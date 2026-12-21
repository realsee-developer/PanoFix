"""DDP training state stored separately from portable LoRA safetensors."""
import json
import os
import random
import uuid
import hashlib
from pathlib import Path

import numpy as np
import torch


class TrainingState:
    def __init__(self, accelerator, optimizer, scheduler, logger, args, dataset):
        if accelerator.distributed_type.name not in ("NO", "MULTI_GPU", "MULTI_CPU"):
            raise ValueError("Separate training-state checkpoints currently support DDP only")
        self.accelerator = accelerator
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.logger = logger
        self.root = Path(args.output_path) / "training_state"
        self.progress = {"epoch": 0, "next_batch": 0, "global_step": 0}
        self.contract = {
            "dataset": os.path.realpath(args.dataset_base_path),
            "dataset_size": len(dataset),
            "cache_entries_sha256": hashlib.sha256(
                "\n".join(getattr(dataset, "cached_data", [])).encode()
            ).hexdigest(),
            "world_size": accelerator.num_processes,
            "gradient_accumulation_steps": accelerator.gradient_accumulation_steps,
            "data_seed": args.training_data_seed,
            "lora_rank": args.lora_rank,
            "lora_target_modules": args.lora_target_modules,
            "learning_rate": args.learning_rate,
            "weight_decay": args.weight_decay,
        }
        self.pending_rng = None

    def rng_state(self):
        return {"python": random.getstate(), "numpy": np.random.get_state(),
                "torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state(self.accelerator.device)
                if self.accelerator.device.type == "cuda" else None}

    def restore_rng(self):
        if self.pending_rng is None:
            return
        state = self.pending_rng
        random.setstate(state["python"])
        np.random.set_state(state["numpy"])
        torch.set_rng_state(state["torch"])
        if state["cuda"] is not None:
            torch.cuda.set_rng_state(state["cuda"], self.accelerator.device)
        self.pending_rng = None

    def save(self, lora_path):
        acc = self.accelerator
        if not acc.sync_gradients:
            raise RuntimeError("Save training state only at an optimizer update boundary")
        self.progress["global_step"] = self.logger.num_steps
        name = Path(lora_path).stem
        destination = self.root / name
        # A shared temporary directory is published only after every rank saves.
        token = [uuid.uuid4().hex if acc.is_main_process else None,
                 destination.exists() if acc.is_main_process else None]
        if acc.num_processes > 1:
            torch.distributed.broadcast_object_list(token, src=0)
        if token[1]:
            raise FileExistsError(f"Training state already exists: {destination}")
        temporary = self.root / ("." + name + "." + token[0])
        if acc.is_main_process:
            temporary.mkdir(parents=True)
        acc.wait_for_everyone()
        torch.save(self.rng_state(), temporary / f"rng-rank-{acc.process_index}.pt")
        if acc.is_main_process:
            payload = {"optimizer": self.optimizer.state_dict(),
                       "scheduler": self.scheduler.state_dict(),
                       "scaler": acc.scaler.state_dict() if acc.scaler is not None else None}
            torch.save(payload, temporary / "optimizer.pt")
        acc.wait_for_everyone()
        if acc.is_main_process:
            metadata = {"format_version": 1, "contract": self.contract,
                        "progress": dict(self.progress),
                        "lora_checkpoint": str(Path(lora_path).resolve())}
            (temporary / "progress.json").write_text(json.dumps(metadata, indent=2))
            temporary.rename(destination)
            print(f"TRAINING_STATE_SAVED step={self.logger.num_steps} path={destination}", flush=True)
        acc.wait_for_everyone()

    def load(self, directory):
        directory = Path(directory)
        metadata = json.loads((directory / "progress.json").read_text())
        if metadata["format_version"] != 1 or metadata["contract"] != self.contract:
            raise ValueError("Training state does not match dataset, world size, accumulation, seed, or LoRA configuration")
        payload = torch.load(directory / "optimizer.pt",
                             map_location="cpu", weights_only=False)
        self.optimizer.load_state_dict(payload["optimizer"])
        self.scheduler.load_state_dict(payload["scheduler"])
        if payload["scaler"] is not None:
            if self.accelerator.scaler is None:
                raise ValueError("Saved gradient scaler is incompatible with this run")
            self.accelerator.scaler.load_state_dict(payload["scaler"])
        self.progress = metadata["progress"]
        self.logger.num_steps = self.progress["global_step"]
        self.pending_rng = torch.load(directory / f"rng-rank-{self.accelerator.process_index}.pt",
                                      map_location="cpu", weights_only=False)
        print(f"TRAINING_STATE_LOADED {self.progress}", flush=True)


def resume_lora_path(directory):
    metadata = json.loads((Path(directory) / "progress.json").read_text())
    path = metadata["lora_checkpoint"]
    if not Path(path).is_file():
        raise FileNotFoundError(path)
    return path
