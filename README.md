# PanoFix

**Scaffold-Conditioned Restoration for Poisson-Rendered Panoramas** · AAAI 2027

PanoFix restores a degraded panoramic render using a posed reference panorama.
A Poisson scaffold supplies the target layout. Plücker rays tie the target
and the reference to their respective camera poses.

[Project page files](https://github.com/realsee-developer/PanoFix/tree/codex/project-page) ·
[Paper PDF](https://github.com/realsee-developer/PanoFix/blob/codex/project-page/PanoFix.pdf) ·
[Model weights](https://huggingface.co/RealseeTechnology/PanoFix) · [Inference](infer.py) · [Training](training)

## Run inference

Use a fresh Python 3.10 environment and a BF16-capable CUDA GPU. The demo
was run with PyTorch 2.6.0 and CUDA 12.6 on NVIDIA L20.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
```

Provide a local [FLUX.2-klein-4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B)
snapshot with the tokenizer, two text encoder shards, transformer and VAE.
Request access to the [PanoFix adapter](https://huggingface.co/RealseeTechnology/PanoFix).
Once approved, sign in to Hugging Face and run

```bash
hf download RealseeTechnology/PanoFix step-9000.safetensors --local-dir checkpoints
```

The demo loader checks the SHA-256 digest of `step-9000.safetensors` before loading it.

```bash
python infer.py \
  --base models/FLUX.2-klein-4B \
  --checkpoint checkpoints/step-9000.safetensors \
  --raw data/raw.png --target-cam data/target.cam \
  --reference data/ref.png --reference-cam data/reference.cam \
  --output outputs/restored.png
```

Use two 2:1 equirectangular images. Supply the camera of the Poisson render
and the camera of the reference in the same world frame. Each camera file
contains 12 whitespace-separated numbers, the translation vector followed by
the row-major 3 × 3 rotation for the world-to-camera transform `x_cam = R x_world + t`.
Use a new output filename for each run.

The demo produces a 2048 × 1024 PNG with seed 42. Each of the 50 denoising
steps blends predictions at 0° and 180° longitude, giving 100 model calls.
The VAE decodes with horizontal wraparound. The 4K tour textures are enhanced
for display and the interactive Gaussian scenes are separate demo assets.

## Model and training

- [Transformer and cue adapters](third_party/DiffSynth-Studio/diffsynth/models/flux2_dit.py)
- [Plücker rays](third_party/DiffSynth-Studio/diffsynth/models/plucker_embedding.py)
- [FLUX.2 pipeline](third_party/DiffSynth-Studio/diffsynth/pipelines/flux2_image.py)
- [Training module](training/train_1218_plucker.py) and [loss](training/loss_denoising_plucker.py)

The checkpoint uses rank-32 LoRA, a 128-wide Plücker adapter and 256-wide
cue adapters. The checkpoint registers cue indices 15, 30 and 45. Klein 4B
has 20 single-stream blocks, so only zero-based index 15 executes.

For the training example, install the training extras and supply your own
training and validation manifests. Each JSON array contains records with
absolute image paths. The two edit images are ordered as degraded target
then reference. The training camera lookup uses the first eight filename
characters and the parent directory above `obj_render_pano`. For example,
`/scene/obj_render_pano/00000001.png` uses `/scene/00000001.cam`.

```json
[{
  "image": "/scene/ground_truth/00000001.png",
  "edit_image": ["/scene/obj_render_pano/00000001.png", "/scene/obj_render_pano/00000002.png"]
}]
```

```bash
python -m pip install -e './third_party/DiffSynth-Studio[training]'
bash training/train.sh models/FLUX.2-klein-4B data/train.json data/eval.json outputs/run
```

The example defaults to offline W&B logging. Evaluation and perceptual loss
require LPIPS weights. Training data, base weights and the trained adapter
are excluded from Git.

## Preview the project page locally

The static site lives on the separate `codex/project-page` branch. Fetch
that branch only when you need the full demo. To clone only the code, use
`git clone --single-branch --branch main git@github.com:realsee-developer/PanoFix.git`.

```bash
git fetch origin refs/heads/codex/project-page
git worktree add --detach ../PanoFix-site FETCH_HEAD
python -m http.server 8173 --bind 127.0.0.1 --directory ../PanoFix-site
```

Open [the introduction](http://127.0.0.1:8173/) or go straight to
[the Gaussian walkthrough](http://127.0.0.1:8173/#walks). Use a WebGL 2
browser. Drag to turn and move with WASD, the floor plan or the touch joystick.

## Licenses

Copyright (c) 2026 如视 Realsee

The original PanoFix code and the PanoFix adapter weights are licensed under
[Creative Commons Attribution-NonCommercial 4.0 International](https://creativecommons.org/licenses/by-nc/4.0/).
See [LICENSE](LICENSE) for the full terms.

Third-party components retain their own licenses. See the
[DiffSynth-Studio notices](third_party/DiffSynth-Studio/README.md) and
[Apache 2.0 license](third_party/DiffSynth-Studio/LICENSE) for the upstream
code and adapted training examples. The FLUX.2 base model is distributed
separately under its own license. The project page includes separate notices
for Three.js and its fonts. Datasets and captured scenes are separate assets.
