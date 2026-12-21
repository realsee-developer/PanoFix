# DiffSynth-Studio for PanoFix

This directory contains the FLUX.2 subset used by PanoFix, based on
[DiffSynth-Studio](https://github.com/modelscope/DiffSynth-Studio) 2.1.8.
The original [Apache 2.0 license](LICENSE) applies to the upstream code and
the adapted DiffSynth training examples in the top-level training folder.

PanoFix extends the FLUX.2 transformer and pipeline with aligned cue
adapters and Plücker ray conditioning. The model and VRAM registries,
dataset exports and metric exports are scoped to this distribution. Other
model families, unrelated datasets and optional applications are omitted.
Install in a clean environment to avoid namespace conflicts with other
versions of the diffsynth package.
