# RAVE Experiments

## Project

A Python CLI script for encoding audio into a latent trajectory using RAVE (TorchScript), and decoding it back. Foundation for latent space experimentation.

See `.planning/PROJECT.md` for full context.

## GSD Workflow

This project uses GSD for planning and execution.

- Roadmap: `.planning/ROADMAP.md`
- Requirements: `.planning/REQUIREMENTS.md`
- State: `.planning/STATE.md`

**Next action:** `/gsd-plan-phase 1`

## Key Decisions

- Single Python file (`rave_encode_decode.py`), pure functions, no class
- `encode()` and `decode()` are separate functions with the latent tensor as explicit handoff
- `run_pipeline(model, audio, latent_transform=None)` returns `(latent, reconstructed_audio)`
- Do NOT install the full `rave` Python package — inference only needs `torch.jit.load()`
- Local path detection: has `.ts` suffix or path separator → local; otherwise → HuggingFace repo ID

## Critical Implementation Notes

- Always call `model.eval()` and `map_location=torch.device("cpu")` immediately after `torch.jit.load()`
- Always read `model.sr` and enforce sample rate — mismatch is silent and produces wrong output
- Input tensor shape into `encode()` must be `[1, 1, T]` (batch, mono, samples)
- Wrap all inference in `torch.no_grad()`
- Pad input to multiple of compression ratio before encode; trim output to original length after decode
- Assert `waveform.abs().max() <= 1.0` before encode — un-normalized audio produces garbage silently

## Stack

```
torch>=2.2,<2.5
torchaudio  # must match torch minor version
huggingface_hub>=0.22
soundfile>=0.12.1
numpy>=1.24,<2.0
```
