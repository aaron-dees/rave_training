# RAVE Experiments

## What This Is

A CLI script for encoding audio into a latent trajectory using a trained RAVE model, then decoding that trajectory back to audio. Built as a foundation for experimenting with RAVE's latent space — round-trip fidelity first, latent manipulation later.

## Core Value

Audio goes in, latent is computed in-memory, audio comes out — with encode and decode cleanly separated so the latent can be intercepted and altered in future experiments.

## Requirements

### Validated

(None yet — ship to validate)

### Active

- [ ] Load a RAVE model from a local `.ts` (TorchScript) file path
- [ ] Load a RAVE model from a HuggingFace model ID (Intelligent Instruments Lab collection)
- [ ] Encode input audio (WAV) through RAVE's encoder to a latent trajectory
- [ ] Decode the latent trajectory back to audio through RAVE's decoder
- [ ] Save decoded audio as a WAV file
- [ ] CLI interface: `--model`, `--input`, `--output` arguments
- [ ] Encode and decode steps are clearly separated in code (ready for latent manipulation)

### Out of Scope

- Saving the latent trajectory to disk — not needed yet; in-memory pipeline only
- Latent manipulation / interpolation — future work once round-trip is verified
- Training RAVE models — using pretrained `.ts` checkpoints only

## Context

- RAVE: https://github.com/acids-ircam/rave — real-time audio variational autoencoder by ACIDS/IRCAM
- Pretrained models: https://huggingface.co/Intelligent-Instruments-Lab/rave-models
- RAVE models export as TorchScript (`.ts`), loaded via `torch.jit.load()`
- The model exposes `encode()` and `decode()` methods on the loaded script
- Project is greenfield — experimentation focus, not production use

## Constraints

- **Tech stack**: Python + PyTorch (torch.jit) — RAVE's native export format
- **Audio I/O**: torchaudio or soundfile for reading/writing WAV
- **Model interface**: Must match RAVE's actual `.ts` API (encode/decode methods and expected tensor shapes)

## Key Decisions

| Decision | Rationale | Outcome |
|----------|-----------|---------|
| CLI script over notebook | Easier to iterate and compose with other tools | — Pending |
| In-memory latent (no disk save) | Simplest path for round-trip; save format is a future decision | — Pending |
| Support both local path and HuggingFace | Flexibility for own trained models vs. community pretrained | — Pending |

## Evolution

This document evolves at phase transitions and milestone boundaries.

**After each phase transition:**
1. Requirements invalidated? → Move to Out of Scope with reason
2. Requirements validated? → Move to Validated with phase reference
3. New requirements emerged? → Add to Active
4. Decisions to log? → Add to Key Decisions
5. "What This Is" still accurate? → Update if drifted

**After each milestone:**
1. Full review of all sections
2. Core Value check — still the right priority?
3. Audit Out of Scope — reasons still valid?
4. Update Context with current state

---
*Last updated: 2026-06-24 after initialization*
