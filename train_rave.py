#!/usr/bin/env python3
from __future__ import annotations

"""
RAVE model training pipeline wrapper.

Stages:
  preprocess  — Convert raw audio files to RAVE dataset format
  train       — Train the RAVE model (auto-detects GPU or CPU)
  export      — Export checkpoint to TorchScript (.ts)
  all         — Run preprocess → train → export in sequence

Examples:
  # Full pipeline (GPU auto-detected):
  python train_rave.py --input_path ./audio --name mymodel

  # Train only (dataset already preprocessed):
  python train_rave.py --stage train --name mymodel

  # Export a specific run:
  python train_rave.py --stage export --run ./rave_runs/mymodel_XXXX/

  # Small architecture for limited VRAM:
  python train_rave.py --input_path ./audio --name mymodel --config v2_small

Requirements:
  pip install acids-rave torch torchaudio
  conda install ffmpeg  (required by rave preprocess)

Training time:
  GPU (RTX 3090/4090): 3–6 days for good quality (3M+ steps recommended)
  CPU: impractically slow — only use for pipeline sanity-testing

GPU VRAM requirements:
  v2_small: 8 GB   v2: 16 GB   v3: 32 GB   discrete: 18 GB
"""

import argparse
import subprocess
import sys
from pathlib import Path

import torch


STAGES = ("preprocess", "train", "export", "all")


def detect_device() -> tuple[str, int | None]:
    """Returns (device_type, gpu_index). gpu_index is None for CPU."""
    if torch.cuda.is_available():
        gpu_idx = 0
        name = torch.cuda.get_device_name(gpu_idx)
        vram_gb = torch.cuda.get_device_properties(gpu_idx).total_memory / 1e9
        print(f"Device:  CUDA — {name} ({vram_gb:.1f} GB VRAM)")
        return "cuda", gpu_idx
    else:
        print("Device:  CPU (CUDA not available)")
        print("WARNING: Training on CPU is extremely slow. Use this only to verify the pipeline.")
        return "cpu", None


def run_cmd(cmd: list[str], stage: str) -> None:
    print(f"\n{'='*60}")
    print(f"[{stage}] " + " ".join(cmd))
    print("=" * 60)
    result = subprocess.run(cmd)
    if result.returncode != 0:
        print(f"\nERROR: {stage} exited with code {result.returncode}.", file=sys.stderr)
        sys.exit(result.returncode)


def stage_preprocess(args: argparse.Namespace) -> None:
    cmd = [
        "rave", "preprocess",
        "--input_path", args.input_path,
        "--output_path", args.db_path,
        "--channels", str(args.channels),
        "--sampling_rate", str(args.sr),
    ]
    if args.lazy:
        cmd.append("--lazy")
    run_cmd(cmd, "preprocess")


def stage_train(args: argparse.Namespace, device_type: str, gpu_idx: int | None) -> None:
    batch_size = args.batch
    if batch_size is None:
        # 16 GB VRAM fits batch=8 for v2; halve for CPU to keep memory pressure low
        batch_size = 8 if device_type == "cuda" else 1

    cmd = [
        "rave", "train",
        "--db_path", args.db_path,
        "--out_path", args.out_path,
        "--name", args.name,
        "--channels", str(args.channels),
        "--batch", str(batch_size),
        "--val_every", str(args.val_every),
    ]
    for cfg in args.config:
        cmd += ["--config", cfg]
    for aug in args.augment:
        cmd += ["--augment", aug]
    # RAVE requires --gpu -1 explicitly for CPU; omitting the flag skips training on Mac
    cmd += ["--gpu", str(gpu_idx) if gpu_idx is not None else "-1"]

    print(f"Batch size: {batch_size} ({'auto' if args.batch is None else 'explicit'})")
    run_cmd(cmd, "train")


def stage_export(args: argparse.Namespace) -> None:
    run_path = args.run
    if not run_path:
        # Auto-detect most recently modified run directory
        out = Path(args.out_path)
        candidates = sorted(
            out.glob(f"{args.name}_*"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if not candidates:
            print(
                f"ERROR: No run directories matching '{args.name}_*' found in {args.out_path}.\n"
                "Pass --run /path/to/run to specify explicitly.",
                file=sys.stderr,
            )
            sys.exit(1)
        run_path = str(candidates[0])
        print(f"Run:     {run_path} (auto-detected)")

    config_gin = Path(run_path) / "config.gin"
    if not config_gin.exists():
        print(
            f"ERROR: {config_gin} not found.\n"
            "Training was likely killed before initialization completed.\n"
            "Re-run training and wait until you see step logs before stopping it.",
            file=sys.stderr,
        )
        sys.exit(1)

    cmd = [
        "rave", "export",
        "--run", run_path,
        "--channels", str(args.channels),
        "--sr", str(args.sr),
    ]
    if args.streaming:
        cmd.append("--streaming")
    run_cmd(cmd, "export")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="RAVE model training pipeline (preprocess → train → export).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    parser.add_argument(
        "--stage",
        choices=STAGES,
        default="all",
        metavar="STAGE",
        help=f"Pipeline stage: {{{', '.join(STAGES)}}} (default: all)",
    )

    # Paths
    io = parser.add_argument_group("paths")
    io.add_argument("--input_path", metavar="DIR", help="Raw audio folder (WAV/MP3/OGG; required for preprocess)")
    io.add_argument("--db_path", default="./rave_dataset", metavar="DIR", help="Preprocessed dataset path (default: ./rave_dataset)")
    io.add_argument("--out_path", default="./rave_runs", metavar="DIR", help="Training output directory (default: ./rave_runs)")
    io.add_argument("--run", metavar="DIR", help="Specific run directory for export (auto-detected if omitted)")

    # Audio
    audio = parser.add_argument_group("audio")
    audio.add_argument("--name", default="mymodel", metavar="NAME", help="Model name (default: mymodel)")
    audio.add_argument("--channels", type=int, default=1, choices=[1, 2], help="Audio channels — 1=mono, 2=stereo (default: 1; stereo support is limited)")
    audio.add_argument("--sr", type=int, default=44100, metavar="HZ", help="Sample rate in Hz (default: 44100)")

    # Architecture
    arch = parser.add_argument_group("architecture")
    arch.add_argument(
        "--config",
        action="append",
        default=[],
        metavar="CFG",
        help=(
            "RAVE config (repeatable). Architecture: v1, v2, v2_small, v3, discrete. "
            "Modifier: causal, noise, hybrid. Regularization: wasserstein, spherical. "
            "Default: v2"
        ),
    )
    arch.add_argument(
        "--augment",
        action="append",
        default=[],
        metavar="AUG",
        help="Training augmentation (repeatable): mute, compress, gain",
    )

    # Training
    train = parser.add_argument_group("training")
    train.add_argument("--batch", type=int, default=None, metavar="N", help="Batch size (default: 8 on GPU, 1 on CPU)")
    train.add_argument("--val_every", type=int, default=5000, metavar="N", help="Checkpoint interval in steps (default: 5000)")

    # Preprocess options
    pre = parser.add_argument_group("preprocess")
    pre.add_argument("--lazy", action="store_true", help="Skip conversion; read raw files during training (higher CPU load)")

    # Export options
    exp = parser.add_argument_group("export")
    exp.add_argument("--streaming", action="store_true", default=True, help="Export with streaming/cached convolutions (default: on; required for realtime use)")
    exp.add_argument("--no-streaming", dest="streaming", action="store_false", help="Disable streaming export")

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if not args.config:
        args.config = ["v2"]

    print(f"Stage:   {args.stage}")
    print(f"Model:   {args.name}  config={'+'.join(args.config)}  channels={args.channels}  sr={args.sr}")
    print(f"Paths:   db={args.db_path}  out={args.out_path}")

    device_type, gpu_idx = detect_device()

    needs_preprocess = args.stage in ("preprocess", "all")
    if needs_preprocess and not args.input_path:
        print("ERROR: --input_path is required for the preprocess stage.", file=sys.stderr)
        sys.exit(1)

    Path(args.db_path).mkdir(parents=True, exist_ok=True)
    Path(args.out_path).mkdir(parents=True, exist_ok=True)

    if args.stage == "preprocess":
        stage_preprocess(args)
    elif args.stage == "train":
        stage_train(args, device_type, gpu_idx)
    elif args.stage == "export":
        stage_export(args)
    elif args.stage == "all":
        stage_preprocess(args)
        stage_train(args, device_type, gpu_idx)
        stage_export(args)

    print("\nDone.")


if __name__ == "__main__":
    main()
