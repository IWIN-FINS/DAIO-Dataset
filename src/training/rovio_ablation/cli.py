"""Train and evaluate DAIO velocity models."""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Any


# -----------------------------------------------------------------------------
# Usually only these three paths need editing or CLI overrides; do not pass a raw-data directory.
# -----------------------------------------------------------------------------
from dataset_index import CONFIG, ROOT
from .utils import read_yaml

PROJECT_ROOT = ROOT
DEFAULT_DATA_ROOT = ROOT / read_yaml(CONFIG)["data_root"]
DEFAULT_CONFIG = ROOT / "config/training/horizontal_rpm.yaml"
DEFAULT_MANIFEST = CONFIG
DEFAULT_RUNS_ROOT = ROOT / "outputs/runs"


def _add_data_arguments(parser: argparse.ArgumentParser, *, include_config: bool = True) -> None:
    """Add shared data-reading arguments with consistent semantics across commands."""
    parser.add_argument(
        "--data-root",
        type=Path,
        default=DEFAULT_DATA_ROOT,
        help="Directory containing the split folders and dataset index.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_MANIFEST,
        help="Data-split YAML; defaults to the fixed paper split, which should normally be retained.",
    )
    if include_config:
        parser.add_argument(
            "--config",
            type=Path,
            default=DEFAULT_CONFIG,
            help="Experiment YAML configuration; supplies all parameters not explicitly overridden.",
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train and evaluate DAIO velocity models.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    commands = parser.add_subparsers(dest="command", required=True, title="Available commands")

    show = commands.add_parser("show-config", help="Print the default YAML configuration before editing.")
    show.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="YAML configuration file to display.")

    validate = commands.add_parser("validate", help="Check processed CSV files, 200 Hz timelines, fields, and splits.")
    _add_data_arguments(validate)
    validate.add_argument("--write-report", type=Path, default=None, help="Optionally write the JSON validation report to this file.")

    train = commands.add_parser("train", help="Start a new training run from random initialization without overwriting existing runs.")
    _add_data_arguments(train)
    train.add_argument("--runs-root", type=Path, default=DEFAULT_RUNS_ROOT, help="Parent directory for all experiment runs.")
    train.add_argument("--name", type=str, default=None, help="Experiment identifier saved in the frozen configuration; runs-root controls the output location.")
    train.add_argument("--seed", type=int, default=None, help="Random seed to aid reproducibility in the same environment.")
    train.add_argument("--device", choices=("auto", "cuda", "cpu"), default=None, help="Training device.")
    train.add_argument("--epochs", type=int, default=None, help="Total number of training epochs.")
    train.add_argument("--phase1-epochs", type=int, default=None, help="Number of initial Huber-only epochs.")
    train.add_argument("--batch-size", type=int, default=None, help="Windows per optimization step; reduce if GPU memory is insufficient.")
    train.add_argument("--num-workers", type=int, default=None, help="DataLoader worker processes; start with 0 on Windows.")
    train.add_argument("--learning-rate", type=float, default=None, help="Initial AdamW learning rate.")
    train.add_argument("--weight-decay", type=float, default=None, help="AdamW weight decay.")
    train.add_argument("--grad-clip-norm", type=float, default=None, help="Gradient-norm clipping threshold.")
    train.add_argument("--nll-weight", type=float, default=None, help="Gaussian NLL weight in the second phase.")
    train.add_argument("--log-every-batches", type=int, default=None, help="If positive, also print training loss every N batches.")
    train.add_argument("--plot-dpi", type=int, default=None, help="Resolution of post-training velocity figures.")
    train.add_argument("--deterministic", action="store_true", help="Require deterministic CUDA algorithms; may reduce speed.")
    train.add_argument("--enable-tf32", action="store_true", help="Allow TF32 on RTX GPUs; recommended only for throughput experiments.")
    train.add_argument("--skip-test", action="store_true", help="Skip held-out test plots after training and retain validation results only.")
    train.add_argument("--print-resolved-config", action="store_true", help="Print the configuration after CLI overrides and exit without training.")

    resume = commands.add_parser("resume", help="Resume interrupted training from last.pt in a run directory.")
    resume.add_argument("--run-dir", type=Path, required=True, help="Specific runs/<experiment>/<timestamp> directory to resume.")
    resume.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT, help="Root of the same processed dataset version.")

    evaluate = commands.add_parser("evaluate", help="Evaluate a checkpoint on one numbered test trajectory.")
    evaluate.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    evaluate.add_argument("--test", type=int, choices=range(1, 5), required=True)
    evaluate.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    evaluate.add_argument("--checkpoint", type=Path)
    evaluate.add_argument("--output", type=Path)
    resume.add_argument("--config", type=Path, help="Check the experiment against the saved run configuration.")

    inspect = commands.add_parser("inspect", help="Inspect checkpoint model configuration, input contract, and best metrics.")
    inspect.add_argument("--run-dir", type=Path, required=True, help="Training run directory.")
    inspect.add_argument("--checkpoint", choices=("best", "last"), default="best", help="Checkpoint to inspect.")
    return parser


def _apply_train_overrides(cfg: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    """Override only explicitly supplied arguments so CLI defaults do not silently change YAML settings."""
    cfg = copy.deepcopy(cfg)
    mapping = {
        "name": ("experiment", "name"), "seed": ("experiment", "seed"), "device": ("experiment", "device"),
        "epochs": ("training", "epochs"), "phase1_epochs": ("training", "phase1_epochs"),
        "batch_size": ("training", "batch_size"), "num_workers": ("training", "num_workers"),
        "learning_rate": ("training", "lr"), "weight_decay": ("training", "weight_decay"),
        "grad_clip_norm": ("training", "grad_clip_norm"), "nll_weight": ("training", "nll_weight"),
        "log_every_batches": ("training", "log_every_batches"), "plot_dpi": ("evaluation", "plot_dpi"),
    }
    for argument, (section, key) in mapping.items():
        value = getattr(args, argument)
        if value is not None:
            cfg[section][key] = value
    if args.deterministic:
        cfg["experiment"]["deterministic"] = True
    if args.enable_tf32:
        cfg["experiment"]["tf32"] = True
    if args.skip_test:
        cfg["evaluation"]["evaluate_test_after_training"] = False
    return cfg


def _require_directory(path: Path, label: str) -> None:
    if not path.is_dir():
        raise FileNotFoundError(f"{label} does not exist: {path}")


def main() -> None:
    from rovio_ablation.config import load_config, validate_config
    from rovio_ablation.data import validate_dataset
    from rovio_ablation.engine import evaluate_existing_run, inspect_existing_run, resume_run, train_new
    from rovio_ablation.utils import atomic_json, canonical_json

    args = build_parser().parse_args()
    if args.command == "show-config":
        print(args.config.read_text(encoding="utf-8"), end="")
        return
    if args.command == "validate":
        _require_directory(args.data_root, "Dataset root")
        cfg = load_config(args.config)
        report = validate_dataset(args.manifest, args.data_root, cfg)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        if args.write_report is not None:
            atomic_json(args.write_report, report)
            print(f"Data validation report written to: {args.write_report}")
        return
    if args.command == "train":
        _require_directory(args.data_root, "Dataset root")
        cfg = validate_config(_apply_train_overrides(load_config(args.config), args))
        if args.print_resolved_config:
            print(json.dumps(cfg, ensure_ascii=False, indent=2))
            return
        run_dir = train_new(cfg, args.config, args.manifest, args.data_root, args.runs_root / cfg["experiment"]["name"], PROJECT_ROOT, sys.argv)
        print(f"\nTraining and automatic evaluation completed. Experiment directory:\n{run_dir}")
        return
    if args.command == "resume":
        _require_directory(args.data_root, "Dataset root")
        if args.config and load_config(args.config)["model"] != load_config(args.run_dir / "resolved_config.yaml")["model"]:
            raise ValueError("Resume configuration does not match the saved model.")
        run_dir = resume_run(args.run_dir, args.data_root, PROJECT_ROOT, sys.argv)
        print(f"\nResumed training completed. Experiment directory:\n{run_dir}")
        return
    if args.command == "evaluate":
        from evaluate_network import evaluate
        name = load_config(args.config)["experiment"]["name"]
        default = "paper/no_rpm" if name == "no_rpm" else f"daio/{name}"
        checkpoint = args.checkpoint or ROOT / "models" / (default + ".pt")
        output = args.output or ROOT / "outputs/network" / name / f"test{args.test}.csv"
        evaluate(checkpoint, args.test, args.device, output, args.config)
        return
    if args.command == "inspect":
        print(canonical_json(inspect_existing_run(args.run_dir, args.checkpoint)))
        return
    raise RuntimeError(f"Unknown command: {args.command}")
