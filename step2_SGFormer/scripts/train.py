"""Train SGFormer v2. Command-line overrides apply only to this run and its saved configuration."""

import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch
import yaml

from vesselseg.config import load_config
from vesselseg.data.augment import build_augment
from vesselseg.data.cached import CachedBatches, PhaseBatches
from vesselseg.data.dataset import PatchDataset, fixed_pixel_split
from vesselseg.data.feature_loader import scan_cases
from vesselseg.engine import Trainer
from vesselseg.models import build_model
from vesselseg.utils.device import resolve_device
from vesselseg.utils.logger import get_logger
from vesselseg.utils.runs import mark_complete, new_run_dir, save_config_snapshot


def training_arguments(parser):
    parser.add_argument("--config", help="Defaults to step2_SGFormer/config.yaml")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--stride", type=int, help="Training stride patch.sample_step (default 4)")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--name", help="Run name for run.experiment_name")
    parser.add_argument("--save-every", type=int, help="Save an extra checkpoint every N epochs (0 to disable)")
    parser.add_argument("--train-cases", help="Comma-separated subset of the configured training cases")
    parser.add_argument("--high-dice", action="store_true", help="Use binary High Dice masks from Step 1.2 as training targets")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                        help="Override an existing setting, e.g. --set train.lr=0.003. May be repeated")


def training_config(args):
    fields = {"train.epochs": args.epochs, "patch.sample_step": args.stride,
              "run.seed": args.seed, "run.experiment_name": args.name,
              "train.save_every": args.save_every}
    overrides = {key: val for key, val in fields.items() if val is not None}
    if args.high_dice:
        overrides["data.training_target"] = "step1_2"
    for pair in args.set:
        key, sep, value = pair.partition("=")
        if not sep or not key or not value or key in overrides:
            raise ValueError(f"Invalid or duplicate override {pair}")
        overrides[key] = yaml.safe_load(value)
    cfg = load_config(args.config, overrides)
    train_side = cfg["data"]["train"]
    if args.train_cases is not None:
        ids = scan_cases(train_side, args.train_cases)
        train_side["cases"] = {cid: train_side["cases"][cid] for cid in ids}

    return cfg


def train(cfg):
    train_side = cfg["data"]["train"]
    seed = cfg["run"]["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    device = resolve_device(cfg)
    run_dir = new_run_dir(cfg)
    save_config_snapshot(cfg, run_dir)  # Save the effective settings with the checkpoint for evaluation and visualization.
    logger = get_logger("train", run_dir)
    logger.info(f"Run {cfg['run']['experiment_name']} | model {cfg['model'].get('name')} | device {device}")
    logger.info(f"Run directory {run_dir}")

    logger.info(f"Training labels {train_side['target']} | cases {scan_cases(train_side)} | seed={seed} | "
                f"stride={cfg['patch']['sample_step']}")
    dataset = PatchDataset(cfg, side="train")
    if len(dataset) < 2:
        raise ValueError("Fewer than two valid training patches. Check the RoI and patch.sample_step")
    # Sample 90% of the reference grid per epoch. Only the fixed pixel mask defines validation.
    epoch_size = len(dataset) - max(1, len(dataset) // 10)
    options = cfg["train"]
    dataset, val_ds = fixed_pixel_split(dataset, options["val_seed"])
    logger.info("Fixed validation region with %d pixels", sum(c["mask"].sum() for c in val_ds.cases.values()))
    mix = build_augment(options["aug"], seed)
    if mix is not None:
        logger.info("Training augmentation %s", options["aug"])
    train_loader = PhaseBatches(
        dataset, epoch_size, options["batch_size"], device, phase_seed=seed, mix=mix,
        square_seed=seed if options["square_aug"] else None, jitter=options["contrast_jitter"],
    )
    val_loader = CachedBatches(val_ds, options["batch_size"], device)

    model = build_model(cfg)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Trainable parameters {n_params}")

    trainer = Trainer(cfg, model, device, run_dir, logger)
    trainer.fit(train_loader, val_loader)
    mark_complete(run_dir)
    return run_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train SGFormer v2")
    training_arguments(parser)
    train(training_config(parser.parse_args()))
