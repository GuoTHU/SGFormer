"""Evaluate at a fixed threshold of 0.5. Multiple v2 checkpoints contribute equally to the mean probability."""

import argparse
import csv
import json
import os
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vesselseg.config import load_config
from vesselseg.data.feature_loader import load_image, load_label_roi, scan_cases
from vesselseg.engine.predictor import predict_case
from vesselseg.metrics import THRESHOLD, binarize, compute_metrics, summarize
from vesselseg.models import build_model
from vesselseg.utils.checkpoint import load_checkpoint
from vesselseg.utils.device import resolve_device
from vesselseg.utils.logger import get_logger
from vesselseg.utils.runs import latest_run_dir


def evaluation_arguments(parser):
    parser.add_argument("--config", help="Use the configuration next to each checkpoint by default, or locate the latest run in the current group")
    parser.add_argument("--checkpoint", nargs="+", type=Path, help="Paths to one or more v2 checkpoints")
    parser.add_argument("--cases", default="all", help="Evaluate the full test set by default or provide comma-separated case IDs for debugging")
    parser.add_argument("--output", type=Path, help="Separate output directory for evaluating multiple seeds or checkpoints")


def load_members(checkpoints=None, cfg=None):
    """Use each member's own architecture and require identical case splits across members."""
    latest = not checkpoints
    if latest:
        cfg = cfg or load_config()
        checkpoints = [latest_run_dir(cfg) / cfg["inference"]["checkpoint"]]
    paths = [Path(p).resolve() for p in checkpoints]
    if len(paths) != len(set(paths)):
        raise ValueError("Duplicate checkpoint path")
    batch_size = cfg["inference"]["batch_size"] if cfg else None
    members, metadata = [], []
    for path in paths:
        snapshot = path.parent / "config_used.yaml"
        if snapshot.is_file():
            member = load_config(snapshot)
        elif cfg and len(paths) == 1:
            member = cfg
        else:
            raise FileNotFoundError(f"Missing checkpoint configuration {snapshot}")
        if cfg is None:
            cfg = member
        for side in ("train", "test"):
            if member["data"][side] != cfg["data"][side]:
                raise ValueError(f"The data.{side} split for {path} differs from the evaluation split. Check the training and test cases")
        if batch_size is not None:
            member["inference"]["batch_size"] = batch_size
        if latest:
            # Use current inference settings for the latest run and saved configurations for explicit checkpoint paths.
            step = cfg["inference"].get("step", member["patch"]["out_size"])
            if step > member["patch"]["out_size"]:
                raise ValueError("Inference stride cannot exceed the output width of the selected model")
            member["inference"].update(step=step, views=cfg["inference"]["views"])
        device = resolve_device(cfg)
        model = build_model(member)
        state = load_checkpoint(path, model, device="cpu", expected_model_name="v2")
        members.append((model.to(device).eval(), member))
        metadata.append({"seed": member["run"]["seed"], "epoch": state["epoch"],
                         "stride": member["patch"]["sample_step"], "path": path})
    return cfg, members, metadata, device


def output_dir(metadata, output, full):
    """Keep subset, ensemble, and non-best checkpoint results separate from the standard test report."""
    if output:
        return Path(output)
    first = metadata[0]["path"]
    if len(metadata) == 1 and first.name == "best.pt" and full:
        return first.parent
    tag = "subset" if not full else "ensemble" if len(metadata) > 1 else first.stem
    return first.parent / f"{tag}_{datetime.now():%Y%m%d_%H%M%S_%f}"


def render(folder, side, cid, prob, label):
    from vesselseg.utils.visualize import save_binary_image, save_gray_image, save_segmentation_panel
    pred = binarize(prob)
    image = load_image(side, cid)
    save_gray_image(prob, folder / "gray" / f"{cid}.png")
    save_binary_image(pred, folder / "binary" / f"{cid}.png")
    save_segmentation_panel(image, prob, pred, label, folder / "panel" / f"{cid}.png",
                            case_id=cid, threshold=THRESHOLD)


def evaluate(checkpoints=None, cfg=None, cases="all", visualize=0, output=None, *, views=None, inference_step=None, save_prob=False):
    cfg, members, metadata, device = load_members(checkpoints, cfg)
    if views is not None or inference_step is not None:
        if output is None:
            raise ValueError("Specify --output when overriding inference settings")
        for _, member in members:
            infer = member["inference"]
            if views is not None:
                if views not in (1, 4, 8):
                    raise ValueError("views must be 1, 4, or 8")
                infer["views"] = views
            if inference_step is not None:
                if not 1 <= inference_step <= member["patch"]["out_size"]:
                    raise ValueError("Inference stride cannot exceed the output width of any member")
                infer["step"] = inference_step
    for item, (_, member) in zip(metadata, members):
        item["views"] = member["inference"].get("views",1)
        item["inference_step"] = member["inference"].get("step",member["patch"]["out_size"])
    side = cfg["data"]["test"]
    ids = scan_cases(side, cases)
    full = set(ids) == set(scan_cases(side))
    if not checkpoints and output is None and full and metadata[0]["path"].name == "best.pt":
        # Preserve the original report when reevaluating the latest run with different inference settings.
        output = metadata[0]["path"].parent / f"replay_{datetime.now():%Y%m%d_%H%M%S_%f}"
    run = output_dir(metadata, output, full)
    logger = get_logger("test", run)
    logger.info(f"{device} | {len(members)} v2 models | evaluating {len(ids)}/{len(side['cases'])} cases")
    rows = []
    if save_prob:
        prob_dir = run / "vis" / "test" / "prob"
        prob_dir.mkdir(parents=True, exist_ok=True)
    for i, cid in enumerate(ids, 1):
        prob = predict_case(members, side, cid, device)
        pred = binarize(prob)
        if save_prob:
            np.save(prob_dir / f"{cid}.npy", prob, allow_pickle=False)
        label, mask = load_label_roi(side, cid)
        if prob.shape != mask.shape:
            raise ValueError(f"Prediction and RoI dimensions differ for {cid}")
        metrics = compute_metrics(prob, pred, label, mask)
        rows.append({"dataset": side["cases"][cid], "case": cid, **metrics})
        logger.info(f"[{i}/{len(ids)}] {cid} Dice@0.5={metrics['dice']:.6f}")
        if visualize < 0 or i <= visualize:
            render(run / "vis" / "test", side, cid, prob, label)

    mean = summarize(rows)
    result = {"threshold": THRESHOLD, "postprocess": False, "complete_test": full,
              "count": len(rows), "expected_count": len(side["cases"]),
              "mean_dice": mean["dice"], "cases": ids, "members": []}
    for item in metadata:
        result["members"].append({**item, "path": Path(os.path.relpath(item["path"], run)).as_posix()})
    target = run / "test"
    target.mkdir(parents=True, exist_ok=True)
    with (target / "metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        writer.writerow({"dataset": "ALL", "case": "MEAN", **mean})
    (target / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2,
                                                    allow_nan=False) + "\n", encoding="utf-8")
    logger.info(f"{'Full test set' if full else 'Debug subset'} | Mean Dice@0.5={mean['dice']:.6f} | {target}")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate SGFormer v2 at a fixed threshold of 0.5")
    evaluation_arguments(parser)
    parser.add_argument("--visualize", type=int, default=0, help="Visualize the first N cases (-1 for all, 0 to skip)")
    parser.add_argument("--views", type=int, choices=[1,4,8], help="Number of transformations per window. Requires --output")
    parser.add_argument("--inference-step", type=int, help="Override the inference stride for all models. Requires --output")
    parser.add_argument("--save-prob", action="store_true", help="Save floating-point probabilities for Step 3")
    args = parser.parse_args()
    evaluate(args.checkpoint, load_config(args.config) if args.config else None,
             args.cases, args.visualize, args.output, views=args.views, inference_step=args.inference_step, save_prob=args.save_prob)
