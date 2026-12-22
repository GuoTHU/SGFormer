"""Combine Step 2 probabilities with structural responses to produce binary vessel masks."""
import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
import sys

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))

from step1_preprocessing.jerman.inputs import check_custom_inputs
from step2_SGFormer.vesselseg.utils.runs import mark_complete
from methods.config import DEFAULT_CONFIG, METHODS, load_config
from methods.image_io import read_map, save_mask
from methods.predict_adaptive import infer
from methods.predict_sgapl import segment
from methods.ridges import process


def latest_prob_dir(features):
    """Read probability maps from the latest complete Step 2 run."""
    root = features / "step2_output_SGFormer"
    pointer = root / "latest.txt"
    if not pointer.is_file():
        raise FileNotFoundError(
            f"Run Step 2 on all of {features.name} first, or specify the probability directory with --prob-dir"
        )
    run = pointer.read_text(encoding="utf-8").strip()
    if not run or Path(run).name != run or run in (".", ".."):
        raise ValueError(f"Invalid run directory name. Check {pointer}")
    return root / run / "vis" / "test" / "prob"


def verify_run(features, prob_dir, dataset):
    """Verify the automatically selected prediction set before using it."""
    metadata = prob_dir.parents[2] / "run.json"
    record = json.loads(metadata.read_text(encoding="utf-8")) if metadata.exists() else {}
    if dataset == "mydata":
        _, digest = check_custom_inputs(ROOT / "datasets" / dataset, features)
        if record.get("input_digest") != digest:
            raise ValueError("Step 2 predictions do not match the current images. Rerun Step 2 for mydata.")
    if record and set(record["cases"]) != {p.stem for p in prob_dir.glob("*.npy")}:
        raise ValueError(f"Incomplete or unexpected probability maps in {prob_dir}. Rerun Step 2.")
    return record


def predict(file, method, dataset="ARCADE", *, config=None, high_dice=False):
    """Use the probability map and only the structural responses and pseudo-labels required by the selected method."""
    config = config or load_config()
    if method not in METHODS:
        raise ValueError(f"Unknown method {method}")
    cid = file.stem
    p = np.load(file, allow_pickle=False)
    if p.ndim != 2 or not np.issubdtype(p.dtype, np.floating):
        raise ValueError(f"Expected a 2D floating-point probability map in {file}")
    if not np.isfinite(p).all() or p.size == 0 or p.min() < 0 or p.max() > 1:
        raise ValueError(f"Expected a nonempty map with finite probabilities in [0, 1] in {file}")
    p = np.ascontiguousarray(p, dtype=np.float32)
    features = ROOT / "datasets_pipeline_outputs" / dataset
    hd = features / "step1_2_output_HighDiceJerman"
    if method != "ridges":
        if high_dice:
            pseudo = hd / "binary" / f"{cid}.png"
        else:
            name = str(int(cid)) if dataset == "ARCADE" else cid
            pseudo = ROOT / "datasets" / dataset / "SGA_PL" / f"{name}_fake_label.png"
        if not pseudo.is_file():
            hint = "Rerun Step 1.2." if high_dice else "Use --high-dice for automatic Step 1.2 masks."
            raise FileNotFoundError(f"Missing {pseudo}. {hint}")
        s = read_map(pseudo, p.shape, binary=True)
        if method == "light":
            return segment(p, s, "light", config=config)
    hr = features / "step1_3_output_HighRecallHeatmap"
    h, r, x = [read_map(folder / f"{cid}.png", p.shape) for folder in (hd, hr, hd / "raw")]
    if method == "ridges":
        return process(p, h, r, x, **config.ridges)
    if method == "full":
        return segment(p, s, "full", hd=h, hr=r, raw=x, config=config)
    return infer(p, s, h, r, x, protect=method == "core", config=config)


def evaluate_arcade(out, files):
    """Load ARCADE annotations and RoI masks for scoring after generating all predictions."""
    sys.path.insert(0, str(ROOT / "step2_SGFormer"))
    from vesselseg.config import load_config as load_model_config
    from vesselseg.data.feature_loader import load_label_roi
    from vesselseg.metrics import compute_metrics, summarize

    side = load_model_config()["data"]["test"]
    rows = []
    for file in files:
        cid = file.stem
        y, roi = load_label_roi(side, cid)
        mask = read_map(out / f"{cid}.png", roi.shape, binary=True)
        metrics = compute_metrics(mask, mask, y, roi, with_auc=False)
        rows.append(dict(dataset="ARCADE", case=cid, **metrics))
    avg = summarize(rows)
    with (out / "metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        writer.writerow(dict(dataset="ALL", case="MEAN", **avg))
    print(f"ARCADE | {len(rows)} cases | Mean Dice@0.5={avg['dice']:.6f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="Step 3 YAML configuration")
    parser.add_argument("--dataset", choices=("ARCADE", "mydata"), default="ARCADE")
    parser.add_argument("--case", nargs="+", help="Image names without extensions (default all)")
    parser.add_argument("--prob-dir", type=Path, help="Directory containing .npy probability maps")
    parser.add_argument(
        "--high-dice", action="store_true", help="Use Step 1.2 binary masks instead of SGA-PL"
    )
    parser.add_argument(
        "--method",
        choices=METHODS,
        help="Override the dataset default in config.yaml. The ridges method needs no pseudo-labels",
    )
    parser.add_argument("--out-dir", type=Path, help="New output directory (default timestamped)")
    parser.add_argument("--evaluate", action="store_true", help="Compute metrics for the ARCADE test set")
    args = parser.parse_args()
    if args.evaluate and args.dataset != "ARCADE":
        parser.error("--evaluate is available only for ARCADE")
    try:
        config = load_config(args.config)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    features = ROOT / "datasets_pipeline_outputs" / args.dataset
    try:
        prob_dir = args.prob_dir or latest_prob_dir(features)
        record = {} if args.prob_dir else verify_run(features, prob_dir, args.dataset)
    except (FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))
    method = args.method or config.defaults[args.dataset]
    high_dice = args.high_dice or record.get("training_target") == "step1_2"
    if args.case:
        if any(not cid or Path(cid).name != cid or cid in (".", "..") for cid in args.case):
            parser.error("Provide image names without directory paths")
        ids = list(dict.fromkeys(args.case))
        if args.dataset == "ARCADE":
            if any(not cid.isdecimal() or not 1 <= int(cid) <= 99 for cid in ids):
                parser.error("ARCADE case IDs must be between 01 and 99")
            ids = list(dict.fromkeys(f"{int(cid):02d}" for cid in ids))
        files = [prob_dir / f"{cid}.npy" for cid in ids]
    else:
        pattern = "[0-9][0-9].npy" if args.dataset == "ARCADE" else "*.npy"
        files = sorted(prob_dir.glob(pattern))
    if not files or not all(file.is_file() for file in files):
        parser.error(f"Check the probability maps in {prob_dir}")
    out = (
        args.out_dir
        or features / "step3_output_Postprocess" / f"{method}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    )
    if out.exists():
        parser.error(
            f"Output directory {out} already exists. Choose a new directory to preserve existing results"
        )
    out.mkdir(exist_ok=False, parents=True)
    cv2.setNumThreads(1)
    empty = []
    for file in files:
        try:
            result = predict(file, method, args.dataset, config=config, high_dice=high_dice)
            if args.dataset == "mydata" and not args.prob_dir:
                cache = features / "step1_1_output_preprocess" / f"{file.stem}.npz"
                with np.load(cache, allow_pickle=False) as data:
                    result = result & data["roi"].astype(bool)
        except (FileNotFoundError, ValueError) as exc:
            parser.error(str(exc))
        save_mask(out / (file.stem + ".png"), result)
        if not result.any():
            empty.append(file.stem)
    if empty:
        print(
            f"Warning: {len(empty)} empty masks ({', '.join(empty[:5])}). "
            "Check the Step 2 predictions and the pixel area thresholds in Step 3.",
            file=sys.stderr,
        )
    print(f"{method} generated {len(files)} masks in {out}")
    if args.evaluate:
        evaluate_arcade(out, files)
    if not (args.case or args.out_dir or args.prob_dir):
        info = dict(
            dataset=args.dataset,
            method=method,
            pseudo_label_source=None if method == "ridges" else ("step1_2" if high_dice else "SGA_PL"),
            step2_run=prob_dir.parents[2].name,
            cases=[file.stem for file in files],
            evaluated=args.evaluate,
        )
        (out / "run.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
        mark_complete(out)


if __name__ == "__main__":
    main()
