"""Train SGFormer v2 and evaluate ARCADE or predict masks for unlabeled custom images."""

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from step1_preprocessing.jerman.inputs import check_custom_inputs
from scripts.check_data import check_data, check_side
from scripts.test import evaluate, load_members
from scripts.train import train, training_arguments, training_config
from vesselseg.data.feature_loader import scan_cases
from vesselseg.engine.predictor import predict_case
from vesselseg.metrics import binarize
from vesselseg.utils.runs import mark_complete


def custom_input(cfg):
    """Read custom image names from the Step 1 manifest to exclude stale cached files."""
    side = cfg["data"]["test"]
    source = Path(side["label_root"]) / "mydata"
    output = Path(side["root"]) / "mydata"
    images, digest = check_custom_inputs(source, output)
    return {**side, "role": "predict", "cases": dict.fromkeys(images, "mydata"), "input_digest": digest}


def predict_unlabeled(checkpoints, cfg, side, args, run):
    from vesselseg.utils.visualize import save_binary_image, save_gray_image

    ids = scan_cases(side, args.cases)
    _, members, _, device = load_members(checkpoints, cfg)
    folder = run / "vis" / "test"
    if args.save_prob:
        (folder / "prob").mkdir(parents=True)
    for i, cid in enumerate(ids, 1):
        prob = predict_case(members, side, cid, device)
        if args.dataset == "mydata":
            cache = Path(side["root"]) / "mydata" / "step1_1_output_preprocess" / f"{cid}.npz"
            with np.load(cache, allow_pickle=False) as data:
                prob[~data["roi"].astype(bool)] = 0
        if args.save_prob:
            np.save(folder / "prob" / f"{cid}.npy", prob, allow_pickle=False)
        save_binary_image(binarize(prob), folder / "binary" / f"{cid}.png")
        if args.visualize < 0 or i <= args.visualize:
            save_gray_image(prob, folder / "gray" / f"{cid}.png")
    print(f"{args.dataset} | {len(ids)} predictions -> {folder}")
    return len(ids) == len(side["cases"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    training_arguments(parser)
    parser.add_argument(
        "--dataset",
        choices=("ARCADE", "mydata"),
        default="ARCADE",
        help="Inference dataset. Training uses the configured ARCADE cases",
    )
    parser.add_argument("--skip-check", action="store_true", help="Skip ARCADE data checks")
    parser.add_argument(
        "--skip-train", action="store_true", help="Reuse the most recent completed training run"
    )
    parser.add_argument("--cases", default="all", help="Case IDs for inference (default all)")
    parser.add_argument(
        "--visualize", type=int, default=-1, help="Visualize the first N cases (-1 for all, 0 to skip)"
    )
    parser.add_argument(
        "--save-prob",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Save float32 probability maps for Step 3",
    )
    args = parser.parse_args()
    try:
        run_step2(args)
    except (FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))


def run_step2(args):
    cfg = training_config(args)
    custom = custom_input(cfg) if args.dataset == "mydata" else None
    side = custom or cfg["data"]["test"]
    cases = scan_cases(side, args.cases)
    references = Path(side["label_root"]) / args.dataset / "Target_ForEvaluationOnly"
    score = custom is None and any(references.glob("*-target*.png"))
    if custom is None and not score:
        print("No ARCADE reference masks found. Saving predictions without evaluation.")
    if not args.skip_check:
        if score:
            check_data(cfg)
        elif not args.skip_train:
            check_side(cfg, "train")
    checkpoints = None
    if not args.skip_train:
        training = train(cfg)
        checkpoints = [training / cfg["inference"]["checkpoint"]]

    root = Path(cfg["data"]["test"]["root"]) / args.dataset / "step2_output_SGFormer"
    run = root / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    if score:
        result = evaluate(
            checkpoints, cfg, args.cases, args.visualize, output=run, save_prob=args.save_prob
        )
        complete = result["complete_test"]
    else:
        complete = predict_unlabeled(checkpoints, cfg, side, args, run)
    metadata = {
        "dataset": args.dataset,
        "training_target": cfg["data"]["training_target"],
        "evaluated": score,
        "inference": cfg["inference"],
        "cases": cases,
        "input_digest": custom["input_digest"] if custom else None,
    }
    (run / "run.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    if complete and args.save_prob:
        mark_complete(run)
        print(f"Step 2 probabilities | {run / 'vis' / 'test' / 'prob'}")
    else:
        print("Step 3 still uses the last complete run with saved probabilities.")


if __name__ == "__main__":
    main()
