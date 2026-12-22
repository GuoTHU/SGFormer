"""Export probability maps, binary masks at 0.5, and comparison panels for selected cases."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.test import evaluation_arguments, load_members, output_dir, render
from vesselseg.config import load_config
from vesselseg.data.feature_loader import load_label_roi, scan_cases
from vesselseg.engine.predictor import predict_case


def main():
    parser = argparse.ArgumentParser(description="Visualize SGFormer v2 results")
    evaluation_arguments(parser)
    parser.add_argument("--side", choices=["train", "test"], default="test")
    args = parser.parse_args()
    cfg = load_config(args.config) if args.config else None
    cfg, members, metadata, device = load_members(args.checkpoint, cfg)
    side = cfg["data"][args.side]
    folder = output_dir(metadata, args.output, True) / "vis" / args.side
    for cid in scan_cases(side, args.cases):
        prob = predict_case(members, side, cid, device)
        label, _ = load_label_roi(side, cid)
        render(folder, side, cid, prob, label)
        print(f"{cid} → {folder}")


if __name__ == "__main__":
    main()
