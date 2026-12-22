"""Run the SGFormer pipeline or a single stage from the same entry point."""

import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
STEP1 = ROOT / "step1_preprocessing" / "step1_main.py"
STEP2 = ROOT / "step2_SGFormer" / "step2_main.py"
STEP3 = ROOT / "step3_postprocessing" / "step3_main.py"


def run_stage(script, *options):
    print(f"\n--- {script.stem} {' '.join(options)} ---", flush=True)
    result = subprocess.run([sys.executable, str(script), *options], cwd=ROOT)
    if result.returncode:
        raise SystemExit(result.returncode)


def check_checkpoint(high_dice):
    """Catch missing weights before spending time on preprocessing."""
    from step2_SGFormer.vesselseg.config import load_config
    from step2_SGFormer.vesselseg.utils.runs import latest_run_dir

    cfg = load_config(overrides={"data.training_target": "step1_2"} if high_dice else None)
    checkpoint = latest_run_dir(cfg) / cfg["inference"]["checkpoint"]
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Missing {checkpoint}. Run once without --skip-train.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        choices=("ARCADE", "mydata"),
        default="ARCADE",
        help="Evaluate ARCADE (default) or segment PNGs in datasets/mydata",
    )
    parser.add_argument(
        "--step", type=int, choices=(1, 2, 3), help="Run just one stage. By default all three run in order."
    )
    parser.add_argument("--skip-train", action="store_true", help="Reuse the latest trained model")
    parser.add_argument(
        "--high-dice",
        action="store_true",
        help="Use the automatic High Dice masks from Step 1.2 instead of SGA-PL",
    )
    parser.add_argument(
        "--final", action="store_true", help="Use stride 1 and eight views for final inference (slower)"
    )
    args = parser.parse_args()
    if args.step in (1, 3) and (args.final or args.skip_train):
        parser.error("--final and --skip-train apply to Step 2 or the full pipeline")
    if args.step == 1 and args.high_dice:
        parser.error("--high-dice applies to training and postprocessing only")

    selected = ["--dataset", args.dataset]
    custom = args.dataset == "mydata"
    if custom and args.step in (None, 1):
        from step1_preprocessing.jerman.config import settings

        _, (dataset,) = settings(STEP1.with_name("config.yaml"), "mydata")
        if dataset.is_empty():
            run_stage(STEP1, *selected)
            print("Place PNG images in datasets/mydata/ to start.")
            return

    if args.skip_train:
        try:
            check_checkpoint(args.high_dice)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))

    if args.step in (None, 1):
        # A first full custom run also needs the ARCADE training image.
        prepare_both = custom and args.step is None and not args.skip_train
        run_stage(STEP1, *([] if prepare_both else selected))
    if args.step in (None, 2):
        options = selected.copy()
        if args.skip_train:
            options.append("--skip-train")
        if args.high_dice:
            options.append("--high-dice")
        if args.final:
            options.extend(["--set", "inference.step=1", "--set", "inference.views=8"])
        run_stage(STEP2, *options)
    if args.step in (None, 3):
        options = selected.copy()
        if not custom and any((ROOT / "datasets/ARCADE/Target_ForEvaluationOnly").glob("*-target*.png")):
            options.append("--evaluate")
        if args.high_dice:
            options.append("--high-dice")
        run_stage(STEP3, *options)


if __name__ == "__main__":
    main()
