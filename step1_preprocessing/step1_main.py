"""Prepare data by running preprocessing, segmentation, heatmap generation, visualization, and multiscale Hessian feature extraction."""
import step1_1_preprocess
import step1_2_high_dice
import step1_3_high_recall
from step1_4_visualize import gallery
import step1_5_hessian_features
from jerman.config import cli


def main():
    cfg, groups, step = cli(__doc__, select_step=True)
    try:
        run_steps(cfg, groups, step)
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(f"Step 1 error: {exc}") from exc


def run_steps(cfg, groups, step):
    stages = (step1_1_preprocess, step1_2_high_dice, step1_3_high_recall)
    for number, stage in enumerate(stages, 1):
        if step in (None, number):
            for group in groups:
                stage.run(group, cfg)
    if step in (None, 3, 4):
        gallery(groups)
    if step in (None, 5):
        for group in groups:
            step1_5_hessian_features.run(group, cfg)


if __name__ == "__main__":
    main()
