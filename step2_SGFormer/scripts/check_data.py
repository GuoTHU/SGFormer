"""Check cases, features, labels, RoI masks, and images in both splits defined by config.yaml."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vesselseg.config import load_config
from vesselseg.data.feature_loader import FEATURE_KEYS, load_case, scan_cases, prepare_features
from vesselseg.data.patch_sampler import center_grid


def check_side(cfg: dict, side: str):
    side_cfg = cfg["data"][side]
    sigmas = cfg["data"]["sigmas"]
    ids = scan_cases(side_cfg)
    print(f"  Scales σ={sigmas} ({len(sigmas)} total)")
    print(f"\n=== {side} split | {len(ids)} cases ({ids[0] if ids else '-'} to {ids[-1] if ids else '-'}) ===")

    for cid in ids:
        case = load_case(side_cfg, cid, with_aux=True, sigmas=sigmas, priors=cfg["data"]["prior_channels"])
        f = prepare_features(case["features"], cfg["data"])

        # Match shapes to the number of scales. Append prior channels only to the two λ inputs.
        shapes = {f[k].shape[:2] for k in FEATURE_KEYS}
        assert len(shapes) == 1, f"Inconsistent feature shapes for {cid} {shapes}"
        h, w = shapes.pop()
        s = len(sigmas) + len(cfg["data"]["context_radii"])
        priors = len(cfg["data"].get("prior_channels", []))
        assert f["lambda1"].shape == f["lambda2"].shape == (h, w, s + priors), f"Expected {s + priors} λ features for {cid}, got {f['lambda1'].shape[-1]}"
        assert f["qx"].shape == f["qy"].shape == (h, w, s), f"Expected {s} Q features for {cid}, got {f['qx'].shape[-1]}"

        # Label and mask statistics
        label, mask = case["label"], case["mask"]
        mask_cov = mask.mean()
        vessel_ratio = label[mask].mean() if mask.any() else float("nan")
        n_patch = len(center_grid(mask, cfg["patch"]["sample_step"]))

        print(f"  {side_cfg['cases'][cid]}/{cid} ({h}x{w}x{s}) | mask coverage {mask_cov:6.1%} | "
              f"vessel fraction in RoI {vessel_ratio:7.3%} | patches (stride={cfg['patch']['sample_step']}) {n_patch}")


def main():
    parser = argparse.ArgumentParser(description="VesselSeg data checks")
    parser.add_argument("--config", default=None, help="YAML configuration path (default config.yaml)")
    args = parser.parse_args()

    check_data(load_config(args.config))


def check_data(cfg: dict):
    print(f"Dataset root {cfg['data']['root']}")
    for side in ("train", "test"):
        check_side(cfg, side)
    print("\nData checks passed.")


if __name__ == "__main__":
    main()
