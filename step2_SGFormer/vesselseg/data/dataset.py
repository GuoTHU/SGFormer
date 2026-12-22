"""PatchDataset provides patch samples as a PyTorch Dataset."""

import numpy as np
import torch
from torch.utils.data import Dataset

from .feature_loader import load_case, scan_cases, prepare_features
from .patch_sampler import build_patch, center_grid


class PatchDataset(Dataset):
    """Preload all cases into memory (about 40 MB each) and extract patches in __getitem__.

    Each sample contains the following fields in order.
        x_lambda (d_lambda, d_lambda, Cλ) float32, 12 channels by default
        x_q      (d_q, d_q, Cq) float32, 8 channels by default
        y        (out_size, out_size) float32 0/1
        valid    (out_size, out_size) bool
    """

    def __init__(self, cfg: dict, side: str = "train", case_ids: list | None = None):
        self.patch_cfg = cfg["patch"]
        side_cfg = cfg["data"][side]

        ids = case_ids if case_ids is not None else scan_cases(side_cfg)
        if not ids:
            raise RuntimeError(f"No cases found for {side}. Check the paths in data.{side}")

        self.cases = {}
        self.index = []  # [(case_id, cy, cx), ...]
        for cid in ids:
            case = load_case(side_cfg, cid, sigmas=cfg["data"]["sigmas"],
                             priors=cfg["data"]["prior_channels"])
            case["features"] = prepare_features(case["features"], cfg["data"])
            self.cases[cid] = case
            centers = center_grid(case["mask"], self.patch_cfg["sample_step"])
            self.index.extend((cid, int(cy), int(cx)) for cy, cx in centers)

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i: int):
        cid, cy, cx = self.index[i]
        case = self.cases[cid]
        *inputs, y, valid = build_patch(
            case, cy, cx,
            self.patch_cfg["d_lambda"],
            self.patch_cfg["d_q"],
            self.patch_cfg["out_size"],
        )
        if getattr(self, "center_only", False) and valid.shape[0] > 3:
            c = valid.shape[0] // 2
            core = np.zeros_like(valid)
            core[c-1:c+2,c-1:c+2] = valid[c-1:c+2,c-1:c+2]
            valid = core
        return tuple(torch.from_numpy(np.ascontiguousarray(x)) for x in (*inputs, y, valid))


def fixed_pixel_split(dataset, seed):
    """Define validation pixels on a fixed stride-5 grid with 3×3 outputs so the region stays constant across patch settings."""
    from copy import copy
    validation = copy(dataset)
    anchors = [(cid, int(y), int(x)) for cid, case in dataset.cases.items()
               for y, x in center_grid(case["mask"], 5)]
    chosen = np.random.default_rng(seed).permutation(len(anchors))[:max(1, len(anchors)//10)]
    centers = [anchors[i] for i in chosen]
    holdout = {cid: np.zeros_like(case["mask"]) for cid, case in dataset.cases.items()}
    for cid,y,x in centers:
        holdout[cid][max(0,y-1):y+2, max(0,x-1):x+2] = True
    training = copy(dataset)
    training.cases = {}
    validation.cases = {}
    for cid, case in dataset.cases.items():
        roi = case["mask"]
        held = holdout[cid] & roi
        valid = roi & ~held
        training.cases[cid] = {**case,"sampling_roi":roi,"mask":valid,
                               "label":np.where(valid,case["label"],0.)}
        validation.cases[cid] = {**case,"mask":held,"label":np.where(held,case["label"],0.)}
    if dataset.patch_cfg["out_size"] == 1:
        validation.index = [(cid,int(y),int(x)) for cid,c in validation.cases.items()
                            for y,x in np.argwhere(c["mask"])]
    else:
        validation.index = centers
    validation.center_only = True
    return training, validation
