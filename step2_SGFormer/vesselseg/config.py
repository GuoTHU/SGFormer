"""Read Step 2 settings. Explicit splits can be loaded without a preprocessing cache."""

import json
import math
from pathlib import Path

import yaml

from . import MODEL_NAME

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.yaml"
DEFAULT_TRAINING_DIR = "../datasets_pipeline_outputs/ARCADE/step2_training"


def load_config(config_path: str | Path | None = None, overrides: dict | None = None) -> dict:
    """Load YAML settings, apply overrides, resolve paths, and validate the configuration.

    Args:
        config_path: Path to the YAML file (default config.yaml).
        overrides: Settings indexed by dotted keys, e.g. {"train.epochs": 100}.

    Returns:
        Configuration dictionary with absolute paths for the training and test splits.
    """
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    cfg["train"].setdefault("save_every", 0)
    cfg["data"].setdefault("training_target", "SGA_PL")
    cfg["inference"].setdefault("step", cfg["patch"]["out_size"])
    if overrides:
        for dotted_key, value in overrides.items():
            _set_by_dotted_key(cfg, dotted_key, value)

    _resolve_paths(cfg)
    _validate(cfg)
    _resolve_output_dir(cfg)
    return cfg


def _set_by_dotted_key(cfg: dict, dotted_key: str, value):
    """Set a nested value using a dotted path such as "a.b.c"."""
    keys = dotted_key.split(".")
    node = cfg
    for k in keys[:-1]:
        if not isinstance(node.get(k), dict):
            raise ValueError(f"Unknown configuration key {dotted_key}")
        node = node[k]
    if keys[-1] not in node or isinstance(node[keys[-1]], dict):
        raise ValueError(f"Select an existing setting within the configuration group {dotted_key}")
    node[keys[-1]] = value


def _resolve_paths(cfg: dict):
    data = cfg["data"]
    root = (PROJECT_ROOT / data["root"]).resolve()
    label_root = (PROJECT_ROOT / data["label_root"]).resolve()
    available, used = {}, set()
    for side in ("train", "test"):
        cases = {}
        for dataset, selection in data[side].items():
            if dataset != "ARCADE":
                raise ValueError(f"Unknown dataset {dataset} in data.{side}")
            if selection == []:
                continue
            if not isinstance(selection, list) and dataset not in available:
                manifest = root / dataset / "step1_1_output_preprocess" / "config.json"
                if not manifest.is_file():
                    raise FileNotFoundError(f"Run python step1_preprocessing/step1_main.py --dataset {dataset} first")
                available[dataset] = json.loads(manifest.read_text(encoding="utf-8"))["images"]
            if selection == "all":
                ids = available[dataset]
            elif selection == "remaining" and side == "test":
                ids = [cid for cid in available[dataset] if cid not in used]
            elif isinstance(selection, list):
                ids = [str(cid).zfill(2) for cid in selection]
            else:
                raise ValueError(f"Set data.{side}.{dataset} to a case list, all, or remaining for the test split")
            for cid in ids:
                if not cid.isascii() or not cid.isdigit() or len(cid) != 2 or cid == "00":
                    raise ValueError(f"Invalid ARCADE case ID {cid!r}. Use two digits, e.g. '02'")
                if cid in used or cid in cases:
                    raise ValueError(f"Duplicate case {dataset}/{cid} or overlap between training and test sets")
                cases[cid] = dataset
        if not cases:
            raise ValueError(f"data.{side} is empty. Specify cases in config.yaml")
        used.update(cases)
        data[side] = {"role": side, "cases": cases, "root": str(root), "label_root": str(label_root)}
    if data["training_target"] not in ("SGA_PL", "step1_2"):
        raise ValueError("data.training_target must be SGA_PL or step1_2")
    data["train"]["target"] = data["training_target"]


def _resolve_output_dir(cfg: dict):
    """Organize checkpoint directories by model and run name."""
    out = Path(cfg["run"].setdefault("output_dir", DEFAULT_TRAINING_DIR))
    if not out.is_absolute():
        out = PROJECT_ROOT / out
    run_name = f"{MODEL_NAME}_{cfg['run']['experiment_name']}"
    if cfg["data"]["training_target"] == "step1_2":
        run_name += "_high_dice"
    cfg["run"]["output_dir_abs"] = str((out / run_name).resolve())


def _validate(cfg: dict):
    data, train = cfg["data"], cfg["train"]
    if data["lambda_norm"] != "half":
        raise ValueError("SGFormer uses half-power eigenvalue normalization")
    if not 0 <= train["contrast_jitter"] < 1:
        raise ValueError("contrast_jitter must be in [0, 1)")
    radii = cfg["data"]["context_radii"]
    if (not isinstance(radii, list) or any(type(r) is not int or not 1 <= r <= 128 for r in radii)
            or len(set(radii)) != len(radii)):
        raise ValueError("context_radii must list distinct integers from 1 to 128")
    gain = cfg["data"]["lambda_gain"]
    if not math.isfinite(gain) or gain <= 0:
        raise ValueError("data.lambda_gain must be positive")
    from .data.feature_loader import PRIOR_FILES
    priors = cfg["data"]["prior_channels"]
    if (not isinstance(priors, list) or len(set(priors)) != len(priors)
            or any(p not in PRIOR_FILES for p in priors)):
        raise ValueError(f"data.prior_channels={priors} must be a subset of {tuple(PRIOR_FILES)} without duplicates")
    patch, model = cfg["patch"], cfg["model"]
    for seed in (cfg["run"]["seed"], cfg["train"]["val_seed"]):
        if type(seed) is not int or not 0 <= seed < 2**32:
            raise ValueError("Random seeds must be nonnegative 32-bit integers")
    name = str(cfg["run"]["experiment_name"])
    if not name or "/" in name or "\\" in name:
        raise ValueError("The run name must be a single directory name")

    for key in ("d_lambda", "d_q", "out_size"):
        if type(patch[key]) is not int or patch[key] <= 0 or patch[key] % 2 == 0:
            raise ValueError(f"patch.{key}={patch[key]} must be odd for center alignment")
    if patch["d_lambda"] < patch["out_size"] or patch["d_q"] < patch["out_size"]:
        raise ValueError("The window width must be at least out_size")
    train, infer = cfg["train"], cfg["inference"]
    if infer["checkpoint"] not in ("last.pt", "best.pt"):
        raise ValueError("inference.checkpoint must be last.pt or best.pt")
    for node, key in ((patch, "sample_step"), (train, "epochs"), (train, "batch_size"),
                      (train, "log_interval"), (infer, "batch_size")):
        if type(node[key]) is not int or node[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if type(train["save_every"]) is not int or train["save_every"] < 0:
        raise ValueError("train.save_every must be a nonnegative integer")
    if type(infer["views"]) is not int or infer["views"] not in (1,4,8):
        raise ValueError("inference.views must be 1, 4, or 8")
    step = infer.get("step", patch["out_size"])
    if type(step) is not int or not 1 <= step <= patch["out_size"]:
        raise ValueError("inference.step must be between 1 and patch.out_size")
    # PyYAML can read scientific notation without a decimal point, such as 1e-4, as a string.
    for key in ("lr", "weight_decay"):
        train[key] = float(train[key])
        if not math.isfinite(train[key]) or train[key] < 0 or (key == "lr" and train[key] == 0):
            raise ValueError("lr must be positive and weight_decay must be nonnegative")
    params = {**model, **model.get("v2", {})}
    dim = params.get("transformer_d_model", 32)
    for key in ("transformer_n_heads", "cross_heads"):
        heads = params.get(key, 4)
        if type(heads) is not int or heads < 1 or dim <= 0 or dim % heads:
            raise ValueError(f"{key} must be a positive integer that divides transformer_d_model evenly")
    if params.get("transformer_layers", 1) < 1 or params.get("cross_layers", 1) < 1:
        raise ValueError("v2 requires at least one layer each of self-attention and cross-attention")
    if not 0 <= params.get("dropout", 0.3) < 1:
        raise ValueError("dropout must be in [0, 1)")
    if model.get("activation", "gelu") not in ("gelu", "relu"):
        raise ValueError(f"Unsupported model.activation={model.get('activation')}. Choose gelu or relu")

    loss = cfg["loss"]
    if loss["name"] != "log_bce":
        raise ValueError("SGFormer uses log_bce")
    for key in ("pos_weight", "tail_neg"):
        if not math.isfinite(loss[key]) or loss[key] <= 0:
            raise ValueError(f"loss.{key} must be positive and finite")

    if model.setdefault("name", MODEL_NAME) != MODEL_NAME:
        raise ValueError(f"This project supports only the {MODEL_NAME} model")

    # Validate Hessian scales
    sigmas = cfg["data"].get("sigmas")
    if not isinstance(sigmas, list) or not sigmas:
        raise ValueError("data.sigmas must be a nonempty list of scales")
    if any(not isinstance(s, int) or not 1 <= s <= 9 for s in sigmas):
        raise ValueError(f"data.sigmas={sigmas} must list integers from 1 to 9")
    if len(set(sigmas)) != len(sigmas):
        raise ValueError(f"data.sigmas={sigmas} contains duplicates")
