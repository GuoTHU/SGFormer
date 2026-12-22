"""Read the shared Step 3 settings for batch and single-image predictions."""
from dataclasses import dataclass
import math
from pathlib import Path

import yaml

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "config.yaml"
METHODS = ("core", "adaptive", "full", "light", "ridges")


@dataclass(frozen=True)
class AdaptiveSettings:
    inner_weight: float
    inner_ratio: float
    inner_scale: float
    outer_weight: float
    outer_ratio: float
    decay: float
    strength: float
    holes: int
    gap: int
    area: int


@dataclass(frozen=True)
class CoreSettings:
    density_scale: float
    min_density: float
    prior_scale: float
    prior_weights: list[float]
    prior_weight: float


@dataclass(frozen=True)
class Config:
    defaults: dict
    adaptive: AdaptiveSettings
    core: CoreSettings
    ridges: dict
    sgapl: dict


def load_config(path=DEFAULT_CONFIG):
    """Resolve all settings once before processing a batch."""
    try:
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        adaptive = AdaptiveSettings(**data["adaptive"])
        core = CoreSettings(**data["core"])
        cfg = Config(data["defaults"], adaptive, core, data["ridges"], data["sgapl"])
        for dataset in ("ARCADE", "mydata"):
            if cfg.defaults[dataset] not in METHODS:
                raise ValueError(f"Unknown default method for {dataset}")
        if not isinstance(cfg.ridges["pre"], dict):
            raise ValueError("ridges.pre must contain the preprocessing options")
        for profile in ("light", "gaussian", "full"):
            if not isinstance(cfg.sgapl[profile], dict):
                raise ValueError(f"Invalid sgapl.{profile} settings")
        for value in (adaptive.inner_scale, adaptive.decay, core.density_scale, core.prior_scale):
            if not math.isfinite(value) or value <= 0:
                raise ValueError("Scales and decay must be positive and finite")
        for value in (adaptive.holes, adaptive.gap, adaptive.area):
            if type(value) is not int or value < 0:
                raise ValueError("holes, gap, and area must be nonnegative integers")
        for value in (adaptive.inner_weight, adaptive.inner_ratio, adaptive.outer_weight,
                      adaptive.outer_ratio, adaptive.strength, core.min_density,
                      core.prior_weight, *core.prior_weights):
            if not 0 <= value <= 1:
                raise ValueError("Weights, ratios, density, and strength must be in [0, 1]")
        if len(core.prior_weights) != 3 or not math.isclose(sum(core.prior_weights), 1):
            raise ValueError("core.prior_weights must contain three weights that sum to 1")
    except (KeyError, TypeError, ValueError, yaml.YAMLError) as exc:
        raise ValueError(f"Invalid Step 3 configuration in {path}. {exc}") from exc
    return cfg
