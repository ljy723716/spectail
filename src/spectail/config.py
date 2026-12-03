"""Per-cell settings of SpecTail.

Every count is a parameter. The values used in the paper are stored in ``configs/*.json``.
"""
from __future__ import annotations

from dataclasses import dataclass, field, fields
import hashlib
import json
from pathlib import Path

import numpy as np

ORIENTATION_RULES = (None, "roll_seam", "orientation_step")


@dataclass(frozen=True)
class SpecTailConfig:
    """Settings of one model x benchmark cell.

    window:            h, actions checked (and at most executed) per round.
    t_r, t_v:          refinement and verification timesteps (t_r < t_v).
    threshold:         per-action discard thresholds T_k (length h), from calibration.
    gripper_margin:    neighbouring actions that must agree for a gripper conflict.
    gripper_confidence: c, |u| <= c marks an uncertain gripper command.
    gripper_stop:      whether a gripper conflict stops the check.
    stable_steps:      denoising steps when the chunk is regenerated outside sensitive phases.
    sensitive_steps:   N, denoising steps of full denoising in sensitive phases.
    fine_steps:        steps used to refine a passed draft from t_r to 0 in sensitive phases.
    orientation_rule:  optional third sensitive signal ("roll_seam" or "orientation_step").
    orientation_limit: limit of that rule (|roll| seam in rad, or SO(3) step in rad).
    keep_reused_orientation: keep the draft orientation of reused actions (with orientation_step).
    """

    window: int
    t_r: float
    t_v: float
    threshold: tuple[float, ...]
    gripper_margin: int = 2
    gripper_confidence: float = 0.2
    gripper_stop: bool = True
    stable_steps: int = 2
    sensitive_steps: int = 10
    fine_steps: int = 10
    orientation_rule: str | None = None
    orientation_limit: float | None = None
    keep_reused_orientation: bool = False
    # Model-specific constants of the verifier metric (see models/*).
    metric: dict = field(default_factory=dict)
    source: str | None = None
    sha256: str | None = None

    def __post_init__(self):
        threshold = tuple(float(x) for x in self.threshold)
        object.__setattr__(self, "threshold", threshold)
        if not isinstance(self.window, int) or self.window < 1:
            raise ValueError("window must be a positive integer")
        if len(threshold) != self.window or not np.isfinite(threshold).all() or min(threshold) < 0:
            raise ValueError("Need one finite nonnegative threshold per checked action")
        if not 0 < self.t_r < self.t_v <= 1:
            raise ValueError("Need 0 < t_r < t_v <= 1")
        if not 0 <= self.gripper_confidence < 1 or self.gripper_margin < 0:
            raise ValueError("Invalid gripper margin or confidence")
        if min(self.stable_steps, self.sensitive_steps, self.fine_steps) < 1:
            raise ValueError("Denoising step counts must be positive")
        if self.orientation_rule not in ORIENTATION_RULES:
            raise ValueError(f"orientation_rule must be one of {ORIENTATION_RULES}")
        if self.orientation_rule is not None and self.orientation_limit is None:
            raise ValueError("An orientation rule needs orientation_limit")
        if self.keep_reused_orientation and self.orientation_rule != "orientation_step":
            raise ValueError("keep_reused_orientation is defined together with orientation_step")

    @property
    def times(self):
        """Probe timesteps in batch order: refinement copy first, verification copy second."""
        return (self.t_r, self.t_v)


@dataclass(frozen=True)
class CellConfig:
    """One configs/*.json file: model, benchmark, checkpoint and method settings."""

    model: str
    benchmark: str
    checkpoint: str | None
    horizon: int
    baseline_steps: int
    calibration_steps: int
    spectail: SpecTailConfig | None
    model_options: dict
    baselines: dict
    path: str


def load_cell(path, checkpoint=None):
    path = Path(path)
    raw = path.read_bytes()
    data = json.loads(raw)
    spectail = None
    if data.get("spectail") is not None:
        known = {f.name for f in fields(SpecTailConfig)}
        values = {k: v for k, v in data["spectail"].items() if k in known}
        spectail = SpecTailConfig(**values, source=str(path.resolve()), sha256=hashlib.sha256(raw).hexdigest())
    root = path.resolve().parent.parent  # relative paths in configs are relative to the repository root

    def resolve(value):
        return None if value is None else str(Path(value) if Path(value).is_absolute() else root / value)

    options = dict(data.get("model_options", {}))
    if "tokenizer" in options:
        options["tokenizer"] = resolve(options["tokenizer"])
    return CellConfig(model=data["model"], benchmark=data["benchmark"],
                      checkpoint=checkpoint or resolve(data.get("checkpoint")), horizon=int(data["horizon"]),
                      baseline_steps=int(data.get("baseline_steps", 10)),
                      calibration_steps=int(data.get("calibration_steps", 2)),
                      spectail=spectail, model_options=options,
                      baselines=data.get("baselines", {}), path=str(path.resolve()))
