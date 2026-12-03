"""Comparison methods: RTI-DP, Falcon and VLA-Rolling.

Settings come from the "baselines" block of configs/*.json; keyword options override them.
"""
from __future__ import annotations


def build_comparison(method, model, cell, *, window, **options):
    # Keys starting with "_" are notes (e.g. the calibration quantile that produced eps).
    settings = {k: v for k, v in cell.baselines.get(method, {}).items() if not k.startswith("_")}
    settings.update({k: v for k, v in options.items() if v is not None})
    if method in ("rti_dp", "falcon"):
        from spectail.compare.rti_falcon import RTIFalcon, RTIFalconConfig
        settings.setdefault("steps", cell.baseline_steps)
        return RTIFalcon(model, RTIFalconConfig(group=method, window=window, **settings))
    if method == "vla_rolling":
        from pathlib import Path
        from spectail.compare.vla_rolling import VLARolling
        root = Path(cell.path).parent.parent   # relative paths in configs start at the repository root
        settings["ace"] = str(root / settings["ace"]) if not Path(settings["ace"]).is_absolute() else settings["ace"]
        return VLARolling(model, cell, window=window, **settings)
    raise ValueError(f"Unknown comparison method {method}")
