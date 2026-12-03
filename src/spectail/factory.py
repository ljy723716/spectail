"""Build a model adapter and a policy from a cell config."""
from __future__ import annotations

from spectail.config import CellConfig

METHODS = ("spectail", "full_generation", "rti_dp", "falcon", "vla_rolling")


def build_model(cell: CellConfig, *, device="cuda:0", compile_model=False, seed=7, spectail=None):
    if cell.model in ("pi0", "pi05"):
        from spectail.models.openpi import OpenPIModel
        return OpenPIModel(cell.model, cell.benchmark, cell.checkpoint, device=device, seed=seed,
                           compile_model=compile_model, options=cell.model_options, spectail=spectail)
    if cell.model == "xvla":
        from spectail.models.xvla import XVLAModel
        return XVLAModel(cell.benchmark, cell.checkpoint, device=device, compile_model=compile_model,
                         options=cell.model_options, spectail=spectail)
    raise ValueError(f"Unknown model {cell.model}")


def build_policy(cell: CellConfig, method: str, *, steps=None, window=None, device="cuda:0",
                 compile_model=False, seed=7, **options):
    """method: spectail | full_generation | rti_dp | falcon | vla_rolling.

    steps:  denoising steps of full_generation (default: cell.baseline_steps).
    window: actions executed per round for the baselines (default: the SpecTail window h).
    """
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}")
    window = int(window or (cell.spectail.window if cell.spectail else cell.baselines.get("window")))
    if method == "spectail":
        if cell.spectail is None:
            raise ValueError(f"{cell.path} has no calibrated SpecTail settings")
        from spectail.method import SpecTail
        model = build_model(cell, device=device, compile_model=compile_model, seed=seed, spectail=cell.spectail)
        return SpecTail(model, cell.spectail)
    model = build_model(cell, device=device, compile_model=compile_model, seed=seed)
    if method == "full_generation":
        from spectail.baseline import FullGeneration
        return FullGeneration(model, int(steps or cell.baseline_steps), window, record=options.get("record"))
    options.pop("record", None)
    from spectail.compare import build_comparison
    return build_comparison(method, model, cell, window=window, **options)
