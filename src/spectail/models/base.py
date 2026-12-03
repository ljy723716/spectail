"""Interface between the SpecTail control loop and a flow-matching VLA.

A *plan* is the chunk the robot draws actions from. It is a dict with
``model`` (actions in the model's own space, horizon x model_dim) and
``control`` (the same actions as sent to the robot, horizon x control_dim).
"""
from __future__ import annotations

from dataclasses import dataclass
import time

import numpy as np
import torch


@dataclass
class Probe:
    """Result of the batched verify-refine pass (Eq. 1 of the paper).

    estimates: clean-action estimates, batch order (t_r, t_v), on the host.
    noisy:     the two noisy copies of the draft (device).
    first:     what the model returned for them (velocity for pi0/pi0.5, raw clean
               prediction for X-VLA); reused as the first step of fine refinement.
    """

    estimates: np.ndarray
    noisy: torch.Tensor
    first: torch.Tensor
    tensor_estimates: torch.Tensor


class ActionModel:
    """Methods every model adapter implements. See models/openpi.py and models/xvla.py."""

    horizon: int
    device: str
    compiled: bool = False

    # Randomness ---------------------------------------------------------
    def seed(self, value: int):
        self.rng.manual_seed(int(value))

    def noise(self) -> torch.Tensor:
        """One noise chunk (1, horizon, dim)."""
        raise NotImplementedError

    def probe_noise(self) -> torch.Tensor:
        """Noise of the two probe copies (2, horizon, dim)."""
        raise NotImplementedError

    # Inference stages ------------------------------------------------------
    def prepare(self, observation: dict):
        """Observation -> model inputs (no GPU work that belongs to the context)."""
        raise NotImplementedError

    def context(self, inputs):
        """Image encoder + VLM prefill, run once per round."""
        raise NotImplementedError

    def generate(self, context, inputs, noise, steps: int) -> dict:
        """Full denoising from noise with `steps` Euler steps; returns a plan."""
        raise NotImplementedError

    def encode_draft(self, observation: dict, plan: dict, start: int, length: int) -> torch.Tensor:
        """Unexecuted plan actions -> model-space draft (1, horizon, dim), padded with the last action."""
        raise NotImplementedError

    def probe(self, context, draft, noise, times) -> Probe:
        raise NotImplementedError

    def plan_from_estimate(self, inputs, probe: Probe, index: int) -> dict:
        """Plan made of the one-step estimate of copy `index` (refined chunk outside sensitive phases)."""
        raise NotImplementedError

    def refine(self, context, inputs, draft, noise, probe: Probe, start: float, steps: int) -> dict:
        """Refine copy 0 (noised at `start` = t_r) to t = 0 in `steps` steps; reuses probe.first."""
        raise NotImplementedError

    def verifier_signals(self, draft_host, estimate_host, pending_control, config):
        """Return (change[h], gripper u[h + margin], old_open[h]) for the phase-aware verifier."""
        raise NotImplementedError

    # Utilities ---------------------------------------------------------------
    def sync(self):
        if torch.device(self.device).type == "cuda":
            torch.cuda.synchronize(self.device)

    def begin_round(self):
        """Mark a new CUDA-graph step when the model runs compiled graphs."""

    def metadata(self) -> dict:
        return {}


class Timer:
    """Wall-clock phase timer with device synchronisation at both ends."""

    def __init__(self, model):
        self.model, self.values = model, {}

    def __call__(self, name, function):
        self.model.sync()
        begin = time.perf_counter()
        result = function()
        self.model.sync()
        self.values[name] = self.values.get(name, 0.0) + (time.perf_counter() - begin) * 1000
        return result


def pad_to_horizon(actions: np.ndarray, horizon: int) -> np.ndarray:
    """Pad with copies of the last action (only for the action head; never executed)."""
    if not 1 <= len(actions) <= horizon:
        raise ValueError("Invalid draft length")
    return np.concatenate([actions, np.repeat(actions[-1:], horizon - len(actions), axis=0)])
