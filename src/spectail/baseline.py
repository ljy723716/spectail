"""Full-generation baseline: every round denoises a new chunk from noise in N steps.

With ``record`` set, every round also saves what SpecTail would have seen (calibration data):
the observation, the draft built from the previous chunk's unexecuted tail, and the new chunk.
"""
from __future__ import annotations

from pathlib import Path
import time

import numpy as np

from spectail.models.base import ActionModel, Timer


class FullGeneration:
    name = "full_generation"

    def __init__(self, model: ActionModel, steps: int, window: int, record=None):
        if steps < 1 or not 1 <= window <= model.horizon:
            raise ValueError("Need positive steps and 1 <= window <= horizon")
        self.model, self.steps, self.window = model, int(steps), int(window)
        self.record = None if record is None else Path(record)
        if self.record is not None:
            self.record.mkdir(parents=True, exist_ok=True)
        self.plan = None
        self.rounds = 0

    def reset(self):
        self.plan = None

    @property
    def metadata(self):
        return dict(method=self.name, denoising_steps=self.steps, max_execution_steps=self.window,
                    horizon=self.model.horizon, **self.model.metadata())

    def _save(self, observation, executed, plan):
        arrays = {f"obs/{k}": np.asarray(v) for k, v in observation.items() if not k.startswith("__")}
        remaining = self.model.horizon - executed if self.plan is not None else 0
        if remaining > 0:
            draft = self.model.encode_draft(observation, self.plan, executed, remaining)
            arrays["draft"] = draft[0].float().cpu().numpy() if hasattr(draft, "cpu") else np.asarray(draft)[0]
        np.savez_compressed(self.record / f"round_{self.rounds:06d}.npz", valid=remaining,
                            plan_model=np.asarray(plan["model"]), **arrays)

    def infer(self, observation):
        model = self.model
        executed = int(observation.get("__executed_steps__", 0))
        model.begin_round()
        timer = Timer(model)
        model.sync()
        begin = time.perf_counter()
        inputs = model.prepare(observation)
        context = timer("context_ms", lambda: model.context(inputs))
        noise = model.noise()
        plan = timer("generation_ms", lambda: model.generate(context, inputs, noise, self.steps))
        actions = plan["control"][:self.window].copy()
        model.sync()
        timing = dict(timer.values, total_ms=(time.perf_counter() - begin) * 1000)
        if self.record is not None:
            self._save(observation, executed, plan)
            self.rounds += 1
        self.plan = plan
        return dict(actions=actions, execution_length=len(actions), round_type="full_generation",
                    generation_steps=self.steps, timing=timing)
