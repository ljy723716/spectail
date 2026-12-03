"""SpecTail: reuse the discarded tail of the previous chunk as a draft, verify and refine it.

One call of :meth:`SpecTail.infer` is one control round:

1. Route. Without a usable draft (first round, too few actions left, or the
   previous round stopped early) the chunk is regenerated from noise.
2. Verify-refine parallel action generation. The draft is noised at t_r and t_v
   and both copies go through the action head in one batched pass.
3. Phase-aware verifier. Actions are checked in order against T_k and for gripper
   conflicts; the round is sensitive on an uncertain gripper command or a conflict.
4. Execution. The refined chunk (one-step estimate at t_r, or full refinement from
   t_r in sensitive phases) supplies the passed actions and becomes the next draft.
"""
from __future__ import annotations

import time

import numpy as np

from spectail.config import SpecTailConfig
from spectail.models.base import ActionModel, Timer
from spectail import rules


def decide(change, u, old_open, config: SpecTailConfig):
    """Number of executable draft actions s and the sensitive-phase signals."""
    w, m, c = config.window, config.gripper_margin, config.gripper_confidence
    position = np.asarray(change) > np.asarray(config.threshold)
    u = np.asarray(u, dtype=np.float64)
    # Gripper conflict: the estimate shows the opposite state at this action and its neighbours.
    gripper = np.array([np.all(u[max(0, k - m):k + m + 1] < -c) if old_open[k]
                        else np.all(u[max(0, k - m):k + m + 1] > c) for k in range(w)])
    if not config.gripper_stop:
        gripper = np.zeros(w, dtype=bool)
    bad = np.flatnonzero(position | gripper)
    stop = int(bad[0]) if len(bad) else w
    reasons = ([] if stop == w else
               (["position"] if position[stop] else []) + (["gripper"] if gripper[stop] else []))
    sensitive = ["uncertain_gripper"] if np.any(np.abs(u[:w]) <= c) else []
    if "gripper" in reasons:
        sensitive.append("gripper_conflict")
    return dict(s=stop, stop_reasons=reasons, sensitive=bool(sensitive), sensitive_reasons=sensitive,
                change=np.asarray(change).tolist(), gripper_u=u.tolist(),
                position_flags=position.tolist(), gripper_flags=gripper.tolist())


def route(plan_exists, remaining, force_next, window):
    if not plan_exists:
        return "initial"
    if force_next:
        return "regenerate_after_stop"
    if remaining < window:
        return "regenerate_short_draft"
    return "probe"


class SpecTail:
    name = "spectail"

    def __init__(self, model: ActionModel, config: SpecTailConfig):
        self.model, self.config = model, config
        self._forced_decision = None     # (s, sensitive), set only by spectail.warmup
        self._forced_orientation = None  # bool, set only by spectail.warmup
        self.reset()

    def reset(self):
        self.plan = None              # dict(model, control); refined chunk of the last round
        self.fresh_remaining = 0      # real (not padded) actions in the plan
        self.issued = 0               # actions issued in the last round
        self.force_next = False       # previous round stopped early -> regenerate
        self.sensitive = False        # last verifier decision
        self.sensitive_reasons = []
        self.previous_control = None  # last executed action (orientation_step rule)

    @property
    def metadata(self):
        return dict(method=self.name, max_execution_steps=self.config.window, horizon=self.model.horizon,
                    config=self.config.source, config_sha256=self.config.sha256, **self.model.metadata())

    def _generate(self, context, inputs, steps, timer):
        noise = self.model.noise()
        self.plan = timer("generation_ms", lambda: self.model.generate(context, inputs, noise, steps))
        self.fresh_remaining, self.issued = self.model.horizon, self.config.window

    def infer(self, observation):
        cfg, model, w = self.config, self.model, self.config.window
        model.begin_round()
        executed = int(observation.get("__executed_steps__", 0))
        if not 0 <= executed <= self.issued:
            raise ValueError("Executed count exceeds issued actions")
        if cfg.orientation_rule == "orientation_step":
            if self.plan is None:
                self.previous_control = None
            if executed:
                self.previous_control = self.plan["control"][executed - 1].copy()
        remaining = max(0, self.fresh_remaining - executed) if self.plan is not None else 0
        kind = route(self.plan is not None, remaining, self.force_next, w)
        self.force_next = False
        timer = Timer(model)
        model.sync()
        begin = time.perf_counter()
        inputs = model.prepare(observation)
        context = timer("context_ms", lambda: model.context(inputs))
        decision, steps, fine = None, 0, False
        if kind == "probe":
            start = time.perf_counter()
            pending = self.plan["control"][executed:executed + remaining].copy()
            draft = model.encode_draft(observation, self.plan, executed, remaining)
            noise = model.probe_noise()
            probe = model.probe(context, draft, noise, cfg.times)
            draft_host = draft[0].float().cpu().numpy()
            change, u, old_open = model.verifier_signals(draft_host, probe.estimates[1], pending, cfg)
            decision = decide(change, u, old_open, cfg)
            if self._forced_decision is not None:  # warm-up only: exercise every path once
                decision.update(s=self._forced_decision[0], sensitive=self._forced_decision[1],
                                sensitive_reasons=["warmup"] if self._forced_decision[1] else [])
            self.sensitive, self.sensitive_reasons = decision["sensitive"], decision["sensitive_reasons"]
            model.sync()
            timer.values["probe_ms"] = (time.perf_counter() - start) * 1000
            if decision["s"] == 0:
                kind = "regenerate_after_reject"
            else:
                kind = "execute_draft"
                fine = decision["sensitive"]
                if fine:
                    self.plan = timer("fine_refinement_ms", lambda: model.refine(
                        context, inputs, draft, noise[:1], probe, cfg.t_r, cfg.fine_steps))
                else:
                    self.plan = model.plan_from_estimate(inputs, probe, 0)
                if cfg.keep_reused_orientation:
                    self.plan["control"][:remaining, 3:6] = pending[:remaining, 3:6]
                self.fresh_remaining, self.issued = remaining, decision["s"]
                self.force_next = decision["s"] < w
        if kind != "execute_draft":
            steps = cfg.sensitive_steps if kind != "initial" and self.sensitive else cfg.stable_steps
            self._generate(context, inputs, steps, timer)
        orientation = {}
        if cfg.orientation_rule is not None and steps != cfg.sensitive_steps:
            issued = self.plan["control"][:self.issued]
            if cfg.orientation_rule == "roll_seam":
                trigger = rules.leaves_roll_seam(model.state_roll(observation), issued[:, 3], cfg.orientation_limit)
            else:
                largest = rules.orientation_step_max(issued, self.previous_control)
                trigger = largest > cfg.orientation_limit
                orientation["orientation_step_max"] = largest
            if self._forced_orientation is not None:  # warm-up only
                trigger = self._forced_orientation
            orientation["orientation_redo"] = bool(trigger)
            if trigger:
                # Orientation inconsistent with the current pose: full denoising with N steps.
                steps = cfg.sensitive_steps
                self._generate(context, inputs, steps, timer)
                self.force_next = False
        if self.issued > self.fresh_remaining:
            raise RuntimeError("Padded actions must never be executed")
        actions = self.plan["control"][:self.issued].copy()
        model.sync()
        timing = dict(timer.values, total_ms=(time.perf_counter() - begin) * 1000)
        return dict(actions=actions, execution_length=len(actions), round_type=kind,
                    generation_steps=steps, fine_refined=fine, remaining_before=remaining,
                    decision=decision, timing=timing, **orientation)
