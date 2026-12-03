"""pi0 / pi0.5 (openpi PyTorch) adapter.

The model is run in stages so that the image encoder and VLM prefill (the context)
are computed once per round and shared by every action-head pass of that round.
With ``compile=True`` each stage is compiled with torch.compile (max-autotune,
CUDA graphs); :func:`spectail.warmup.warmup` records all graphs before timing.
"""
from __future__ import annotations

import sys

import numpy as np
import torch

from openpi import transforms
from openpi.models import model as model_types
from openpi.models_pytorch.pi0_pytorch import make_att_2d_masks

from spectail.models.base import ActionModel, Probe
from spectail.models.openpi_policies import create_policy

try:
    from transformers.cache_utils import DynamicCache
except ImportError:  # pragma: no cover
    DynamicCache = None


# --------------------------------------------------------------------------- staged model


def _expand_batch(x, k):
    """B -> B*K without copying (expand + reshape)."""
    if k == 1:
        return x
    b = x.shape[0]
    return x.unsqueeze(1).expand(b, k, *x.shape[1:]).reshape(b * k, *x.shape[1:])


def expand_kv_cache(cache, k):
    if k == 1:
        return cache
    if DynamicCache is not None and isinstance(cache, DynamicCache):
        return DynamicCache.from_legacy_cache(tuple(
            (_expand_batch(cache[i][0], k), _expand_batch(cache[i][1], k)) for i in range(len(cache))))
    return [(_expand_batch(key, k), _expand_batch(value, k)) for key, value in cache]


def encode_prefix(model, images, image_masks, tokens, token_masks):
    return model.embed_prefix(images, image_masks, tokens, token_masks)


def prefill(model, embeddings, pad_masks, att_masks):
    """VLM pass over images and prompt; returns the key/value cache used by the action head."""
    att_2d = make_att_2d_masks(pad_masks, att_masks)
    positions = torch.cumsum(pad_masks, dim=1) - 1
    model.paligemma_with_expert.paligemma.language_model.config._attn_implementation = "eager"  # noqa: SLF001
    _, cache = model.paligemma_with_expert.forward(
        attention_mask=model._prepare_attention_masks_4d(att_2d), position_ids=positions,
        past_key_values=None, inputs_embeds=[embeddings, None], use_cache=True)
    return cache


def generate_chunk(model, state, pad_masks, cache, noise, steps: int):
    """Euler integration from t = 1 to t = 0 in `steps` uniform steps (the model's own sampler)."""
    batch = state.shape[0]
    dt_value = -1.0 / float(steps)
    dt = torch.tensor(dt_value, dtype=torch.float32, device=noise.device)
    x = noise
    for i in range(int(steps)):
        t = torch.full((batch,), 1.0 + i * dt_value, dtype=torch.float32, device=noise.device)
        x = x + dt * model.denoise_step(state, pad_masks, cache, x, t)
    return x


def refine_chunk(model, times, state, pad_masks, cache, draft, noise, prefix_mask, x, first_velocity):
    """Denoise from times[0] (the t_r copy) to 0; the first velocity comes from the probe pass.

    prefix_mask keeps positions fixed on the noised draft (all False in SpecTail); it keeps
    the compiled graph independent of how many actions are frozen.
    """
    x = torch.where(prefix_mask, (1 - times[0]) * draft + times[0] * noise, x.clone())
    for index, (current, following) in enumerate(zip(times, times[1:])):
        if index == 0:
            velocity = first_velocity
        else:
            t = torch.full((x.shape[0],), current, device=x.device, dtype=torch.float32)
            velocity = model.denoise_step(state, pad_masks, cache, x, t)
        x = x + (following - current) * velocity
        x = torch.where(prefix_mask, (1 - following) * draft + following * noise, x)
    return x


def fine_schedule(start, steps):
    return tuple(round(start * (steps - i) / steps, 10) for i in range(steps + 1))


class Stages:
    """Eager or compiled callables of every model stage."""

    def __init__(self, model, probe_times, fine_schedules, compile_model):
        compile_fn = (lambda f: torch.compile(f, mode="max-autotune")) if compile_model else (lambda f: f)
        self.encode = compile_fn(lambda *a: encode_prefix(model, *a))
        self.prefill = compile_fn(lambda *a: prefill(model, *a))
        self.generate = compile_fn(lambda *a: generate_chunk(model, *a))
        self.velocity = compile_fn(model.denoise_step)
        count = len(probe_times)
        self.expand = compile_fn(lambda state, masks, cache: (
            state.expand(count, -1), masks.expand(count, -1), expand_kv_cache(cache, count)))
        self.refiners = {times: compile_fn(lambda *a, times=times: refine_chunk(model, times, *a))
                         for times in fine_schedules}


def install_fast_typecheck():
    """Skip openpi's jaxtyping dataclass checks when they are reached from jax tree utilities.

    The checks themselves are unchanged elsewhere; this removes a large per-round CPU cost.
    """
    import jaxtyping._decorator
    from openpi.shared import array_typing
    original = getattr(array_typing, "_original_check_dataclass_annotations", None)
    if original is None:
        return

    def check(instance, typechecker):
        frame = sys._getframe()
        try:
            while frame is not None:
                if frame.f_globals.get("__name__") in {"jax._src.tree_util", "flax.nnx.transforms.compilation"}:
                    return None
                frame = frame.f_back
        finally:
            del frame
        return original(instance, typechecker)

    jaxtyping._decorator._check_dataclass_annotations = check


# --------------------------------------------------------------------------- adapter


class OpenPIModel(ActionModel):
    """pi0 or pi0.5 on LIBERO(-Plus) or VLABench.

    options (configs/*.json, "model_options"):
        two_view:  drop LIBERO's empty third camera before the encoder (no effect on valid tokens).
        tokenizer: PaliGemma sentencepiece model (pi0.5 LIBERO only).
    """

    def __init__(self, model_name, benchmark, checkpoint, *, device="cuda:0", seed=7, compile_model=False,
                 options=None, spectail=None):
        options = options or {}
        if model_name not in ("pi0", "pi05") or benchmark not in ("libero_plus", "vlabench"):
            raise ValueError("Supported: pi0 / pi05 on libero_plus / vlabench")
        self.name, self.benchmark, self.device = model_name, benchmark, device
        self.two_view = bool(options.get("two_view", False))
        if benchmark == "vlabench" and self.two_view:
            raise ValueError("VLABench uses three real cameras")
        self.policy = create_policy(model_name, benchmark, checkpoint, device, tokenizer=options.get("tokenizer"))
        self.model = self.policy._model.eval()
        self.horizon = self.model.config.action_horizon
        self.action_dim = self.model.config.action_dim
        self.rng = torch.Generator(device=device).manual_seed(seed)
        install_fast_typecheck()
        input_steps = self.policy._input_transform.transforms
        # Action-only part of the input pipeline, used to turn executed-space actions back into a draft.
        self.draft_transforms = tuple(t for t in input_steps if isinstance(
            t, (transforms.DeltaActions, transforms.Normalize, transforms.PadStatesAndActions)))
        self.gripper_scale, self.gripper_offset = self._gripper_affine()
        self.metric = {}
        probe_times, schedules = (), set()
        if spectail is not None:
            self.metric = dict(spectail.metric)
            self._check_metric()
            probe_times = spectail.times
            schedules.add(fine_schedule(spectail.t_r, spectail.fine_steps))
        self.compiled = bool(compile_model)
        self.stages = Stages(self.model, probe_times or (0.0,), schedules, self.compiled)
        self.probe_times = torch.tensor(probe_times, device=device, dtype=torch.float32) if probe_times else None

    def metadata(self):
        return dict(model=self.name, benchmark=self.benchmark, backend="torch.compile" if self.compiled else "eager",
                    two_view=self.two_view, gripper_affine=[self.gripper_scale, self.gripper_offset])

    # -- normalisation constants -------------------------------------------------------

    def _unnormalize(self):
        found = [t for t in self.policy._output_transform.transforms if isinstance(t, transforms.Unnormalize)]
        if len(found) != 1:
            raise ValueError("Expected one Unnormalize output transform")
        return found[0]

    def _gripper_affine(self):
        """Executed gripper command = model value * scale + offset (the gripper is never a delta)."""
        unnormalize = self._unnormalize()
        stats = unnormalize.norm_stats["actions"]
        if unnormalize.use_quantiles:
            scale = float(np.asarray(stats.q99)[6] - np.asarray(stats.q01)[6] + 1e-6) / 2
            return scale, scale + float(np.asarray(stats.q01)[6])
        epsilon = 0. if type(unnormalize).__name__ == "LerobotUnnormalize" else 1e-6
        return float(np.asarray(stats.std)[6]) + epsilon, float(np.asarray(stats.mean)[6])

    def _check_metric(self):
        """VLABench Euler differences wrap in radians: model-space slope of dims 3..5 must match."""
        if self.benchmark != "vlabench":
            return
        unnormalize = self._unnormalize()
        stats = unnormalize.norm_stats["actions"]
        scale = (((np.asarray(stats.q99) - np.asarray(stats.q01) + 1e-6) / 2) if unnormalize.use_quantiles
                 else np.asarray(stats.std))
        np.testing.assert_array_equal(scale[3:6], self.metric["euler_wrap_scale"])

    # -- randomness ---------------------------------------------------------------------

    def noise(self):
        return torch.randn((1, self.horizon, self.action_dim), generator=self.rng,
                           device=self.device, dtype=torch.float32)

    def probe_noise(self):
        return torch.cat([self.noise(), self.noise()], dim=0)

    def begin_round(self):
        if self.compiled:
            torch.compiler.cudagraph_mark_step_begin()

    # -- stages ---------------------------------------------------------------------------

    def prepare(self, observation):
        data = {k: v.copy() if isinstance(v, np.ndarray) else v
                for k, v in observation.items() if not k.startswith("__")}
        return self.policy._input_transform(data)

    @torch.inference_mode()
    def context(self, inputs):
        import jax
        tensors = jax.tree.map(lambda v: torch.as_tensor(np.asarray(v).copy(), device=self.device)[None], inputs)
        observation = model_types.Observation.from_dict(tensors)
        images, masks, tokens, token_masks, state = self.model._preprocess_observation(observation, train=False)
        if self.two_view:
            if len(images) != 3 or not bool(masks[0][0]) or not bool(masks[1][0]) or bool(masks[2][0]):
                raise RuntimeError("two_view needs two valid cameras and an empty third slot")
            images, masks = images[:2], masks[:2]
        embeddings, pad_masks, att_masks = self.stages.encode(tuple(images), tuple(masks), tokens, token_masks)
        return state, pad_masks, self.stages.prefill(embeddings, pad_masks, att_masks)

    def decode(self, inputs, actions):
        model_actions = actions[0].float().cpu().numpy().copy()
        output = self.policy._output_transform({"state": np.array(inputs["state"], copy=True),
                                                "actions": model_actions.copy()})
        return {"control": np.array(output["actions"], dtype=np.float32, copy=True), "model": model_actions}

    @torch.inference_mode()
    def generate(self, context, inputs, noise, steps):
        state, masks, cache = context
        return self.decode(inputs, self.stages.generate(state, masks, cache, noise, int(steps)))

    def encode_draft(self, observation, plan, start, length):
        controls = plan["control"][start:start + length]
        data = {"state": np.array(observation["observation/state"], copy=True),
                "actions": np.array(controls, dtype=np.float32, copy=True)}
        for transform in self.draft_transforms:
            data = transform(data)
        encoded = np.asarray(data["actions"], dtype=np.float32).copy()
        width = controls.shape[-1]
        # Padded model dimensions carry over from the refined chunk.
        encoded[:, width:] = plan["model"][start:start + length, width:]
        if length < self.horizon:
            encoded = np.concatenate([encoded, np.repeat(encoded[-1:], self.horizon - length, axis=0)])
        return torch.as_tensor(encoded, device=self.device)[None]

    @torch.inference_mode()
    def probe(self, context, draft, noise, times):
        t = self.probe_times
        noisy = (1 - t[:, None, None]) * draft + t[:, None, None] * noise
        state, masks, cache = self.stages.expand(*context)
        velocity = self.stages.velocity(state, masks, cache, noisy, t).clone()
        endpoints = noisy - t[:, None, None] * velocity
        return Probe(estimates=endpoints.float().cpu().numpy().copy(), noisy=noisy, first=velocity,
                     tensor_estimates=endpoints)

    def plan_from_estimate(self, inputs, probe, index):
        return self.decode(inputs, probe.tensor_estimates[index:index + 1])

    @torch.inference_mode()
    def refine(self, context, inputs, draft, noise, probe, start, steps):
        times = fine_schedule(start, steps)
        mask = torch.zeros((1, self.horizon, 1), dtype=torch.bool, device=self.device)
        x = self.stages.refiners[times](*context, draft, noise, mask, probe.noisy[:1].clone(), probe.first[:1].clone())
        return self.decode(inputs, x)

    # -- verifier signals ------------------------------------------------------------------

    def verifier_signals(self, draft_host, estimate_host, pending_control, config):
        w, m = config.window, config.gripper_margin
        diff = estimate_host[:w, :6].astype(np.float64) - draft_host[:w, :6].astype(np.float64)
        if self.benchmark == "vlabench":
            # Absolute Euler angles: wrap the difference in radians, then return to model space.
            scale = np.asarray(self.metric["euler_wrap_scale"], dtype=np.float64)
            diff[:, 3:6] = (np.pi - np.remainder(np.pi - diff[:, 3:6] * scale, 2 * np.pi)) / scale
        change = np.sqrt(np.mean(diff ** 2, axis=1))
        g = estimate_host[:w + m, 6].astype(np.float64) * self.gripper_scale + self.gripper_offset
        if self.benchmark == "vlabench":   # 1 = open, 0 = closed
            u = 2 * g - 1
            old_open = pending_control[:w, 6] >= self.metric["old_open_threshold"]
        else:                              # LIBERO: -1 = open, +1 = closed
            u = -g
            old_open = pending_control[:w, 6] < 0
        return change, u, old_open

    def state_roll(self, observation):
        return float(np.asarray(observation["observation/state"])[3])
