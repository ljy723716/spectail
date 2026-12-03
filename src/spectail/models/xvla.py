"""X-VLA adapter (official Hugging Face checkpoint, loaded from local files).

X-VLA's action head predicts the clean chunk directly (not a velocity). Plans are kept as
post-processed X-VLA actions (horizon x 20: xyz, 6-D rotation, gripper probability, unused
second-arm dims). The model is run eagerly, like the official server.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import torch

from spectail.models.base import ActionModel, Probe, pad_to_horizon

ACTION_DIM = 20


def rotation6d_to_euler(v6):
    """VLABench adapter: interleaved 6-D rotation -> extrinsic xyz Euler angles."""
    from scipy.spatial.transform import Rotation
    v6 = np.asarray(v6)
    a, b = v6[..., 0:5:2], v6[..., 1:6:2]
    a = a / np.linalg.norm(a, axis=-1, keepdims=True)
    b = b - np.sum(a * b, axis=-1, keepdims=True) * a
    b = b / np.linalg.norm(b, axis=-1, keepdims=True)
    return Rotation.from_matrix(np.stack([a, b, np.cross(a, b)], axis=-1)).as_euler("xyz")


def vlabench_controls(actions):
    """X-VLA actions -> VLABench controls (xyz, Euler, open indicator: open iff probability <= .5)."""
    actions = np.asarray(actions)
    return np.concatenate([actions[:, :3], rotation6d_to_euler(actions[:, 3:9]),
                           (actions[:, 9:10] <= .5).astype(np.float32)], axis=-1).astype(np.float32)


class XVLAModel(ActionModel):
    """options: domain_id (X-VLA embodiment id: 3 = LIBERO, 8 = VLABench)."""

    def __init__(self, benchmark, checkpoint, *, device="cuda:0", compile_model=False, options=None,
                 spectail=None, seed=7):
        from transformers import AutoModel
        if compile_model:
            raise ValueError("X-VLA runs eagerly (prompt-dependent shapes); drop --compile")
        options = options or {}
        self.benchmark, self.device, self.horizon = benchmark, device, 30
        self.domain = int(options.get("domain_id", 8 if benchmark == "vlabench" else 3))
        checkpoint = str(Path(checkpoint).resolve())
        spec = importlib.util.spec_from_file_location("xvla_processor", Path(checkpoint) / "processing_xvla.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.processor = module.XVLAProcessor.from_pretrained(checkpoint, local_files_only=True)
        self.model = AutoModel.from_pretrained(checkpoint, trust_remote_code=True, local_files_only=True,
                                               torch_dtype=torch.float32).to(device).eval()
        self.rng = torch.Generator(device=device)
        self.rng.manual_seed(seed)
        self.metric = dict(spectail.metric) if spectail is not None else {}

    def metadata(self):
        return dict(model="xvla", benchmark=self.benchmark, domain_id=self.domain, backend="eager")

    # -- randomness -----------------------------------------------------------------

    def _randn(self, count):
        return torch.randn(count, self.horizon, ACTION_DIM, device=self.device, dtype=torch.float32,
                           generator=self.rng)

    def noise(self):
        return self._randn(1)

    def probe_noise(self):
        return self._randn(2)

    # -- model calls ------------------------------------------------------------------

    @torch.inference_mode()
    def prepare(self, observation):
        from PIL import Image
        images = [Image.fromarray(np.asarray(observation[f"xvla/image{i}"], dtype=np.uint8))
                  for i in range(3) if f"xvla/image{i}" in observation]
        data = {k: v.to(self.device) for k, v in self.processor(images, observation["prompt"]).items()}
        data["proprio"] = torch.as_tensor(observation["xvla/proprio"], device=self.device, dtype=torch.float32)[None]
        data["domain_id"] = torch.tensor([self.domain], device=self.device)
        return data

    @torch.inference_mode()
    def context(self, inputs):
        encoded = self.model.forward_vlm(inputs["input_ids"], inputs["image_input"], inputs["image_mask"])
        return {**encoded, "domain_id": inputs["domain_id"], "proprio": inputs["proprio"]}

    @torch.inference_mode()
    def predict(self, context, noisy, times):
        """Clean-chunk prediction for a batch of noisy chunks (raw, before post-processing)."""
        if len(context["proprio"]) != len(noisy):
            context = {k: v.expand(len(noisy), *v.shape[1:]).contiguous() for k, v in context.items()}
        proprio, noisy = self.model.action_space.preprocess(context["proprio"], noisy)
        return self.model.transformer(**{**context, "proprio": proprio}, action_with_noise=noisy, t=times).clone()

    def post(self, raw):
        return self.model.action_space.postprocess(raw.clone())

    def to_plan(self, actions):
        model = actions[0].float().cpu().numpy() if torch.is_tensor(actions) else np.asarray(actions)
        model = model.copy()
        control = vlabench_controls(model[:, :10]) if self.benchmark == "vlabench" else model.copy()
        return {"model": model, "control": control}

    @torch.inference_mode()
    def generate(self, context, inputs, noise, steps):
        """X-VLA sampler: x_t = t * noise + (1 - t) * clean estimate, t = steps/steps ... 1/steps."""
        action = torch.zeros_like(noise)
        for i in range(steps, 0, -1):
            t = torch.full((len(noise),), i / steps, device=self.device)
            action = self.predict(context, noise * t[:, None, None] + action * (1 - t[:, None, None]), t)
        return self.to_plan(self.post(action))

    def encode_draft(self, observation, plan, start, length):
        draft = pad_to_horizon(plan["model"][start:start + length], self.horizon)
        return torch.as_tensor(draft, device=self.device)[None]

    @torch.inference_mode()
    def probe(self, context, draft, noise, times):
        t = torch.tensor(times, device=self.device, dtype=torch.float32)
        mixed = noise * t[:, None, None] + draft * (1 - t[:, None, None])
        raw = self.predict(context, mixed, t)
        estimates = self.post(raw)
        return Probe(estimates=estimates.float().cpu().numpy(), noisy=mixed, first=raw,
                     tensor_estimates=estimates)

    def plan_from_estimate(self, inputs, probe, index):
        return self.to_plan(probe.estimates[index].copy())

    @torch.inference_mode()
    def refine(self, context, inputs, draft, noise, probe, start, steps):
        action = draft.expand(len(noise), -1, -1).clone()
        for i in range(steps, 0, -1):
            t = torch.full((len(noise),), start * i / steps, device=self.device)
            action = (probe.first[:1].clone() if i == steps else
                      self.predict(context, noise * t[:, None, None] + action * (1 - t[:, None, None]), t))
        return self.to_plan(self.post(action))

    # -- verifier ------------------------------------------------------------------------

    def verifier_signals(self, draft_host, estimate_host, pending_control, config):
        w, m = config.window, config.gripper_margin
        scale = np.asarray(self.metric["distance_scale"])
        diff = (estimate_host[:w, :9].astype(np.float64) - draft_host[:w, :9].astype(np.float64)) / scale
        change = np.sqrt(np.mean(diff ** 2, axis=-1))
        u = 2 * np.asarray(estimate_host[:w + m, 9], dtype=np.float64) - 1   # gripper probability -> [-1, 1]
        old_open = np.asarray(draft_host[:w, 9]) <= .5
        return change, u, old_open
