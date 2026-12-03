"""VLA-Rolling (confidence-guided rolling inference) on the same model adapters as SpecTail.

Each round after the first, a learned Action Confidence Estimator (ACE) scores every action of
the previous chunk's unexecuted tail (length L = H - K) from the frozen policy's features of the
current and previous observation. The tail is mixed with noise per position by its confidence,
followed by K fresh noise positions, and the chunk is denoised in N = ceil((1 - min c) * 10) steps
starting from t = N / 10. The first round denoises pure noise in 10 steps.

Features follow the port used in the paper: camera tokens of the VLM prefix (pi) or of the
X-VLA encoder; proprio = pi0 state projection, pi0.5 LIBERO pooled state-prompt tokens,
X-VLA state part of the action encoder; pi0.5 VLABench has none. pi features use every camera
slot the ACE was trained with (no two_view).
"""
from __future__ import annotations

from dataclasses import asdict
import time

import numpy as np
import torch

from spectail.models.base import Timer
from spectail.compare.vla_rolling_upstream.ace_inputs import run_ace_forward, visual_pair_inputs
from spectail.compare.vla_rolling_upstream.ace_model import ACEModel, ACEModelConfig
from spectail.compare.vla_rolling_upstream.adaptive_inference import (
    AdaptiveInferenceConfig, build_confidence_guided_init, confidence_to_denoise_steps)
from spectail.compare.vla_rolling_upstream.flow_schedule import flow_times

FULL_STEPS = 10


class SentencePieceOffsets:
    """Upstream's span-pooling tokenizer interface, served by the policy's sentencepiece model."""

    def __init__(self, processor):
        self.processor = processor

    def __call__(self, prompts, *, max_length, **kwargs):
        ids, offsets = [], []
        for text in prompts:
            proto = self.processor.encode(text, out_type="immutable_proto")
            row_ids = [self.processor.bos_id(), *[p.id for p in proto.pieces]][:max_length]
            row_offsets = [(0, 0), *[(p.begin, p.end) for p in proto.pieces]][:max_length]
            ids.append(row_ids + [0] * (max_length - len(row_ids)))
            offsets.append(row_offsets + [(0, 0)] * (max_length - len(row_offsets)))
        return dict(input_ids=torch.tensor(ids), offset_mapping=torch.tensor(offsets))


class PiFeatures:
    """pi0 / pi0.5: context (state, masks, cache) plus ACE features from one prefix pass."""

    action_dim = 7

    def __init__(self, model, compile_model):
        from openpi.models_pytorch.pi0_pytorch import make_att_2d_masks
        self.adapter, net = model, model.model
        self.visual_dim = 2048
        libero = model.benchmark == "libero_plus"
        self.proprio_dim = 1024 if model.name == "pi0" else (2048 if libero else 0)

        def prefill(embeddings, masks, attention):
            att = net._prepare_attention_masks_4d(make_att_2d_masks(masks, attention))
            positions = torch.cumsum(masks, dim=1) - 1
            net.paligemma_with_expert.paligemma.language_model.config._attn_implementation = "eager"
            hidden, cache = net.paligemma_with_expert.forward(attention_mask=att, position_ids=positions,
                                                              past_key_values=None, inputs_embeds=[embeddings, None],
                                                              use_cache=True)
            return hidden[0], cache

        fn = (lambda f: torch.compile(f, mode="max-autotune-no-cudagraphs")) if compile_model else (lambda f: f)
        self.encode_fn, self.prefill_fn = fn(net.embed_prefix), fn(prefill)
        self.velocity = fn(net.denoise_step)

    def encode(self, observation, inputs):
        return self.encode_batch([observation], [inputs])

    @torch.no_grad()
    def encode_batch(self, observations, inputs):
        """observations: raw requests; inputs: their model.prepare() outputs (same order)."""
        import jax
        from openpi.models.model import Observation
        from spectail.compare.vla_rolling_upstream.proprio_tokens import pi05_state_tokens
        from spectail.compare.vla_rolling_upstream.visual_tokens import image_tokens_from_prefix
        model, net = self.adapter, self.adapter.model
        tensors = jax.tree.map(lambda *v: torch.as_tensor(np.stack([np.asarray(x) for x in v]), device=model.device),
                               *inputs)
        images, masks, tokens, token_mask, state = net._preprocess_observation(Observation.from_dict(tensors), train=False)
        embeddings, prefix_masks, attention = self.encode_fn(images, masks, tokens, token_mask)
        hidden, cache = self.prefill_fn(embeddings, prefix_masks, attention)
        visual, visual_mask = image_tokens_from_prefix(hidden, prefix_masks, num_views=len(images),
                                                       non_image_tokens=tokens.shape[1])
        proprio = None
        if model.name == "pi0":
            proprio = net.state_proj(state.to(net.state_proj.weight.dtype)).float()
        elif model.benchmark == "libero_plus":
            from spectail.models.pi05_lerobot import StateTokenizer, full_prompt
            tokenizer = next(t for t in model.policy._input_transform.transforms if isinstance(t, StateTokenizer))
            prompts = [full_prompt(o["prompt"], np.asarray(i["state"])[:8]) for o, i in zip(observations, inputs)]
            proprio = pi05_state_tokens(hidden, tokens, token_mask, prompts,
                                        SentencePieceOffsets(tokenizer.tokenizer), state_dim=8)
        return dict(visual_embed=visual.float(), visual_mask=visual_mask, proprio=proprio,
                    context=(state, prefix_masks, cache))

    @torch.no_grad()
    def sample(self, condition, inputs, steps, init):
        """Returns (normalized 7-D chunk, plan). init=None: 10-step generation from Gaussian noise."""
        model = self.adapter
        state, masks, cache = condition["context"]
        if init is None:
            x = torch.randn(1, model.horizon, model.action_dim, device=model.device, generator=model.rng)
            times, dt = [1 - i / steps for i in range(steps)], -1.0 / steps
        else:
            x = torch.nn.functional.pad(init, (0, model.action_dim - init.shape[-1]))
            times, dt = [1.0 - tau for tau in flow_times(steps, FULL_STEPS, device=x.device).tolist()], -1.0 / FULL_STEPS
        for t in times:
            x = x + dt * self.velocity(state, masks, cache, x, torch.full((1,), t, device=x.device))
        chunk = x[..., :self.action_dim]
        padded = torch.nn.functional.pad(chunk, (0, model.action_dim - self.action_dim))
        return chunk, model.decode(inputs, padded)

    def noise(self):
        m = self.adapter
        return torch.randn(1, m.horizon, self.action_dim, device=m.device, generator=m.rng)


class XVLAFeatures:
    action_dim = 20

    def __init__(self, model, compile_model):
        self.adapter, net = model, model.model
        self.visual_dim = net.vlm.config.vision_config.projection_dim
        self.proprio_dim = net.transformer.action_encoder.output_size if net.use_proprio else 0

    def encode(self, observation, inputs):
        return self.encode_batch([observation], [inputs])

    @torch.no_grad()
    def encode_batch(self, observations, inputs):
        from spectail.compare.vla_rolling_upstream.proprio_tokens import xvla_state_component
        from spectail.compare.vla_rolling_upstream.visual_tokens import xvla_visual_tokens
        model, net = self.adapter, self.adapter.model
        inputs = inputs[0] if len(inputs) == 1 else {k: torch.cat([x[k] for x in inputs]) for k in inputs[0]}
        context = model.context(inputs)
        visual, mask = xvla_visual_tokens(context, language_length=inputs["input_ids"].shape[1],
                                          image_mask=inputs["image_mask"])
        count = len(inputs["proprio"])
        state, _ = net.action_space.preprocess(inputs["proprio"], torch.zeros(count, 1, 20, device=model.device))
        proprio = xvla_state_component(net.transformer.action_encoder, state, inputs["domain_id"], action_dim=20)
        return dict(visual_embed=visual, visual_mask=mask, proprio=proprio, context=context)

    @torch.no_grad()
    def sample(self, condition, inputs, steps, init):
        # Upstream X-VLA: the confidence-mixed init replaces the Gaussian endpoint of the sampler.
        model = self.adapter
        plan = model.generate(condition["context"], inputs, model.noise() if init is None else init, steps)
        return torch.as_tensor(plan["model"], device=model.device)[None], plan

    def noise(self):
        return self.adapter.noise()


class VLARolling:
    name = "vla_rolling"

    def __init__(self, model, cell, *, window, ace, compile_model=None):
        compile_model = model.compiled if compile_model is None else compile_model
        self.model, self.K, self.H = model, int(window), model.horizon
        self.features = (XVLAFeatures if type(model).__name__ == "XVLAModel" else PiFeatures)(model, compile_model)
        saved = torch.load(ace, map_location=model.device, weights_only=False)
        expected = asdict(ACEModelConfig(visual_dim=self.features.visual_dim, proprio_dim=self.features.proprio_dim,
                                         action_dim=self.features.action_dim, horizon=self.H,
                                         use_proprio=self.features.proprio_dim > 0))
        if saved["ace_model_config"] != expected or saved["chunk"]["K"] != self.K:
            raise ValueError(f"ACE checkpoint {ace} does not match this model / horizon / window")
        self.ace = ACEModel(**saved["ace_model_config"]).to(model.device).eval()
        self.ace.load_state_dict(saved["ace_model_state"], strict=True)
        self.schedule = AdaptiveInferenceConfig(H=self.H, K=self.K)
        self.ace_path = str(ace)
        self.reset()

    def reset(self):
        self.chunk = self.previous = None

    def seed(self, seed):
        self.model.seed(seed)
        torch.manual_seed(seed)   # ACE builds its own padding noise with the global generator

    @property
    def metadata(self):
        return dict(method=self.name, max_execution_steps=self.K, horizon=self.H, ace=self.ace_path,
                    **self.model.metadata())

    @torch.no_grad()
    def infer(self, observation):
        model, K = self.model, self.K
        if self.chunk is not None and int(observation.get("__executed_steps__", 0)) != K:
            raise ValueError("VLA-Rolling executes the full window every round")
        timer = Timer(model)
        model.sync()
        begin = time.perf_counter()
        inputs = model.prepare(observation)
        condition = timer("context_ms", lambda: self.features.encode(observation, inputs))
        steps, init, confidence = FULL_STEPS, None, None
        if self.chunk is not None:
            def estimate():
                inherited = self.chunk[:, K:]
                proprio = condition["proprio"]
                conf = run_ace_forward(self.ace, **visual_pair_inputs(condition, self.previous),
                                       curr_proprio=proprio,
                                       delta_proprio=None if proprio is None else proprio - self.previous["proprio"],
                                       inherited_action=inherited, last_executed_action=self.chunk[:, K - 1],
                                       horizon=self.H)[:, :self.H - K]
                n = confidence_to_denoise_steps(conf, self.schedule)
                mixed = build_confidence_guided_init(inherited_action=inherited, confidence=conf, H=self.H, K=K,
                                                     noise=self.features.noise())
                return conf, n, mixed
            confidence, steps, init = timer("ace_ms", estimate)
        chunk, plan = timer("generation_ms", lambda: self.features.sample(condition, inputs, steps, init))
        self.chunk = chunk.detach()
        self.previous = {k: condition[k] for k in ("visual_embed", "visual_mask", "proprio")}
        actions = plan["control"][:K].copy()
        model.sync()
        timing = dict(timer.values, total_ms=(time.perf_counter() - begin) * 1000)
        return dict(actions=actions, execution_length=K, round_type="initial" if confidence is None else "rolling",
                    generation_steps=steps, timing=timing,
                    min_confidence=None if confidence is None else float(confidence.min()))
