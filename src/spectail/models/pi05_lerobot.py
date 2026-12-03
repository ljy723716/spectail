"""pi0.5 LIBERO checkpoint in LeRobot format, loaded into the openpi PyTorch model.

LIBERO actions of this checkpoint are already deltas; inputs are two real cameras
(third slot empty) and an 8-D state tokenised into the prompt.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from safetensors.torch import load_file
import sentencepiece
import torch

from openpi import transforms
from openpi.models.pi0_config import Pi0Config
from openpi.models_pytorch.pi0_pytorch import PI0Pytorch
from openpi.policies.policy import Policy
from openpi.shared.normalize import NormStats

CAMERAS = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")
TOKEN_LENGTH = 200


def full_prompt(task, state):
    cleaned = task.strip().replace("_", " ").replace("\n", " ")
    bins = np.digitize(state, bins=np.linspace(-1, 1, 257)[:-1]) - 1
    return f"Task: {cleaned}, State: {' '.join(map(str, bins))};\nAction: "


class StateTokenizer:
    def __init__(self, path):
        if path is None or not Path(path).is_file():
            raise FileNotFoundError(f"PaliGemma sentencepiece model not found: {path}")
        self.tokenizer = sentencepiece.SentencePieceProcessor(model_file=str(path))

    def __call__(self, data):
        prompt = data.pop("prompt")
        tokens = self.tokenizer.encode(full_prompt(prompt, data["state"]), add_bos=True)[:TOKEN_LENGTH]
        data["tokenized_prompt"] = np.asarray(tokens + [0] * (TOKEN_LENGTH - len(tokens)), dtype=np.int64)
        data["tokenized_prompt_mask"] = np.arange(TOKEN_LENGTH) < len(tokens)
        return data


class LerobotNormalize(transforms.Normalize):
    def _normalize(self, x, stats):
        return (x.astype(np.float32) - stats.mean) / (stats.std + np.float32(1e-8))


class LerobotUnnormalize(transforms.Unnormalize):
    def _unnormalize(self, x, stats):
        # LeRobot post-processing multiplies by std without the epsilon.
        return x[..., :7].astype(np.float32) * stats.std + stats.mean


class Inputs:
    def __call__(self, data):
        images = [np.asarray(data[k]) for k in ("observation/image", "observation/wrist_image")]
        if any(image.shape != (256, 256, 3) or image.dtype != np.uint8 for image in images):
            raise ValueError("pi0.5 LIBERO expects rotated 256x256 uint8 RGB images")
        state = np.asarray(data["observation/state"], dtype=np.float32)
        if state.shape != (8,):
            raise ValueError(f"pi0.5 LIBERO expects an 8-D axis-angle state, got {state.shape}")
        result = dict(state=state, prompt=str(data["prompt"]),
                      image=dict(zip(CAMERAS, [*(x.astype(np.float32) / 255 for x in images),
                                               np.zeros((224, 224, 3), dtype=np.float32)])),
                      image_mask=dict(zip(CAMERAS, (np.True_, np.True_, np.False_))))
        if "actions" in data:
            result["actions"] = np.asarray(data["actions"], dtype=np.float32)
        return result


class Outputs:
    def __call__(self, data):
        return {"actions": np.asarray(data["actions"][..., :7], dtype=np.float32)}


class LiberoPI05Pytorch(PI0Pytorch):
    def _preprocess_observation(self, observation, *, train=True):
        if train:
            raise ValueError("Inference only")
        images = []
        for key in CAMERAS:
            # LeRobot resizes [0, 1] images before mapping them to [-1, 1].
            image = observation.images[key].float().permute(0, 3, 1, 2)
            if image.shape[-2:] != (224, 224):
                image = torch.nn.functional.interpolate(image, size=(224, 224), mode="bilinear",
                                                       align_corners=False).clamp(0., 1.)
            images.append(image * 2 - 1)
        return (images, [observation.image_masks[k] for k in CAMERAS],
                observation.tokenized_prompt, observation.tokenized_prompt_mask, observation.state)


def load_model(checkpoint, device):
    checkpoint = Path(checkpoint)
    cfg = json.loads((checkpoint / "config.json").read_text())
    if (cfg["type"], cfg["chunk_size"], cfg["max_action_dim"], cfg["tokenizer_max_length"]) != ("pi05", 50, 32, 200):
        raise ValueError("Expected a LeRobot pi05 50x32 checkpoint with 200 prompt tokens")
    config = Pi0Config(pi05=True, action_horizon=50, max_token_len=200, dtype=cfg["dtype"])
    if hasattr(config, "pytorch_compile_mode"):
        from dataclasses import replace
        config = replace(config, pytorch_compile_mode=None)
    model = LiberoPI05Pytorch(config)
    weights = {key.removeprefix("model."): value
               for key, value in load_file(str(checkpoint / "model.safetensors")).items()}
    # safetensors omits the tied input embedding; restore it from the LM head.
    embedding = "paligemma_with_expert.paligemma.model.language_model.embed_tokens.weight"
    head = "paligemma_with_expert.paligemma.lm_head.weight"
    if embedding not in weights and head in weights:
        weights[embedding] = weights[head]
    model.load_state_dict(weights, strict=True, assign=True)  # keeps the checkpoint's bf16/fp32 mix
    return model.eval().to(device)


def load_stats(checkpoint):
    path = Path(checkpoint)
    values = load_file(str(path / "policy_preprocessor_step_2_normalizer_processor.safetensors"))
    return {key: NormStats(mean=values[f"{name}.mean"].numpy(), std=values[f"{name}.std"].numpy())
            for key, name in (("state", "observation.state"), ("actions", "action"))}


def create_policy(checkpoint, device, *, tokenizer):
    stats = load_stats(checkpoint)
    model = load_model(checkpoint, device)
    return Policy(model, transforms=(Inputs(), LerobotNormalize(stats), StateTokenizer(tokenizer),
                                     transforms.PadStatesAndActions(32)),
                  output_transforms=(LerobotUnnormalize({"actions": stats["actions"]}), Outputs()),
                  metadata={"model": "pi05"}, pytorch_device=device, is_pytorch=True)
