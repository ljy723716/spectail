"""OpenPI policies (input / output transforms + PyTorch model) for the benchmarks used here.

- pi0  x LIBERO(-Plus): openpi `pi0_libero` config.
- pi0 / pi0.5 x VLABench: VLABench primitive fine-tunes, three real cameras.
- pi0.5 x LIBERO(-Plus): LeRobot-format pi0.5 LIBERO checkpoint (see pi05_lerobot.py).
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from openpi import transforms
from openpi.policies import libero_policy, policy_config
from openpi.training import config as openpi_config


@dataclass(frozen=True)
class VLABenchInputs(libero_policy.LiberoInputs):
    """VLABench observation -> openpi inputs; three valid cameras."""

    def __call__(self, data):
        cameras = {"base_0_rgb": "observation/image",
                   "left_wrist_0_rgb": "observation/second_image",
                   "right_wrist_0_rgb": "observation/wrist_image"}
        result = {"state": transforms.pad_to_dim(np.asarray(data["observation/state"]), 32),
                  "image": {slot: libero_policy._parse_image(data[key]) for slot, key in cameras.items()},
                  "image_mask": {slot: np.True_ for slot in cameras}}
        if "actions" in data:
            result["actions"] = transforms.pad_to_dim(np.asarray(data["actions"]), 32)
        if "prompt" in data:
            result["prompt"] = data["prompt"]
        return result


def vlabench_train_config(model):
    """Inference config of the VLABench primitive fine-tunes (absolute Euler EE actions)."""
    from openpi.models.pi0_config import Pi0Config
    base = openpi_config.get_config("pi0_libero")
    if model == "pi05":
        base = replace(base, model=Pi0Config(pi05=True, action_horizon=30, max_token_len=200,
                                           discrete_state_input=False))
    mask = transforms.make_bool_mask(6, -1)
    data = openpi_config.SimpleDataConfig(
        repo_id="vlabench/vlabench_ft_primitive",
        assets=openpi_config.AssetsConfig(asset_id="vlabench/vlabench_ft_primitive"),
        base_config=openpi_config.DataConfig(use_quantile_norm=model == "pi05"),
        data_transforms=lambda model_config: transforms.Group(
            inputs=[VLABenchInputs(model_type=model_config.model_type), transforms.DeltaActions(mask)],
            outputs=[transforms.AbsoluteActions(mask), libero_policy.LiberoOutputs()]))
    return replace(base, name=f"{model}_ft_vlabench_primitive", data=data)


def _without_auto_compile(train_config):
    # SpecTail compiles its own stages; the model's sample_actions is never called.
    if hasattr(train_config.model, "pytorch_compile_mode"):
        return replace(train_config, model=replace(train_config.model, pytorch_compile_mode=None))
    return train_config


def create_policy(model, benchmark, checkpoint, device, *, tokenizer=None):
    """Return an openpi Policy whose `_model` is the PyTorch flow-matching VLA."""
    if checkpoint is None or not (Path(checkpoint) / "model.safetensors").is_file():
        raise FileNotFoundError(f"PyTorch checkpoint not found: {checkpoint}")
    if benchmark == "vlabench":
        cfg = _without_auto_compile(vlabench_train_config(model))
        policy = policy_config.create_trained_policy(cfg, checkpoint, pytorch_device=device)
        normalize = next(t for t in policy._input_transform.transforms if isinstance(t, transforms.Normalize))
        if normalize.use_quantiles != (model == "pi05"):
            raise ValueError("VLABench normalization disagrees with the model")
        return policy
    if model == "pi0":
        cfg = _without_auto_compile(openpi_config.get_config("pi0_libero"))
        return policy_config.create_trained_policy(cfg, checkpoint, pytorch_device=device)
    from spectail.models.pi05_lerobot import create_policy as create_pi05
    return create_pi05(checkpoint, device, tokenizer=tokenizer)
