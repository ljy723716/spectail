"""LIBERO-Plus client helpers (simulator side; no model code).

Observation formats:
  pi0   rotated, resized-with-pad 224x224 images; 8-D state (pos, axis-angle, gripper qpos)
  pi05  rotated raw 256x256 images; 8-D state with float32 axis-angle (LeRobot processing)
  xvla  agent view rotated, wrist view raw; 20-D proprio tracked open loop (official X-VLA client)
"""
from __future__ import annotations

import math
import os

import numpy as np
from openpi_client import image_tools

DUMMY_ACTION = [0.0] * 6 + [-1.0]
RESOLUTION = 256
STABILIZATION_STEPS = 10
ENV_SEED = 7
SUITE_CONTROL_STEPS = {"libero_spatial": 220, "libero_object": 280, "libero_goal": 300, "libero_10": 520}


def quat2axisangle(quat):
    """robosuite transform_utils.quat2axisangle (xyzw)."""
    quat = np.array(quat, copy=True)
    quat[3] = min(max(quat[3], -1.0), 1.0)
    den = np.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(den, 0.0):
        return np.zeros(3)
    return (quat[:3] * 2.0 * math.acos(quat[3])) / den


def make_env(task):
    """LIBERO-Plus parses perturbations from the BDDL file name; send only the original instruction."""
    from pathlib import Path
    from libero.libero import get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    filename = Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    env = OffScreenRenderEnv(bddl_file_name=str(filename), camera_heights=RESOLUTION, camera_widths=RESOLUTION)
    env.seed(ENV_SEED)
    return env, task.language.split(" view ")[0]


def _rotated(obs, key):
    return np.ascontiguousarray(obs[key][::-1, ::-1])


def pi0_observation(obs, prompt):
    return {"observation/image": image_tools.convert_to_uint8(image_tools.resize_with_pad(_rotated(obs, "agentview_image"), 224, 224)),
            "observation/wrist_image": image_tools.convert_to_uint8(image_tools.resize_with_pad(_rotated(obs, "robot0_eye_in_hand_image"), 224, 224)),
            "observation/state": np.concatenate((obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]),
                                                 obs["robot0_gripper_qpos"])),
            "prompt": str(prompt)}


def pi05_observation(obs, prompt):
    import torch
    # Same float32 quaternion -> axis-angle as LeRobot's LIBERO processor.
    quat = torch.as_tensor(np.array(obs["robot0_eef_quat"], copy=True), dtype=torch.float32)
    w = quat[3].clamp(-1., 1.)
    den = torch.sqrt(torch.clamp(1. - w * w, min=0.))
    axisangle = quat[:3] / den * (2. * torch.acos(w)) if den > 1e-10 else torch.zeros(3)
    state = np.concatenate((np.asarray(obs["robot0_eef_pos"], np.float32), axisangle.numpy(),
                            np.asarray(obs["robot0_gripper_qpos"], np.float32)))
    return {"observation/image": _rotated(obs, "agentview_image"),
            "observation/wrist_image": _rotated(obs, "robot0_eye_in_hand_image"),
            "observation/state": state, "prompt": str(prompt)}


class XVLAProprio:
    """X-VLA LIBERO proprio: measured at the start, then the last executed action (open loop)."""

    def __init__(self, env):
        controller = env.env.robots[0].controller
        matrix = controller.ee_ori_mat
        first = np.concatenate([controller.ee_pos, matrix[:3, 0], matrix[:3, 1], [0.]])
        self.state = np.concatenate([first, np.zeros_like(first)])
        for robot in env.env.robots:
            robot.controller.use_delta = False   # X-VLA outputs absolute poses

    def update(self, raw_actions, executed):
        if executed:
            self.state = self.state.copy()
            self.state[:9] = np.asarray(raw_actions)[executed - 1, :9]


def xvla_observation(obs, prompt, proprio: XVLAProprio):
    return {"xvla/image0": _rotated(obs, "agentview_image"),
            "xvla/image1": np.ascontiguousarray(obs["robot0_eye_in_hand_image"]),
            "xvla/proprio": proprio.state.copy(), "prompt": str(prompt)}


def xvla_controls(raw):
    """X-VLA 20-D actions -> LIBERO controls (official client conversion)."""
    import robosuite.utils.transform_utils as T
    raw = np.asarray(raw, dtype=np.float64)
    a1, a2 = raw[:, 3:6], raw[:, 6:9]
    b1 = a1 / (np.linalg.norm(a1, axis=-1, keepdims=True) + 1e-6)
    orth = a2 - np.sum(b1 * a2, axis=-1, keepdims=True) * b1
    b2 = orth / (np.linalg.norm(orth, axis=-1, keepdims=True) + 1e-6)
    matrices = np.stack([b1, b2, np.cross(b1, b2, axis=-1)], axis=-1)
    angles = np.stack([T.quat2axisangle(T.mat2quat(matrix)) for matrix in matrices])
    actions = np.concatenate([raw[:, :3], angles, raw[:, 9:10]], axis=-1).astype(np.float32)
    actions[:, -1] = np.where(actions[:, -1] > .5, 1., -1.)
    return actions


def request(element, executed, first, seed):
    element = {**element, "__executed_steps__": int(executed), "__client_pid__": os.getpid()}
    if first:
        element.update(__reset__=True, __seed__=int(seed))
    return element
