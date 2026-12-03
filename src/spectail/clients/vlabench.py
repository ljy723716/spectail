"""VLABench client helpers (simulator side; no model code).

Observation formats:
  pi0 / pi05  three views (front, second, wrist) resized-with-pad to 224x224; 7-D state (xyz, Euler, gripper)
  xvla        three raw views; 20-D proprio (xyz, 6-D rotation, gripper, zero second arm)
Every model returns VLABench controls: xyz, extrinsic xyz Euler angles, gripper (open iff >= 0.1).
"""
from __future__ import annotations

import numpy as np
from openpi_client import image_tools

OFFSET = np.array([0., -.4, .78])           # robot base offset of the VLABench Franka scenes
MAX_SUBSTEPS = {"pi0": 1, "pi05": 1, "xvla": 10}   # X-VLA follows its official client


def pi_observation(obs, prompt):
    from VLABench.utils.utils import quaternion_to_euler
    ee = np.asarray(obs["ee_state"]).copy()
    out = {"observation/state": np.concatenate([ee[:3] - OFFSET, quaternion_to_euler(ee[3:7]), ee[-1:]]),
           "prompt": str(prompt)}
    for key, index in (("observation/image", 2), ("observation/second_image", 0), ("observation/wrist_image", 3)):
        out[key] = image_tools.convert_to_uint8(image_tools.resize_with_pad(obs["rgb"][index], 224, 224))
    return out


def xvla_observation(obs, prompt):
    from scipy.spatial.transform import Rotation
    ee = np.asarray(obs["ee_state"]).reshape(-1).copy()
    # ee_state[3:7] is scalar-first (wxyz) in this VLABench build; scipy expects xyzw.
    rotation = Rotation.from_quat(ee[[4, 5, 6, 3]]).as_matrix()[:, :2].reshape(6)
    state = np.concatenate([ee[:3] - OFFSET, rotation, ee[7:8]])
    out = {"xvla/proprio": np.concatenate([state, np.zeros_like(state)]), "prompt": str(prompt)}
    for i, index in enumerate((0, 2, len(obs["rgb"]) - 1)):
        out[f"xvla/image{i}"] = np.asarray(obs["rgb"][index]).copy()
    return out


def step(env, action, max_substeps, tolerance):
    """IK to joint targets, then the official Evaluator's substep loop. Returns True on task success."""
    from VLABench.utils.utils import euler_to_quaternion
    pos, euler = action[:3].astype(np.float64) + OFFSET, action[3:6]
    gripper = np.full(2, .04) if action[6] >= .1 else np.zeros(2)
    _, qpos = env.robot.get_qpos_from_ee_pos(physics=env.physics, pos=pos, quat=euler_to_quaternion(*euler))
    command = np.concatenate([qpos, gripper])
    for _ in range(max_substeps):
        timestep = env.step(command)
        if timestep.last():
            break
        current = np.array(env.task.robot.get_qpos(env.physics)).reshape(-1)
        if np.max(current - command[:7]) < tolerance and np.min(current - command[:7]) > -tolerance:
            break
    return bool(timestep.last())
