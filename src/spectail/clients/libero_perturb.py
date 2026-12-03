"""Object perturbation on LIBERO: move the target object once while the arm approaches it.

Trigger ("halfway"): the horizontal distance from the end effector to the first movable object of
interest has shrunk to half its value at the start of the episode, and the end effector is still at
least 8 cm above the object. The object is then moved horizontally by `distance` in a seeded random
direction (up to 16 seeded directions are tried until the object does not penetrate anything other
than the table). Nothing is moved if the object is already lifted (grasped). At most once per episode.
"""
from __future__ import annotations

import numpy as np

HALFWAY = 0.5
MIN_HEIGHT = 0.08
TRIES = 16
LIFTED = 0.02


def target(env):
    inner = env.env
    name = next(n for n in inner.obj_of_interest if n in inner.objects_dict)
    return name, inner.objects_dict[name].joints[-1]


def offsets(env, obs):
    """(horizontal distance, end-effector height above the object) in metres."""
    _, joint = target(env)
    position = np.asarray(env.env.sim.data.get_joint_qpos(joint)[:3])
    eef = np.asarray(obs["robot0_eef_pos"])
    return float(np.hypot(*(eef[:2] - position[:2]))), float(eef[2] - position[2])


def _penetrates(inner, name):
    model, data = inner.sim.model, inner.sim.data
    body = model.body_name2id(inner.objects_dict[name].root_body)
    own = set()
    for geom in range(model.ngeom):
        b = model.geom_bodyid[geom]
        while b not in (0, body):
            b = model.body_parentid[b]
        if b == body:
            own.add(geom)
    for contact in data.contact[:data.ncon]:
        g1, g2 = contact.geom1, contact.geom2
        if (g1 in own) == (g2 in own):
            continue
        other = model.body_id2name(model.geom_bodyid[g2 if g1 in own else g1]) or ""
        if contact.dist < -0.002 and "table" not in other and "floor" not in other:
            return True
    return False


class Perturbation:
    def __init__(self, env, obs, seed, distance):
        self.env, self.distance = env, distance
        self.angles = np.random.default_rng([seed, 6007]).uniform(0, 2 * np.pi, TRIES)
        _, joint = target(env)
        self.start_z = float(env.env.sim.data.get_joint_qpos(joint)[2])
        self.start_xy = offsets(env, obs)[0]
        self.record = dict(object=target(env)[0], trigger_step=None, applied=False, reason="not_reached")

    def maybe_apply(self, obs, step):
        """Call before each environment step."""
        if self.record["trigger_step"] is not None:
            return
        horizontal, height = offsets(self.env, obs)
        if horizontal > HALFWAY * self.start_xy or height < MIN_HEIGHT:
            return
        inner = self.env.env
        name, joint = target(self.env)
        qpos = np.array(inner.sim.data.get_joint_qpos(joint), dtype=np.float64)
        self.record.update(trigger_step=step, before_xyz=qpos[:3].tolist(), reason=None)
        if qpos[2] > self.start_z + LIFTED:
            self.record["reason"] = "object_lifted"
            return
        for attempt, angle in enumerate(self.angles):
            moved = qpos.copy()
            moved[0] += self.distance * np.cos(angle)
            moved[1] += self.distance * np.sin(angle)
            inner.sim.data.set_joint_qpos(joint, moved)
            inner.sim.data.set_joint_qvel(joint, np.zeros(6))
            inner.sim.forward()
            if not _penetrates(inner, name):
                self.record.update(applied=True, attempt=attempt, angle=float(angle), after_xyz=moved[:3].tolist())
                return
        inner.sim.data.set_joint_qpos(joint, qpos)
        inner.sim.data.set_joint_qvel(joint, np.zeros(6))
        inner.sim.forward()
        self.record["reason"] = "no_free_direction"
