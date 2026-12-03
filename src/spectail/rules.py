"""Orientation consistency signals (third sensitive-phase signal) for absolute Euler actions."""
import numpy as np


def euler_quaternions(euler):
    """Extrinsic xyz Euler angles (radians) -> wxyz quaternions, float64, vectorised."""
    roll, pitch, yaw = np.moveaxis(np.asarray(euler, dtype=np.float64), -1, 0) / 2
    cr, cp, cy = np.cos(roll), np.cos(pitch), np.cos(yaw)
    sr, sp, sy = np.sin(roll), np.sin(pitch), np.sin(yaw)
    return np.stack((cr*cp*cy + sr*sp*sy, sr*cp*cy - cr*sp*sy,
                     cr*sp*cy + sr*cp*sy, cr*cp*sy - sr*sp*cy), axis=-1)


def orientation_change_max(control, reference):
    """Largest SO(3) angle between corresponding poses (columns 3:6 are Euler angles)."""
    if not len(control):
        return 0.
    a = euler_quaternions(np.asarray(control)[:, 3:6])
    b = euler_quaternions(np.asarray(reference)[:, 3:6])
    scalar = np.sum(a * b, axis=1)
    vector = a[:, :1] * b[:, 1:] - b[:, :1] * a[:, 1:] - np.cross(a[:, 1:], b[:, 1:])
    return float(np.max(2 * np.arctan2(np.linalg.norm(vector, axis=1), np.abs(scalar))))


def orientation_step_max(control, previous=None):
    """Largest SO(3) step along [last executed action] + actions to be executed."""
    seq = np.asarray(control, dtype=np.float64)
    if previous is not None:
        seq = np.concatenate((np.asarray(previous, dtype=np.float64)[None], seq))
    if len(seq) < 2:
        return 0.
    return orientation_change_max(seq[:-1], seq[1:])


def leaves_roll_seam(state_roll, issued_roll, seam):
    """The robot sits on the +/-pi roll seam but the actions leave it (averaged +pi / -pi routes)."""
    return abs(float(state_roll)) > seam and bool(np.any(np.abs(np.asarray(issued_roll)) < seam))
