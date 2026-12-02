"""FR3 Cartesian action convention shared by OpenPI training and simulation rollout."""

import numpy as np


HOME_QUATERNION = np.array([1.0, 0.0, 0.0, 0.0])  # xyzw, gripper-down pose


def canonical_quaternion(quaternion):
    quaternion = np.asarray(quaternion)
    sign = np.where(
        np.sum(quaternion * HOME_QUATERNION, axis=-1, keepdims=True) < 0, -1, 1
    )
    return quaternion * sign


def quaternion_multiply(left, right):
    x1, y1, z1, w1 = np.moveaxis(left, -1, 0)
    x2, y2, z2, w2 = np.moveaxis(right, -1, 0)
    return np.stack(
        (
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        ),
        axis=-1,
    )


def quaternion_inverse(quaternion):
    quaternion = np.asarray(quaternion)
    return (
        quaternion
        * np.array([-1, -1, -1, 1])
        / np.sum(quaternion**2, axis=-1, keepdims=True)
    )


def rotation_6d(quaternion):
    """xyzw quaternion -> first two rows of its rotation matrix, continuous and identical for q and -q."""
    x, y, z, w = np.moveaxis(np.asarray(quaternion, dtype=np.float64), -1, 0)
    n = x * x + y * y + z * z + w * w
    s = 2 / n
    return np.stack(
        (
            1 - s * (y * y + z * z), s * (x * y - z * w), s * (x * z + y * w),
            s * (x * y + z * w), 1 - s * (x * x + z * z), s * (y * z - x * w),
        ),
        axis=-1,
    )


def model_state(state):
    """[xyz, xyzw, width] -> [xyz, 6D rotation, width] for the policy.

    A quaternion state jumps sign once the hand turns more than 180 degrees from the
    reference pose (e.g. 330-degree thread turns), which scrambles pi0.5's discretized
    state tokens; the 6D rotation stays continuous through any turn.
    """
    state = np.asarray(state, dtype=np.float64)
    return np.concatenate((state[..., :3], rotation_6d(state[..., 3:7]), state[..., 7:8]), axis=-1).astype(np.float32)


def anchored_actions(state, targets):
    """Absolute [xyz, xyzw, width] targets -> [dxyz, world rotvec, width]."""
    state = np.asarray(state, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.float64)
    delta = quaternion_multiply(
        targets[..., 3:7],
        np.broadcast_to(quaternion_inverse(state[3:7]), targets[..., 3:7].shape),
    )
    delta = delta / np.linalg.norm(delta, axis=-1, keepdims=True)
    delta = np.where(delta[..., 3:4] < 0, -delta, delta)
    norm = np.linalg.norm(delta[..., :3], axis=-1, keepdims=True)
    angle = 2 * np.arctan2(norm, np.clip(delta[..., 3:4], -1, 1))
    rotvec = np.where(norm > 1e-12, delta[..., :3] / np.maximum(norm, 1e-12) * angle, 0)
    return np.concatenate(
        (targets[..., :3] - state[:3], rotvec, targets[..., 7:8]), axis=-1
    ).astype(np.float32)


def absolute_targets(state, actions):
    """Invert anchored_actions using the observation that requested the entire chunk."""
    state = np.asarray(state, dtype=np.float64)
    actions = np.asarray(actions, dtype=np.float64)
    rotation = actions[..., 3:6]
    angle = np.linalg.norm(rotation, axis=-1, keepdims=True)
    vector = rotation * np.where(
        angle > 1e-12, np.sin(angle / 2) / np.maximum(angle, 1e-12), 0.5
    )
    quaternion = np.concatenate((vector, np.cos(angle / 2)), axis=-1)
    target_quaternion = quaternion_multiply(
        quaternion, np.broadcast_to(state[3:7], quaternion.shape)
    )
    return np.concatenate(
        (state[:3] + actions[..., :3], target_quaternion, actions[..., 6:7]), axis=-1
    ).astype(np.float32)


def rotation_6d_to_quaternion(rot6d):
    """First two rows of a rotation matrix (Gram-Schmidt, as GR00T) -> xyzw quaternion, canonical sign."""
    rot6d = np.asarray(rot6d, dtype=np.float64).reshape(*np.shape(rot6d)[:-1], 2, 3)
    a = rot6d[..., 0, :] / np.linalg.norm(rot6d[..., 0, :], axis=-1, keepdims=True)
    b = rot6d[..., 1, :] - np.sum(a * rot6d[..., 1, :], axis=-1, keepdims=True) * a
    b = b / np.linalg.norm(b, axis=-1, keepdims=True)
    m = np.stack((a, b, np.cross(a, b)), axis=-2)
    diagonal = np.stack((
        1 + m[..., 0, 0] - m[..., 1, 1] - m[..., 2, 2],
        1 - m[..., 0, 0] + m[..., 1, 1] - m[..., 2, 2],
        1 - m[..., 0, 0] - m[..., 1, 1] + m[..., 2, 2],
        1 + m[..., 0, 0] + m[..., 1, 1] + m[..., 2, 2],
    ), axis=-1)
    xy, xz, yz = m[..., 0, 1] + m[..., 1, 0], m[..., 0, 2] + m[..., 2, 0], m[..., 1, 2] + m[..., 2, 1]
    xw, yw, zw = m[..., 2, 1] - m[..., 1, 2], m[..., 0, 2] - m[..., 2, 0], m[..., 1, 0] - m[..., 0, 1]
    candidates = np.stack((
        np.stack((diagonal[..., 0], xy, xz, xw), axis=-1),
        np.stack((xy, diagonal[..., 1], yz, yw), axis=-1),
        np.stack((xz, yz, diagonal[..., 2], zw), axis=-1),
        np.stack((xw, yw, zw, diagonal[..., 3]), axis=-1),
    ), axis=-2)
    # Recover signs from the largest quaternion component, which stays nonzero at 180 degrees.
    index = np.argmax(diagonal, axis=-1)
    quaternion = np.take_along_axis(candidates, index[..., None, None], axis=-2)[..., 0, :]
    quaternion /= np.linalg.norm(quaternion, axis=-1, keepdims=True)
    return canonical_quaternion(quaternion)


def targets_from_rotation_6d(targets):
    """[xyz, 6D rotation, width] absolute targets -> [xyz, xyzw, width]."""
    targets = np.asarray(targets, dtype=np.float64)
    return np.concatenate((targets[..., :3], rotation_6d_to_quaternion(targets[..., 3:9]), targets[..., 9:10]), axis=-1)
