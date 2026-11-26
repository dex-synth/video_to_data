# SPDX-License-Identifier: Apache-2.0
"""World palm poses to the common XYZ slide / intrinsic XYZ hinge chain."""

import warnings

import numpy as np
from scipy.spatial.transform import Rotation


def xyz_angles(quat_wxyz, previous=None):
    """Choose a continuous solution of R=Rx(a)Ry(b)Rz(c), including gimbal lock."""
    r = Rotation.from_quat(np.asarray(quat_wxyz)[[1, 2, 3, 0]]).as_matrix()
    b = np.arctan2(r[0, 2], np.hypot(r[0, 0], r[0, 1]))
    previous = np.zeros(3) if previous is None else np.asarray(previous)
    if np.hypot(r[0, 0], r[0, 1]) < 1e-6:
        a = previous[0]
        c = np.arctan2(r[1, 0], r[1, 1]) - np.sign(b) * a
    else:
        a, c = np.arctan2(-r[1, 2], r[2, 2]), np.arctan2(-r[0, 1], r[0, 0])
    candidates = np.array([[a, b, c], [a + np.pi, np.pi - b, c + np.pi]])
    candidates += 2 * np.pi * np.round((previous - candidates) / (2 * np.pi))
    candidates = np.where(candidates > 6.2, candidates - 2 * np.pi, candidates)
    candidates = np.where(candidates < -6.2, candidates + 2 * np.pi, candidates)
    # These are the packaged Sharpa limits, checked against the imported model.
    valid = np.all(np.abs(candidates) <= 6.2, axis=1)
    if not valid.any():
        raise ValueError("Palm orientation has no continuous solution inside wrist limits")
    cost = np.sum((candidates - previous) ** 2, axis=1)
    cost[~valid] = np.inf
    return candidates[np.argmin(cost)]


def wrist_coordinates(position, quat_wxyz, base_pos, previous=None):
    return np.concatenate((np.asarray(position) - base_pos, xyz_angles(quat_wxyz, previous)))


# Continuous trajectory conversion, ported from lean-retarget's continuous_wrist_angles
# (kinematic_retarget/bench_native/ablation_reference.py) with the packaged Sharpa wrist.
LIMIT = 6.2
MAX_WRIST_SPEED = 10.0  # rad/s
MAX_WRIST_DEVIATION_DEG = 15.0
REFINE_PAD_S = 0.25
REFINE_WIDENINGS = 3
SPEED_TOLERANCE = 1.05
SPEED_WEIGHT = 10.0
_PERIOD = 2 * np.pi


def _in_range_shifts(branches):
    out = []
    for branch in branches:
        lower = np.ceil((-LIMIT - branch) / _PERIOD).astype(int)
        upper = np.floor((LIMIT - branch) / _PERIOD).astype(int)
        if np.any(lower > upper):
            continue
        turns = np.stack(
            np.meshgrid(*(np.arange(lo, hi + 1) for lo, hi in zip(lower, upper)), indexing="ij"), axis=-1
        ).reshape(-1, 3)
        out.append(branch + turns * _PERIOD)
    if not out:
        return np.empty((0, 3))
    out = np.concatenate(out)
    _, keep = np.unique(np.round(out, 9), axis=0, return_index=True)
    return out[np.sort(keep)]


def _candidates(angles, anchors):
    """Exact in-range solutions; at gimbal lock, the family member nearest each anchor."""
    a, b, c = angles
    branches = np.array([[a, b, c], [a + np.pi, np.pi - b, c + np.pi]])
    if abs(np.cos(b)) < 1e-12:
        slope = np.sign(b)  # a + slope*c = a0 (mod 2 pi)
        family = []
        for turn in range(int(np.ceil((-2 * LIMIT - a) / _PERIOD)), int(np.floor((2 * LIMIT - a) / _PERIOD)) + 1):
            combined = a + turn * _PERIOD
            lo, hi = max(-LIMIT, combined - LIMIT), min(LIMIT, combined + LIMIT)
            for previous in anchors:
                qa = np.clip((previous[0] + combined - slope * previous[2]) / 2, lo, hi)
                family.append([qa, b, (combined - qa) / slope])
        if family:
            branches = np.array(family)
    return _in_range_shifts(branches)


def _viterbi(rotations, initial):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Gimbal lock detected")
        angles = rotations.as_euler("XYZ")
    candidates, back = [], []
    anchors = initial[None]
    for i, frame in enumerate(angles):
        current = _candidates(frame, anchors)
        if not len(current):
            raise ValueError(f"Palm orientation has no solution inside wrist limits at frame {i}")
        if i == 0:
            cost = np.sum((current - initial) ** 2, axis=1)
        else:
            step = np.sum((current[:, None] - anchors[None]) ** 2, axis=2) + cost[None]
            back.append(np.argmin(step, axis=1))
            cost = step[np.arange(len(current)), back[-1]]
        candidates.append(current)
        anchors = current
    index = int(np.argmin(cost))
    result = np.empty((len(angles), 3))
    for i in range(len(angles) - 1, -1, -1):
        result[i] = candidates[i][index]
        if i:
            index = back[i - 1][index]
    return result


def _speed(q, times):
    if len(q) < 2:
        return np.zeros(0)
    return np.max(np.abs(np.diff(q, axis=0)), axis=1) / np.diff(times)


def _deviation_deg(q, rotations):
    return np.rad2deg((Rotation.from_euler("XYZ", q).inv() * rotations).magnitude())


def _refine(q, rotations, times, first, last, max_speed):
    from scipy.optimize import least_squares
    from scipy.sparse import lil_matrix

    n = last - first + 1
    lo_anchor = first - 1 if first > 0 else None
    hi_anchor = last + 1 if last + 1 < len(q) else None
    path_lo = first if lo_anchor is None else lo_anchor
    path_hi = last if hi_anchor is None else hi_anchor
    scale = max_speed * np.diff(times[path_lo : path_hi + 1])
    targets = rotations[first : last + 1]
    weight = np.sqrt(SPEED_WEIGHT)

    def residuals(x):
        free = x.reshape(n, 3)
        error = (Rotation.from_euler("XYZ", free).inv() * targets).as_rotvec()
        path = [free]
        if lo_anchor is not None:
            path.insert(0, q[lo_anchor][None])
        if hi_anchor is not None:
            path.append(q[hi_anchor][None])
        speed = np.abs(np.diff(np.concatenate(path), axis=0)) / scale[:, None]
        return np.concatenate((error.ravel(), weight * np.maximum(speed - 1, 0).ravel()))

    steps = len(scale)
    sparsity = lil_matrix((3 * n + 3 * steps, 3 * n), dtype=int)
    for i in range(n):
        sparsity[3 * i : 3 * i + 3, 3 * i : 3 * i + 3] = 1
    offset = 0 if lo_anchor is None else 1
    for k in range(steps):
        for frame in (k - offset, k + 1 - offset):
            if 0 <= frame < n:
                for j in range(3):
                    sparsity[3 * n + 3 * k + j, 3 * frame + j] = 1
    solution = least_squares(residuals, q[first : last + 1].ravel(), jac_sparsity=sparsity,
                             bounds=(-LIMIT, LIMIT), method="trf", x_scale="jac")
    return solution.x.reshape(n, 3)


def continuous_xyz_trajectory(quats_wxyz, times, previous=None, max_speed=MAX_WRIST_SPEED,
                              max_deviation_deg=MAX_WRIST_DEVIATION_DEG):
    """Continuous, speed-limited intrinsic XYZ wrist angles of a palm orientation trajectory.

    Stage A picks the exact Euler branch and 2 pi turn of every frame with the least
    total joint motion. Where that still exceeds the speed bound (near gimbal lock,
    or an unavoidable branch switch), Stage B trades a bounded palm orientation
    deviation for continuity on a padded window. Other frames stay exact.
    Returns ``(angles, refined, report)``.
    """
    rotations = Rotation.from_quat(np.asarray(quats_wxyz)[:, [1, 2, 3, 0]])
    times = np.asarray(times, dtype=float)
    initial = np.zeros(3) if previous is None else np.asarray(previous, dtype=float)
    exact = _viterbi(rotations, initial)
    speed = _speed(exact, times)
    # Trigger at the guaranteed bound, so converting the FK of a converted path is exact.
    fast = np.flatnonzero(speed > SPEED_TOLERANCE * max_speed)
    pads = np.full(len(fast), REFINE_PAD_S)
    result, windows = exact, []
    for attempt in range(REFINE_WIDENINGS + 1):
        result = exact.copy()
        spans = sorted(
            (int(np.searchsorted(times, times[k] - pad, side="left")),
             int(np.searchsorted(times, times[k + 1] + pad, side="right")) - 1, index)
            for index, (k, pad) in enumerate(zip(fast, pads))
        )
        windows = []
        for first, last, index in spans:
            if windows and first <= windows[-1][1] + 1:
                windows[-1][1] = max(windows[-1][1], last)
                windows[-1][2].append(index)
            else:
                windows.append([first, last, [index]])
        failed = []
        for first, last, members in windows:
            result[first : last + 1] = _refine(exact, rotations, times, first, last, max_speed)
            span = slice(max(first - 1, 0), min(last + 2, len(result)))
            window_speed = _speed(result[span], times[span]).max()
            deviation = _deviation_deg(result[first : last + 1], rotations[first : last + 1]).max()
            if window_speed > SPEED_TOLERANCE * max_speed or deviation > max_deviation_deg:
                failed.append((members, window_speed, deviation))
        if not failed:
            break
        if attempt == REFINE_WIDENINGS:
            members, window_speed, deviation = failed[0]
            k = fast[max(members, key=lambda m: speed[fast[m]])]
            raise ValueError(
                f"Wrist joints cannot follow the palm within {max_speed:g} rad/s and {max_deviation_deg:g} deg "
                f"at frame {k + 1} (t={times[k + 1]:.3f} s): the exact conversion needs {speed[k]:.1f} rad/s; "
                f"refinement reached {window_speed:.1f} rad/s with {deviation:.1f} deg deviation"
            )
        for members, _, _ in failed:
            pads[members] *= 2
    refined = np.zeros(len(result), dtype=bool)
    for first, last, _ in windows:
        refined[first : last + 1] = True
    deviation = _deviation_deg(result[refined], rotations[refined])
    report = {
        "max_speed": float(max_speed),
        "max_deviation_deg": float(max_deviation_deg),
        "exact_fast_steps": int(len(fast)),
        "windows": [[int(first), int(last)] for first, last, _ in windows],
        "refined_frames": int(refined.sum()),
        "speed_before": float(speed.max(initial=0.0)),
        "speed_after": float(_speed(result, times).max(initial=0.0)),
        "deviation_max_deg": float(deviation.max(initial=0.0)),
        "deviation_mean_deg": float(deviation.mean()) if len(deviation) else 0.0,
    }
    return result, refined, report
