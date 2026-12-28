#!/usr/bin/env python3
"""Trajectory metrics. Functions copied unchanged from hch_slam/scripts/hch_eval.py, so that the numbers of
vision_slam and hch_slam are directly comparable; keep both files in step."""
import json
import math
import os

import numpy as np


# ----------------------------------------------------------------------------- rotations
def quat_to_rot(q):
    """q = [qx, qy, qz, qw] (N,4) or (4,) -> (N,3,3) or (3,3)."""
    q = np.asarray(q, dtype=float)
    single = q.ndim == 1
    q = np.atleast_2d(q)
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    x, y, z, w = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    R = np.empty((len(q), 3, 3))
    R[:, 0, 0] = 1 - 2 * (y * y + z * z)
    R[:, 0, 1] = 2 * (x * y - z * w)
    R[:, 0, 2] = 2 * (x * z + y * w)
    R[:, 1, 0] = 2 * (x * y + z * w)
    R[:, 1, 1] = 1 - 2 * (x * x + z * z)
    R[:, 1, 2] = 2 * (y * z - x * w)
    R[:, 2, 0] = 2 * (x * z - y * w)
    R[:, 2, 1] = 2 * (y * z + x * w)
    R[:, 2, 2] = 1 - 2 * (x * x + y * y)
    return R[0] if single else R


def rot_to_quat(R):
    R = np.asarray(R, dtype=float)
    single = R.ndim == 2
    R = R.reshape(-1, 3, 3)
    out = np.empty((len(R), 4))
    for i, m in enumerate(R):
        tr = np.trace(m)
        if tr > 0:
            s = math.sqrt(tr + 1.0) * 2
            w, x, y, z = 0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s
        elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
            s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
            w, x, y, z = (m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s
        elif m[1, 1] > m[2, 2]:
            s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
            w, x, y, z = (m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s
        else:
            s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
            w, x, y, z = (m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s
        out[i] = [x, y, z, w]
    return out[0] if single else out


def rot_angle(R):
    """Rotation angle(s) [rad] of (N,3,3) or (3,3)."""
    tr = np.trace(R, axis1=-2, axis2=-1)
    return np.arccos(np.clip((tr - 1.0) / 2.0, -1.0, 1.0))


def slerp(q0, q1, s):
    q0 = q0 / np.linalg.norm(q0)
    q1 = q1 / np.linalg.norm(q1)
    d = float(np.dot(q0, q1))
    if d < 0:
        q1, d = -q1, -d
    if d > 0.9995:
        q = q0 + s * (q1 - q0)
        return q / np.linalg.norm(q)
    th = math.acos(d)
    return (math.sin((1 - s) * th) * q0 + math.sin(s * th) * q1) / math.sin(th)


# ----------------------------------------------------------------------------- trajectory IO
class Trajectory:
    """stamps (N,), positions (N,3), quats (N,4: x y z w), rots (N,3,3)."""

    def __init__(self, stamps, positions, quats):
        self.stamps = np.asarray(stamps, dtype=float)
        self.positions = np.asarray(positions, dtype=float).reshape(-1, 3)
        self.quats = np.asarray(quats, dtype=float).reshape(-1, 4)
        self.rots = quat_to_rot(self.quats) if len(self.quats) else np.zeros((0, 3, 3))

    def __len__(self):
        return len(self.stamps)

    def subset(self, mask):
        return Trajectory(self.stamps[mask], self.positions[mask], self.quats[mask])

    def path_length(self):
        if len(self) < 2:
            return np.zeros(len(self))
        d = np.linalg.norm(np.diff(self.positions, axis=0), axis=1)
        return np.concatenate([[0.0], np.cumsum(d)])


def load_tum(path):
    data = np.loadtxt(path, comments='#', ndmin=2)
    if data.size == 0:
        return Trajectory(np.zeros(0), np.zeros((0, 3)), np.zeros((0, 4)))
    return Trajectory(data[:, 0], data[:, 1:4], data[:, 4:8])


def save_tum(path, traj):
    with open(path, 'w') as f:
        for t, p, q in zip(traj.stamps, traj.positions, traj.quats):
            f.write(f'{t:.9f} {p[0]:.6f} {p[1]:.6f} {p[2]:.6f} {q[0]:.9f} {q[1]:.9f} {q[2]:.9f} {q[3]:.9f}\n')


def load_csv(path):
    """CSV with header -> dict of numpy arrays (non-numeric columns kept as str arrays)."""
    import csv
    with open(path) as f:
        rows = list(csv.reader(f))
    if not rows:
        return {}
    header, body = rows[0], rows[1:]
    out = {}
    for i, name in enumerate(header):
        col = [r[i] if i < len(r) else '' for r in body]
        try:
            out[name] = np.array([float(v) for v in col])
        except ValueError:
            out[name] = np.array(col)
    return out


# ----------------------------------------------------------------------------- association
def interpolate(gt, stamps, max_gap=0.25):
    """GT pose at each stamp (linear position, slerp rotation). Returns (Trajectory, valid mask)."""
    stamps = np.asarray(stamps, dtype=float)
    k = np.searchsorted(gt.stamps, stamps)
    valid = (k > 0) & (k < len(gt))
    kk = np.clip(k, 1, len(gt) - 1)
    t0, t1 = gt.stamps[kk - 1], gt.stamps[kk]
    valid &= (t1 - t0) < max_gap
    s = np.clip((stamps - t0) / np.maximum(t1 - t0, 1e-9), 0, 1)
    pos = gt.positions[kk - 1] * (1 - s)[:, None] + gt.positions[kk] * s[:, None]
    quats = np.array([slerp(gt.quats[a - 1], gt.quats[a], b) for a, b in zip(kk, s)]) if len(kk) else np.zeros((0, 4))
    return Trajectory(stamps, pos, quats), valid


def associate(est, gt):
    """Return (est_subset, gt_at_est) with only stamps covered by GT."""
    gti, valid = interpolate(gt, est.stamps)
    return est.subset(valid), gti.subset(valid)


# ----------------------------------------------------------------------------- alignment
def umeyama(src, dst, with_scale=False):
    """Find R, t (, s) minimizing |dst - (s R src + t)|^2. src/dst (N,3)."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    cov = xd.T @ xs / len(src)
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    s = (np.trace(np.diag(D) @ S) / (xs ** 2).sum(1).mean()) if with_scale else 1.0
    t = mu_d - s * R @ mu_s
    return R, t, s


def align_se3(est, gt_assoc):
    """SE(3) Umeyama alignment of est onto GT. Returns aligned Trajectory and (R, t)."""
    R, t, _ = umeyama(est.positions, gt_assoc.positions)
    pos = est.positions @ R.T + t
    rots = np.einsum('ij,njk->nik', R, est.rots)
    return Trajectory(est.stamps, pos, rot_to_quat(rots)), (R, t)


# ----------------------------------------------------------------------------- metrics
def ate(est_aligned, gt_assoc):
    e = est_aligned.positions - gt_assoc.positions
    et = np.linalg.norm(e, axis=1)
    dR = np.einsum('nji,njk->nik', gt_assoc.rots, est_aligned.rots)
    er = np.degrees(rot_angle(dR))
    return {'ate_trans_rmse': float(np.sqrt(np.mean(et ** 2))), 'ate_trans_mean': float(et.mean()),
            'ate_trans_median': float(np.median(et)), 'ate_trans_max': float(et.max()),
            'ate_xy_rmse': float(np.sqrt(np.mean(np.sum(e[:, :2] ** 2, 1)))),
            'ate_z_rmse': float(np.sqrt(np.mean(e[:, 2] ** 2))),
            'ate_rot_rmse_deg': float(np.sqrt(np.mean(er ** 2)))}, e, er


def _relative(rots, pos, i, j):
    Ri = rots[i]
    Rrel = np.einsum('nji,njk->nik', Ri, rots[j])
    trel = np.einsum('nji,nj->ni', Ri, pos[j] - pos[i])
    return Rrel, trel


def rpe(est, gt_assoc, delta=1.0):
    """RPE over pairs separated by `delta` seconds (SE(3), frame-independent)."""
    t = est.stamps
    j = np.searchsorted(t, t + delta)
    ok = j < len(t)
    i = np.nonzero(ok)[0]
    j = j[ok]
    if len(i) == 0:
        return {}
    Re, te = _relative(est.rots, est.positions, i, j)
    Rg, tg = _relative(gt_assoc.rots, gt_assoc.positions, i, j)
    # E = G^-1 * E_est
    dR = np.einsum('nji,njk->nik', Rg, Re)
    dt = np.einsum('nji,nj->ni', Rg, te - tg)
    et = np.linalg.norm(dt, axis=1)
    er = np.degrees(rot_angle(dR))
    return {'rpe_delta': f'{delta:.1f} s', 'rpe_trans_rmse': float(np.sqrt(np.mean(et ** 2))),
            'rpe_trans_mean': float(et.mean()), 'rpe_rot_rmse_deg': float(np.sqrt(np.mean(er ** 2))),
            'rpe_rot_mean_deg': float(er.mean())}


def kitti_segments(est, gt_assoc, lengths=(100, 200, 300, 400, 500, 600, 700, 800), step=10):
    """KITTI odometry metric: mean translational [%] and rotational [deg/100m] error over segments."""
    dist = gt_assoc.path_length()
    terr, rerr = [], []
    for first in range(0, len(est), step):
        for L in lengths:
            last = int(np.searchsorted(dist, dist[first] + L))
            if last >= len(est):
                continue
            Rre, tre = _relative(est.rots, est.positions, np.array([first]), np.array([last]))
            Rrg, trg = _relative(gt_assoc.rots, gt_assoc.positions, np.array([first]), np.array([last]))
            dR = Rrg[0].T @ Rre[0]
            dt = Rrg[0].T @ (tre[0] - trg[0])
            terr.append(np.linalg.norm(dt) / L)
            rerr.append(rot_angle(dR) / L)
    if not terr:
        return {}
    return {'kitti_trans_pct': float(100 * np.mean(terr)), 'kitti_rot_deg_per_100m': float(np.degrees(np.mean(rerr)) * 100)}


def evaluate(est, gt, rpe_delta=1.0):
    """Full metric dict plus per-pose arrays for plotting."""
    e, g = associate(est, gt)
    if len(e) < 10:
        return {'n': int(len(e))}, None
    aligned, (R, t) = align_se3(e, g)
    m, err_vec, err_rot = ate(aligned, g)
    m.update(rpe(e, g, rpe_delta))
    m.update(kitti_segments(e, g))
    # alignment-free tilt (roll/pitch) error: body-frame 'up' of est (world assumed gravity-aligned) vs GT
    up_e = e.rots[:, 2, :]
    up_g = g.rots[:, 2, :]
    tilt = np.degrees(np.arccos(np.clip(np.sum(up_e * up_g, 1), -1, 1)))
    m['tilt_rmse_deg'] = float(np.sqrt(np.mean(tilt ** 2)))
    m['length_m'] = float(g.path_length()[-1])
    m['n'] = int(len(e))
    detail = {'est': e, 'gt': g, 'aligned': aligned, 'R': R, 't': t, 'err_vec': err_vec, 'err_rot_deg': err_rot}
    return m, detail


def evaluate_dir(result_dir, gt=None, names=('slam', 'odom_online', 'odom_raw', 'keyframes'), rpe_delta=1.0):
    if gt is None:
        gt = load_tum(os.path.join(result_dir, 'gt.tum'))
    out = {}
    for name in names:
        path = os.path.join(result_dir, f'{name}.tum')
        if os.path.exists(path) and os.path.getsize(path) > 0:
            out[name], _ = evaluate(load_tum(path), gt, rpe_delta)
    return out


def format_table(metrics):
    cols = [('ate_trans_rmse', 'ATE[m]'), ('ate_rot_rmse_deg', 'ATErot[deg]'), ('ate_xy_rmse', 'xy[m]'),
            ('ate_z_rmse', 'z[m]'), ('rpe_trans_rmse', 'RPE[m/1s]'), ('rpe_rot_rmse_deg', 'RPErot[deg/1s]'),
            ('kitti_trans_pct', 'seg[%]'), ('kitti_rot_deg_per_100m', 'seg[deg/100m]'), ('tilt_rmse_deg', 'tilt[deg]'),
            ('n', 'N')]
    lines = ['{:<12}'.format('traj') + ''.join(f'{c[1]:>15}' for c in cols)]
    for name, m in metrics.items():
        if not isinstance(m, dict) or 'n' not in m:
            continue
        vals = []
        for key, _ in cols:
            v = m.get(key, float('nan'))
            vals.append(f'{v:>15d}' if isinstance(v, int) else f'{v:>15.4f}')
        lines.append(f'{name:<12}' + ''.join(vals))
    return '\n'.join(lines)


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(description='Evaluate a result directory against its gt.tum')
    ap.add_argument('result_dir')
    ap.add_argument('--gt', default=None)
    a = ap.parse_args()
    res = evaluate_dir(a.result_dir, load_tum(a.gt) if a.gt else None)
    print(format_table(res))
    print(json.dumps(res, indent=1))
