"""Harmful drift caused by proprioceptive misgrounding (review check, v15).

Drop into simulation/ and run: OPENBLAS_NUM_THREADS=1 python dp_misgrounding.py

Table 1's harmful drift refits the visual readout to a camera change that did not
occur, with proprioception unbiased. Here proprioception itself is distorted,
Eq. 5 recalibrates the visual readout against that biased anchor, and no camera
change occurs. simulate.py is used unchanged; the controller below is its rollout
with one added term (prop) on the proprioceptive channel.

Expected from Eq. 6 with the extra term, delta_e_I = b_o - alpha*b_s - (1-alpha)*d_p,
and calibration convergence lam (b_s = lam*d_p):
  shared  -> (1-alpha)*(1-lam)*|d_p|      frozen -> (1-alpha+alpha*lam)*|d_p|
"""
import csv
from pathlib import Path

import numpy as np

import simulate as s

ALPHAS = [0.0, 0.25, 0.5, 0.75, 1.0]


def rollout(ws, wo, q0, qg, alpha, noise, prop):
    q, target = q0.copy(), s.predict(wo, qg)
    for eps in noise:
        p = s.tip(q)
        e = target - (alpha * s.predict(ws, q) + (1 - alpha) * (prop(p) + eps))
        a, b = q[:, 0], q.sum(1)
        j = np.stack([-np.sin(a) - 0.75 * np.sin(b), -0.75 * np.sin(b),
                      np.cos(a) + 0.75 * np.cos(b), 0.75 * np.cos(b)], -1).reshape(-1, 2, 2)
        dq = (j.transpose(0, 2, 1) @ np.linalg.solve(j @ j.transpose(0, 2, 1) + 0.035 * np.eye(2), e[..., None]))[..., 0]
        q = np.clip(q + np.clip(0.22 * dq, -0.12, 0.12), [-1.6, 0.2], [1.6, 2.4])
    return s.rmse(s.tip(q) - s.tip(qg))


def main():
    rng = np.random.default_rng(20261127)
    qtrain = s.sample(rng, 1800)
    w0 = s.fit(s.camera(qtrain), s.tip(qtrain), lam=0.015)
    rows = []
    for kind in ("constant_offset", "affine_distortion"):
        for seed in range(s.N):
            r = np.random.default_rng(1000 + seed)
            mat, off = s.randshift(r)
            if kind == "constant_offset":
                d = r.normal(0, 0.055, 2)
                prop = lambda p, d=d: p + d
            else:
                prop = lambda p, mat=mat, off=off: p @ mat.T + off
            zp = prop(s.tip(qtrain))
            bias = s.rmse(zp - s.tip(qtrain))
            w1 = s.fit(s.camera(qtrain), zp, prior=w0)      # Eq. 5 against the biased anchor
            wh = w0 + 0.5 * (w1 - w0)                       # half-converged calibration
            r = np.random.default_rng(3000 + seed)          # Table 1 trials and noise
            q0, qg = s.sample(r, s.TRIALS), s.sample(r, s.TRIALS)
            noise = r.normal(0, s.NOISE_SD, (s.STEPS, s.TRIALS, 2))
            for a in ALPHAS:
                for name, ws, wo in [("shared", w1, w1), ("frozen", w1, w0), ("uncalibrated", w0, w0),
                                     ("half_shared", wh, wh), ("half_frozen", wh, w0)]:
                    rows.append(dict(kind=kind, seed=seed, alpha=a, architecture=name,
                                     proprioceptive_bias_rms=bias,
                                     endpoint_rmse=rollout(ws, wo, q0, qg, a, noise, prop)))
    # Written beside this script, outside results/, so verify.py --regenerate still matches.
    with (Path(__file__).parent / "dp_misgrounding_seeds.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for kind in ("constant_offset", "affine_distortion"):
        sub = [r for r in rows if r["kind"] == kind]
        print(f"\n{kind}: proprioceptive bias RMS {np.mean([r['proprioceptive_bias_rms'] for r in sub]):.4f}")
        print("alpha  shared   frozen   shared<frozen | half_shared half_frozen shared<frozen")
        for a in ALPHAS:
            get = lambda n: np.array([r["endpoint_rmse"] for r in sub if r["alpha"] == a and r["architecture"] == n])
            sh, fr, hs, hf = get("shared"), get("frozen"), get("half_shared"), get("half_frozen")
            print(f"{a:<5}  {sh.mean():.5f}  {fr.mean():.5f}  {int((sh < fr).sum())}/{s.N}         | "
                  f"{hs.mean():.5f}     {hf.mean():.5f}     {int((hs < hf).sum())}/{s.N}")


if __name__ == "__main__":
    main()
