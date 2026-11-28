# Drop into the simulation folder and run: OPENBLAS_NUM_THREADS=1 python roll_closed_loop.py
# Closed-loop harmful drift with the demonstrator seen through a rolled camera and a learned
# output-space affine T. Self is seen unrolled. Uses the v8 drift seeds (8100+) and RNG order.
# Gains are estimated from 32 probe poses at 0 rad separation (the operating point).
# Also checks whether the uncentered, unequal-variance form of eq. 8 predicts frozen vs full.
import numpy as np

import simulate as s
from partial_sharing import gain

ALPHAS = (0.25, 0.5, 0.75)
VIEWS = (30, 60)
PROBES = 32
GRID = np.linspace(0, 1, 21)


def jacobian(q):
    a, b = q[:, 0], q.sum(1)
    return np.stack([-np.sin(a) - 0.75 * np.sin(b), -0.75 * np.sin(b), np.cos(a) + 0.75 * np.cos(b), 0.75 * np.cos(b)], -1).reshape(-1, 2, 2)


def rollout_view(w_self, w_other, q0, qg, alpha, noise, view, t):
    q, target = q0.copy(), s.predict(w_other, qg, view) @ t[:2] + t[2]
    for eps in noise:
        e = target - (alpha * s.predict(w_self, q) + (1 - alpha) * (s.tip(q) + eps))
        j = jacobian(q)
        dq = (j.transpose(0, 2, 1) @ np.linalg.solve(j @ j.transpose(0, 2, 1) + 0.035 * np.eye(2), e[..., None]))[..., 0]
        q = np.clip(q + np.clip(0.22 * dq, -0.12, 0.12), [-1.6, 0.2], [1.6, 2.4])
    return s.rmse(s.tip(q) - s.tip(qg))


def seed_setup(q, w0, seed, view):
    rng = np.random.default_rng(8100 + seed)
    w1 = s.fit(s.camera(q, shift=s.randshift(rng)), s.tip(q), prior=w0)
    qp, _, qc = s.sample(rng, 2048), s.sample(rng, 600), s.sample(rng, 600)
    rng.normal(size=qp.shape), rng.normal(size=(600, 2))
    q0, qg = s.sample(rng, s.TRIALS), s.sample(rng, s.TRIALS)
    noise = rng.normal(0, s.NOISE_SD, (s.STEPS, s.TRIALS, 2))
    raw = s.predict(w0, qc, view)
    t = np.linalg.lstsq(np.c_[raw, np.ones(len(raw))], s.tip(qc), rcond=None)[0]
    dw = w1 - w0
    b_self = s.features(s.camera(qp[:PROBES])) @ dw
    b_other = s.features(s.camera(qp[:PROBES], view)) @ dw @ t[:2]
    return w1, dw, q0, qg, noise, t, b_self, b_other


def run_view(q, w0, view):
    arms = ("no_drift", "frozen", "full", "centered_0rad", "uncentered_0rad")
    rmse = {k: {a: [] for a in ALPHAS} for k in arms}
    grid = {a: np.zeros((s.N, len(GRID))) for a in ALPHAS}
    moments = []
    for seed in range(s.N):
        w1, dw, q0, qg, noise, t, b_self, b_other = seed_setup(q, w0, seed, view)
        moments.append((np.mean(b_other * b_self), np.mean(b_other**2)))
        for a in ALPHAS:
            readouts = {
                "no_drift": (w0, w0),
                "frozen": (w1, w0),
                "full": (w1, w1),
                "centered_0rad": (w1, w0 + gain(b_other, a * b_self, True) * dw),
                "uncentered_0rad": (w1, w0 + gain(b_other, a * b_self, False) * dw),
            }
            for name, (ws, wo) in readouts.items():
                rmse[name][a].append(rollout_view(ws, wo, q0, qg, a, noise, view, t))
            grid[a][seed] = [rollout_view(w1, w0 + c * dw, q0, qg, a, noise, view, t) for c in GRID]
    cross, other_sq = np.mean(moments, 0)
    return rmse, grid, cross, other_sq


def main():
    q = s.sample(np.random.default_rng(20261127), 1800)
    w0 = s.fit(s.camera(q), s.tip(q), lam=0.015)
    for view in VIEWS:
        rmse, grid, cross, other_sq = run_view(q, w0, view)
        print(f"\nroll {view} deg, endpoint RMSE (alpha " + " / ".join(str(a) for a in ALPHAS) + ")")
        for name, by_alpha in rmse.items():
            print(f"  {name:16s}" + "".join(f"{np.mean(by_alpha[a]):9.4f}" for a in ALPHAS))
        best = [f"c={GRID[grid[a].mean(0).argmin()]:.2f}:{grid[a].mean(0).min():.4f}" for a in ALPHAS]
        print("  best single fixed c (diagnostic): " + "  ".join(best))
        for a in ALPHAS:
            predicted = "full" if 2 * a * cross - other_sq > 0 else "frozen"
            observed = "full" if np.mean(rmse["full"][a]) < np.mean(rmse["frozen"][a]) else "frozen"
            print(f"  eq. 8 (uncentered, unequal variance) alpha={a}: predicted {predicted}, observed {observed}")


if __name__ == "__main__":
    main()
