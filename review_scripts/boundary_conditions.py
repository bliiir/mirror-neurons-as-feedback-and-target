#!/usr/bin/env python3
# Add-on to simulate.py. Place in mirror_simulation/ and run: OPENBLAS_NUM_THREADS=1 python boundary_conditions.py
# Adds the manuscript's primary B control (frozen target branch) and a partial-sharing sweep.
# Analytic expectations, equal marginal variances:
#   harmful drift: shared beats frozen target iff alpha * rho > 1/2
#   helpful correction transferred to other role: helps iff rho > sigma_u / (2 * sigma_v)
import numpy as np

from simulate import ALPHAS, N, camera, fit, predict, randshift, rmse, sample, tip

STEPS, TRIALS, NOISE_SD, BUDGET = 70, 80, 0.025, 32
KAPPAS = [0.0, 0.25, 0.5, 0.75, 0.9, 1.0]


def jacobian(q):
    a, b = q[:, 0], q.sum(1)
    return np.stack([-np.sin(a) - 0.75 * np.sin(b), -0.75 * np.sin(b), np.cos(a) + 0.75 * np.cos(b), 0.75 * np.cos(b)], -1).reshape(-1, 2, 2)


def rollout(w_self, w_other, q0, qg, noise, alpha, shift=None):
    q, target = q0.copy(), predict(w_other, qg, shift=shift)
    for eps in noise:
        e = target - (alpha * predict(w_self, q, shift=shift) + (1 - alpha) * (tip(q) + eps))
        J = jacobian(q)
        dq = (J.transpose(0, 2, 1) @ np.linalg.solve(J @ J.transpose(0, 2, 1) + 0.035 * np.eye(2), e[..., None]))[..., 0]
        q = np.clip(q + np.clip(0.22 * dq, -0.12, 0.12), [-1.6, 0.2], [1.6, 2.4])
    return rmse(tip(q) - tip(qg))


def trials(seed):
    rng = np.random.default_rng(3000 + seed)
    return sample(rng, TRIALS), sample(rng, TRIALS), rng.normal(0, NOISE_SD, (STEPS, TRIALS, 2))


def drifted_readouts(qtrain, w0):
    pairs = []
    for s in range(N):
        rng = np.random.default_rng(1000 + s)
        pairs.append([fit(camera(qtrain, shift=randshift(rng)), tip(qtrain), prior=w0, lam=0.05) for _ in range(2)])
    return pairs


def harmful_drift(qtrain, w0):
    readouts = drifted_readouts(qtrain, w0)
    arms = {
        "shared": lambda wa, wb: (wa, wa),
        "independent": lambda wa, wb: (wa, wb),
        "frozen_target": lambda wa, wb: (wa, w0),
    }
    return {name: [np.mean([rollout(*arm(*readouts[s]), *trials(s), alpha) for s in range(N)]) for alpha in ALPHAS] for name, arm in arms.items()}


def common_correction(qtrain, w0):
    shifts = [randshift(np.random.default_rng(1000 + s)) for s in range(N)]
    recal = [fit(camera(qtrain, shift=sh), tip(qtrain), prior=w0, lam=0.05) for sh in shifts]
    arms = {"shared": lambda w: (w, w), "frozen_target": lambda w: (w, w0)}
    return {name: [np.mean([rollout(*arm(recal[s]), *trials(s), alpha, shift=shifts[s]) for s in range(N)]) for alpha in ALPHAS] for name, arm in arms.items()}


def mixed_shift(common, specific, kappa):
    (mc, oc), (mx, ox) = common, specific
    w = np.sqrt(1 - kappa**2)
    return np.eye(2) + kappa * (mc - np.eye(2)) + w * (mx - np.eye(2)), kappa * oc + w * ox


def partial_sharing(w0):
    rows = {}
    for kappa in KAPPAS:
        gains = []
        for s in range(N):
            rng = np.random.default_rng(5000 + s)
            common, specific = randshift(rng), randshift(rng)
            data, evalq = sample(rng, BUDGET), sample(rng, 500)
            other = mixed_shift(common, specific, kappa)
            w = fit(camera(data, shift=common), tip(data), prior=w0, lam=0.1)
            gains.append(rmse(predict(w0, evalq, shift=other) - tip(evalq)) - rmse(predict(w, evalq, shift=other) - tip(evalq)))
        rows[kappa] = (np.mean(gains), np.std(gains, ddof=1))
    return rows


def main():
    qtrain = sample(np.random.default_rng(20261127), 1800)
    w0 = fit(camera(qtrain), tip(qtrain), lam=0.015)
    header = "alpha " + " ".join(f"{a:>7.2f}" for a in ALPHAS)
    for title, result in [("Harmful drift (shipped closed-loop setup)", harmful_drift(qtrain, w0)),
                          ("Common camera change, self branch correctly recalibrated", common_correction(qtrain, w0))]:
        print(f"\n{title}\n{header}")
        for name, values in result.items():
            print(f"{name:14s}" + " ".join(f"{v:7.4f}" for v in values))
    print(f"\nSelf-to-other calibration gain at {BUDGET} pairs vs frozen, other shift correlation kappa")
    for kappa, (mean, sd) in partial_sharing(w0).items():
        print(f"kappa={kappa:.2f}  gain {mean:+.4f}  seed sd {sd:.4f}")


if __name__ == "__main__":
    main()
