#!/usr/bin/env python3
"""Exploratory planar-arm tests of calibration transfer and drift boundaries."""

import csv
import json
import platform
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).parent / "results"
N = 40
STEPS = 70
TRIALS = 80
NOISE_SD = 0.025
BUDGET = 32
ALPHAS = [0.0, 0.25, 0.5, 0.75, 1.0]
KAPPAS = [-1.0, -0.5, 0.0, 0.25, 0.5, 0.75, 0.9, 1.0]
BUDGETS = [0, 4, 8, 16, 32, 64, 128, 256, 512]
VIEWS = [0, 15, 30, 60]
DISTANCES = [0.0, 0.1, 0.3, 0.6, 1.0]


def sample(rng, n):
    return rng.uniform([-0.8, 0.65], [0.8, 1.65], (n, 2))


def fk(q):
    a, b = q[..., 0], q.sum(-1)
    elbow = np.stack([np.cos(a), np.sin(a)], -1)
    tip = elbow + 0.75 * np.stack([np.cos(b), np.sin(b)], -1)
    return np.concatenate([elbow, tip], -1)


def tip(q):
    return fk(q)[..., 2:]


def camera(q, view=0.0, shift=None):
    p = fk(q).reshape(*q.shape[:-1], 2, 2)
    a = np.deg2rad(view)
    rotation = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    p = p @ rotation.T
    p = p * (1 + 0.035 * np.sum(p * p, axis=-1, keepdims=True))
    if shift is not None:
        mat, off = shift
        p = p @ mat.T + off
    return p.reshape(*q.shape[:-1], 4)


def features(x):
    i, j = np.triu_indices(4)
    return np.concatenate([np.ones((*x.shape[:-1], 1)), x, x[..., i] * x[..., j]], -1)


def fit(x, y, prior=None, lam=0.05):
    f = features(x)
    if len(f) == 0:
        return prior.copy()
    return np.linalg.solve(
        f.T @ f + lam * np.eye(f.shape[-1]),
        f.T @ y + (0 if prior is None else lam * prior),
    )


def predict(w, q, view=0.0, shift=None):
    return features(camera(q, view, shift)) @ w


def mixed_shift(common, specific, kappa):
    """Merge the add-on camera changes with specified parameter correlation."""
    mc, oc = common
    mx, ox = specific
    w = np.sqrt(max(0.0, 1.0 - kappa**2))
    return np.eye(2) + kappa * (mc - np.eye(2)) + w * (mx - np.eye(2)), kappa * oc + w * ox


def shift_from_vector(v):
    return np.eye(2) + v[:4].reshape(2, 2), v[4:]


def randshift(rng):
    return shift_from_vector(rng.normal(0, 0.035, 6))


def rmse(e):
    return float(np.sqrt(np.mean(np.sum(e**2, axis=-1))))


def moments(a, b):
    # Center each coordinate; pool coordinate variances/covariances.
    a = a - a.mean(axis=tuple(range(a.ndim - 1)), keepdims=True)
    b = b - b.mean(axis=tuple(range(b.ndim - 1)), keepdims=True)
    va, vb, cov = float(np.mean(a*a)), float(np.mean(b*b)), float(np.mean(a*b))
    rho = cov / np.sqrt(va * vb) if va * vb > 0 else float("nan")
    return va, vb, cov, rho


def write(name, rows):
    with (OUT / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summary(rows, keys, metrics):
    groups = {}
    for row in rows:
        groups.setdefault(tuple(row[k] for k in keys), []).append(row)
    ans = []
    for key, group in sorted(groups.items()):
        row = dict(zip(keys, key))
        for metric in metrics:
            vals = np.array([v[metric] for v in group])
            row[metric] = float(vals.mean())
            row[metric + "_seed_sd"] = float(vals.std(ddof=1))
        ans.append(row)
    return ans


def plot_lines(name, lines, xlabel, ylabel, title, zero=False):
    fig, ax = plt.subplots(figsize=(7.1, 4.5))
    for x, y, label in lines:
        ax.plot(x, y, marker="o", label=label)
    if zero:
        ax.axhline(0, color="gray", linestyle="--", linewidth=1)
    ax.set(xlabel=xlabel, ylabel=ylabel, title=title)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=180)
    plt.close(fig)


def experiment_boundaries():
    """Controlled algebra illustration, not evidence for naturally correlated drift."""
    rng = np.random.default_rng(7)
    a, c = rng.normal(size=(2, 20000))
    a -= a.mean()
    a /= a.std()
    c -= c.mean()
    c -= np.dot(c, a) / np.dot(a, a) * a
    c /= c.std()
    drift, correction = [], []
    for rho in np.linspace(-1, 1, 21):
        b = rho * a + np.sqrt(max(0, 1-rho*rho)) * c
        for alpha in ALPHAS:
            shared = float(np.var(b - alpha*a))
            frozen = float(np.var(alpha*a))
            drift.append(dict(alpha=alpha, rho=rho, shared_variance=shared,
                              frozen_variance=frozen, gain=frozen-shared,
                              predicted_gain=2*alpha*rho-1))
        for ratio in [0.5, 1.0, 1.5, 2.0]:
            u, v = ratio*a, b
            gain = float(np.mean(v*v) - np.mean((v-u)**2))
            correction.append(dict(rho=rho, sigma_u_over_sigma_v=ratio, gain=gain,
                                   predicted_gain=2*ratio*rho-ratio**2))
    write("drift_boundary.csv", drift)
    write("correction_boundary.csv", correction)
    plot_lines("drift_boundary.png", [([r["rho"] for r in drift if r["alpha"]==a],
                [r["gain"] for r in drift if r["alpha"]==a], f"alpha={a:g}") for a in ALPHAS],
               "Imposed error correlation", "Frozen minus shared variance", "Analytical drift boundary (implementation check)", True)
    plot_lines("correction_boundary.png", [([r["rho"] for r in correction if r["sigma_u_over_sigma_v"] == ratio], [r["gain"] for r in correction if r["sigma_u_over_sigma_v"] == ratio], f"sigma_u/sigma_v={ratio:g}") for ratio in [0.5, 1.0, 1.5, 2.0]], "Imposed correction correlation", "Frozen minus shared MSE (normalized)", "Analytical correction boundary (implementation check)", True)
    return drift, correction


def rollout(ws, wo, q0, qg, alpha, noise, shift=None):
    q = q0.copy()
    target = tip(qg) if wo is None else predict(wo, qg, shift=shift)
    history, poses = [], []
    for eps in noise:
        p = tip(q)
        history.append(rmse(p-tip(qg)))
        poses.append(q.copy())
        visual = p if ws is None else predict(ws, q, shift=shift)
        e = target - (alpha*visual + (1-alpha)*(p+eps))
        a, b = q[:, 0], q.sum(1)
        j = np.stack([-np.sin(a)-0.75*np.sin(b), -0.75*np.sin(b),
                      np.cos(a)+0.75*np.cos(b), 0.75*np.cos(b)], -1).reshape(-1,2,2)
        dq = (j.transpose(0,2,1) @ np.linalg.solve(j @ j.transpose(0,2,1)+0.035*np.eye(2), e[...,None]))[...,0]
        q = np.clip(q+np.clip(0.22*dq,-0.12,0.12),[-1.6,0.2],[1.6,2.4])
    return rmse(tip(q)-tip(qg)), history, np.array(poses+[q])


def experiment_closed_loop(w0, qtrain):
    """A shares self recalibration; primary B freezes target at W0."""
    rows, paths, wa, wb = [], [], [], []
    for seed in range(N):
        rng = np.random.default_rng(1000+seed)
        change, independent_change = randshift(rng), randshift(rng)
        w1 = fit(camera(qtrain,shift=change),tip(qtrain),prior=w0)
        w2 = fit(camera(qtrain,shift=independent_change),tip(qtrain),prior=w0)
        wa.append(w1)
        wb.append(w2)
        rng = np.random.default_rng(3000+seed)
        q0, qg = sample(rng, TRIALS), sample(rng, TRIALS)
        noise = rng.normal(0, NOISE_SD, (STEPS, TRIALS, 2))
        for scenario, actual in [("harmful_drift",None),("common_camera_correction",change)]:
            branches = [("shared",w1,w1),("frozen_target",w1,w0),
                        ("uncorrected",w0,w0),("oracle",None,None)]
            if actual is None:
                branches.append(("independent_drift",w1,w2))
            for alpha in ALPHAS:
                for name,ws,wo in branches:
                    final, hist, _ = rollout(ws,wo,q0,qg,alpha,noise,actual)
                    rows.append(dict(seed=seed,scenario=scenario,architecture=name,alpha=alpha,
                                     endpoint_rmse=final,mean_path_rmse=float(np.mean(hist))))
                    for step,val in enumerate(hist+[final]):
                        paths.append(dict(seed=seed,scenario=scenario,architecture=name,alpha=alpha,step=step,rmse=val))
    write("closed_loop_seeds.csv",rows)
    write("trajectory_seeds.csv",paths)
    sums=summary(rows,["scenario","architecture","alpha"],["endpoint_rmse","mean_path_rmse"])
    write("closed_loop_summary.csv",sums)
    for scenario in ["harmful_drift","common_camera_correction"]:
        lines=[]
        for arch in ["shared","frozen_target","independent_drift","uncorrected","oracle"]:
            subset=[r for r in sums if r["scenario"]==scenario and r["architecture"]==arch]
            if subset:
                lines.append(([r["alpha"] for r in subset],[r["endpoint_rmse"] for r in subset],("independent drift (check)" if arch == "independent_drift" else arch.replace("_", " "))))
        plot_lines(scenario+".png",lines,"Imposed visual weight","Physical endpoint RMSE (link units)",scenario.replace("_"," ").capitalize())
    return np.array(wa),np.array(wb),sums


def experiment_geometry(w0, wa, wb, qcal, qtest):
    """Learn affine T from disjoint calibration pairs; never invert roll analytically."""
    rng=np.random.default_rng(23)
    direction=rng.normal(size=qtest.shape)
    direction/=np.linalg.norm(direction,axis=1,keepdims=True)
    fs=features(camera(qtest))
    ds=np.einsum("nk,skd->snd",fs,wa-w0)
    rows=[]
    for view in VIEWS:
        raw_cal=predict(w0,qcal,view)
        # T maps baseline other readout to physical task coordinates.
        t=np.linalg.lstsq(np.c_[raw_cal,np.ones(len(raw_cal))],tip(qcal),rcond=None)[0]
        for distance in DISTANCES:
            qo=qtest+distance*direction
            fo=features(camera(qo,view))
            base=fo@w0
            base_mapped=base@t[:2]+t[2]
            for arch,w in [("shared",wa),("independent_drift",wb)]:
                do=np.einsum("nk,skd->snd",fo,w-w0)@t[:2]
                vs,vo,cov,rho=moments(ds,do)
                absolute=base_mapped[None,:,:]+do-tip(qo)[None,:,:]
                for alpha in ALPHAS:
                    err=do-alpha*ds
                    rows.append(dict(view_deg=view,pose_distance_rad=distance,architecture=arch,alpha=alpha,
                                     rho=rho,self_variance=vs,other_variance=vo,covariance=cov,
                                     discrepancy_variance=float(err.var(axis=(0,1)).mean()),
                                     predicted_variance=vo+alpha**2*vs-2*alpha*cov,
                                     frozen_variance=alpha**2*vs,
                                     baseline_other_rmse=rmse(base_mapped-tip(qo)),other_rmse=rmse(absolute)))
    write("geometry.csv",rows)
    for metric,label in [("rho","Correlation of readout changes"),("other_rmse","Absolute other-state RMSE")]:
        lines=[]
        for view in VIEWS:
            sub=[r for r in rows if r["view_deg"]==view and r["architecture"]=="shared" and r["alpha"]==1]
            lines.append(([r["pose_distance_rad"] for r in sub],[r[metric] for r in sub],f"{view}° roll"))
        plot_lines("geometry_"+metric+".png",lines,"Pose separation (rad)",label,"Held-out geometry after learned alignment")
    return rows


def experiment_learning(w0):
    """Common-change curves plus partial correlation of camera changes (kappa)."""
    rows, sweep=[],[]
    for seed in range(N):
        rng=np.random.default_rng(5000+seed)
        a,c=rng.normal(0,0.035,(2,6))
        data=[sample(rng,max(BUDGETS)),sample(rng,max(BUDGETS))]
        test=[sample(rng,500),sample(rng,500)]
        for kappa in KAPPAS:
            changes = [shift_from_vector(a), mixed_shift(shift_from_vector(a), shift_from_vector(c), kappa)]
            x=[camera(data[i],shift=changes[i]) for i in range(2)]
            y=[tip(d) for d in data]
            for source in [0,1]:
                target=1-source
                direction=["self_to_other","grounded_other_to_self"][source]
                old=predict(w0,test[target],shift=changes[target])
                needed=tip(test[target])-old
                base=rmse(needed)
                for n in (BUDGETS if kappa==1 else [BUDGET]):
                    w=fit(x[source][:n],y[source][:n],prior=w0,lam=0.1)
                    new=predict(w,test[target],shift=changes[target])
                    carried=new-old
                    post=rmse(new-tip(test[target]))
                    if n == BUDGET:
                        sweep.append(dict(seed=seed,kappa=kappa,direction=direction,n_pairs=n,
                                          frozen_rmse=base,shared_rmse=post,mse_gain=base**2-post**2,
                                          u2=float(np.mean(carried**2)),v2=float(np.mean(needed**2)),uv=float(np.mean(carried*needed)), u_mean_x=float(carried[:,0].mean()), u_mean_y=float(carried[:,1].mean()), v_mean_x=float(needed[:,0].mean()), v_mean_y=float(needed[:,1].mean())))
                    if kappa==1:
                        direct=fit(x[target][:n],y[target][:n],prior=w0,lam=0.1)
                        direct_rmse=rmse(predict(direct,test[target],shift=changes[target])-tip(test[target]))
                        for arch,value in [("shared",post),("frozen_opposite",base),("direct_calibration",direct_rmse)]:
                            rows.append(dict(seed=seed,direction=direction,architecture=arch,n_pairs=n,opposite_rmse=value))
    write("learning_common_seeds.csv",rows)
    write("kappa_seeds.csv",sweep)
    sums=summary(rows,["direction","architecture","n_pairs"],["opposite_rmse"])
    write("learning_common_summary.csv",sums)
    ks=summary(sweep,["kappa","direction"],["frozen_rmse","shared_rmse","mse_gain","u2","v2","uv","u_mean_x","u_mean_y","v_mean_x","v_mean_y"])
    for row in ks:
        # Uncentered normalized second moments: exact MSE comparison even with nonzero mean.
        row["correction_cosine"]=row["uv"]/np.sqrt(row["u2"]*row["v2"])
        row["threshold"]=np.sqrt(row["u2"]/row["v2"])/2
        mu = np.array([row["u_mean_x"], row["u_mean_y"]])
        mv = np.array([row["v_mean_x"], row["v_mean_y"]])
        vu = row["u2"] - np.mean(mu**2)
        vv = row["v2"] - np.mean(mv**2)
        row["centered_rho"] = (row["uv"] - np.mean(mu*mv)) / np.sqrt(vu*vv)
        row["centered_threshold"] = np.sqrt(vu/vv)/2
    write("kappa_summary.csv",ks)
    lines=[]
    for direction in ["self_to_other","grounded_other_to_self"]:
        for arch in ["shared","frozen_opposite","direct_calibration"]:
            sub=[r for r in sums if r["direction"]==direction and r["architecture"]==arch]
            lines.append(([r["n_pairs"] for r in sub],[r["opposite_rmse"] for r in sub],direction+" / "+arch))
    plot_lines("learning_common.png",lines,"Grounded calibration pairs","Opposite-role RMSE","Common camera change: calibration transfer")
    plot_lines("kappa.png",[([r["kappa"] for r in ks if r["direction"]==d],[r["mse_gain"] for r in ks if r["direction"]==d],d) for d in ["self_to_other","grounded_other_to_self"]],"Camera-parameter correlation kappa","Frozen minus shared mean squared error","Partial camera-change correlation (32 pairs)",True)
    return sums,ks


def main():
    OUT.mkdir(exist_ok=True)
    rng=np.random.default_rng(20261127)
    qtrain,qcal,qtest=sample(rng,1800),sample(rng,600),sample(rng,600)
    w0=fit(camera(qtrain),tip(qtrain),lam=0.015)
    experiment_boundaries()
    wa,wb,_=experiment_closed_loop(w0,qtrain)
    experiment_geometry(w0,wa,wb,qcal,qtest)
    experiment_learning(w0)
    meta=dict(seeds=N,training_pairs=len(qtrain),alignment_pairs=len(qcal),geometry_test_pairs=len(qtest),closed_loop_trials_per_seed=TRIALS,steps=STEPS,initial_rmse=rmse(predict(w0,qtest)-tip(qtest)),numpy=np.__version__,matplotlib=matplotlib.__version__,python=platform.python_version(),alphas=ALPHAS,kappas=KAPPAS,calibration_budget=BUDGET)
    (OUT/"run_metadata.json").write_text(json.dumps(meta,indent=2)+"\n")
    print(json.dumps(meta,indent=2))


if __name__ == "__main__":
    main()
