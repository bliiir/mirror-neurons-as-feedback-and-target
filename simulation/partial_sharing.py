"""Partial update transfer: operating-point gains and calibration priors."""
import numpy as np
import simulate as s

PROBES = (8, 32, 2048)
LABEL_BUDGETS = (1, 2, 4, 8, 32)


def gain(x, y, centered=False):
    if centered:
        x, y = x-x.mean(axis=0), y-y.mean(axis=0)
    den = np.mean(x*x)
    return float(np.clip(np.mean(x*y)/den, 0, 1)) if den > 1e-15 else 0.


def candidates(x, y, xt, yt, centered=False):
    return [('frozen',0.,0),('full',1.,0)] + [
        (f'probe_{n}' if n<2048 else 'reference_2048',gain(x[:n],y[:n],centered),n)
        for n in PROBES] + [('test_oracle_bound',gain(xt,yt,centered),0)]


def drift(w0,qtrain):
    rows,closed=[],[]
    for seed in range(s.N):
        rng=np.random.default_rng(8100+seed)
        w1=s.fit(s.camera(qtrain,shift=s.randshift(rng)),s.tip(qtrain),prior=w0)
        dw=w1-w0
        qp,qt,qc=s.sample(rng,2048),s.sample(rng,600),s.sample(rng,600)
        dp,dt=rng.normal(size=qp.shape),rng.normal(size=qt.shape)
        dp/=np.linalg.norm(dp,axis=1,keepdims=True)
        dt/=np.linalg.norm(dt,axis=1,keepdims=True)
        q0,qg=s.sample(rng,s.TRIALS),s.sample(rng,s.TRIALS)
        noise=rng.normal(0,s.NOISE_SD,(s.STEPS,s.TRIALS,2))
        sp,st=s.features(s.camera(qp))@dw,s.features(s.camera(qt))@dw
        for view in (0,30,60):
            raw=s.predict(w0,qc,view)
            T=np.linalg.lstsq(np.c_[raw,np.ones(len(raw))],s.tip(qc),rcond=None)[0]
            for d in (0.,.6,1.):
                op=s.features(s.camera(qp+d*dp,view))@dw@T[:2]
                ot=s.features(s.camera(qt+d*dt,view))@dw@T[:2]
                vs,vo,cov,rho=s.moments(st,ot)
                raw_rho=float(np.mean(st*ot)/np.sqrt(np.mean(st**2)*np.mean(ot**2)))
                for a in s.ALPHAS:
                    for arch,c,n in candidates(op,a*sp,ot,a*st,True):
                        err=c*ot-a*st
                        rows.append(dict(seed=seed,view=view,distance=d,alpha=a,architecture=arch,n_probe=n,gain=c,rho=rho,uncentered_rho=raw_rho,variance=float(err.var(axis=0).mean()),mse=float(np.mean(err**2)),predicted_variance=c*c*vo+a*a*vs-2*c*a*cov))
                        if view==0 and d==.6 and arch in ('frozen','full','probe_32'):
                            final,hist,_=s.rollout(w1,w0+c*dw,q0,qg,a,noise)
                            closed.append(dict(seed=seed,alpha=a,architecture=('centered_0.6_probe32' if arch=='probe_32' else arch),n_probe=n,gain=c,endpoint_rmse=final,mean_path_rmse=float(np.mean(hist))))
                if view == 0 and d == 0.:
                    for a in s.ALPHAS:
                        final,hist,_=s.rollout(w0,w0,q0,qg,a,noise)
                        closed.append(dict(seed=seed,alpha=a,architecture="no_drift",n_probe=0,gain=0.,endpoint_rmse=final,mean_path_rmse=float(np.mean(hist))))
                if view == 0 and d in (0., .6):
                    # Control uses identity T (same camera); do not introduce a learned T
                    # into gain selection. At d=0 identical tokens imply c=alpha.
                    op_control=s.features(s.camera(qp+d*dp))@dw
                    for a in s.ALPHAS:
                        c=gain(op_control[:32],a*sp[:32],False)
                        final,hist,_=s.rollout(w1,w0+c*dw,q0,qg,a,noise)
                        closed.append(dict(seed=seed,alpha=a,architecture=('operating_point_mse_0' if d==0 else 'mse_0.6_probe32'),n_probe=32,gain=c,endpoint_rmse=final,mean_path_rmse=float(np.mean(hist))))
    s.write('partial_drift_seeds.csv',rows)
    s.write('partial_drift_summary.csv',s.summary(rows,['view','distance','alpha','architecture','n_probe'],['gain','rho','uncentered_rho','variance','mse']))
    s.write('partial_closed_seeds.csv',closed)
    cs=s.summary(closed,['alpha','architecture','n_probe'],['gain','endpoint_rmse','mean_path_rmse'])
    s.write('partial_closed_summary.csv',cs)
    s.plot_lines('partial_closed.png',[([r['alpha'] for r in cs if r['architecture']==a],[r['endpoint_rmse'] for r in cs if r['architecture']==a],a) for a in ('frozen','full','centered_0.6_probe32','mse_0.6_probe32','operating_point_mse_0')],'Visual reliance','Physical endpoint RMSE','Harmful drift: independently estimated gain')


def correction(w0):
    rows=[]
    budget_rows=[]
    for seed in range(s.N):
        rng=np.random.default_rng(9100+seed)
        a,b=s.randshift(rng),s.randshift(rng)
        train=[s.sample(rng,32),s.sample(rng,32)]
        probes=[s.sample(rng,2048),s.sample(rng,2048)]
        test=[s.sample(rng,600),s.sample(rng,600)]
        for k in s.KAPPAS:
            changes=[a,s.mixed_shift(a,b,k)]
            for source in (0,1):
                t=1-source
                w=s.fit(s.camera(train[source],shift=changes[source]),s.tip(train[source]),prior=w0,lam=.1)
                def pair(q, w=w, shift=changes[t]):
                    old=s.predict(w0,q,shift=shift)
                    return s.predict(w,q,shift=shift)-old,s.tip(q)-old
                up,vp=pair(probes[t]); u,v=pair(test[t])
                direction=('self_to_other','grounded_other_to_self')[source]
                for arch,c,n in candidates(up,vp,u,v):
                    post=s.rmse(v-c*u)
                    rows.append(dict(seed=seed,kappa=k,direction=direction,architecture=arch,n_probe=n,gain=c,rmse=post,mse_gain=s.rmse(v)**2-post**2))
                for n in (8,32):
                    q=probes[t][:n]
                    direct=s.fit(s.camera(q,shift=changes[t]),s.tip(q),prior=w0,lam=.1)
                    post=s.rmse(s.predict(direct,test[t],shift=changes[t])-s.tip(test[t]))
                    rows.append(dict(seed=seed,kappa=k,direction=direction,architecture=f'direct_probe_{n}',n_probe=n,gain=float('nan'),rmse=post,mse_gain=s.rmse(v)**2-post**2))
                for n in LABEL_BUDGETS:
                    q=probes[t][:n]
                    c=gain(up[:n],vp[:n])
                    prior=w0+c*(w-w0)
                    x,y=s.camera(q,shift=changes[t]),s.tip(q)
                    # Same n labels estimate gain and fit ridge; no extra target labels.
                    direct=s.fit(x,y,prior=w0,lam=.1)
                    transferred=s.fit(x,y,prior=prior,lam=.1)
                    full_prior=s.fit(x,y,prior=w,lam=.1)
                    for arch,weights,labels in [('frozen',w0,0),('full',w,0),('gain_only',prior,n),('direct_w0',direct,n),('direct_transfer',transferred,n),('direct_full_prior',full_prior,n)]:
                        post=s.rmse(s.predict(weights,test[t],shift=changes[t])-s.tip(test[t]))
                        budget_rows.append(dict(seed=seed,kappa=k,direction=direction,budget=n,architecture=arch,target_labels=labels,source_labels=0 if arch in ('frozen','direct_w0') else 32,gain=c if arch in ('gain_only','direct_transfer') else float('nan'),rmse=post))
    s.write('probe_budget_seeds.csv',budget_rows)
    bs=s.summary(budget_rows,['kappa','direction','budget','architecture','target_labels','source_labels'],['rmse'])
    s.write('probe_budget_summary.csv',bs)
    for k in (0.,.75,1.):
        for d in ('self_to_other','grounded_other_to_self'):
            lines=[]
            for arch in ('frozen','full','gain_only','direct_w0','direct_transfer','direct_full_prior'):
                sub=[r for r in bs if r['kappa']==k and r['direction']==d and r['architecture']==arch]
                lines.append(([r['budget'] for r in sub],[r['rmse'] for r in sub],arch))
            s.plot_lines(f'probe_budget_{k:g}_{d}.png',lines,'Target label budget','Held-out RMSE',f'{d} / kappa={k:g}')
    s.write('partial_correction_seeds.csv',rows)
    sums=s.summary(rows,['kappa','direction','architecture','n_probe'],['gain','rmse','mse_gain'])
    s.write('partial_correction_summary.csv',sums)
    for d in ('self_to_other','grounded_other_to_self'):
        s.plot_lines('partial_correction_'+d+'.png',[([r['kappa'] for r in sums if r['direction']==d and r['architecture']==a],[r['mse_gain'] for r in sums if r['direction']==d and r['architecture']==a],a) for a in ('frozen','full','probe_8','probe_32','reference_2048','test_oracle_bound','direct_probe_32')],'Camera-change parameter correlation','Held-out MSE gain over frozen',d.replace('_',' '),True)


# Integrated from supplied roll_closed_loop.py (V10).
ROLL_ALPHAS = (0.25, 0.5, 0.75)
ROLL_VIEWS = (30, 60)
ROLL_PROBES = 32
ROLL_GRID = np.linspace(0, 1, 21)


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


def roll_seed_setup(q, w0, seed, view):
    rng = np.random.default_rng(8100 + seed)
    w1 = s.fit(s.camera(q, shift=s.randshift(rng)), s.tip(q), prior=w0)
    qp, _, qc = s.sample(rng, 2048), s.sample(rng, 600), s.sample(rng, 600)
    rng.normal(size=qp.shape), rng.normal(size=(600, 2))
    q0, qg = s.sample(rng, s.TRIALS), s.sample(rng, s.TRIALS)
    noise = rng.normal(0, s.NOISE_SD, (s.STEPS, s.TRIALS, 2))
    raw = s.predict(w0, qc, view)
    t = np.linalg.lstsq(np.c_[raw, np.ones(len(raw))], s.tip(qc), rcond=None)[0]
    dw = w1 - w0
    b_self = s.features(s.camera(qp[:ROLL_PROBES])) @ dw
    b_other = s.features(s.camera(qp[:ROLL_PROBES], view)) @ dw @ t[:2]
    return w1, dw, q0, qg, noise, t, b_self, b_other


def roll_run_view(q, w0, view):
    arms = ("no_drift", "frozen", "full", "centered_0rad", "uncentered_0rad")
    gains = {k: {a: [] for a in ROLL_ALPHAS} for k in arms}
    rmse = {k: {a: [] for a in ROLL_ALPHAS} for k in arms}
    grid = {a: np.zeros((s.N, len(ROLL_GRID))) for a in ROLL_ALPHAS}
    moments = []
    for seed in range(s.N):
        w1, dw, q0, qg, noise, t, b_self, b_other = roll_seed_setup(q, w0, seed, view)
        moments.append((np.mean(b_other * b_self), np.mean(b_other**2), np.mean(b_self**2)))
        for a in ROLL_ALPHAS:
            readouts = {
                "no_drift": (w0, w0),
                "frozen": (w1, w0),
                "full": (w1, w1),
                "centered_0rad": (w1, w0 + gain(b_other, a * b_self, True) * dw),
                "uncentered_0rad": (w1, w0 + gain(b_other, a * b_self, False) * dw),
            }
            for name, (ws, wo) in readouts.items():
                c = {"no_drift": 0., "frozen": 0., "full": 1., "centered_0rad": gain(b_other, a*b_self, True), "uncentered_0rad": gain(b_other, a*b_self, False)}[name]
                gains[name][a].append(c)
                rmse[name][a].append(rollout_view(ws, wo, q0, qg, a, noise, view, t))
            grid[a][seed] = [rollout_view(w1, w0 + c * dw, q0, qg, a, noise, view, t) for c in ROLL_GRID]
    return rmse, grid, moments, gains


def roll_closed_loop(qtrain, w0):
    rows, grids, probes, checks = [], [], [], []
    for view in ROLL_VIEWS:
        rmse, grid, moments, gains = roll_run_view(qtrain, w0, view)
        cross, other_sq, _ = np.mean(moments, 0)
        for seed, (xy, yy, xx) in enumerate(moments):
            probes.append(dict(view=view, seed=seed, n_probe=ROLL_PROBES, cross=xy,
                               other_sq=yy, self_sq=xx, uncentered_rho=xy/np.sqrt(xx*yy)))
        for alpha in ROLL_ALPHAS:
            for name in rmse:
                for seed, err in enumerate(rmse[name][alpha]):
                    rows.append(dict(view=view, alpha=alpha, architecture=name, seed=seed,
                                     n_probe=ROLL_PROBES if name.endswith('0rad') else 0,
                                     gain=gains[name][alpha][seed], endpoint_rmse=err))
            for seed in range(s.N):
                for c, err in zip(ROLL_GRID, grid[alpha][seed]):
                    grids.append(dict(view=view, alpha=alpha, gain=c, seed=seed, endpoint_rmse=err))
            margin = 2*alpha*cross-other_sq
            frozen, full = np.mean(rmse['frozen'][alpha]), np.mean(rmse['full'][alpha])
            predicted = 'full' if margin > 0 else 'frozen'
            observed = 'full' if full < frozen else 'frozen'
            best = grid[alpha].mean(0).argmin()
            checks.append(dict(view=view, alpha=alpha, probe_cross=cross, probe_other_sq=other_sq,
                               predicted_mse_gain=margin, predicted=predicted, observed=observed,
                               agreement=predicted==observed, frozen_rmse=frozen, full_rmse=full,
                               diagnostic_grid_gain=ROLL_GRID[best], diagnostic_grid_rmse=grid[alpha].mean(0)[best]))
    summary = s.summary(rows, ['view','alpha','architecture','n_probe'], ['gain','endpoint_rmse'])
    for name, data in [('roll_closed_seeds',rows),('roll_closed_summary',summary),('roll_probe_moments',probes),
                       ('roll_grid_seeds',grids),('roll_grid_summary',s.summary(grids,['view','alpha','gain'],['endpoint_rmse'])),('roll_boundary_check',checks)]:
        s.write(name+'.csv',data)
    for view in ROLL_VIEWS:
        s.plot_lines(f'roll_closed_{view}.png', [([r['alpha'] for r in summary if r['view']==view and r['architecture']==a],
                     [r['endpoint_rmse'] for r in summary if r['view']==view and r['architecture']==a],a)
                     for a in ('no_drift','frozen','full','centered_0rad','uncentered_0rad')],
                     'Visual reliance','Physical endpoint RMSE',f'Harmful drift: learned {view} degree roll alignment')
    for row in checks:
        print(row, flush=True)


def run():
    s.OUT.mkdir(exist_ok=True)
    q=s.sample(np.random.default_rng(20261127),1800)
    w=s.fit(s.camera(q),s.tip(q),lam=.015)
    drift(w,q)
    correction(w)
    roll_closed_loop(q,w)


if __name__=='__main__':
    run()
