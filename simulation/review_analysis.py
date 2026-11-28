"""V16 tables and descriptive paired seed statistics from original V10 and Fable runs.
Run dp_misgrounding.py first. The original reviewer scripts are unchanged.
"""
import csv
from collections import defaultdict
from pathlib import Path
import shutil
import numpy as np
from scipy.stats import t as student_t
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).parent
R = ROOT / 'results'



def load(name, condition_keys, value, root=None):
    if root is None:
        root = R
    groups = defaultdict(dict)
    with (root / name).open(newline='') as f:
        for row in csv.DictReader(f):
            keys = tuple(row[k] if k in ('scenario', 'kind', 'architecture', 'direction') else float(row[k]) for k in condition_keys)
            groups[keys][int(row['seed'])] = float(row[value])
    assert all(set(g) == set(range(40)) for g in groups.values())
    return {k: np.array([g[i] for i in range(40)]) for k, g in groups.items()}


def write(name, rows):
    with (R / name).open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def main():
    original_dp = ROOT / 'dp_misgrounding_seeds.csv'
    if original_dp.exists():
        shutil.copyfile(original_dp, R / original_dp.name)
    dp = load('dp_misgrounding_seeds.csv', ('kind','alpha','architecture'), 'endpoint_rmse')
    base = load('closed_loop_seeds.csv', ('scenario','alpha','architecture'),'endpoint_rmse')
    roll = load('roll_closed_seeds.csv', ('view','alpha','architecture'),'endpoint_rmse')
    zero = load('partial_closed_seeds.csv', ('alpha','architecture'),'endpoint_rmse')
    probe = load('probe_budget_seeds.csv', ('kappa','direction','budget','architecture'),'rmse')
    diffs = []
    def paired(experiment, condition, comparison, a, b):
        d = a - b; m = d.mean(); hw = student_t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
        diffs.append(dict(experiment=experiment, condition=condition, comparison=comparison, n=len(d), difference=m, lower95=m-hw, upper95=m+hw, a_wins=int((d<0).sum())))
        return f'{m*1000:.2f} [{(m-hw)*1000:.2f}, {(m+hw)*1000:.2f}]'
    def fmt(a):
        m = a.mean()*1000
        return f'{m:.2f}'
    def row(items):
        return ' & '.join(str(i) for i in items) + r' \\'
    alphas = (0,.25,.5,.75,1)
    table1=[]
    table1_cells={a: [] for a in alphas}
    for scenario,title in [('harmful_drift','Vision-origin drift'),('common_camera_correction','Common correction'),('constant_offset','Proprioceptive misgrounding')]:
        for a in alphas:
            if scenario=='constant_offset':
                x,y=dp[scenario,a,'shared'],dp[scenario,a,'frozen']
            else: x,y=base[scenario,a,'shared'],base[scenario,a,'frozen_target']
            table1_cells[a].extend([fmt(x)+'/'+fmt(y),paired('table1',f'{scenario};{a}','shared minus frozen',x,y)])
    table1=[row([a,*table1_cells[a]]) for a in alphas]
    dp_summary=[]
    for (kind,a,arch),v in sorted(dp.items()):
        dp_summary.append(dict(kind=kind,alpha=a,architecture=arch,n=len(v),endpoint_rmse=v.mean(),seed_sd=v.std(ddof=1)))
    for kind in ('constant_offset','affine_distortion'):
        for a in alphas:
            for arch1,arch2 in [('shared','frozen'),('half_shared','half_frozen')]:
                paired('misgrounding',f'{kind};{a}',f'{arch1} minus {arch2}',dp[kind,a,arch1],dp[kind,a,arch2])
    write('v16_misgrounding_summary.csv',dp_summary)
    table2a=[]
    for v in (30,60,0):
        for a in (.25,.5,.75):
            g=lambda name: roll[v,a,name] if v else zero[a,'operating_point_mse_0' if name=='uncentered_0rad' else name]
            f,full,part=g('frozen'),g('full'),g('uncentered_0rad')
            table2a.append(row([f'{v}' if v else '0*',a,fmt(g('no_drift')),fmt(f),fmt(full),fmt(part),paired('table2A',f'{v};{a}','partial minus frozen',part,f),paired('table2A',f'{v};{a}','partial minus full',part,full)]))
    table2b=[]
    for (k,d,n,arch),x in sorted(probe.items()):
        if arch!='direct_transfer': continue
        w0=probe[k,d,n,'direct_w0']; full=probe[k,d,n,'direct_full_prior']
        dx=paired('table2B',f'{k};{d};{n}','gain prior minus W0 prior',x,w0)
        dy=paired('table2B',f'{k};{d};{n}','gain prior minus full prior',x,full)
        if k==.75 and d=='self_to_other':
            table2b.append((n,row([int(n),fmt(probe[k,d,n,'gain_only']),fmt(w0),fmt(x),fmt(full),dx,dy])))
    write('v16_paired_intervals.csv',diffs)
    moments={(int(r['view']),int(r['seed'])):r for r in csv.DictReader((R/'roll_probe_moments.csv').open())}
    signs=[]
    for v in (30,60):
        for a in (.25,.5,.75):
            full=roll[v,a,'full']<roll[v,a,'frozen']
            margin=np.array([2*a*float(moments[v,i]['cross'])-float(moments[v,i]['other_sq']) for i in range(40)])
            pred=margin>0
            for i in range(40):
                signs.append(dict(view=v,alpha=a,seed=i,margin=margin[i],predicted_full=bool(pred[i]),observed_full=bool(full[i]),agreement=bool(pred[i]==full[i])))
    write('v16_seed_sign_check.csv',signs)
    assert sum(r['agreement'] for r in signs)==233
    assert sum(not r['observed_full'] for r in signs)==182
    for k in ('constant_offset','affine_distortion'):
        for a in alphas:
            assert np.all(dp[k,a,'shared']<dp[k,a,'frozen'])
            assert np.all(dp[k,a,'half_shared']<dp[k,a,'half_frozen'])
    # Rebuildable plot; the LaTeX manuscript embeds equivalent vector points.
    fig,axes=plt.subplots(1,2,figsize=(8,3.2),sharey=True,layout='constrained')
    for ax, title, source, key, frozen in [(axes[0],'Vision-origin drift',base,'harmful_drift','frozen_target'),(axes[1],'Proprioceptive misgrounding',dp,'constant_offset','frozen')]:
        for name,label,ls in [('shared','Shared','-'),(frozen,'Frozen','--')]:
            ax.plot(alphas,[source[key,a,name].mean()*1000 for a in alphas],marker='o',linestyle=ls,label=label)
        ax.set(title=title,xlabel='Visual weight (α)',xticks=alphas,ylim=(0,90)); ax.grid(alpha=.2)
    axes[0].set_ylabel('Endpoint RMSE (10⁻³ length units)'); axes[1].legend(frameon=False)
    fig.savefig(R/'v16_drift_sources.png',dpi=180); plt.close(fig)
    (R/'v16_table1_rows.tex').write_text('\n'.join(table1)+'\n')
    (R/'v16_table2a_rows.tex').write_text('\n'.join(table2a)+'\n')
    (R/'v16_table2b_rows.tex').write_text('\n'.join(r for _,r in sorted(table2b))+'\n')
    print('V16 analysis: 233/240 sign predictions, always-frozen 182/240; misgrounding checks pass.')

if __name__=='__main__':
    main()
