# Mirror neurons as feedback and target — V10 simulation companion

Exploratory planar-arm implementation of the manuscript's Test 6. This is **not** a biological simulation, a test of raw-video learning, or an RL benchmark. The analytical boundaries and operating-point gains are the claims; the experiments illustrate them in a restricted sensor model. The previous shared-versus-independent-drift percentage is withdrawn as a headline because correlated perturbations were imposed by design.

## Reproduce

Python 3.11+ (generated with the Python environment recorded in `results/run_metadata.json`). From this directory:

```sh
python -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
OPENBLAS_NUM_THREADS=1 python simulate.py
OPENBLAS_NUM_THREADS=1 python partial_sharing.py
OPENBLAS_NUM_THREADS=1 python -m pytest -q
```

Optional formatting: `pip install -r requirements-dev.txt` followed by `ruff format simulate.py partial_sharing.py test_simulate.py`. Ruff remains unavailable (installation failed in earlier revisions); formatting and lint checks were not run. The unused import was removed and the loop closure now binds its values as defaults. All eight pytest tests passed. Both `simulate.py` (including the entire V7 portion) and `partial_sharing.py` were rerun for V10; the matched-geometry drift experiment was also rerun separately to add its no-drift control. The original seed and RNG order are retained. Random seeds are fixed. The supplied `boundary_conditions.py` has been integrated into the closed-loop and learning experiments rather than maintained as a separate script. The partial-correlation sweep extends its specified points to include negative correlations and both directions; the original correction and harmful-drift scenarios are preserved. No synchronized-clone rows are published: exact clone equivalence is a test assertion only.

## 1. Experimental design

- 40 independent camera/calibration seeds; 1,800 initial self-calibration pairs; 600 separate roll-alignment pairs and 600 held-out geometry poses. The camera returns synthetic 2D elbow and wrist landmarks with radial distortion and optional affine change, not RGB images. The fitted readout is a ridge-regression model on second-order landmark features. Link lengths are 1 and 0.75 simulated units. Grounded labels are exact simulator tip positions.
- 80 closed-loop trials per seed (3,200 per arm/weight/scenario), 70 controller steps. Starting and target configurations and proprioceptive noise are matched across arms. A fixed damped least-squares controller uses exact joint angles for its Jacobian; only the task-state proprioceptive estimate is corrupted (SD 0.025 per coordinate). Visual weights are imposed, not estimated. The controller is not learned. Endpoint RMSE is calculated in physical tip coordinates, not in the learned space. Reported values are means of per-seed Euclidean RMSEs, with seed SD in CSVs; not 3,200 independent model replications.
- **A shared:** both streams use recalibrated W1. **B frozen target (primary):** self uses W1; demonstrator uses W0. Independent drift is secondary, with a different recalibrated W2 for the demonstrator. Uncorrected W0/W0 and exact-coordinate oracle are controls. Under harmful drift, the camera remains unchanged after the readout is refitted on incorrectly shifted calibration data; under common correction, both cameras actually change as assumed by the self-calibration. Thus the same update is harmful in the first scenario and useful in the second.
- The geometry experiment freezes a separately fitted affine T for each roll angle (600 calibration pairs). T maps baseline demonstrator readout to physical coordinates; it is **not** computed from the known rotation. Evaluate on new poses, including poses shifted up to 1 radian (some outside the calibration range). Report pooled centered cross-role drift correlation (the `rho` column in `geometry.csv`), marginal variances and absolute other-state RMSE. The geometry sweep is static, not evidence that correlation causally increases along each closed-loop trajectory.
- Learning curves use independent source and target calibration/test draws from the same configuration distribution. In the common-change case the two camera changes are identical and direct calibration has the same expected performance as transferred calibration. In the kappa sweep, the second camera's six affine-change parameters are kappa times the first plus sqrt(1-kappa^2) times an independent draw. This specifies population parameter correlation, not realized error correlation. At 32 grounded pairs, train only one role, transfer its updated readout to the opposite role and compare to W0 on held-out target-role states. Other-to-self uses independently grounded demonstrator pairs, not video-only imitation. No policy is trained and no equivalent-practice budgets are inferred.

## 2. Boundary conditions (analytical)

### Harmful drift

For centered perturbations of equal marginal component variance sigma², identity T, fixed alpha, and no new target drift in B, the added discrepancy is b_o - alpha b_s in A and -alpha b_s in B. Their variances are sigma²(1 + alpha² - 2 alpha rho) and alpha² sigma². A has smaller variance **iff alpha rho > 1/2** (nonzero sigma²). For unequal marginal variances, the exact difference (B minus A) is 2 alpha Cov(b_o,b_s) - Var(b_o). This is an incremental variance comparison, not a guarantee of absolute state accuracy or physical endpoint improvement. Nonzero bias means, baseline error, nonidentity T and controller dynamics require additional terms.

### Helpful correction

Let u be the correction carried to the opposite role and v the correction it needs relative to W0. Frozen error is v; shared residual is v-u. The squared-error gain is 2 E[u v] - E[u²] per component. For zero-mean errors and nonzero SDs, A helps iff rho > sigma_u/(2 sigma_v); equal SDs give rho > 1/2. For noncentered errors, replace SDs by root second moments and correlation by the uncentered normalized inner product. The output reports both versions; kappa is not rho. The two-dimensional Euclidean MSE gain sums component gains (factor two for pooled component statistics).

The synthetic boundary grids exactly construct their moments, so matching the formula is only an implementation check. See `drift_boundary.csv`, `correction_boundary.csv`, and their plots. They are not empirical evidence for naturally occurring correlations.

## 3. Illustrative results

### Closed-loop endpoint RMSE (link units)

| Visual weight alpha | Harmful: shared | Harmful: frozen target | Harmful: independent drift | Common correction: shared | Common correction: frozen target |
|---:|---:|---:|---:|---:|---:|
| 0.00 | 0.07853 | 0.01170 | 0.07771 | 0.01169 | 0.07889 |
| 0.25 | 0.05911 | 0.02154 | 0.07891 | 0.00877 | 0.07855 |
| 0.50 | 0.03944 | 0.03938 | 0.08476 | 0.00585 | 0.07833 |
| 0.75 | 0.01972 | 0.05846 | 0.09451 | 0.00293 | 0.07824 |
| 1.00 | 0.0000034 | 0.07792 | 0.10747 | 0.0000033 | 0.07829 |

The harmful-drift reversal around alpha=0.5 is the relevant comparison. At alpha=1 and identical views, both arms' pose is mapped by the same function in A; exact matching largely cancels its own error. The independent-drift contrast is an implementation illustration of the stipulated covariance structure, not an architecture-discovery result. The common-change result likewise follows from matched sensor geometry and useful calibration, not evidence of generic transfer. Uncorrected and oracle results are in the CSV; the uncorrected shared readout can also match endpoints well at alpha=1 while remaining absolutely biased. This illustrates why absolute errors matter.

![Harmful drift](results/harmful_drift.png)

![Common camera correction](results/common_camera_correction.png)

### Learned roll alignment

| Roll | Pose separation | Pooled centered drift rho (shared) | Absolute other RMSE (shared) | Baseline other RMSE |
|---:|---:|---:|---:|---:|
| 0° | 0 rad | 1.000 | 0.0850 | 0.0009 |
| 0° | 1 rad | 0.770 | 0.0850 | 0.0294 |
| 30° | 0 rad | 0.836 | 0.0851 | 0.0041 |
| 30° | 1 rad | 0.663 | 0.0888 | 0.0365 |
| 60° | 0 rad | 0.497 | 0.0887 | 0.0128 |
| 60° | 1 rad | 0.389 | 0.1057 | 0.0586 |

Even an almost perfectly correlated drift can coexist with poor absolute estimation. This is a limited image-plane-roll test with synthetic landmarks and a learned affine readout mapping, not a general 3D viewpoint or cross-embodiment test. The larger pose differences may also test extrapolation.

![Measured geometry correlation](results/geometry_rho.png)

![Absolute geometry error](results/geometry_other_rmse.png)

### Grounded calibration transfer

At 32 pairs in the common-change case, the shared self-to-other RMSE was 0.00164 versus 0.08476 frozen and 0.00185 direct calibration. Grounded other-to-self RMSE was 0.00181 versus 0.08500 frozen and 0.00163 direct. Their near equivalence is expected from the matched sensor model and sample distribution. Do not interpret finite-sample differences as a transfer advantage over direct calibration.

| Camera-change parameter kappa | Self→other MSE gain | Grounded other→self MSE gain |
|---:|---:|---:|
| -1.00 | -0.02664 | -0.02581 |
| -0.50 | -0.01910 | -0.01941 |
| 0.00 | -0.01034 | -0.01151 |
| 0.25 | -0.00583 | -0.00690 |
| 0.50 | -0.00126 | -0.00191 |
| 0.75 | +0.00341 | +0.00333 |
| 0.90 | +0.00629 | +0.00650 |
| 1.00 | +0.00850 | +0.00856 |

Gain = frozen minus shared mean squared Euclidean tip error (link units squared). Positive means a useful transfer. At kappa=0.50 the measured uncentered correction alignment is approximately 0.42, below thresholds 0.49/0.53; at kappa=0.75 it is approximately 0.70, above thresholds 0.50/0.51. These thresholds are calculated from the actual corrections, not inferred from kappa. The sign reversal illustrates the prediction in this model; exact moment arithmetic is not independent validation.

![Partial correlation sweep](results/kappa.png)

![Common-change transfer curves](results/learning_common.png)

## 4. File map

- `simulate.py`: one entry point; experiment functions for analytical boundaries, closed-loop control (both scenarios), geometry and calibration learning.
- `test_simulate.py`: analytical equalities, synchronized-clone equivalence, mixing endpoints and generated-result integrity. Tests require regenerated results or the included CSVs.
- `requirements.txt`, `requirements-dev.txt`: pinned direct runtime/test and formatter dependencies (transitive dependencies not locked).
- `results/closed_loop_seeds.csv`, `closed_loop_summary.csv`, `trajectory_seeds.csv`: raw per-seed outcomes and summaries.
- `results/geometry.csv`: correlation, variance and absolute error after learned roll alignment.
- `results/learning_common_*`, `kappa_*`: common-change curves and partial-correlation sweep; raw seed-level data and mean/SD summaries.
- `results/drift_boundary.csv`, `correction_boundary.csv`: constructed analytical checks.
- `results/run_metadata.json`: configuration and package versions.

## 5. Limits and next step

The primary contrast is **self-observation calibrates the demonstrator pathway**. The reverse encoder direction requires independent grounding of demonstrator observations; imitation trials alone provide more self-observation and may widen the goal distribution, but do not identify a reverse encoder update. Synchronized copies with identical updates are equivalent to tied weights. No claim is made of general superiority over untied but synchronized systems, raw-video perception, standard goal-conditioned RL, physical robots, or biological mirror circuitry. Artificial drift and camera correlation do not establish naturally occurring error statistics. The next empirical test is to measure the two boundaries prospectively on real sensor data and evaluate physical performance relative to a frozen target, while controlling uncertainty, geometry, controller and training budget. A full learned-policy experiment is deferred to a separate methods study.


## 6. V9 partial sharing: operating-point gains and transfer priors

The reviewer-described `gain_check.py` protocol motivated the new arms; the file itself was not accessible, so the protocol was independently implemented from the written specification, not literally merged. The inherited V8 seed streams (8100–8139 and 9100–9139) and RNG order are unchanged. All baseline V7 outputs were regenerated, rather than carried forward from the previous archive. The initial readout uses 1,800 self-calibration pairs; each extension uses 40 seeds and separate probe/test draws.

### Gain objectives

The target readout is `W0 + c*(W1-W0)`, with `c` between 0 and 1. For centered drift, minimize incremental variance of `c*b_other - alpha*b_self`. For control, minimize the uncentered incremental MSE using `clip(alpha*mean(b_other*b_self)/mean(b_other**2),0,1)`. Centering per seed removes mean bias; a gain optimized away from the endpoint need not optimize endpoint accuracy. At matched geometry and coincident poses the readout changes are identical and `c=alpha` (zero-update cases are degenerate). For helpful correction, minimize `mean((v-c*u)**2)` using `clip(mean(u*v)/mean(u**2),0,1)`. These are distinct objectives; neither identifies the cause of an update without grounding.

The geometry statistics are explicitly distinct: `geometry.csv:rho` pools centered deviations across seeds and poses; `partial_drift_*:rho` is the mean of per-seed centered correlations (raw seeds retain their own values), and `uncentered_rho` uses per-seed normalized raw inner products. Camera parameter `kappa` is not either measure. The roll alignment T acts on readout outputs, not landmarks. It is learned on 600 separate pairs; analytic landmark derotation would exactly remove the rotation-symmetric distortion. The 30°/0.6 rad/alpha=.75 variance illustration is .000261 frozen, .000626 full, .000182 for the centered 32-probe gain, and .000180 for the in-sample oracle. The mean centered correlation there is .445; mean uncentered correlation is .708.

### Closed-loop harmful drift

Matched camera geometry and identity T are used in control. The original centered gain uses 32 probes separated by .6 rad and a near-identity learned output map; the new MSE gains use identity T and 32 probe pairs at either .6 or 0 rad. The test target and rollout noise are separate; no held-out oracle is deployed. Fixed gains are used through the trajectory, not a dynamic schedule. The 2,048-probe reference and test oracle remain in the static drift results; the closed-loop table focuses on the five stated arms.

| Gain selection | α = 0.25 | α = 0.50 | α = 0.75 |
|---|---:|---:|---:|
| Frozen | 0.02034 | 0.03618 | 0.05337 |
| Full | 0.05401 | 0.03601 | 0.01799 |
| Centered, 0.6 rad (32 probes) | 0.01388 | 0.02106 | 0.03001 |
| MSE, 0.6 rad (32 probes) | 0.00923 | 0.00752 | 0.00677 |
| MSE, 0 rad (32 probes) | 0.00884 | 0.00589 | 0.00295 |

At all five tested alpha values, the operating-point gain beats or ties frozen and full on mean endpoint RMSE. It reproduces the reviewer's .0059/.0029 result, but the V8 seed stream has different endpoint comparator errors than the V7 seed stream. Mean path RMSE and seed variation are reported in the CSVs. The mathematical guarantee concerns the incremental objective, not physical control in arbitrary dynamics.

![Closed-loop partial sharing](results/partial_closed.png)

### Calibration prior at matched target labels

For each kappa and both directions, fit W1 on 32 grounded source pairs. Draw a separate target probe sequence and 600 held-out target states. At each budget (1, 2, 4, 8, 32), use the same target pairs both to estimate c and to fit ridge regression (lambda=.1) around the gain-scaled prior W0+c(W1-W0). Compare with ridge around W0 using precisely the same target pairs and regularization, and also report a full-transfer-prior ablation. The gain-only arm uses the same probes. Frozen and full transfer actually use zero target labels; their repeated rows are reference lines. Transfer uses 32 source labels, while the W0-prior baseline does not; this matches target cost, not total label cost. The bounded gain is estimated for all kappa, not selected from test performance. Grounded other-to-self requires demonstrator labels; imitation alone cannot supply them.

Self-to-other at kappa=.75 (mean held-out Euclidean RMSE):

| Target label budget | Frozen | Full | Gain only | Direct (W0 prior) | Direct (transfer prior) |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.06923 | 0.06217 | 0.04820 | 0.03414 | 0.02609 |
| 2 | 0.06923 | 0.06217 | 0.04763 | 0.01662 | 0.01266 |
| 4 | 0.06923 | 0.06217 | 0.04680 | 0.00786 | 0.00538 |
| 8 | 0.06923 | 0.06217 | 0.04653 | 0.00462 | 0.00345 |
| 32 | 0.06923 | 0.06217 | 0.04645 | 0.00167 | 0.00148 |

At kappa=.75, gain-scaled transfer prior beats W0-prior direct calibration at every tested budget in both directions. Near kappa=0, it is inconsistent; full prior without gain scaling can cause negative transfer. At kappa=1, full transfer alone can beat small-budget direct refinement. The V9 values below were regenerated unchanged in V10. The subsequent review reported reproduction of the zero-separation, gain-only and W0-prior results; some numbers quoted in the earlier V8 review differed. The original gain_check.py was unavailable for direct comparison. No general sample-efficiency advantage, significance test, or matched-total-label superiority is claimed.

![Probe-budget curve, aligned changes](results/probe_budget_0.75_self_to_other.png)

![Probe-budget curve, independent changes](results/probe_budget_0_self_to_other.png)

### Grounding and limitations

Readout changes can be computed without physical labels given paired observations and known alignment; deciding whether those changes are corrections or harmful drift generally requires grounding. In the primary regime, self updates are supervised by physical labels, so faulty grounding is needed to induce harmful self drift. Proprioceptive recalibration in biological systems motivates the manuscript's Test 3. Neither simulation tests raw video, policy learning, real robots, or neural mechanisms. Dynamic gain scheduling is deferred.

### V9 files

- `partial_sharing.py`: static partial-gain, closed-loop and calibration-prior experiments.
- `results/partial_drift_*`, `partial_closed_*`, `partial_correction_*`: per-seed CSVs, summaries and plots.
- `results/probe_budget_*`: all correlations, both directions, six methods, label costs and seed statistics; plots for kappa 0, .75 and 1.
- `test_simulate.py`: seven automated tests, including gain bounds, static oracle inequalities, covariance identity, operating-point identity, label accounting and synchronized-clone equivalence. These are implementation checks, not inferential statistics.
- Direct dependencies are pinned; transitive dependencies are not locked. The environment is recorded in `results/run_metadata.json`.


## 7. V10: closed-loop drift with learned roll alignment

The supplied `roll_closed_loop.py` is integrated into `partial_sharing.py` (functions `roll_seed_setup`, `roll_run_view`, `rollout_view` and `roll_closed_loop`). Its controller, camera model, 40 V8 drift seeds (8100–8139), RNG order and five primary arms are preserved. The experiment rolls only the demonstrator camera by 30° or 60°; a separate 600-pair affine fit maps baseline readout outputs into physical coordinates. The map is frozen when the harmful self update is applied. Gains are estimated from 32 matched-pose probes independent of the rollout start and goal configurations, then held fixed during each rollout. Both centered and uncentered gains are evaluated. The no-drift arm uses W0 for both roles. Each row aggregates 40 seed-level Euclidean endpoint RMSEs (80 trials per seed; 70 steps); these are paired simulation conditions, not independent hypothesis tests.

At matched geometry, identity T and coincident poses, b_other = b_self, so c = alpha cancels the **incremental discrepancy** exactly. The computed 0-rad gain is therefore analytical, not evidence for estimation. The resulting physical endpoint RMSE agrees with the no-drift control to the precision shown, not necessarily throughout the trajectory. The older 0.6-rad gains remain in the companion.

| Roll | Alpha | No drift | Frozen | Full | Centered gain | Uncentered gain |
|---:|---:|---:|---:|---:|---:|---:|
| 30° | 0.25 | 0.00966 | 0.02078 | 0.05322 | 0.01618 | 0.01434 |
| 30° | 0.5 | 0.00708 | 0.03646 | 0.04316 | 0.02587 | 0.02122 |
| 30° | 0.75 | 0.00492 | 0.05358 | 0.03894 | 0.03664 | 0.03004 |
| 60° | 0.25 | 0.01533 | 0.02439 | 0.06108 | 0.02319 | 0.02191 |
| 60° | 0.5 | 0.01388 | 0.03894 | 0.06095 | 0.03634 | 0.03304 |
| 60° | 0.75 | 0.01295 | 0.05544 | 0.06529 | 0.05094 | 0.04630 |
| 0° (analytic) | 0.25 | 0.00884 | 0.02034 | 0.05401 | — | 0.00884 |
| 0° (analytic) | 0.5 | 0.00589 | 0.03618 | 0.03601 | — | 0.00589 |
| 0° (analytic) | 0.75 | 0.00295 | 0.05337 | 0.01799 | — | 0.00295 |

The uncentered gain beats both binary architectures in all six rolled conditions; the relative improvement over the better endpoint declines at 60°, and residual physical error remains above the no-drift baseline.

### Boundary-1 prediction

The probe-based uncentered, unequal-variance incremental MSE gain (frozen minus full) is `2*alpha*mean(b_other*b_self) - mean(b_other**2)`, with the other bias mapped through the fixed T. Pool the second moments across the 40 seeds (each uses 32 probes), not the per-seed Pearson correlations. A positive sign predicts full sharing; a negative sign predicts frozen. Evaluate against the independently simulated mean endpoint RMSE. The endpoint measure is not algebraically identical to the probe objective. This is the first boundary-1 closed-loop experiment in this series where correlation arises from viewpoint geometry and fitted readouts rather than being imposed; camera drift and roll are still engineered.

| Roll | Alpha | Predicted incremental MSE gain | Predicted winner | Observed winner |
|---:|---:|---:|---|---|
| 30° | 0.25 | -0.0013900 | frozen | frozen |
| 30° | 0.5 | -0.0003169 | frozen | frozen |
| 30° | 0.75 | +0.0007563 | full | full |
| 60° | 0.25 | -0.0019087 | frozen | frozen |
| 60° | 0.5 | -0.0014034 | frozen | frozen |
| 60° | 0.75 | -0.0008980 | frozen | frozen |

All six predictions agree. At identity alignment and alpha=.5 the analytical binary boundary is zero; frozen and full control are nearly tied (0.03618 vs 0.03601 in the V8 seed stream; 0.03938 vs 0.03944 in the V7 seed stream). Baseline bias, transient motion and noise explain why exact equality is not required for physical endpoints. This is a finite, controlled simulation, not validation of natural error statistics or a general control theorem.

The 21-point gain grid (0 to 1 in steps of .05) uses test rollouts and is diagnostic only; it is **not** used to select the reported gains or make the six predictions.

![30 degree roll](results/roll_closed_30.png)

![60 degree roll](results/roll_closed_60.png)

### New V10 output

- `roll_closed_seeds.csv`, `roll_closed_summary.csv`: per-seed gains, endpoint errors and aggregate SDs.
- `roll_probe_moments.csv`: uncentered cross moments, second moments and normalized inner products for each seed.
- `roll_boundary_check.csv`: six independent-of-rollout predictions and observed comparisons, plus diagnostic grid minima.
- `roll_grid_seeds.csv`, `roll_grid_summary.csv`: post-hoc gain sweep, retained for audit only.
- `roll_closed_30.png`, `roll_closed_60.png`: plots of the five arms.
- `partial_closed_*`: matched-geometry no-drift control added; earlier gain choices retained.

The full simulation and tests have been regenerated; eight pytest tests passed. The new bookkeeping test checks the probe-to-prediction calculation and reported winner, not whether the prediction agrees (agreement is an experimental outcome). Ruff was not available. No further biological, policy-learning or physical-robot claims are made.

## V16 supplement

The preceding V10 protocol and results are retained. The author-supplied Fable scripts are `dp_misgrounding.py` and `seed_checks.py`. Run them from this directory after generating the baseline; then run `review_analysis.py` to reproduce the additional CSVs, paired intervals, sign check, figure and table rows. The raw misgrounding CSV is written locally and copied into `results/`. See the bundle-level README for commands and provenance.

## V17 verification and display update

No simulation algorithm, seed, or numerical CSV was changed. Manuscript tables and the supplemental drift plot use units of 10^-3 simulated length units; RMSEs and paired intervals in the tables are printed to two decimal places. A printed 0.00 means rounded, not an exact zero. Historical V10 tables above and raw CSVs retain their original unscaled units for continuity. The supplemental analysis retains the historical `v16_*` filenames; the table-row snippets and plot label are updated for V17.

`test_supplement.py` adds four tests covering the misgrounding identity, rollout parity and visual-only limit, one-seed execution of the supplied `dp_misgrounding.py`, and regeneration of the supplemental analysis, including tables, seed sign check and plot. All twelve tests pass. `verify.py --supplement-only` regenerated the supplement and compared all 28 CSVs successfully; the 24 baseline CSVs were carried over. The latest author-supplied AI review reports independently regenerating the full V16 archive under pinned NumPy 2.3.5/Python 3.12.3, with all 28 CSVs matching.

## Release 1.0 statistical correction

The active analysis and seed-check scripts use the exact Student-t quantile from SciPy, pinned in requirements.txt. Historical descriptions and logs document prior versions; the current manuscript uses regenerated intervals. Simulation outputs and conclusions are unchanged.
