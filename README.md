# Mirror Neurons as Feedback and Target: Simulation Code and Data

Release 1.0 (manuscript V19).

DOI: [10.5281/zenodo.24631361](https://doi.org/10.5281/zenodo.24631361).

Affiliation: Independent researcher. Correspondence: rasgroth@gmail.com.

Author: Rasmus Groth. Version 16 clarifies the dual-purpose intent-space hypothesis and incorporates the supplied Fable review, a proprioceptive-misgrounding simulation and seed-level analyses. Version 17 narrows the biological scope to primates, clarifies the untested robotics extension, standardizes result presentation and adds four supplemental tests. Release 1.0 cleans the manuscript for submission and recalculates paired confidence intervals using the exact Student-t quantile. The simulation algorithms, seeds, means, and conclusions are unchanged.

## Contents

- `manuscript/`: Release manuscript PDF and self-contained LaTeX source (embedded bibliography and vector figures).
- `simulation/`: original V10 simulation, twelve automated tests, pinned dependencies, seed-level data and plots. The original `dp_misgrounding.py` is included verbatim; the original supplied `seed_checks.py` is preserved as `review_scripts/seed_checks_original.py` and its executable copy computes the exact quantile; `review_analysis.py` generates the V16 supplemental summaries, paired intervals, sign-check CSV, table rows and plot. The historical V16 output filenames are retained; table-row text and plot labels now use a consistent display convention.
- `review_scripts/`: original boundary-condition and roll scripts, the Fable review of V15, original seed-check script and additional reference audit. Historical scripts may expect an older simulator API.
- `dp_run.log`, `seed_checks.log`: execution of the supplied Fable scripts; `verification_v15.log`: the previous clean full regeneration; `verification_v16.log`: V16 supplement regeneration with archived baseline data; `verification_v17.log`: V17 supplemental regeneration and comparison of all 28 CSVs (baseline files carried over); `verification_v17_tests.log`: twelve tests passed.
- `verify.py`: tests and regenerates in a temporary directory, preserving the archived data. `SHA256SUMS`: file integrity manifest (excluding itself).

The original gain_check.py was unavailable. Its described experiments were independently implemented in partial_sharing.py and reviewed in earlier revisions. This is the only known missing original review script.

## Reproduction

Use a virtual environment with Python 3.13 (original baseline: 3.13.5):

```sh
python -m venv .venv
. .venv/bin/activate
pip install -r simulation/requirements.txt
python verify.py
python verify.py --supplement-only
python verify.py --regenerate
```

The first command runs twelve tests. The second regenerates the new V16 experiment and analyses using the archived V10 baseline CSVs. The third regenerates the entire suite from scratch, including the baseline. Both regeneration modes compare all 28 numerical CSVs, headers, ordering and cells. Default tolerances are absolute 1e-10 and relative 1e-8; adjust with `--atol` and `--rtol`. PNGs are regenerated but not pixel-compared. Direct dependencies are pinned; transitive dependencies and BLAS are not locked. The original baseline run metadata is in `simulation/results/run_metadata.json`. Ruff was unavailable during prior development runs.

For file integrity, before modifying files, run `sha256sum -c SHA256SUMS` from this directory. To build the paper, run `pdflatex -halt-on-error mirror_neurons_perspective_v19.tex` twice from `manuscript/` with the required LaTeX packages installed.

## New evidence and scope

- Vision-origin drift and proprioceptive misgrounding produce different sharing predictions. The supplied new simulation was run on the original code: shared beats frozen in every seed at every visual weight under the modeled constant and affine proprioceptive distortions, for full and half calibration. This is a restricted simulated imitation-control result, not evidence that biased sensory estimates become veridical.
- Rolled-camera predictions: 233/240 seed-condition comparisons agree, against 182/240 for always freezing. The unit is a seed-condition comparison, not an independent trial; the same seeds are reused across conditions.
- New tables include paired, unadjusted 95% t intervals, the full-prior comparator and the distinction between the matched-geometry analytic case and learned roll alignment.
- The mixed-gain result is a derivation, not a simulated classifier of drift versus correction. The scenarios have known labels.
- V15 baseline was fully regenerated and its 24 CSVs compared; the V16 supplement is separately regenerated. See the logs. The original 24 baseline CSVs are byte-identical to the V15 archive. The latest author-supplied AI review reports a successful full V16 regeneration with pinned NumPy 2.3.5/Python 3.12.3, eight tests passing and all 28 CSVs matching. V17 independently reran the supplement, not the complete baseline; all 28 CSVs compared successfully, and all 28 archived numerical CSVs remain byte-identical to V16.

## AI provenance

- OpenAI GPT-6.2: writing, formalization, literature checks, simulation development, Python and LaTeX. Extended reasoning in the current session; earlier High as reported by the author.
- Anthropic Claude Opus 5.5: critical review and supplemental scripts/analyses (boundary-condition, gain-check and roll protocols). Extreme reasoning as reported by the author.
- Anthropic Claude Fable 5.2 Extra: V15 review, derivations, reference-record checks, supplemental proprioceptive-misgrounding and seed-check scripts. The author supplied a screenshot of the selected model/setting; the screenshot is omitted from this release. model string `claude-fable-5-2` is reviewer-reported. The two original new scripts were rerun here.
- Fable reports regenerating all 24 V15 CSVs (1,198,443 cells): identical strings with pinned NumPy 2.3.5/Python 3.12.3, and 96.4% identical with NumPy 2.5.4/Matplotlib 3.11.2/Python 3.12.3, with largest absolute difference 1.45e-15 versus the archived Python 3.13.5 run. This cross-version check is reviewer-reported, not independently reproduced here or human validation.

The latest reviewer also reports reference-record checks covering all 63 entries; this is not human verification. V17 checked the GoalsEye title and Sober–Sabes DOI against public records. Historical reasoning settings are not independently verified. The simulations address graded reaching with synthetic landmarks and exact grounding in a restricted model. They do not establish biological intent coding, real-robot performance, self-supervised intent learning or learning across robot sensory streams. 

## Release 1.0 changes and citation

The active analysis and seed-check scripts compute the two-sided Student-t quantile as `scipy.stats.t.ppf(0.975, n - 1)` (2.022690920036761 at n=40). SciPy 1.17.0 is pinned. The original reviewer script is retained separately. The regenerated paired-interval CSV and derived LaTeX rows supersede the rounded-quantile outputs. This correction leaves all substantive comparisons unchanged. Historical logs refer to the earlier releases and are kept for provenance.

Cite: Groth, R. (2026). *Mirror Neurons as Feedback and Target: Simulation Code and Data*, release 1.0. See `CITATION.cff`. DOI: [10.5281/zenodo.24631361](https://doi.org/10.5281/zenodo.24631361). The author supplied this DOI for the Zenodo record; the manuscript and citation metadata are aligned with it. Publication of the record is managed by the author.

Licensing approved by the author: MIT for software; CC BY 4.0 for original generated simulation data and figures. The manuscript, reviewer prose and historical correspondence/logs are outside these grants. See `LICENSE`.

Release verification: all twelve tests passed on the updated archive. The supplemental regeneration produced the results successfully; the combined verification command timed out during its second test invocation, and the regenerated CSV comparison was then completed separately (see verification_v18.log). The unchanged baseline was not rerun in this release.

Metadata finalization: V19 adds the author-approved affiliation, correspondence address, DOI and license statement. No scientific content, scripts or numerical results were modified.
