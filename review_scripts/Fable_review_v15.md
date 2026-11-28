# Review of v15 for the writer session - Mirror Neurons as Feedback and Target

Nov 28, 2026 · @Rasmus

## Scope

The algebra and the archive hold. The changes below concern what the results are claimed to show, the framing, and the reference list.

- Eqs. 2, 4 and 6-12 re-derived by hand - no errors found.
- Archive regenerated from source with pinned NumPy 2.3.5 on Python 3.12.3 - 8 tests pass, all 1,198,443 CSV cells string-identical to the archived ones. SHA256SUMS clean.
- Same run on NumPy 2.5.4 - 96.4% of cells identical, worst absolute gap 1.45e-15.
- Tables 1, 2A, 2B and the .50 roll correlation at 60 degrees match the CSVs cell for cell.
- Both scripts in review\_scripts/ still run against the packaged simulate.py and print the Table 1 and Table 2A values.
- All 57 references looked up - see References.
- Two new scripts accompany this review - dp\_misgrounding.py and seed\_checks.py. Both run from simulation/ and read or reuse the v10 code unchanged.
- Not checked - Figure 1 as rendered, the LaTeX build.

Review run by Claude in a chat session with the author on 28 Nov 2026. Model string per its own system prompt - claude-fable-5-2. Self-reported, as with the earlier AI provenance lines.

## Results and claims

Seven changes. The first changes a prediction, the rest change what is reported.

### 1. Boundary 1 holds for vision-origin drift and reverses under proprioceptive misgrounding

- Eqs. 7-11 and Table 1 keep proprioception unbiased while the visual readout drifts. Test 6 then names shifted proprioception misgrounding DE through Eq. 5 as the biological source of harmful drift. That case is outside the analysis.
- With a proprioceptive goal-state bias d\_p, Eq. 6 gains a term - see Formulas. If Eq. 5 has pulled the visual readout a fraction lam of the way to the biased anchor, b\_s = lam d\_p.
- Shared target, T = I - imitation error is -(1 - alpha)(1 - lam) d\_p.
- Frozen target - imitation error is -(1 - alpha + alpha lam) d\_p.
- Frozen minus shared is lam |d\_p| at every alpha. The optimal transfer gain is c = 1 at every alpha and lam.
- Simulated in the v10 simulator with the Table 1 trials and noise, 40 seeds (dp\_misgrounding.py). No camera change. Proprioception is offset by a constant vector, bias RMS .0756, and the readout is refit against it.

| alpha | shared | frozen | shared, half-converged | frozen, half-converged |
| --- | --- | --- | --- | --- |
| 0 | .01168 | .07684 | .04013 | .07684 |
| .25 | .00877 | .07636 | .03012 | .06703 |
| .5 | .00585 | .07603 | .02010 | .05724 |
| .75 | .00292 | .07586 | .01006 | .04750 |
| 1 | .00000 | .07586 | .00000 | .03793 |

- Physical endpoint RMSE, mean of seed-level values, same units as Table 1. Half-converged means lam = .5.
- Shared beats frozen in 40/40 seeds at every alpha, converged and half-converged. An affine proprioceptive distortion (bias RMS .0800) gives the same pattern - shared .01169 down to 0, frozen .0794 to .0801.
- Converged shared equals the oracle row of closed\_loop\_summary.csv.
- Table 1 has frozen ahead in 40/40 seeds at alpha 0 and .25. Same simulator, opposite ordering. Only the drift source differs.

Requested edits:

- Extend Eq. 6 with the d\_p term.
- Title Boundary 1 as vision-origin drift and say what produces such drift in a brain or a robot.
- Add the misgrounding case with its result, c\* = 1.
- Replace "lower alignment or (for drift cancellation) lower self-visual reliance predicts less shared adaptation". The alpha dependence applies to vision-origin drift only.
- The two drift sources predict different alpha dependence of transfer. That is a test. Add it to Test 3 or Test 4.
- If the misgrounding run goes into the paper, the companion is no longer the unchanged v10. Add dp\_misgrounding.py and its CSV to the archive, regenerate SHA256SUMS, and change the disclosure line "No new simulation is reported".

### 2. Sign check - report it per seed

- Pooled over seeds the check scores 6/6. A rule that always picks frozen scores 5/6.
- The two alpha .25 rows are forced. Full sharing needs E\[b\_o b\_s\]/E\[b\_o^2\] > 2 there, and Cauchy-Schwarz caps that ratio at 1.10 (roll 30) and 1.11 (roll 60) for the measured second moments.
- Per seed, each seed's own 32 probes against its own 80-trial outcome - 233/240 agree. Always-frozen scores 182/240.

| roll (deg) | alpha | sign check agrees | seeds where full wins |
| --- | --- | --- | --- |
| 30 | .25 | 40/40 | 0 |
| 30 | .5 | 38/40 | 14 |
| 30 | .75 | 40/40 | 30 |
| 60 | .25 | 40/40 | 0 |
| 60 | .5 | 38/40 | 1 |
| 60 | .75 | 37/40 | 13 |

- Edits - the abstract sentence "independent probes predict the better binary architecture in all six rolled conditions" and Sec. 5.1 "in 6/6 conditions". Give the per-seed count and the always-frozen baseline.

### 3. Table 2B - add the full-prior arm

- probe\_budget\_seeds.csv holds direct\_full\_prior - prior W1, c = 1, same target labels. Table 2B leaves it out.
- Self-to-other RMSE, mean of 40 seeds:

| kappa | target labels | W0 prior | estimated-gain prior | full prior |
| --- | --- | --- | --- | --- |
| .75 | 1 | .03414 | .02609 | .02724 |
| .75 | 2 | .01662 | .01266 | .01519 |
| .75 | 4 | .00786 | .00538 | .00584 |
| .75 | 8 | .00462 | .00345 | .00357 |
| .75 | 32 | .00167 | .00148 | .00144 |
| 0 | 1 | .03854 | .03894 | .05332 |
| 0 | 2 | .02030 | .02099 | .03035 |
| 0 | 4 | .00792 | .00776 | .01084 |
| 0 | 8 | .00490 | .00474 | .00593 |
| 0 | 32 | .00178 | .00176 | .00191 |

- Kappa .75 - estimated-gain prior and full prior are indistinguishable. The paired interval includes zero in 9 of 10 cells across both directions. Exception - self-to-other at 2 labels, -.00253 \[-.00457, -.00049\].
- Kappa 0 - the full prior is worse than both others at every budget, and the estimated gain falls back to the W0 prior.
- Kappa 1 - full prior equal to or ahead of the estimated-gain prior at every budget, by at most .0004.
- Reading - the transferred prior gives the kappa .75 saving. Estimating c protects when alignment is unknown.
- Edit - add the column, and reword "the transferred prior improves direct calibration at every tested budget in both directions" to say which part the prior does and which part c does.

### 4. Tables carry no uncertainty

- Seed SDs sit in the summary CSVs. The tables print five-digit means. Seed CV of the drift error is .42, so a 40-seed mean has a 95% half-width near 13%.
- Paired intervals for the claims that lean on them (seed\_checks.py, t(39) = 2.023):
  - Table 1 tie at alpha .5 - shared minus frozen +.00006 \[-.00027, +.00040\], shared ahead in 17/40 seeds.
  - Uncentered partial gain against each endpoint - all twelve intervals exclude zero. It beats both endpoints in 40, 40, 39, 29, 30 and 29 of 40 seeds (roll 30 then 60, alpha .25, .5, .75).
  - Table 2B at kappa .75, estimated-gain prior minus W0 prior - all ten intervals exclude zero, ahead in 22 to 33 of 40 seeds.
- Edit - add paired differences with intervals to Tables 1 and 2 and print three significant digits.

### 5. Table 1 and the 0-degree rows of Table 2A use different seed draws

- Table 1 - camera changes from seeds 1000+, trials from 3000+. Table 2A - seeds 8100+.
- Same nominal condition, means 9% apart (.03944 against .03601 at alpha .5). The gap is 0.9 SE.
- Edit - one clause in the Table 2 caption.

### 6. Disclosure - the cross-version figure and its scope

- Measured in this review - NumPy 2.5.4, Matplotlib 3.11.2, Python 3.12.3 against the archived run (NumPy 2.3.5, Python 3.13.5). All 24 CSVs, 1,198,443 cells. 96.4% string-identical. Worst absolute difference 1.45e-15, in roll\_closed\_seeds.csv.
- "to within 10^-15" is a hair too tight. Quote 1.45e-15 or say 2e-15.
- Pinned NumPy 2.3.5 on Python 3.12.3 gives string-identical CSVs.
- This is still an AI-run check. Keep that caveat.

### 7. The simulation is told whether an update is drift or correction

- Harmful drift and common correction run as separately labelled scenarios. An agent holding the label would revert the drift - the no-drift column beats every gain.
- The text defers this ("Mixed drift and correction require a combined objective"). The combined least-squares gain is one line - see Formulas. With equal second moments and a fully common correction it is c = p + (1 - p) alpha rho, p being the probability that an update is a correction.
- Edit - add the mixed gain to Sec. 5 and state that the simulations assume the label.

## Argument and framing

Six changes. The second would shorten the paper and give it a result that can refute it.

### 1. The formal half and the evidence sit on different intent forms

- Eqs. 2-12, both boundaries and every simulation are graded intent.
- The neural evidence cited is categorical or stage-wise - eat against place \[49\], evaluation of an observed error \[57\], behavioural epochs \[56\]. Nothing cited shows a metric progress signal in F5 or IPL.
- Edit - say so in "Three forms of intent" and in the Discussion. Test 1's comparison of graded against stage-wise coding is the gate for reading Sec. 5 as biology.

### 2. Make the transfer gain c the hypothesis

- Strict, linked or separate mechanisms times three intent forms gives nine variants. A linked code with a fitted map fits almost any two goal-coding populations, so "linked" cannot fail.
- Sec. 5 already holds a sharper statement. Separate codes are c = 0, strict sharing is c = 1, a linked code is a c in between, set by plasticity coupling or routing gain.
- Predictions that follow - c tracks alpha rho for vision-origin drift, and c goes to 1 for proprioceptive-origin drift and for common corrections (item 1 under Results).
- c is measurable in Test 3 as the fraction of a trained goal-map change that shows up in the untrained role.
- Edit - move "A biological linked code could implement partial update transfer..." from the end of Sec. 5 to Sec. 1 or Sec. 3. State the refuting result - c indistinguishable from 0 in Test 3 at adequate power, after the exposure and rule-knowledge controls.

### 3. The model does not say what execution discharge in darkness is

- Mirror neurons are defined by discharge during execution, and that discharge persists without sight of the hand. Pomper et al. recorded execution in darkness \[34\].
- The model gives the observation response a term, E\_theta(v). The execution response has none.
- Candidates - the desired goal z\* = G(g\_t) written in intent coordinates, or an achieved-intent estimate driven by z\_p.
- Edit - one paragraph in Sec. 3 choosing one. The choice decides whether the shared code holds target and feedback, or desired and observed.

### 4. "A differentiating perturbation" does not separate the hypothesis from perceptual matching

- The paragraph's own closing sentences say ordinary perceptual matching yields the same algebra.
- Edit - retitle it, for example "Perturbation predictions for graded intent", and state what it does separate - graded from discrete variants, and self-only from both-actor perturbation.

### 5. Missing precedents

- [Bonaiuto and Arbib 2010](https://doi.org/10.1007/s00422-010-0371-0), Biol Cybern 102(4):341-359 - mirror neurons monitoring one's own actions and feeding learning of executability and desirability. Closest prior statement of the feedback half. Cite in Sec. 2 beside \[4\] and say what the present hypothesis adds.
- [Jiang et al. 2020](https://doi.org/10.1016/j.celrep.2020.108006), Cell Reports 32(6):108006 - observed and executed movement share a population subspace built from congruent and incongruent neurons. Bears on strict against linked. Cite in Sec. 3 and beside \[34\] in Sec. 4.
- [Hutchinson, Hager and Corke 1996](https://doi.org/10.1109/70.538972), IEEE Trans Robot Autom 12(5):651-670 - endpoint closed-loop visual servoing, where the camera observes both target and end-effector, against open-loop systems that are sensitive to calibration error. Boundary 1 at alpha = 1 is that case. Cite in Sec. 5 and name the new part, the dependence on the fusion weight.
- [Sober and Sabes 2005](https://www.nature.com/articles/nn1427), Nat Neurosci 8:490-497, and their 2003 paper in J Neurosci 23:6982-6992 - the weights given to vision and proprioception differ between stages of reach planning and with the task. Direct support for separate alpha\_S and alpha\_I. Cite at Eq. 6.

### 6. Cut or move

- Sec. 6 - one untested paragraph. Fold a sentence into the Discussion.
- The 4 Hz multiplexing paragraph in Test 1 - the step from rhythmic attentional sampling \[41, 42\] to a 2 Hz tracking ceiling has no cited support. Move to a supplement or drop.

### Keep unchanged

- Test 3 - reversed tools with occluded outcome, runnable without neural recording.
- Test 4 - the failure rule fixed before the perturbation.

## References

All 57 exist and match the manuscript on authors, title, venue, year, volume and pages wherever the lookup showed them. No fabricated or misattributed reference. A handful of entries need a small edit or a second look, and one cited claim needs tighter wording.

Checked on 28 Nov 2026 against records returned by web search - PubMed, PMC, publisher, DBLP, arXiv, PMLR and library pages. For 13 entries the record was an author publication list or the reference list of a citing paper. Records were read as search results, pages were not opened in full.

### Edits

- &#91;21\] Title wording - the authors' lab page has "do not result in the updating of internal models for aiming". The manuscript drops "the". Check the publisher page. Volume and pages were not shown in the lookup.
- &#91;31\] GoalsEye appeared at IROS 2022. Cite the proceedings version with the arXiv number.
- &#91;44\] and \[16\] each have a published PLOS ONE correction. The one for \[44\] concerns its Table 1. Confirm neither touches what is cited.
- &#91;46\] Springer lists the hardcover as published August 2003, and the chapters carry a 2004 copyright. 2004 matches Crossref - keep it, knowing both dates circulate.
- &#91;34\] Title, journal, DOI and year confirmed. The author list was not shown in the lookup.

### Claim checks

- &#91;56\] The hidden states in Mazurek et al. are trial epochs named initial, reaction, movement and final. Three contain no movement. The populations are premotor and M1 mirror neurons. The citing sentence is accurate, but it sits under "reach, grasp, transport, place" and reads as support for subgoal coding. Say epochs, and say the link to subgoals is open.
- Confirmed as cited:
  - &#91;5\] F5 mirror neurons sensitive to visual feedback of the monkey's own hand.
  - &#91;20\] No after-effects for active imitators or passively moved observers.
  - &#91;22\] Absent after-effects read as inverse-model updating without forward-model updating.
  - &#91;35\] Recordings in supplementary motor area and medial temporal lobe.
  - &#91;41\] 4 Hz sampling in antiphase at two locations.
  - &#91;50\] Normal and reverse pliers.
  - &#91;53\] Parietal reach region and area 5.
  - &#91;55\] 74% of tested mirror neurons view-dependent.
  - &#91;57\] PMv-to-MPFC blockade impairing processing of observed but not executed actions.

### Identifiers not shown in the lookup

- The DOI, PMID or arXiv number printed in the manuscript did not appear in the record I saw for \[4\], \[6\], \[11\], \[13\], \[17\], \[18\], \[21\], \[24\], \[25\], \[32\], \[33\], \[36\], \[42\], \[48\], \[51\] and \[52\]. The reference itself matched in each case. Resolve each identifier once before submission.

### All 57

| # | Reference | Result |
| --- | --- | --- |
| 1 | [Meltzoff and Moore 1997](https://pmc.ncbi.nlm.nih.gov/articles/PMC3953219) | match, PMCID confirmed |
| 2 | [Powers 1973](https://search.ub.tum.de/vufind/Record/DE-604.BV007290255) | match - Chicago, Aldine, xi + 296 pp |
| 3 | [Hommel et al. 2001](https://wikidp.org/Q30463185) | match, PMID confirmed |
| 4 | [Oztop and Arbib 2002](https://unpaywall.org/10.1007%2Fs00422-010-0371-0) | match, from a citing reference list |
| 5 | [Maranesi et al. 2015](https://pubmed.ncbi.nlm.nih.gov/26311766/) | match, PMID confirmed |
| 6 | [Wolpert et al. 1995](https://www.nature.com/articles/nn.2229) | match, from a citing reference list |
| 7 | [Wolpert, Doya and Kawato 2003](https://pmc.ncbi.nlm.nih.gov/articles/PMC1693134) | match, PMCID confirmed |
| 8 | [Oztop, Kawato and Arbib 2006](https://dblp.dagstuhl.de/rec/journals/nn/OztopKA06.html) | match, PMID confirmed |
| 9 | [Kilner et al. 2007](https://pmc.ncbi.nlm.nih.gov/articles/PMC2649419) | match, DOI confirmed |
| 10 | [Friston et al. 2011](https://pmc.ncbi.nlm.nih.gov/articles/PMC3491875) | match, DOI confirmed |
| 11 | [Heyes 2010](https://www.neuroscience.ox.ac.uk/publications/271338) | match |
| 12 | [Cook et al. 2014](https://pubmed.ncbi.nlm.nih.gov/24775147/) | match, PMID confirmed |
| 13 | [Catmur et al. 2007](https://www.nature.com/articles/nrn2243) | match, from a citing highlight |
| 14 | [Heyes and Catmur 2022](https://journals.sagepub.com/doi/pdf/10.1177/1745691621990638) | match, DOI confirmed |
| 15 | [Oh et al. 2011](https://pmc.ncbi.nlm.nih.gov/articles/PMC4121861) | match, DOI confirmed |
| 16 | [Dawood and Loo 2016](https://pmc.ncbi.nlm.nih.gov/articles/PMC4801384) | match, correction exists |
| 17 | [Mattar and Gribble 2005](https://www.psych.mcgill.ca/labs/mcl/pdf/neuron_mattar_2005.pdf) | match |
| 18 | [Brown et al. 2009](https://uwo.ca/bmi/research/featured/gribble.html) | match, from a publication list |
| 19 | [Ong and Hodges 2010](https://msl.kin.educ.ubc.ca/node/94) | match, DOI confirmed |
| 20 | [Ong 2010, thesis](https://circle.ubc.ca/handle/2429/22825) | match, handle confirmed |
| 21 | [Ong et al. 2012](https://msl.kin.educ.ubc.ca/node/159) | title wording to check, volume and pages not shown |
| 22 | [Rudisch et al. 2024](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11449917/) | match, DOI confirmed |
| 23 | [Downing et al. 2001](https://www.nature.com/articles/nrn2195) | match, DOI confirmed |
| 24 | [Demiris and Khadhouri 2006](https://spiral.imperial.ac.uk/entities/publication/ee1536cf-56b0-49dd-9dcf-aed9e88f86f5) | match |
| 25 | [Dawood and Loo 2018](https://eprints.um.edu.my/22153) | match, article number confirmed |
| 26 | [Zahra et al. 2022](https://pmc.ncbi.nlm.nih.gov/articles/PMC8963868) | match, DOI confirmed |
| 27 | [Sermanet et al. 2018](https://arxiv.org/abs/1704.06888v3) | match, arXiv number confirmed |
| 28 | [Nair et al. 2018](https://papers.nips.cc/paper/8132-visual-reinforcement-learning-with-imagined-goals) | match, arXiv number confirmed |
| 29 | [Andrychowicz et al. 2017](https://papers.nips.cc/paper/2017/hash/453fadbd8a1a3af50a9df4df899537b5-Abstract.html) | match, arXiv number confirmed |
| 30 | [Lynch et al. 2020](https://proceedings.mlr.press/v100/lynch20a.html) | match, PMLR pages confirmed |
| 31 | [Ding et al. 2022](https://arxiv.org/abs/2210.03662) | match - add IROS 2022 |
| 32 | [Ernst and Banks 2002](https://www.nature.com/articles/nn1427) | match, from a citing reference list |
| 33 | [van Beers et al. 1999](https://www.doi.org/10.1038/81497) | match, from a citing reference list |
| 34 | [Pomper et al. 2023](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10411969/) | match, author list not shown |
| 35 | [Mukamel et al. 2010](https://pmc.ncbi.nlm.nih.gov/articles/PMC2904852) | match, PMID confirmed |
| 36 | [Baker et al. 2022](https://arxiv.org/pdf/2410.11758) | match, from a citing reference list |
| 37 | [Bruce et al. 2024](https://proceedings.mlr.press/v235/bruce24a.html) | match, PMLR pages confirmed |
| 38 | [Nair et al. 2023](https://proceedings.mlr.press/v205/nair23a.html) | match, PMLR pages confirmed |
| 39 | [Ma et al. 2023](https://www.engineering.upenn.edu/~dineshj/publication/ma-2023-vip/) | match, arXiv number confirmed |
| 40 | [Ye et al. 2025](https://arxiv.org/pdf/2410.11758) | title and arXiv number match, ICLR venue not shown |
| 41 | [Landau and Fries 2012](https://cris.huji.ac.il/en/publications/attention-samples-stimuli-rhythmically/) | match, PMID confirmed |
| 42 | [Fiebelkorn et al. 2013](https://www.urmc.rochester.edu/labs/fiebelkorn/publications) | match, from a publication list |
| 43 | [Cressman and Henriques 2010](https://informahealthcare.com/doi/ref/10.1080/00222895.2019.1574258) | match, from a citing reference list |
| 44 | '[t Hart and Henriques 2016](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC5033392/) | match, correction exists |
| 45 | [Mostafa et al. 2019](https://pmc.ncbi.nlm.nih.gov/articles/PMC6715176) | match, DOI confirmed |
| 46 | [Glasserman 2004](https://www.springer.com/978-0-387-00451-8) | match, Sec. 4.1 is control variates |
| 47 | [Todorov and Jordan 2002](https://www.nature.com/articles/nn963.pdf) | match |
| 48 | [Umilta et al. 2001](https://personale.unipr.it/en/ugovdocenti/person/16632) | match, from a publication list |
| 49 | [Fogassi et al. 2005](https://pubmed.ncbi.nlm.nih.gov/15860620/) | match, DOI confirmed |
| 50 | [Umilta et al. 2008](https://pmc.ncbi.nlm.nih.gov/articles/PMC2538900) | match, DOI confirmed |
| 51 | [Ferrari et al. 2005](https://informahealthcare.com/doi/ref/10.1080/17470919.2011.559129) | match, from a citing reference list |
| 52 | [Horner and Whiten 2005](https://www.nature.com/articles/nature04023) | match, from a citing reference list |
| 53 | [Mulliken et al. 2008](https://pmc.ncbi.nlm.nih.gov/articles/PMC2448809) | match, DOI confirmed |
| 54 | [Miall et al. 2007](https://pmc.ncbi.nlm.nih.gov/articles/PMC2229864) | match, DOI confirmed |
| 55 | [Caggiano et al. 2011](https://oecs.mit.edu/pub/tuj66qxb/download/pdf) | match, from a citing reference list |
| 56 | [Mazurek et al. 2018](https://pmc.ncbi.nlm.nih.gov/articles/PMC5932647) | match - see claim check |
| 57 | [Ninomiya et al. 2020](https://pmc.ncbi.nlm.nih.gov/articles/PMC7568569) | match, DOI confirmed |

## Writing

- 28 constructions of the form "X, not Y", "rather than" or ", never" in 5,246 body words - 5.3 per 1000, counted from the PDF text. The author's limit is 2 per 1000. Most are pre-emptive disclaimers. Keep the few that prevent a real misreading. 81 semicolons in the same text.
- Abstract - 144 words, and the fifth and sixth sentences cannot be read before Sec. 5 ("operating-point gains beat or tie frozen and full-transfer endpoints with matched and learned roll alignment"). Suggested order - hypothesis, the three intent forms, the boundaries and the closed-form gain in plain words, one simulation sentence with one number, the proposed tests, the limit.
- Sentences that answer objections the reader never saw. Move them to the companion README or give each its context:
  - "Synchronized copies with identical updates are computationally equivalent to tied weights."
  - "identical synchronized clones are an assertion"
  - "Algebra with imposed covariance is only an implementation check."
  - "camera-parameter correlation kappa is not readout correlation"
  - "The earlier centered .6 rad gain can lose to full sharing"
  - "Imposing rho = 1 versus rho = 0 yields a 2 alpha sigma^2 gap by construction."
- Imperatives with no addressee - "Freeze estimated gains before evaluation", "Map b\_o through T first", "Use tasks where vision matters". Collect them in one protocol box per test.
- No results figure. Endpoint RMSE against alpha for shared and frozen, crossing at .5, carries Boundary 1. A second panel with the misgrounding runs shows the reversal. Data - closed\_loop\_summary.csv and dp\_misgrounding\_seeds.csv. harmful\_drift.png in the archive is most of panel one.

## Formulas and wording to drop in

Derived in this review. The misgrounding result is simulated (dp\_misgrounding.py). The mixed gain is algebra only.

Eq. 6 with a proprioceptive goal-state bias d\_p:

```latex
\delta e_S = -\alpha_S b_s - (1-\alpha_S)\,d_p, \qquad \delta e_I = J_T b_o - \alpha_I b_s - (1-\alpha_I)\,d_p
```

Misgrounding boundary. Eq. 5 has pulled the visual readout a fraction lambda toward the biased anchor, so b\_s = lambda d\_p. T = I, fixed alpha, gain c on the target update, b\_o = c b\_s:

```latex
\delta e_I(c) = \bigl[\lambda\,(c-\alpha) - (1-\alpha)\bigr]\,d_p, \qquad c^{*} = \operatorname{clip}_{[0,1]}\!\Bigl(\alpha + \frac{1-\alpha}{\lambda}\Bigr) = 1
```

```latex
\lvert\delta e_I(0)\rvert - \lvert\delta e_I(1)\rvert = \lambda\,\lvert d_p\rvert \quad \text{for every } \alpha
```

Mixed drift and correction. An update is a correction with probability p, with needed target correction v and carried correction u, and vision-origin drift otherwise:

```latex
J(c) = p\,E\bigl[(v - c\,u)^2\bigr] + (1-p)\,E\bigl[(c\,b_o - \alpha\,b_s)^2\bigr]
```

```latex
c^{*} = \operatorname{clip}_{[0,1]}\!\left[\frac{p\,E[uv] + (1-p)\,\alpha\,E[b_o b_s]}{p\,E[u^2] + (1-p)\,E[b_o^2]}\right]
```

With equal second moments and u = v this is c\* = p + (1 - p) alpha rho. It reduces to Eq. 11 at p = 0 and to Eq. 12 at p = 1.

Sign-check sentence for the abstract and Sec. 5.1:

- Per seed, the sign of 2 alpha E\[b\_o b\_s\] - E\[b\_o^2\] from 32 probes predicts the better binary architecture in 233 of 240 cases. Always choosing the frozen target scores 182.

Cross-version sentence for the disclosure:

- AI-run check, 28 Nov 2026 - simulate.py and partial\_sharing.py regenerated under NumPy 2.5.4, Matplotlib 3.11.2 and Python 3.12.3 and compared with the archived CSVs (NumPy 2.3.5, Python 3.13.5). 24 files, 1,198,443 cells, 96.4% string-identical, largest absolute difference 1.45e-15. Under pinned NumPy 2.3.5 on Python 3.12.3 every cell was string-identical.
