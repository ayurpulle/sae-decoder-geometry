# Rules fixed in advance: reconstruction curves, a coupled power-matched null, and token identity

Date: 2026-11-27 (drafted 2026-11-26). Final. Written before any run of `experiments/r2_job_couple.py` other than
its toy-scale smoke test on a laptop (`--smoke`: a 512-dimensional covariance from another model, stand-in power
lists, a toy random model; none of its numbers bears on a rule below). The hashes at the end fix the job file; if
it changes afterwards the hash no longer matches and the note must be redone with a new date. Windows, γ, fixed-n scoring (8,192 live
latents, 4 draws) and the SAE recipe (TopK, width 16,384, 9.5M tokens × 3 epochs, 0.5M held out) are those of
every earlier run. The bulk windows are ranks 31–450 and 101–1000. R = real SAEs (three seeds), Z = equal-power
null's SAE, N = power-matched null's SAE (dictionary V1 of `notes/prereg_pmatch.md`).

What is already known, from stored runs and CPU work (`results/r2/pilot_power/fvu_curve_check.json`,
`coupling_precheck.json`). Nothing below was trained for this note.
- Layer 13, k = 40: the remainder N − R is .050 / .038 with 8 active atoms per token, .155 / .130 with 16 and
  .286 / .262 with 32, all at ρ .42–.43 and all inside the calibration tolerance.
- Layer 13, equal-power null with 16 active atoms: FVU minus real's is +.091 at k = 8 and −.021, −.022, −.012 at
  k = 16, 24, 40.
- Layer 0, dictionaries only: with the same Σ and the same capped power list as V1, placing atoms along Σ's
  eigen-directions in order of power gives atom clouds of .425 / .472 (band width w = 0.4 decades of rank) and
  .621 / .739 (w = 0.8), against V1's atoms .860 / .941 and the real SAE's .375 / .623.

## Part 1. Which generator settings reproduce real's reconstruction curve (layer 13)

Why. The calibration matches FVU at k = 40 only, and settings with 8, 16 and 32 active atoms all pass it while
their remainders run from .04 to .29. The FVU at smaller k is a second constraint that has not been measured for
any power-matched null or for any setting but the reference one.

Runs. Layer 13, M = 8,192, SAE seed 0, data seed 0, each at the ρ its setting already has at k = 40
(.43, .43, .42 for L = 8, 16, 32).
- N at L = 8, 16, 32 and k = 8, 16, 24 (9 SAEs). The V1 dictionary is rebuilt with the same generator, seed and
  stopping rule and its atom report compared with the stored one.
- A new setting L = 12: Z and N at k = 40, first run at ρ = .43, calibrated by the rule of `prereg_pmatch.md`
  (accept within .03 of .288, Newton step with slope 0.6, at most three runs each); then N at k = 8, 16, 24 at
  N's accepted ρ (5 SAEs if both match at once).
- Z at L = 8, 12, 32 and k = 8, 16, 24 (9 SAEs). Z at L = 16 is stored at every k.
- If the budget allows, last: N with M = 32,768, L = 16, ρ = .34 at k = 8, 16, 24 (3 SAEs).

Measure. F(k) is the eval FVU. Real: .453, .378, .335, .288 at k = 8, 16, 24, 40 (three-seed means). A null's
F(k) is the mean over the SAE seeds available for that null, setting and k: two for the stored equal-power null
with 16 atoms, three for the power-matched null with 16 atoms at k = 40, one for every run of this job. For a
setting S and null X, the shape difference is
  Δ(k) = [F_X,S(k) − F_X,S(40)] − [F_real(k) − F_real(40)].
The difference is taken relative to k = 40 because the stored settings sit up to .023 from the target there,
inside the calibration tolerance, and that offset is not what is being tested. The plain difference
F_X,S(k) − F_real(k) is reported beside it.

Rule. A setting FITS under null X if |Δ(16)| ≤ .03, |Δ(24)| ≤ .03 and Δ(8) ≤ +.03. The tolerance is the
calibration tolerance. The k = 8 test is one-sided because the real k = 8 SAEs have only 6,219–6,507 live
latents: a healthier real SAE would have a lower FVU, so a null that is harder than real at k = 8 fails, and a
null that is easier cannot be judged. Otherwise the setting DOES NOT FIT.

What is done with the verdicts.
- The layer-13 remainder is quoted as the range of N − R at k = 40 over the settings that FIT under N. The
  equal-power gap Z − R is quoted over the settings that FIT under Z.
- If the reference setting (L = 16) does not fit under N, the paper stops calling .13–.16 the reference
  remainder and says so.
- If no setting fits under N, the paper says that no setting of this family with a fixed mean number of active
  atoms reproduces real's curve, keeps the full range, and names the setting with the smallest max |Δ|.
- γ at k = 8, 16, 24 is recorded for every SAE and reported descriptively only.

Already known under this rule: Z at L = 16 does not fit (Δ(8) = +.103).

Predictions.
- Z: L = 32 does not fit, with Δ(16) ≥ +.05 (probability .85). L = 8 fits (.6). L = 12 fits (.7).
- N: the step where k passes L is smaller than Z's at the same L, i.e. Δ_N(8) < Δ_Z(8) at L = 16 (.75).
  L = 32 does not fit (.7). L = 16 fits (.4). L = 8 fits (.6).
- The remainder at L = 12 lies between those at 8 and 16 in both windows (.85).

## Part 2. A power-matched null with power tied to direction (layer 0)

Question. At layer 0 the power-matched null leaves the largest remainder (N − R = .363 / .292). Its atoms keep
power nearly independent of direction. Does a covariance-exact source with the same power list, but with power
tied to direction, put the real decoder inside the range this family spans?

Dictionaries. Same Σ and same capped target powers as V1 at layer 0. Atoms sorted by power; atom j starts on
Σ's eigen-directions around the index where the cumulative eigenvalue share equals its cumulative power share,
with a Gaussian band of w decades in log rank (seed 777); then V1's alternating iteration to exact covariance
(at most 200 rounds, power tolerance .01), as in `experiments/coupling_precheck.py`. Two dictionaries: w = 0.4
(primary) and w = 0.8. Each rebuilt dictionary's atom cloud must agree with the pre-check within .01 in every
window, or no SAE is trained on that dictionary (the other steps still run).

Runs. Generator as in the reference setting (M = 8,192, L = 16, half-normal values, dense share ρ). ρ is
calibrated to the real FVU (.114, tolerance .03) by the rule of `prereg_pmatch.md`, first run at ρ = .13, Newton
step with the equal-power null's slope at layer 0 (.711), at most three runs. w = 0.4: seeds 1 and 2 at the accepted ρ, so C(0.4) is a three-seed mean. w = 0.8: one seed. Latent
power on 1M fresh samples for seed 0 of each.

Rule. C is the coupled null's SAE γ; R = .375 / .623; N = .738 / .916 (three seeds). Per bulk window:
- BRACKETS if C ≤ R + .05;
- REDUCES if R + .05 < C ≤ R + 0.5 (N − R), i.e. C ≤ .556 / .769;
- NO CHANGE otherwise.
For w = 0.4: BRACKETS if both windows bracket, NO CHANGE if either window is no change, REDUCES otherwise. No
verdict if the FVU is unmatched after three runs or if an SAE has fewer than 8,192 live latents (γ at the full
live count is then reported). w = 0.8 is a dose check and has no verdict.

What a verdict will and will not be taken to mean. BRACKETS: covariance, the real power list and FVU do not
exclude a decoder as flat as the real one at layer 0, so the layer-0 remainder is a property of the null's
coupling and not a lower bound on structure in the data. It does not show that real decoders are flat for this
reason. NO CHANGE: tying power to direction at this strength does not remove the remainder in a trained SAE.

Reported beside the verdict, not part of it: the coupled-null SAE's rank correlation of latent power with
Rayleigh quotient (real .21; coupled atoms .95–1.00) and its top-1% power share (real .11); the two top windows.

Predictions.
- C(0.4): .30–.55 in ranks 31–450 and .40–.62 in ranks 101–1000. Verdict BRACKETS .35, REDUCES .45,
  NO CHANGE .20.
- C(0.4) < C(0.8) < N in both bulk windows (.8).
- The coupled-null SAE's rank correlation of power with Rayleigh quotient is at least .6 (.8), i.e. far above
  real's, so a BRACKETS verdict would not be a mechanism.
- In ranks 4–50 and 11–150 the coupled null's SAE stays steeper than real (.6).

Descriptive extra, no verdict, run last: the same construction on random embeddings (embR, w = 0.4, target FVU
.085, first ρ .12, Newton slope .61 from the equal-power null's two calibration runs on this dataset, one seed). The pre-check already shows the atoms cannot reach the isotropic floor with the
SAE's latent power list (.40 against .19), so this is not a control.

Stop rule. One primary width, chosen here. No other width or construction is run after the results are seen;
both outcomes are reported. A null with dependent sources is left as future work.

## Part 3. How much of the random model's first-block activations is token identity

Why. The ladder's conclusion rests on random embeddings and on block 0 of a random model. If block-0 activations
of a random model are almost a function of the current token, these are one comparison, not two.

Run. 2M tokens of the Pile stream used throughout (BOS dropped), split into halves A and B in stream order.
Three datasets: block 0 of the randomly initialised model (initialised exactly as in the ladder job), block 0 of
trained Gemma-2-2B, and the random embeddings as a check that must return 1 among the tokens whose id has a
class mean. For each, the mean vector of every
token id with at least 5 occurrences in A; other ids get A's global mean.
  share = 1 − Σ_B ‖x − mean_A(id)‖² / Σ_B ‖x − mean_A‖².
Also reported: the fraction of B's tokens whose id has a class mean, and the share among those tokens.

Rule. For the random model's block 0: share ≥ .90, the paper treats random embeddings and random block 0 as one
comparison; share ≤ .50, as two; in between, as overlapping, with the number. The trained model's value is
reported beside it without a rule.

Prediction. Random block 0: between .50 and .90 (.6), at least .90 (.3). The step is not allowed to fail the
job: if the model or tokenizer cannot be loaded, or the token stream has not delivered within 25 minutes, it is
skipped and reported as not run.

## Order, budget and pod

Order, so that a budget cut drops the least important work: Part 1 N runs and L = 12; Part 2 w = 0.4; Part 1 Z
runs; Part 2 w = 0.8; Part 3; embR; M = 32,768. No SAE starts later than 360 minutes into the job. 31–41 SAEs if
nothing is cut (27–35 in Parts 1 and 2, 4–6 in the two extras), expected about 32; at 6–8 minutes each plus dictionary builds and Part 3, about 5 to 5.5 hours.

Pod: one RTX PRO 4500 class GPU (32 GB), secure cloud, no network volume, run through `gpu/run_job.sh` with a
7-hour hard limit and a 20-minute grace period, so the pod stops itself on success, failure or timeout. Price
read on 2026-11-26: $0.72/h, so about $3.6–4.0 and at most $5.04 for the job, plus about $0.2 of setup
before it starts; the price is re-read at launch. Results under `results/r2_cpl/`; no earlier
file is overwritten.

## Hashes

sha256 of the files as they stood when this note became final:
- `experiments/r2_job_couple.py` (the job): 58c970eca7f220f425bc84171f97971c1b346fc27a51220f65dea9fbde65c0de
- `experiments/r2_couple_summary.py` (applies the rules above to the rows): bdb9aad57b7ede75044eb684cba7a7fa55869be9c7be6689fca09b8035c67208
- `experiments/coupling_precheck.py` (coupled dictionaries: `coupled_start`, `make_exact`): 6fd747cd69221ab099d61d8b4ec88ce05e73edcdd6b2cdd6374c10f0ab7486e8
- `experiments/r2_pmatch_gen.py` (unchanged from `prereg_pmatch.md`): 9794b80e6548e79bcee9181f9c8444d2058038f13e691d9585f0ddd43d80aa2a
- `experiments/r2_job_pmatch.py` (imported: V1 dictionary, calibration rule, power check): f9905b2932efc417bbf5976ef7f80d425664edb29304d7f75648d6fed14d2483
- `experiments/r2_job_ladder.py` (imported: random model, random embeddings, activation hooks): df6dd2da349f31aca808c80f49159ca5b7d080eb1be352fd5fe08dd1cc2dcd72
- `train_sae.py` (the SAE trainer and the generator): fb348efb95614cda8e1cdc8b33bfe0d9bf82a2ce2038a42973849afd4aae7548
