# Rules fixed in advance, and the methods behind them

This file goes with the paper *Decoder Spectra of Sparse Autoencoders against Synthetic Nulls* and the blog post about it. Before each experiment I wrote down the rule that would decide its outcome and, in most cases, what I expected to happen. This file lists every such rule and prediction with its outcome, together with the methods the rules rely on. A condensed version comes first and the full record follows.

The same record is Appendix A of the paper. The rules as they were written at the time are in the dated notes in this folder, which are linked below.

**Names.** The dated notes, the code and the stored result files use earlier names for three things: "atom" for a synthetic feature, "power" for a feature variance or a latent variance, and "equal-power" and "power-matched" for the equal-variance and variance-matched nulls. Only the names differ.

## Contents

1. [Condensed version](#condensed-version)
2. [Methods](#methods)
3. [Rules, predictions and outcomes](#rules-predictions-and-outcomes)
4. [Chosen after seeing data](#chosen-after-seeing-data)
5. [How the record can be checked](#how-the-record-can-be-checked)

## Condensed version

### What was measured

- **The statistic.** Take the decoder directions of a sparse autoencoder (SAE), one unit vector per latent, and the eigenvalues of their covariance, sorted from largest to smallest. The slope is the least-squares slope of log eigenvalue on log rank over a fixed window of ranks. Four windows were fixed: ranks 4–50 and 11–150 (the top windows, of which 11–150 is the primary one) and ranks 31–450 and 101–1000 (the bulk windows).
- **γ.** Every slope is reported as a ratio, γ, to the slope of the activations' covariance Σ in the same window. γ = 1 means that the dictionary is as steep as the data it was trained on, and a smaller γ means that it is flatter.
- **SAEs.** TopK SAEs of width 16,384 with k = 40 active latents, trained on residual-stream activations of Gemma-2-2B (9.5M tokens of the Pile, three passes, 0.5M tokens held out), with three seeds at each of eight layers. Each SAE is scored on 8,192 live latents drawn at random, averaged over four draws.
- **Nulls.** Synthetic data with covariance exactly Σ and random directions: 8,192 synthetic features, about 16 active per sample, plus a share ρ of dense Gaussian noise. ρ is raised until the SAE trained on the null reconstructs as well as the real one. In the equal-variance null every synthetic feature has the same variance. In the variance-matched null the synthetic features take the real SAE's distribution of latent variances.
- **Three numbers.** R, Z and N are the bulk γ of the real SAE, of the equal-variance null's SAE and of the variance-matched null's SAE. The gap is Z − R, and the remainder is N − R.
- **Rare latents.** A latent is rare if it fires on fewer than 0.01% of 1M tokens. A comparison "without rare latents" leaves them out of every SAE and scores 4,096 of the rows that are left.

### The rules, and how they turned out

| Experiment | Rule fixed beforehand | Expected | Outcome |
|---|---|---|---|
| Every comparison | A conclusion counts if it holds in the primary window and two others | – | applied throughout |
| Calibrating a null | Raise the dense share until the null SAE's reconstruction error (FVU) is within 0.03 of the real SAE's | – | all eight layers matched, within 0.02 |
| Equal-variance null under other generator settings | The bulk gap is at least 0.15 at every matched setting | robust | partial: the smallest gap is 0.137 |
| Variance-matched null | A bulk window is closed if N ends within 0.10 of R, partial if at least 30% of the gap closes, and open otherwise. "Explains" if both windows close, "does not explain" if either is open, "partly explains" otherwise | partly overall, with layer 13 not explained and layer 0 partly | partly overall, but the layers came out the other way round: layer 13 partly, layer 0 not |
| Without a trained model (the ladder) | The remainder persists if it is at least 0.70 of the trained remainder in both bulk windows, is absent if it is below 0.10 in both, and is partial otherwise | uninformative or partial for the embeddings; persists after block 0 | persists in both |
| Reconstruction curves at layer 13 | A setting fits if its FVU curve, taken relative to k = 40, is within 0.03 of the real curve at k = 16 and 24 and at most 0.03 above it at k = 8 | 8 active synthetic features would fit and 32 would not | the reverse for the variance-matched null (32 fits, 8 does not); no equal-variance setting fits |
| Coupled null at layer 0 | Bracketed if its SAE ends at most 0.05 above real in both bulk windows; no change if in either window it ends more than half of the way from real to the variance-matched null; reduced otherwise | reduced | no change |
| Rare latents left out, layers 13 and 0 | Rare latents account for a gap or remainder if at most half of it is left in both bulk windows, do not if at least 80% is left in both, and partly otherwise | do not, at both layers | partly at layer 13; do not at layer 0 |
| Rare latents left out, all eight layers | The finding survives if real is still flatter by at least 0.05 in both bulk windows at seven or eight layers | survives in one window only | survives |
| Rare latents left out, without a trained model | The conclusion stands if both comparisons still persist | stands | stands |
| Feature variance in real SAEs | A head-and-body structure is present at a layer if three thresholds are met (given below); a verdict across layers needs four layers | supported | insufficient: present at one of the two layers that could be retrained |
| SAE quality | γ predicts a quality metric only if it passes a corrected test in the primary window, with the same sign in two other windows | – | no evidence |

Many of the predictions failed. For the variance-matched null the overall prediction held only because both per-layer predictions were reversed. For the reconstruction curves, the coupled null and token identity, four of fourteen predictions held. For the first run without rare latents, five predictions held and three failed. The two later runs without rare latents went better. Besides the main outcome, seven of nine predictions held in one and thirteen of fourteen in the other, although in the first of these the main outcome itself had been given a probability of only 0.3.

## Methods

### Data and activations

Activations are the residual stream of Gemma-2-2B after each block, on the uncopyrighted subset of the Pile, with a context of 1,024 tokens and the beginning-of-sequence position dropped. For the SAEs trained here, 10M tokens were cached per layer and the last 0.5M held out for evaluation. The mean μ and the covariance Σ used for both nulls, and for γ of these SAEs, come from this cache. The analysis of Gemma Scope SAEs uses Σ from 1M tokens.

### The spectrum, the windows and γ

An SAE with n latents has unit-norm decoder rows, one direction per latent. The spectrum is the set of eigenvalues of the rows' centred covariance, sorted from largest to smallest, and the slope is the least-squares slope of log₁₀ eigenvalue on log₁₀ rank over a window of ranks.

The windows are stored in the code as 0-based slices of the sorted eigenvalues: `(3, 50)`, `(10, 150)`, `(30, 450)` and `(100, 1000)` are ranks 4–50, 11–150, 31–450 and 101–1000. The windows were not tuned. For other models each bound is scaled by d/2,304, which keeps the windows at the same fraction of the model dimension: for GPT-2 small (d = 768) they are ranks 2–17, 4–50 (primary), 11–150 and 34–333, and for Gemma-2-9b (d = 3,584) they are ranks 6–78, 17–233 (primary), 48–700 and 157–1556.

γ is the decoder slope divided by the slope of Σ in the same window, where Σ is the raw centred covariance of the residual-stream activations.

### SAEs

The SAEs trained here are TopK SAEs with an auxiliary TopK loss on dead latents (k_aux = 512, coefficient 1/32; a latent is dead after 2M tokens without firing). Decoder rows have unit norm, with the parallel component of the gradient removed. Training uses Adam with learning rate 2 × 10⁻⁴ × √(16384/n) for width n, linear decay over the last 20% of steps, and batches of 4,096 tokens. Inputs are scaled so that E‖x‖² = d, with the same constant for every condition.

Width is 16,384. Real data are 9.5M tokens seen three times, and null samples are drawn fresh for every batch (28.5M distinct samples). FVU, the fraction of variance unexplained, is measured on the 0.5M held-out tokens. Real SAEs at k = 40 have three seeds at each of eight layers of Gemma-2-2B (0, 3, 6, 9, 13, 17, 21 and 24).

### Scoring on a fixed number of rows

The measured slope depends on how many rows it is computed from, so every SAE trained here is scored on 8,192 live latents (latents that fire on the held-out tokens), drawn four times at random (seed 100k + s for SAE seed s), with the slopes averaged. Where fewer than 8,192 latents are live, all of them are used and the point is marked. Gemma Scope SAEs are scored on all rows, to match the protocol of the paper that first reported the power law.

Equalising the number of rows does not remove the error. A Gaussian cloud of 8,192 points whose covariance is exactly Σ, for which the true value is γ = 1, reads 0.96 in ranks 11–150 and 31–450, and 1.08 in ranks 101–1000.

### The two nulls

**Equal-variance null.** Each sample is

x = μ + √(1 − ρ) (s − E s) A + √ρ g, with g drawn from N(0, Σ).

The M = 8,192 rows of A = R Σ^½ are the synthetic features, where R is a random M × d matrix with orthonormal columns, so AᵀA = Σ. The code s is sparse with independent entries, on average L = 16 of them nonzero per token. Nonzero values are half-normal and scaled so that each entry of s has unit variance. The covariance of x is Σ for every ρ, and every synthetic feature has the same expected variance.

**Calibration.** At ρ = 0 an SAE reconstructs these samples almost perfectly, far better than it reconstructs real activations. The dense share ρ is therefore raised at each layer until the null SAE's FVU is within 0.03 of the real SAE's. (M, L) = (8192, 16) with this dense share is the reference setting. ρ runs from 0.13 at layer 0 to 0.43 at layer 13.

**Variance-matched null.** Only A changes. The target variances are the M evenly spaced quantiles of the latent variances π_i = E[a_i²] ‖w_i‖² of the seed-0 real SAE at the same layer, measured on 1M tokens and scaled to sum to tr Σ. By the Schur–Horn theorem a list of variances is reachable with AᵀA = Σ only if it is majorised by the eigenvalues of Σ, so where the head of the distribution violates the bound it is capped just inside it (this moved 4.0% of the variance at layer 13 and none at layer 0). Directions start as in the equal-variance null. The construction then alternates two steps: the least linear change that restores AᵀA = Σ (the Gaussian optimal-transport map), and a rescaling of each synthetic feature towards the target variance of its current rank. The covariance is exact to a relative error of at most 1.5 × 10⁻¹². No real decoder direction enters; the only input from a real SAE is its list of variances.

**Coupled null.** This has the same Σ and the same list of variances as the variance-matched null at layer 0, but ties variance to direction. Synthetic features are sorted by variance, and each one starts on the eigen-directions of Σ around the index where the cumulative eigenvalue share equals its cumulative variance share, within a Gaussian band of w decades in log rank. The same alternating construction then restores the exact covariance. The width w = 0.4 is the primary setting and w = 0.8 is a check on the dose.

### Rare latents

Latents are put in three classes by firing rate on 1M tokens: rare (fewer than 0.01% of tokens), frequent (more than 1%) and between. Three pools are scored, all within the latents that are live on the evaluation split: all of them, the firing latents (all without the rare ones) and the body (the firing latents without the frequent ones). Each pool is scored on 4,096 rows, the mean of four draws. It is 4,096 and not 8,192 because the layer-13 variance-matched null's SAE was expected to keep only about 6,000 latents that are not rare. Earlier runs had saved only decoder covariances, so seed-0 SAEs were retrained to keep their decoder rows.

### Without a trained model

The three-way comparison is repeated on four datasets of 10M Pile tokens each:

- **embT:** the trained Gemma-2-2B input embedding of each token, with no transformer block.
- **embR:** the same with an i.i.d. Gaussian embedding matrix of equal overall RMS.
- **randL0 and randL13:** the residual stream after blocks 0 and 13 of a Gemma-2-2B with every weight at its default random initialisation.

Each dataset gets its own Σ, three real SAEs, an equal-variance null with two SAE seeds and a variance-matched null built from its own seed-0 real SAE's latent variances. Both nulls are calibrated to the real FVU by the rule above.

### Other SAEs and models

- **Gemma Scope.** Decoder rows of the 288 `gemma-scope-2b-pt-res` SAEs (all 26 layers at widths 16k and 65k, plus layer 12 at 32k, 131k, 262k, 524k and 1M), all rows, unit norm. L₀ was measured on 1M tokens for the 22 of the 28 layer-12 SAEs whose encoder was available. Layer profiles at a matched L₀ interpolate each layer's slope linearly in log L₀ between the two SAEs that bracket the target.
- **Gemma-2-9b.** 96 `gemma-scope-9b-pt-res` 16k SAEs: every available L₀ at layers 9, 20 and 31, and the L₀ nearest 40 and 70 elsewhere, with Σ from 1M Pile tokens.
- **GPT-2 small.** The residual stream after all 12 blocks, 10M Pile tokens per layer cached as for Gemma, and the same SAE recipe at width 16,384: one seed per layer at k = 32 (two at layer 6), and two seeds at layer 6 with k of 8, 16, 32, 64 and 128.
- **Whitened SAEs.** At layer 12 the inputs are x_w = (Σ + εI)^(−½) (x − μ), with ε equal to 10⁻³ times the mean eigenvalue of Σ. Decoder rows are mapped back to activation space and scored against Σ like every other SAE.

### The quality analysis

Three samples: (A) 52 Gemma Scope residual SAEs with public SAEBench results; (B) the 42 SAEs of SAEBench's width-4,096 suite on Gemma-2-2B layer 12; (C) 51 of the real-data TopK SAEs trained here. The plan covers seven SAEBench metrics. Model 1 regresses the metric on layer fixed effects, log₂ L₀, (log₂ L₀)² and log₂ width; Model 2 adds FVU and is the decision model for the five metrics other than reconstruction. The effect size is the partial correlation of γ with the metric. Intervals come from a two-stage cluster bootstrap (2,000 replicates) and p-values from 10,000 within-cluster permutations, with a Holm correction over 7 metrics × 4 windows per sample.

## Rules, predictions and outcomes

In the tables below, "prediction" is what I expected when an expectation was stated, with its probability in brackets where one was given, and "–" marks a reading for which none was stated. "Outcome" is the result under the rule. "Record" says where the rule was fixed:

- **pre-specified:** the rule was written into the job file before the run, but no hash was taken at the time, so it cannot be checked independently.
- **job hash:** the hash of the job file that holds the rule is recorded in the run's result rows.
- **note and hash:** the rule and the predictions are in a dated note, and the hash of the job file given in the note is recorded in the run's result rows or status file.

### 1. Rules that apply throughout

| Rule | Record | Prediction | Outcome |
|---|---|---|---|
| Four windows; a conclusion counts if it holds in the primary window and two others | pre-specified | – | applied throughout |
| Dense share ρ raised until the null SAE's FVU is within 0.03 of real | pre-specified | – | all 8 layers matched (within 0.02) |

### 2. The Gaussian null and other early controls

These readings compare real SAEs with SAEs trained on dense Gaussian samples of covariance Σ, and were fixed before their runs.

- **Reading (i).** The Gaussian null's γ declines with k as steadily as real's over k = 16 to 128: in each window, and in both γ and raw slope, the null's change per doubling must keep real's sign under every leave-one-k-out refit and be at least 0.75 of real's.
- **Reading (ii).** With D the null's raw slope minus the real one at a layer, the profile peaks at the middle layers if D is largest at an interior layer (6, 9, 13 or 17) and exceeds D at each end layer (0, 3, 21 and 24) by more than twice their combined seed standard error.
- **Reading (iii).** Decoders of SAEs trained on whitened inputs are isotropic in a window if, mapped back, their γ is within 0.05 of an isotropic reference at k = 16, 40 and 128, and are not if it differs by more than 0.05 and two standard errors at all three.
- **Reading (iv).** Data resynthesised from the second moments of a trained dictionary keep the decline of γ with k.
- **Reading (v).** The three signatures that separate real SAEs from the Gaussian null's (a flatter bulk, a top-window profile that peaks at the middle layers, and the decline of γ with k) also separate real SAEs from the equal-variance null's.
- **GPT-2 small.** R1: real is flatter than the Gaussian null in both bulk windows at every layer by more than two standard errors. R2: the range of the top-window D across layers is above max(0.05, 2 se). R3: the test of reading (i).
- **Gemma-2-9b.** (a) The slope rises with L₀; (b) the top window is steeper at the middle layers; (c) γ < 1.

| Rule or reading | Record | Prediction | Outcome |
|---|---|---|---|
| (i) Gaussian-null γ declines with k as steadily as real | pre-specified | – | contradicted in 3 of 4 windows |
| (ii) Real-minus-Gaussian difference in the top windows peaks at the middle layers | pre-specified | – | supported in both top windows |
| (iii) Whitened-input decoders are isotropic when mapped back | pre-specified | – | contradicted in all 4 windows |
| (iv) Resynthesis: second moments keep the decline with k | pre-specified | – | mixed (retains 0.53–0.79) |
| (v) The equal-variance null separates from real as the Gaussian null does | pre-specified | – | contradicted |
| GPT-2, Gaussian null: R1 bulk, R2 profile, R3 the k test as on Gemma | pre-specified | R3 as on Gemma | R1 partial, R2 holds, R3 fails |
| Gemma-2-9b: (a) L₀ law, (b) steeper at the middle layers, (c) γ < 1 | pre-specified | all hold | all hold under the window rule; (a) and (c) partial in ranks 101–1000 (for (c), one γ of 1.02 among 92) |

R1 is partial because it holds in every point estimate but its margin cannot be tested with one seed per layer.

### 3. Generator settings, the GPT-2 null and feature variance

These three steps share one job file, whose hash every one of the 40 result rows records. The shared code changed during the run: 38 rows record one hash of it and the two real feature-variance rows another. The job file, and with it the rules, is the same in all rows.

- **Generator settings.** The equal-variance bulk gap is at least 0.15 at every FVU-matched setting.
- **GPT-2 equal-variance null.** Separate readings for the bulk, the primary window and the top windows. The prediction was that the bulk gap would clear 0.15 at 90% or more of layers in both bulk windows.
- **Feature variance.** A head-and-body structure is present at a layer if the variance-weighted decoder cloud has bulk γ within 0.25 of 1 and at least 0.15 above the unweighted cloud's, and if the latents outside the top 1% by variance have a median Rayleigh quotient wᵀΣw / (tr Σ / d) below 10^0.5. The rule asked for four real layers before giving a verdict across layers.

| Rule | Record | Prediction | Outcome |
|---|---|---|---|
| Generator settings: bulk gap ≥ 0.15 at every matched setting | job hash | robust | partial (smallest gap 0.137) |
| GPT-2 equal-variance null: bulk, primary, top | job hash | bulk replicates | bulk partial, primary replicates, top fails |
| Feature variance: head-and-body structure on real SAEs | job hash | supported | insufficient (present at 1 of 2 real layers) |

On GPT-2 the bulk gap missed 0.15 at three layers in one window. The feature-variance rule needed real SAEs retrained at four layers. A first attempt to retrain all eight stopped when the new activation caches (46 GB per layer) exceeded the run's storage, and only layers 13 and 0, which the variance-matched null needed, were then retrained.

### 4. The variance-matched null

Note: [`prereg_pmatch.md`](prereg_pmatch.md), dated 13 November 2026. It holds the question, the construction, five settings, the decision rule and the predictions. Besides the job file and the rule code it hashes the generator and the SAE trainer.

**Rule.** With f = (Z − N)/(Z − R) the fraction of the gap that closes, each bulk window gets one class:

- closed: |N − R| ≤ 0.10;
- overshoot: N < R − 0.10;
- partial: f ≥ 0.30, and the window is neither closed nor overshoot;
- open: anything else.

Per setting, unequal variance *explains* the bulk gap if both bulk windows are closed, *partly explains* it if no window is open but the two are not both closed, and *does not explain* it if at least one window is open. The headline answer comes from the reference setting at layers 13 and 0: if both layers give the same verdict that is the answer, and if they disagree the answer is "partly". For the other settings at layer 13 the result is "same" if they give the reference verdict and "differs" otherwise. A second dictionary draw more than 0.05 from the first in either bulk window means the 0.10 margin is too narrow for the noise between draws.

The margins were explained in the note: the spread between seeds at a fixed generator was at most 0.011 and the smallest gap to be explained was 0.293, so 0.10 is a third of that gap and 0.30 is three times what seed noise could fake.

| Rule | Record | Prediction | Outcome |
|---|---|---|---|
| Variance-matched null, overall verdict | note and hashes | partly | partly |
| Per layer | note and hashes | layer 13 does not, layer 0 partly | layer 13 partly, layer 0 does not |
| Other numbers of active synthetic features (L) at layer 13 | note and hashes | same as L = 16 | differs (L = 8 explains, L = 32 partly) |
| Second dictionary within 0.05 | note and hashes | within | within (0.004) |

I expected the dense share at layer 13 (ρ = 0.43) to undo most of the flattening built into the synthetic features. It undid less than that, and the per-layer verdicts came out the other way round. The overall prediction held only because both per-layer predictions were reversed; the note gave it a probability of 0.45, the same as "does not explain".

### 5. More seeds, and 32,768 synthetic features

Note: [`prereg_ladder.md`](prereg_ladder.md), Parts 1 and 2, dated 19 November 2026. It keeps the decision rule of the first note and covers seeds 1 and 2 in the two reference settings, and the setting with 32,768 synthetic features with its three seeds and two further seeds of its equal-variance comparator.

| Rule | Record | Prediction | Outcome |
|---|---|---|---|
| 32,768 synthetic features, verdict | note and hash | explains (0.55) | explains (at ρ = 0.34, not 0) |
| Closed fraction 40–80% in both windows | note and hash | 40–80% | held (65%, 43%) |
| Null SAE's top-1% share of latent variance below 0.45 | note and hash | below 0.45 | failed (0.51–0.53; real 0.35) |
| Three seeds: standard deviation of N at most 0.015 | note and hash | ≤ 0.015 | held (0.0005–0.004) |
| Reference verdicts unchanged | note and hash | unchanged | unchanged (layer 13 partly, layer 0 does not) |
| Closed fractions move less than 5 points | note and hash | < 5 | held (at most 0.6) |

The prediction about the top-1% share was meant to test a run without a dense share, and the run needed one (ρ = 0.34) to reach the real FVU.

The note was last edited five minutes after this run had started, while its first SAE was training and before any SAE had finished or been scored. That edit added the hashes of the two ladder job files, which had not yet run, and left Parts 1 and 2 as they were. The note was not under version control at the time, so the repository cannot confirm this.

### 6. Without a trained model (the ladder)

Note: [`prereg_ladder.md`](prereg_ladder.md), Part 3. Its two hashes, of the job file and of the script that applies the rule, were added a day before the run.

**Rule,** for each random dataset against its trained counterpart (embR against embT; randL0 and randL13 against trained layers 0 and 13):

- uninformative, if the trained counterpart's remainder is below 0.10 in either bulk window, or a needed null is missing or not FVU-matched;
- absent, if the remainder is below 0.10 in both bulk windows;
- persists, if the remainder is at least 0.70 of the trained remainder in both bulk windows;
- partial, otherwise.

**Stop rules and known weak points,** written in the note: a real SAE with fewer than 8,192 live latents is scored on all of them and its dataset's verdict is reported as provisional; real SAEs at k = 4 and 16 are trained on both embedding datasets and reported descriptively, because an SAE may reconstruct embeddings almost exactly; the top eigenvalue shares and the participation ratio of each Σ are logged; and the 0.70 line is a choice made for the note.

| Rule | Record | Prediction | Outcome |
|---|---|---|---|
| embR: raw decoder slope in ranks 31–450 flatter than −0.15 | note and hash | flatter | failed (−0.168) |
| embR against embT | note and hash | uninformative or partial | failed (persists; trained remainder 0.37, 0.26) |
| randL0 against trained layer 0 | note and hash | persists (0.55) | held (ratios 1.53, 1.32) |
| randL13 against trained layer 13 | note and hash | partial or absent (0.60) | failed under the rule (persists); degenerate in practice |
| A dataset fails a stop rule or is uninformative | note and hash | yes (0.7) | failed (none; only the descriptive k = 4 SAE was short) |

The first prediction failed narrowly, although γ is small there (0.19) and the equal-variance gap large (0.67), as its reasoning expected. Reading the randL13 comparison as uninformative in practice was done after seeing the data and is not the rule's verdict. The only SAE with fewer than 8,192 live latents was the descriptive k = 4 SAE on the trained embeddings (7,215 live), which enters no verdict.

A first attempt at this run stopped while collecting the first dataset, when a guard against an idle GPU fired; it trained no SAE and wrote no row. At the end of the run that produced the results, the rule script ran on the training machine without the trained reference rows and returned "uninformative (trained rung missing)" for the two block comparisons, as it is written to do. The reported verdicts are from the same, unchanged script run with those rows.

### 7. Reconstruction curves, the coupled null and token identity

Note: [`prereg_coupled_fvuk.md`](prereg_coupled_fvuk.md), dated 27 November 2026. It also holds a stop rule under which no other width or construction is run once the results are seen, and it hashes the code that builds the coupled dictionaries.

**Shape rule for the FVU curves (layer 13).** For a setting and a null, Δ(k) is the null's rise in FVU from k = 40 to k, minus the real SAE's rise. A setting fits if |Δ(16)| ≤ 0.03, |Δ(24)| ≤ 0.03 and Δ(8) ≤ +0.03, and does not fit otherwise. The k = 8 test is one-sided because the real k = 8 SAEs have many dead latents, so a null that is easier than real there cannot be judged.

**Coupled null (layer 0, w = 0.4).** With C the coupled null's SAE γ, a bulk window brackets if C ≤ R + 0.05, reduces if C is above that but no more than half of the way from R to N, and is no change otherwise. The verdict is *bracketed* if both windows bracket, *no change* if either window is no change, and *reduced* otherwise.

**Token identity.** The share of the variance of the random model's block-0 activations that a token's mean activation explains decides whether random embeddings and random block 0 count as one comparison (share ≥ 0.90), as two (share ≤ 0.50) or as overlapping (in between).

| Rule | Record | Prediction | Outcome |
|---|---|---|---|
| FVU curve shape, variance-matched null with L = 8 / 12 / 16 / 32 | note and hash | fits (0.6) / – / fits (0.4) / does not (0.7) | does not / fits / fits / fits; 32,768 synthetic features fits |
| Equal-variance null with L = 8 / 12 / 32 | note and hash | fits (0.6) / fits (0.7) / does not (0.85) | none fits (L = 16 was known not to) |
| Remainder at L = 12 between those at 8 and 16 | note and hash | between (0.85) | held (0.11, 0.09) |
| Coupled null at layer 0, w = 0.4: bracketed, reduced or no change | note and hash | reduced (0.45) | no change (0.78, 0.79; real 0.38, 0.62) |
| SAE flatter at w = 0.4 than at 0.8, and at 0.8 than the variance-matched null's | note and hash | yes (0.8) | failed in ranks 31–450 |
| SAE latents: rank correlation of variance with direction ≥ 0.6 | note and hash | yes (0.8) | failed (−0.54) |
| Token-identity share of random block 0: one comparison at ≥ 0.90, two at ≤ 0.50 | note and hash | 0.50–0.90 (0.6) | two (0.47; 0.54 among tokens with a class mean) |

Other predictions in the note:

- The equal-variance null with 32 active synthetic features would miss with Δ(16) ≥ 0.05 (0.85): held (+0.144). The misses at 8 and at 12 were by 0.003 and 0.004.
- The variance-matched null with 8 active synthetic features missed by 0.004, and the one with 32 fits more closely than any other setting.
- A smaller Δ(8) for the variance-matched null than for the equal-variance one at 16 synthetic features (0.75): held (−0.048 against +0.103).
- The coupled null's SAE γ would be 0.30–0.55 and 0.40–0.62 at w = 0.4: observed 0.78 and 0.79. The verdicts had probabilities of 0.35 (bracketed), 0.45 (reduced) and 0.20 (no change, the outcome).
- The coupled null's SAE would stay steeper than real in the top windows (0.6): held (0.39 and 0.76 against 0.32 and 0.30).
- A token-identity share of 0.90 or more had a probability of 0.3.

Of these fourteen predictions four held.

Known when the note was written, as it says: the synthetic-feature clouds of the coupled dictionaries, and the FVU curve of the equal-variance null in the reference setting, under which that setting already failed the shape rule. The variance-matched null's SAEs already had a rank correlation of −0.43 to −0.55 in stored rows that were not consulted when writing the note. All 31 SAEs trained and were scored without error, and every calibration matched at its first run. The four variance-matched SAEs at k = 8 with 8,192 synthetic features have only 3,631–5,367 live latents; their FVU enters the rule and their γ is not used.

### 8. Rare latents left out, layers 13 and 0

Note: [`prereg_rare_rows.md`](prereg_rare_rows.md), written 27 November 2026. It fixes the three classes of latents and their thresholds (which had been chosen earlier from stored firing rates), the pools and the 4,096 rows.

**Rule,** per layer, for the remainder on the firing latents against the remainder on all live latents, in the two bulk windows: rare latents *account for* it if at most half is left in both windows, *do not* if at least 80% is left in both, and *partly* otherwise. The same rule is read for the gap as a secondary result.

**Conditions for a verdict:** each retrained SAE reproduces its stored score within 0.03 in both bulk windows, and each pool has at least 4,096 latents.

| Rule | Record | Prediction | Outcome |
|---|---|---|---|
| Remainder with rare latents left out, layer 13 | note and hash | do not (0.50) | partly (0.96 and −0.65 of it left) |
| Layer 0 | note and hash | do not (0.65) | do not (1.04 and 0.88 left) |
| The same rule for the equal-variance gap (secondary) | note and hash | – | account at layer 13 (0.32, −0.10); partly at layer 0 (0.92, 0.75) |

Of the note's predictions five held and three failed. The outcome at layer 13 (partly) had been given a probability of 0.25. The other predictions:

- The equal-variance null's SAE without its rare latents would read within 0.05 of its own synthetic features (0.5): failed; it reads 0.23 and 0.08 below them at layer 13.
- Its γ in ranks 101–1000 at layer 13 would fall by at least 0.05 (0.6): held; it fell by 0.24.
- The real SAE would move by less than 0.03 at both layers (0.7 and 0.99): held; it moved by at most 0.028 and 0.001.
- At least 7,500 latents of each equal-variance SAE would match a synthetic feature at a cosine of 0.9 (0.7): failed (292 and 4,050; at a cosine of 0.7 the counts are 8,091 and 9,481).
- Fewer than 5,500 latents of the layer-13 variance-matched SAE would do so (0.6): held (3,890).

Known when the note was written: the class sizes and variance shares of the stored SAEs, and the γ of the equal-variance dictionary's own synthetic features at 4,096 rows. No decoder row of any of these SAEs had been seen. All seven SAEs trained and were scored without error, and both conditions were met at both layers.

### 9. Rare latents left out, the other six layers

Note: [`prereg_rare_rows_layers.md`](prereg_rare_rows_layers.md), written 28 November 2026. It takes the classes, thresholds, pools, 4,096 rows and scoring code of the previous note unchanged, and rescoring covers the equal-variance gap at layers 3, 6, 9, 17, 21 and 24.

**Reading of the eight layers together.** The statement that real decoders are flatter than the null's *survives* if, with rare latents left out, real is flatter than the null by at least 0.05 in both bulk windows at seven or eight layers. It *survives in one window* if that holds in one window at seven or eight layers and in both at fewer than seven. It *does not survive* otherwise.

| Rule | Record | Prediction | Outcome |
|---|---|---|---|
| The rule of section 8 for the equal-variance gap, six more layers | note and hash | partly at four or more (0.6); account at two or fewer (0.7) | partly at layers 3, 6, 21, 24; account at 9, 17 |
| Eight layers: real flatter by ≥ 0.05 in both bulk windows at seven or eight | note and hash | in one window (0.5); survives (0.3) | survives (8 of 8 and 7 of 8; layer 13 fails ranks 101–1000) |
| Layers 21 and 24 keep a gap ≥ 0.30 in ranks 31–450 | note and hash | yes (0.7) | failed (0.26, 0.29) |

Of the nine other predictions seven held: "partly" at four or more of the six layers (0.6; four), "account" at no more than two (0.7; two), "do not" at none (0.75), real flatter by at least 0.05 without rare latents in ranks 31–450 at all six (0.85) and in ranks 101–1000 at four or more (0.6; all six), the null's SAE lower without its rare latents in both windows at every layer (0.85), and a rare share of at most 20% in every real SAE (0.7; 3.9–13.7%). Two failed: the rare share of every null SAE was expected to lie between 28% and 40% (0.7) and is 38.7–40.1%, 0.05 points above the range at layer 9; and the gap at layers 21 and 24, in the table.

Known when the note was written: the results of the first run, under which layer 13 already failed ranks 101–1000, so that "survives" needed all six new layers to pass in both windows; the stored standard scores at the six layers; and the live counts of the null SAEs at their calibrated share and at ρ = 0. No decoder row and no firing rate of an SAE at these layers had been seen. All twelve SAEs trained and were scored without error, and both conditions were met at every layer.

### 10. Rare latents left out, without a trained model and in the coupled null

Note: [`prereg_rare_rows_ladder.md`](prereg_rare_rows_ladder.md), written 28 November 2026. It takes the classes, thresholds, pools, 4,096 rows and scoring code of section 8 unchanged, and covers embT, embR, randL0 and the coupled null.

**Rules.** The three-way rule of section 8 for each dataset's remainder; the ladder's own rule (section 6) applied to the remainders without rare latents; and a reading of the two comparisons together, under which the statement that a remainder of this size needs no trained model *stands* if both comparisons persist, *stands on one* if exactly one does, and *does not stand* otherwise. The coupled null's rule (section 7) is applied on the same pools. There are three conditions for a verdict: the two of section 8, and that the weights behind the recollected tokens have the stored hashes.

| Rule | Record | Prediction | Outcome |
|---|---|---|---|
| The remainder rule on embR / randL0 / embT | note and hash | do not (0.6) / partly (0.55) / do not (0.55) | do not (0.94, 0.88 left) / partly (0.99, 0.66) / do not (1.10, 1.05) |
| The ladder's rule on those remainders: embR against embT; randL0 against trained layer 0 | note and hash | persists (0.75); persists (0.7) | persists (1.12, 1.24); persists (1.45, 1.07) |
| The statement stands if both persist | note and hash | stands (0.55) | stands |
| Coupled null at layer 0 without rare latents | note and hash | no change (0.8) | no change (0.73, 0.79; real 0.41, 0.78) |
| Rare share of each variance-matched null's SAE within 25–48% | note and hash | yes (0.8) | failed (embT 18%; embR and randL0 39%) |

Of the fourteen other predictions thirteen held, among them: randL0's variance-matched null fell by at least 0.05 in ranks 101–1000 (0.75; it fell by 0.11), embR's moved by less than 0.05 in both windows (0.6; 0.03 and 0.04), no real SAE moved by 0.03 (0.9; at most 0.001), the coupled null's γ moved by less than 0.08 (0.7; 0.01 and 0.07), all ten SAEs reproduced their stored scores within 0.03 (0.85; at most 0.014), the weights matched (0.9), and the equal-variance null's SAE on embT has at least 4,096 latents that are not rare (0.7; 9,012). The one failure is the rare share in the table. That prediction was made from stored shares of 34–46% among latents that fired during a pass over the training data, and the pool scored here is the latents that fire on the evaluation split.

Known when the note was written: the first two rescoring runs, the stored standard scores and firing rates of the ladder SAEs, and the synthetic-feature clouds of the three variance-matched dictionaries. No decoder row of these ten SAEs and no firing rate of the three equal-variance nulls' SAEs had been seen. All ten SAEs trained and were scored without error, and every condition was met.

### 11. SAE quality

Note: [`prereg_quality.md`](prereg_quality.md). By my working record its hash was taken on 13 November 2026, and the note's file time is earlier than the analysis script's. The hash and that record are not in the note itself and the analysis code was not hashed, so for this analysis the hash shows only that the note is unchanged since that record.

**Rule.** γ "predicts" a metric if the primary-window test is Holm-significant, the sign agrees in at least two other windows and in every leave-one-cluster-out refit, and |r| ≥ 0.3. A practical claim needs such a metric outside reconstruction that also has the same sign at p < 0.05 in the other sample.

| Rule | Record | Prediction | Outcome |
|---|---|---|---|
| γ predicts a metric beyond L₀, FVU, layer and width | note | – | one pass, not robust; no evidence |

Two corrections were made after the first run: whitened-input runs were removed from sample C, as the plan's "real-data SAEs" requires, and sample B uses SAEBench's newer absorption field because the older one is absent from that release.

## Chosen after seeing data

Seven comparisons in the paper were not fixed in advance and are presented descriptively:

1. the ±0.06 margin used to describe the difference in the primary window;
2. the reading of the absolute bulk gap under the equal-variance null;
3. the k = 16 to 128 range in the resynthesis control;
4. the autointerp association in the quality analysis;
5. the relation between a setting's fit to the real FVU curve and its remainder;
6. the analysis of the dense share from stored runs, with its firing-rate thresholds;
7. the further checks on the three runs without rare latents (8,192 rows, other thresholds, cosines with synthetic features, the nearer of the two nulls on the datasets without a trained model, and the relation of the null's movement to ρ across layers).

## How the record can be checked

For nine runs or analyses part of the record can be checked against hashes. The rules of the other runs were written into their job files before the runs, but no hash was taken at the time.

All dates and times in this file are my own records (file times or entries in my working notes). None of the notes carries an external timestamp, so the hashes show that files have not changed since they were recorded, not when they were written. Unless stated otherwise, three things hold for each run with a note: the note's file time precedes the start of the run, the job hash recorded in the run's result rows or status file equals the one in its note, and the hash of the script that applies the rule is recorded in the note only.

Full hashes (sha256):

- **Variance-matched null.** Job `f9905b2932efc417bbf5976ef7f80d425664edb29304d7f75648d6fed14d2483`; generator `9794b80e6548e79bcee9181f9c8444d2058038f13e691d9585f0ddd43d80aa2a`; SAE trainer `fb348efb95614cda8e1cdc8b33bfe0d9bf82a2ce2038a42973849afd4aae7548`; code applying the rule `bb67a086d0b6451495572a4537165a4fb5e43d3309df1ed5a71dabb700e3d043` (in the note only).
- **Variance-matched null, seeds and 32,768 synthetic features.** Job `8703fb0638d1e6b1199cd9df09bb8ea3a2233cf4501c6fed5124a834423e4b7f`, recorded in all ten result rows.
- **Quality analysis plan.** `8b2c50312323a63b06cbd4cb5d66d9f7cae236cd51ef017c94d1aaf182d24e53` (in my working record only).
- **Generator settings, GPT-2 null and feature variance.** Job file `004abb481ff7a67161eacd563215b15d9e919d3341eb6dca9e2ebdf3f65b8fdb`, recorded in all 40 result rows.
- **Ladder.** Job `df6dd2da349f31aca808c80f49159ca5b7d080eb1be352fd5fe08dd1cc2dcd72`, recorded in all 36 result rows; code applying the rule `e4affde34d59df204dab5aeca1736504069e6a2d797406e8b7793c8e625c2594` (in the note only).
- **Reconstruction curves, coupled null and token identity.** Job `58c970eca7f220f425bc84171f97971c1b346fc27a51220f65dea9fbde65c0de`, recorded in all 31 result rows; code applying the rules `bdb9aad57b7ede75044eb684cba7a7fa55869be9c7be6689fca09b8035c67208` and code building the coupled dictionaries `6fd747cd69221ab099d61d8b4ec88ce05e73edcdd6b2cdd6374c10f0ab7486e8` (both in the note only).
- **Rare latents, layers 13 and 0.** Job `e3c243e57cc5e0bba417e1115e684c054cfb594e969b6193a44a1d0c887ddaa4`, recorded in the run's status file; code applying the rule `adaa7f91f1a147af9ebbcc9e7f6875ff5fee6f35e1ed195dc6854be05e1a5192` (in the note only).
- **Rare latents, the other six layers.** Job `25c13cabc46188e02b7062366ae99dc9b2d46fff99d15f163404b6d57533caf4`, recorded in the run's status file; code applying the rule `3e799b492b25bc671d90dd0a6496fc4b850147a693b4c068a601c348e987e66c` (in the note only).
- **Rare latents, without a trained model and in the coupled null.** Job `93a501dc41089926cff5a1bd00fd259c9395a6062dd1c23930227ee8deb1433d`, recorded in the run's status file and result rows; code applying the rules `60a14d11778c009a05d81fb3e183906b9b20ed677cc59267fc0539cd9ed1805d` (in the note only).
