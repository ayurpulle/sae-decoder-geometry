# Rare latents on the ladder and in the coupled null: rule and predictions

Written 2026-11-28, before the job below was run. It extends `notes/prereg_rare_rows.md` and
`notes/prereg_rare_rows_layers.md`, whose definitions (classes, thresholds, pools, 4,096 rows, scoring code) are used
unchanged.

## Question

Section 5.5 of the paper says that a remainder at least as large as on the trained model appears without a trained
model: on random embeddings (embR, against the trained embeddings embT) and after block 0 of a randomly initialised
Gemma-2-2B (randL0, against trained layer 0). Those comparisons score all live latents. The power-matched nulls' SAEs
there have 34-46% rare latents and the real SAEs 0-0.5% (stored firing rates). Does the statement hold with the rare
latents left out? Second question: at layer 0, an SAE trained on a dictionary built to be as flat as the real decoder
(the coupled null, w = 0.4) read 0.78 in both bulk windows on all live latents, no closer to real than the
power-matched null's. Does that hold with the rare latents left out?

## Runs

Ten SAEs (job `experiments/r2_job_rows3.py`, output `results/r2_rows3/`), TopK, width 16,384, k = 40, SAE seed 0,
stored configurations, decoder and encoder kept:

- embR, randL0, embT: the real SAE (R, on tokens collected again), the equal-power null's SAE (Z) and the
  power-matched null's SAE (N), nulls at the calibrated rho (.12, .40, .05) and generated from the saved Sigma. The
  power-matched dictionaries are rebuilt from the stored power files.
- the coupled null's SAE at layer 0 (C; w = 0.4, rho .13), dictionary rebuilt. Run last.

Per SAE: firing rate and power of each latent on 1M tokens. Trained layer 0 (R, Z, N) is taken from the first
rescoring run (`results/r2_rows`). randL13 is not rerun: the paper already treats that comparison as uninformative.

## Rule

Applied by `experiments/r2_rows3_summary.py`. Remainder = N - R, gap = Z - R, in the two bulk windows at 4,096 rows,
for the pools ALL (live on the evaluation split) and FIRING (ALL without the latents that fire on fewer than 0.01% of
1M tokens).

Conditions. An SAE enters a verdict only if (a) scored the standard way (all live, 8,192 rows) it is within 0.03 of
its stored seed-0 value in both bulk windows, (b) it has at least 4,096 latents in the pool, and (c) for a real SAE,
the data it was trained on were made from weights whose hashes equal the stored run's (embedding; and block 0 for
the random model).

1. Per dataset (embR, randL0, embT), the rule of the first note for the remainder: RARE ROWS ACCOUNT FOR IT if the
   remainder on FIRING is at most half of the remainder on ALL in both windows; DO NOT if it is at least 80% in both;
   PARTLY otherwise. The same for the gap, as a secondary reading.
2. The ladder's own rule, unchanged, on the FIRING remainders: embR against embT, and randL0 against trained layer 0.
   UNINFORMATIVE if the trained remainder is below 0.10 in either window; ABSENT if the random one is below 0.10 in
   both; PERSISTS if the random one is at least 0.70 of the trained one in both; PARTIAL otherwise.
3. The statement that a remainder of this size needs no trained model, with rare latents left out: STANDS if both
   comparisons persist; STANDS ON ONE if exactly one does (and which); DOES NOT STAND if neither does. A comparison
   that is uninformative, or that gets no verdict because a condition fails, counts as not persisting and is reported
   with its reason.
4. The coupled null, by the rule of `notes/prereg_coupled_fvuk.md` with R and N of the first rescoring run on FIRING:
   per window BRACKETS if C <= R + 0.05, REDUCES if C <= R + 0.5 (N - R), else NO CHANGE; overall BRACKETS if both
   windows bracket, NO CHANGE if either is no change, REDUCES otherwise.

The pool BODY (FIRING without the latents that fire on more than 1% of tokens) is reported for every reading and
decides nothing.

## What is known beforehand

- The first two rescoring runs. Remainder at layer 0: .31 / .23 on ALL, .32 / .20 on FIRING (DO NOT). Remainder at
  layer 13: .12 / .09 -> .11 / -.06 (PARTLY). Across eight layers the equal-power null's drop when rare latents are
  left out grew with rho.
- Stored firing rates of the power-matched nulls' and real SAEs: rare shares of N 34% (embT), 46% (embR), 42%
  (randL0); of R 0.4%, 0%, 0.5%; non-rare latents of N 8,308, 7,750, 9,319. The coupled null's SAE: 30% rare.
- Stored standard scores (8,192 rows, all live), ranks 31-450 / 101-1000: embT R .314 / .576, Z .866 / .951,
  N .680 / .837; embR R .193 / .457, Z .864 / .992, N .699 / .859; randL0 R .401 / .728, Z 1.021 / 1.180,
  N .951 / 1.113; coupled .786 / .785. All-live remainders: embT .37 / .26, embR .51 / .40, randL0 .55 / .39,
  trained layer 0 .36 / .29, with ratios of 1.32-1.53.
- The atom clouds of the three power-matched dictionaries: the null's SAE is below its atoms on embT and embR (by
  .11 / .09 and .11 / .04) and above them on randL0 (by .29 / .25).
- Not seen: any decoder row of these ten SAEs; any firing rate of the three equal-power nulls' SAEs.

## Predictions

1. Three-way verdict for the remainder. embR: DO NOT (.6), PARTLY (.3), ACCOUNT (.1). randL0: PARTLY (.55), DO NOT
   (.35), ACCOUNT (.1). embT: DO NOT (.55), PARTLY (.35), ACCOUNT (.1).
2. Ladder rule on FIRING. embR against embT: PERSISTS (.75). randL0 against trained layer 0: PERSISTS (.7), PARTIAL
   (.25).
3. The statement: STANDS (.55), STANDS ON ONE (.35), DOES NOT STAND (.1).
4. With rare latents left out, randL0's N falls by at least 0.05 in ranks 101-1000 (.75); embR's N moves by less than
   0.05 in both windows (.6); each real SAE moves by less than 0.03 in both windows (.9).
5. Rare share of each N SAE's live latents is between 25% and 48% (.8). The equal-power null's SAE on embT has at
   least 4,096 latents that are not rare (.7).
6. Coupled null: NO CHANGE on FIRING (.8); its gamma moves by less than 0.08 in both windows when the rare latents
   are left out (.7).
7. All ten SAEs meet condition (a) (.85); the rebuilt random model and embeddings match by hash (.9).

## Stop rule

Report the outcome whatever it is. No further run follows from this one without a new note.

## Hashes

Final 2026-11-28, before the volume and the pod were created. The job passed a toy-scale run of every step on the
laptop (exit 0). At toy scale the bulk windows have no finite values, so the rule script was also run on the real
file layout with stand-in scores, and its two rule functions were checked on hand-made cases.

- `experiments/r2_job_rows3.py` sha256 93a501dc41089926cff5a1bd00fd259c9395a6062dd1c23930227ee8deb1433d
- `experiments/r2_rows3_summary.py` sha256 60a14d11778c009a05d81fb3e183906b9b20ed677cc59267fc0539cd9ed1805d
- used unchanged: `experiments/r2_job_ladder.py` df6dd2da349f31ac..., `experiments/r2_job_couple.py` 58c970eca7f220f4..., `experiments/r2_job_rows.py` e3c243e57cc5e0bb..., `experiments/r2_rows_summary.py` adaa7f91f1a147af..., `experiments/r2_job_pmatch.py` f9905b2932efc417..., `experiments/r2_job_robust.py` 004abb481ff7a671..., `experiments/r2_pmatch_gen.py` 9794b80e6548e79b..., `experiments/coupling_precheck.py` 6fd747cd69221ab0...
