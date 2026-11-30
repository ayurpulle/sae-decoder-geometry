# Do rarely firing latents carry the gap or the remainder? Rule and predictions

Written 2026-11-27, before the job below was run. Hashes of the job file and of the rule script are at the end.

## Question

The paper scores each SAE on a random 8,192 of the latents that fired at least once on the 500k-token evaluation
split. In the 8,192-atom nulls at layers 13 and 0, 30-63% of an SAE's live latents fire on fewer than 1 token in
10,000 (real SAEs: 16% and 0.3%), and a small group fires on more than 1% of tokens (Appendix "The dense share").
Only each decoder's covariance was stored, so the earlier runs cannot say how much these groups move gamma.

Question: with the rarely firing latents left out of every SAE, how much of the equal-power gap and of the
power-matched remainder is left, at layers 13 and 0 of Gemma-2-2B?

## Runs

Six SAEs, all TopK, width 16,384, k = 40, SAE seed 0, retrained with the stored configurations and with decoder and
encoder kept (job `experiments/r2_job_rows.py`, output `results/r2_rows/`):

- R: real, layers 13 and 0 (10M tokens collected again by the same recipe).
- Z: equal-power null, reference setting (8,192 atoms, 16 active), rho .43 at layer 13 and .13 at layer 0.
- N: power-matched null, same setting and rho, dictionary V1 rebuilt with the stored generator, seed and stopping rule.

Extra, only if time is left: Z at layer 13 with rho = 0. It enters no rule.

For each SAE: firing rate, power and Rayleigh quotient of every latent on 1M tokens (real: the last 1M cached tokens;
nulls: 1M fresh generator tokens, stream 9,500,000), and the decoder rows.

## Definitions

Classes, by firing rate on the 1M-token sample (the thresholds of the paper's Table "Latents of each SAE by firing
rate"; fixed before this run, chosen earlier after looking at the stored firing rates):

- rare: fires on fewer than 0.01% of tokens;
- frequent: fires on more than 1% of tokens;
- between: everything else.

Pools (all within the latents live on the evaluation split, the paper's pool):

- ALL: every such latent;
- FIRING: ALL without the rare latents;
- BODY: FIRING without the frequent latents.

Score: gamma in the two bulk windows (ranks 31-450 and 101-1000), by the paper's scoring code
(`r2_common._cloud_stats`), at a fixed n of 4,096 rows, mean of 4 draws. 4,096 and not 8,192 because the
power-matched null at layer 13 is expected to have only about 6,000 latents in FIRING. Every SAE and pool is scored
at the same n, so R, Z and N are compared like for like; ALL is also scored at 8,192 to check against the stored
values.

For pool P: gap_P = Z_P - R_P and rem_P = N_P - R_P.

## Rule

Per layer, for the remainder and the pool FIRING (the decisive comparison), in the two bulk windows:

- RARE ROWS ACCOUNT FOR IT if rem_FIRING <= 0.5 * rem_ALL in both windows;
- RARE ROWS DO NOT if rem_FIRING >= 0.8 * rem_ALL in both windows;
- PARTLY otherwise.

The same three-way verdict is reported for the gap (gap_FIRING against gap_ALL), and for BODY in place of FIRING
(rare and frequent latents both left out), as secondary results. A layer where rem_ALL is below 0.05 in a window gets
no verdict for that window's quantity.

Conditions for a verdict at a layer:

1. Reproduction. Each of the layer's three retrained SAEs, scored the standard way (ALL, n = 8,192), is within 0.03
   of the stored seed-0 value in both bulk windows. Stored values (ranks 31-450 / 101-1000): R .595 / .866 (layer
   13), .376 / .625 (layer 0); Z .930 / 1.156, .906 / 1.030; N .751 / .994, .734 / .916.
2. Size. R and N (for the gap: R and Z) each have at least 4,096 latents in the pool. A smaller pool is scored on all
   of its latents and flagged, and gives no verdict.

One SAE seed per condition. The seed standard deviation of bulk gamma in stored runs is at most .007 (nulls) and
.004 (real), so differences below about .02 are not interpreted.

## Descriptive, no rule

- gamma of the rare latents alone and of the frequent latents alone (at n = 4,096 where the class has that many,
  otherwise on all of its latents, flagged);
- for the nulls, each latent's largest cosine with a dictionary atom; "matched" at 0.9 or more; number of latents
  matched, number of distinct atoms matched, by class; gamma of the matched latents;
- all four windows for every pool.

## What is known beforehand

- The class sizes and power shares of the stored SAEs (same configurations): rare latents are 41% of ALL for Z at
  layer 13 and 28% at layer 0 (stored masks); about 62% and 37% of the latents live on the power sample for N.
- Median Rayleigh quotient of Z's rare latents is 3.3 and 3.8, against 1.3 and 2.0 for its latents in between.
- The equal-power dictionary's own 8,192 atoms at layer 13, scored at n = 4,096, read .955 / 1.047 in the bulk
  windows (computed from the dictionary alone, no SAE; they read .99-1.00 at n = 8,192).
- No decoder row of any of these SAEs has been seen. gamma of any subset is unknown.

## Predictions

1. Layer 13, remainder: DO NOT .50, PARTLY .25, ACCOUNT .25. Reason for leaning to DO NOT: the latents of N that fire
   at an atom's rate are probably its strong atoms, whose cloud is steeper than the full dictionary's, and the rare
   latents may hold the weak atoms' directions.
2. Layer 0, remainder: DO NOT .65, PARTLY .20, ACCOUNT .15. At layer 0 the stored SAE of N is flatter than its atoms
   in ranks 31-450 (.73 against .86), so leaving rows out should not flatten it further.
3. Z in the pool FIRING reads within .05 of its own atoms' value at n = 4,096 (.955 / 1.047 at layer 13) in both
   bulk windows at both layers, since FIRING should be close to the atoms plus about 200 frequent latents:
   probability .5.
4. At layer 13 Z_FIRING is below Z_ALL in ranks 101-1000 by at least .05 (the rise of that window with rho sits in
   the rare rows): probability .6.
5. R changes by less than .03 in both bulk windows when its rare latents are left out, at layer 13: probability .7.
   At layer 0 (51 rare latents): .99.
6. For Z at both layers at least 7,500 latents are matched to an atom at cosine .9, and at least 95% of the latents
   in between are matched: probability .7. For N at layer 13 fewer than 5,500 are matched: probability .6.

## Stop rule

Report the outcome whatever it is, including a failed reproduction. No further run follows from this one without a
new note.

## Hashes

Final 2026-11-27, before the pod was created. Both files passed a toy-scale run on the laptop (seven steps, exit 0);
the rule script was also run at full scale on a made-up decoder (the layer-13 atoms plus 200 leading eigenvectors
and 6,000 isotropic rows), where it matched all 8,192 atoms and returned the atoms' own value for the pool BODY.

- `experiments/r2_job_rows.py` sha256 e3c243e57cc5e0bba417e1115e684c054cfb594e969b6193a44a1d0c887ddaa4
- `experiments/r2_rows_summary.py` sha256 adaa7f91f1a147af9ebbcc9e7f6875ff5fee6f35e1ed195dc6854be05e1a5192
- imported unchanged: `experiments/r2_job_couple.py` 58c970eca7f220f4..., `experiments/r2_job_pmatch.py` f9905b2932efc417..., `experiments/r2_job_robust.py` 004abb481ff7a671...
