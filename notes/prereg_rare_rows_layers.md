# Rare latents at the other six layers: rule and predictions

Written 2026-11-28, before the job below was run. It extends `notes/prereg_rare_rows.md`, whose definitions (classes,
thresholds, pools, 4,096 rows, scoring code) are used unchanged.

## Question

At layer 13 most of the equal-power gap sits in rows of null latents that almost never fire; at layer 0 it does not
(run of 2026-11-27). The paper's statement that real decoders are flatter than the equal-power null's in the bulk "at
all eight layers" rests on all live latents. Does it hold at the other six layers (3, 6, 9, 17, 21, 24) with the rare
latents left out?

## Runs

Twelve SAEs (job `experiments/r2_job_rows2.py`, output `results/r2_rows2/`): at each of the six layers the real SAE
(R) and the equal-power null's SAE (Z, reference setting, the layer's calibrated rho: .25, .29, .34, .35, .32, .40),
TopK, width 16,384, k = 40, SAE seed 0, stored configurations, decoder and encoder kept. No power-matched null: none
exists at these layers, so only the gap is at issue. Per SAE: firing rate and power of each latent on 1M tokens.

## Rule

Per layer, as in the first note, for the gap Z - R in the two bulk windows at 4,096 rows:

- RARE ROWS ACCOUNT FOR IT if the gap without rare latents is at most half of the gap on all live latents in both
  windows; DO NOT if it is at least 80% in both; PARTLY otherwise.
- Conditions: R and Z scored the standard way (all live, 8,192 rows) are within 0.03 of the stored seed-0 values in
  both bulk windows; R and Z each have at least 4,096 latents that are not rare.

Across the eight layers (these six and layers 13 and 0 from the first run), counting the layers at which the real
decoder is flatter than the null's by at least 0.05 in a window with the rare latents left out:

- the eight-layer statement SURVIVES if that holds in both bulk windows at 7 or 8 layers;
- it SURVIVES IN ONE WINDOW if it holds in one of the windows at 7 or 8 layers and in both at fewer than 7;
- it DOES NOT SURVIVE otherwise.

0.05 is the floor the first note used for a quantity to count; draw and seed spread are below 0.01. Layer 13 already
fails ranks 101-1000 (-0.02) and layer 0 passes both, so SURVIVES needs all six new layers to pass both windows.

## What is known beforehand

- Layers 13 and 0 (first run): gap .30 / .24 -> .10 / -.02 and .46 / .32 -> .42 / .24.
- Stored standard scores (seed 0, 8,192 rows) of R and Z at the six layers, and Z's live counts at its calibrated rho
  and at rho 0 (the difference, 3,300-4,200 latents, suggests rare shares of roughly 32-39%).
- No decoder row and no firing rate of any SAE at these six layers has been seen.

## Predictions

1. Verdicts for the gap: PARTLY at 4 or more of the six layers (.6); ACCOUNT at no more than two (.7); DO NOT at
   none (.75).
2. With rare latents left out, real is flatter by at least 0.05 in ranks 31-450 at all six layers (.85), and in ranks
   101-1000 at four or more of the six (.6). Overall reading: SURVIVES IN ONE WINDOW (.5), SURVIVES (.3), DOES NOT
   SURVIVE (.2).
3. Z without its rare latents is below Z on all live latents in both bulk windows at every layer (.85).
4. Rare share of Z's live latents is between 28% and 40% at every layer (.7); rare share of R's is at most 20% at
   every layer (.7).
5. Layers 21 and 24 keep a gap of at least 0.30 in ranks 31-450 without rare latents (.7).

## Stop rule

Report the outcome whatever it is. No further run follows from this one without a new note.

## Hashes

Final 2026-11-28, before the volume and the pod were created. Both new files passed a toy-scale run on the laptop
(four steps, exit 0).

- `experiments/r2_job_rows2.py` sha256 25c13cabc46188e02b7062366ae99dc9b2d46fff99d15f163404b6d57533caf4
- `experiments/r2_rows2_summary.py` sha256 3e799b492b25bc671d90dd0a6496fc4b850147a693b4c068a601c348e987e66c
- used unchanged: `experiments/r2_job_rows.py` e3c243e57cc5e0bb..., `experiments/r2_rows_summary.py`
  adaa7f91f1a147af..., `experiments/r2_job_couple.py` 58c970eca7f220f4...,
  `experiments/r2_job_pmatch.py` f9905b2932efc417..., `experiments/r2_job_robust.py` 004abb481ff7a671...
