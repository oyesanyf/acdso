# All-Sector Observatory Deep-Vetting Report: TIC 232541676

- **Repository**: [https://github.com/oyesanyf/acdso](https://github.com/oyesanyf/acdso)
- **Target**: `TIC 232541676` (`Gaia DR3 1645390808478973440`, `RA = 228.1053 deg`, `Dec = +66.9751 deg`, `Tmag = 8.08`, `d = 121.7 pc`, `R_* = 1.685 R_sun`, `T_eff = 6581 K`, `RUWE = 0.950`)
- **Initial 4-Sector Discovery Candidate**: `P = 18.168687 d`, `t0 = 1697.242729 BTJD`, `duration = 0.15 d`, `depth = 170.1 ppm` (`R_p = 2.42 R_Earth`), `SNR = 10.75`, `n_transits = 5` across SPOC Sectors `[14, 15, 16, 21]`
- **Final Observatory Verdict**: **`FALSE_POSITIVE_SYSTEMATIC_NON_PERSISTENT`** (demoted in live swarm blackboard; **not** CTOI-worthy)
- **Full Evidence JSON**: [tic_232541676_all_sector_vetting.json](tic_232541676_all_sector_vetting.json)

## 1. Decisive Out-of-Sample Multi-Sector Ephemeris Test (17 SPOC 2-Min Sectors)

Because `TIC 232541676` lies near the TESS Northern Continuous Viewing Zone (`Dec = +66.98 deg`), NASA MAST holds **17 official SPOC 2-minute sectors** (`S14, 15, 16, 21, 22, 23, 41, 47, 48, 49, 50, 57, 74, 75, 76, 77, 84`). Testing the exact discovery ephemeris `(P = 18.168687 d, t0 = 1697.242729 BTJD)` on the **13 independent out-of-sample sectors** decisively refutes a coherent planet:

| Subset | Sectors | Epochs (`n_tr`) | Stacked Depth (ppm) | SNR | SPN |
| --- | --- | ---: | ---: | ---: | ---: |
| Discovery window | `S14, 15, 16, 21` (4) | 5 | `+170.1 +/- 15.8` | `+10.75` | `+9.59` |
| **Independent Out-of-Sample** | **`S22-S84` (13)** | **19** | **`-10.5 +/- 8.4`** | **`-1.25`** | **`-1.16`** |
| All 17 SPOC sectors combined | `S14-S84` (17) | 24 | `+29.5 +/- 7.4` | `+3.97` | `+3.67` |

## 2. Root-Cause Diagnosis: Single-Epoch Outlier + Momentum-Dump Coincidence + Off-Target TPF

1. **Single-Epoch Dominance (Sector 21 Outlier):**
   - Epoch 11 (`BTJD 1897.10`, Sector 21) alone measured **`+412.2 +/- 37.9 ppm` (`SNR = +10.89`)** — exceeding the entire 5-epoch stacked SNR (`10.75`), while Epoch 1 (`BTJD 1715.41`) was negative (`-23.0 ppm`, `SNR = -0.60`).
2. **Spacecraft Momentum-Dump Coincidence:**
   - Epoch 2 (`+219.4 ppm`, `SNR = +5.56`, Sector 15) and Epoch 3 (`+72.3 ppm`, `SNR = +1.76`, Sector 16) fell just **`0.0917 d` (2.20 h)** and **`0.0950 d` (2.28 h)** from official SPOC reaction-wheel momentum dumps.
3. **4/4 SPOC Target Pixel File (TPF) Difference-Image Centroids Off-Target:**
   - Sector 15: `6.65"` (`6.33 sigma`, `off_target = True`)
   - Sector 16: `19.57"` (`18.63 sigma`, `off_target = True`)
   - Sector 21: `6.73"` (`6.41 sigma`, `off_target = True`)
   - Sector 77: `11.82"` (`11.25 sigma`, `off_target = True`)
4. **Blind All-Sector BLS Peak (`P = 23.3013 d`) Also Refuted:**
   - Blind 17-sector BLS peaked at `P = 23.3013 d` (`SNR = 16.81`, `n_tr = 15`), but epoch-by-epoch inspection revealed a single Sector 57 glitch (`+1341.7 ppm`, `35.1 sigma`, centroid shift `16.36 sigma`) + a Sector 74 momentum-dump dip (`+424.7 ppm`, `0.021 d` = 30 min from dump, centroid shift `12.46 sigma`), with `odd_even_sigma = 10.48`, median epoch depth only `29.6 ppm`, and `eccentric_secondary_flag = True` (`7.07 sigma`).

## 3. Permanent Pipeline Upgrades Folded Into `acdso.astro`

To ensure this false-positive class is rejected automatically fail-closed on future bright-star scans, two permanent gates were added to `src/acdso/astro/deep_vetting.py` and wired into `AstroHunterAgent` / `vet_transit_candidate_fail_closed`:

1. **`analyze_individual_transit_robustness(...)`:** Computes per-epoch depths, leave-one-out stacked SNR (dropping the single strongest transit), max-to-median depth ratio, and momentum-dump coincidence fraction (`single_transit_dominance_flag` and `momentum_dump_artifact_flag`).
2. **`check_out_of_sample_sector_persistence(...)`:** Whenever a candidate clears Gate 0 and additional SPOC sectors exist on MAST beyond the initial discovery sectors, measures stacked out-of-sample depth/SNR and sets `non_persistent_oos_flag = True` if the signal vanishes (`oos_depth <= 0`, `oos_snr < 2.5`, or `< 25%` of discovery depth).
