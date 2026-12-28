# Native C++17 ROOT6 / MAT-MINERvA Multiplicity Harvester

Compiled C++17 analysis executable designed directly for Fermilab / HEP **ROOT6** environments (including the **MINERvA Analysis Toolkit / `MAT` / `PlotUtils`**), with **zero PyROOT dependency**.

## Why Compiled C++ ROOT6 Instead of PyROOT

- Directly compiles against the framework's native ROOT6 libraries (`TChain`, `TTreeReader`, `TH1D`, `TH2D`, `TMatrixD`, `ROOT::EnableImplicitMT()`), scaling cleanly across multi-terabyte playlists (e.g., full 4.1M-event ME $\nu$-mode Data + MC).
- Links directly to `PlotUtils::MnvH1D` / `MnvH2D` when `PLOTUTILSROOT` (`MAT`) is present (`-DHAVE_PLOTUTILS=1`) so vertical & lateral systematic universes stay inside the native MAT container model.
- Enforces **fail-closed data blinding** (`--unblind-multiplicity` aborts with exit code `2` unless `--gates-verified` is also supplied).
- Exports native ROOT6 objects (`harvested_minerva.root`) plus a compact `harvest_summary.json` consumed seamlessly by ACDSO's Wiener-SVD ($+ A_C$) unfolding, full $24 \times 24$ covariance engine, and blinded gate runner (`acdso.physics.root6_bridge`).

## Build (Linux / Fermilab `minervagpvm` / ROOT6 Container)

### Option 1: Make (`root-config`)
```bash
cd cpp/root6_minerva_harvester
make                                     # Standard ROOT6 build
# Or with MAT / PlotUtils:
make PLOTUTILSROOT=$PLOTUTILSROOT
```

### Option 2: CMake
```bash
cmake -S cpp/root6_minerva_harvester -B build/root6_harvester
cmake --build build/root6_harvester --parallel
```

## Physics Features Built Into the C++17 Harvester

- **GENIE 2.12 Base-Model & $E_\nu$ Cross-Checks:** Reconstructs $E_{\nu,\text{reco}} = E_\mu + E_{\text{recoil}}$ (`h_enu_reco`), $Q^2$, $q_3$, $p_\parallel$, $\theta_\mu$, $W_{\exp}$, vertex $(x,y,z)$, and `tdead` on both DATA and MC. On MC ONLY (verified via `mc_incomingE`, `mc_intType`, `mc_targetZ`), harvests true $E_\nu$, the $E_\nu$ migration matrix, GENIE 2.12 interaction channels (`QE=1`, `RES=2`, `DIS=3`, `COH=4`, `2p2h=8`), and `mc_targetZ` counts — explicitly writing `"genie_base_mc_present": false` on DATA-only files so MC is never fabricated.
- **Explicit Nuclear-Target Separation (`--region`):**
  - `--region tracker_ch` *(default)*: isolates the downstream active CH scintillator tracker (`5980 <= vtx_z <= 8422` mm, Modules 27–79, hexagonal apothem $\le 850$ mm) used for proton & charged-hadron multiplicity.
  - `--region nuclear_targets`: selects MINERvA's upstream passive nuclear targets (`Target 1` Fe/Pb, `Target 2` Fe/Pb, `Target 3` C/Fe/Pb, `WaterTarget`, `Target 4` Pb, `Target 5` Fe/Pb with 25 mm transverse seam buffers) plus active upstream/downstream CH plastic sideband planes (`PlasticSideband_US_DS`) for plastic background subtraction.
  - `--region all`: harvests all in-fiducial regions while recording the full per-target event census in `h_detector_region` and `harvest_summary.json`.

## Run

```bash
./minerva_multiplicity_harvester \
  --input /path/to/MasterAnaDev_data_AnaTuple_run00010066_Playlist.root \
  --region tracker_ch \
  --output-root harvested_minerva_data.root \
  --output-json harvest_summary_data.json
```

Or across an entire Fermilab GENIE 2.12 MC playlist file list (`playlist_1a_mc.txt`):

```bash
./minerva_multiplicity_harvester \
  --playlist playlist_1a_mc.txt \
  --region tracker_ch \
  --output-root harvested_playlist1a_mc.root \
  --output-json harvest_playlist1a_mc.json
```
