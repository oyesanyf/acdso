# ACDSO Committed Analysis Runs

Each subfolder under `reports/runs/` stores a complete, self-contained ACDSO analysis run (Markdown report, standalone HTML report with embedded figures, machine-readable JSON summary, publication PNG figures, and stop/go blinding gate artifacts).

## Run Index

| Run Folder | Dataset | Workflow | Unfolding | Blinding Status | Slides |
| :--- | :--- | :--- | :--- | :--- | :--- |
| [`minerva_multiplicity_2026-12-27/`](./minerva_multiplicity_2026-12-27/README.md) | MINERvA Open Data (`C:\dataset\minerva`, `612` files / `223.33 MB`, Playlist 1A `run00010066`) | `minerva_hep` (Native ROOT6 C++ + $1.4 < W < 1.8$ GeV Higher Resonances) | Wiener-SVD ($+ A_C$) primary + D'Agostini & Matrix Inversion | Gate 0 PASS (advisory); Gates 1 & 2 fail-closed BLINDED | [Markdown](./minerva_multiplicity_2026-12-27/slides_for_bryan.md) · [HTML/PDF](./minerva_multiplicity_2026-12-27/slides_for_bryan.html) |

New runs executed via `python run_acdso.py --task physics --dataset-dir <folder> --plots` (or via the ACDSO WebUI) are automatically written into dedicated folders under `reports/runs/physics_<name>_<timestamp>/`.
