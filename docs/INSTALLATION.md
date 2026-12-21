# ACDSO Installation & Requirements Guide

ACDSO v2.1 ships as a **Hybrid Rust + Python** application with zero feature loss:
native Rayon-parallelized Rust kernels (`acdso._rust_core`) plus the native
`acdso-launcher` executable and full Python AutoML, WebUI, CLI, and TUI stack.

## Requirements Files

| File | Purpose | Install Command |
|---|---|---|
| [`docs/requirements.txt`](requirements.txt) | Clean, zero-conflict core ML, WebUI, TUI fallback, Parquet/Excel I/O runtime dependencies (auto-installed by all OS packages) | `python -m pip install -r docs/requirements.txt` |
| [`../requirements.txt`](../requirements.txt) | Complete benchmark suite including optional heavy third-party AutoML, forecasting, and causal frameworks | `python -m pip install -r requirements.txt` |

## Automatic Package Installation (Native OS Installers)

Every OS package includes [`docs/requirements.txt`](requirements.txt) and
`packaging/bootstrap_deps.py`, and automatically installs all required Python
packages into an **isolated virtual environment** without ever modifying your
user or system `PATH` or Windows Registry (**Zero-Touch PATH Law**):

- **Windows (`.msi`)**: Per-user installer (`%LOCALAPPDATA%\Programs\ACDSO`, no
  Admin UAC prompt). During install, `BootstrapAcdsoDeps` creates an isolated
  `.venv` and installs `docs/requirements.txt` automatically. On **Finish**,
  `LaunchAcdsoWebUI` runs `acdso-launcher.exe --web` to start Waitress and open
  the ACDSO WebUI in your default browser.
- **macOS (`.pkg` / `.dmg`)**: Installs `ACDSO.app` into `/Applications`. The
  `.pkg` `postinstall` hook invokes `acdso-launcher --bootstrap-deps` to
  populate `~/.acdso/venv` automatically (and `.dmg` launches trigger the same
  bootstrap on first run).
- **Linux (`.deb` / `.rpm` / `.AppImage` / `.tar.gz`)**: Installs into
  `/opt/acdso` with an `acdso.desktop` menu entry. Both `DEBIAN/postinst` and
  RPM `%post` invoke `/opt/acdso/acdso-launcher --bootstrap-deps`, and first
  launch automatically completes bootstrapping if installed offline.

### Offline / Air-Gapped Installations

To install without internet access:

1. Pre-download wheels on a connected machine:
   ```bash
   python -m pip download -r docs/requirements.txt -d ./wheelhouse
   ```
2. Run the bootstrapper pointing at the local wheelhouse:
   ```bash
   python packaging/bootstrap_deps.py --wheelhouse ./wheelhouse
   ```
3. To skip automatic pip installation during automated/offline MSI checks, set:
   ```bash
   ACDSO_SKIP_AUTO_INSTALL=1
   ```

## Installing from Source (Developers)

```bash
git clone https://github.com/oyesanyf/acdso.git
cd acdso
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install -r docs/requirements.txt
python -m pip install "maturin>=1.7,<2.0"
python -m maturin develop --release
python start.py
```

## Launching ACDSO

- **Desktop / Browser WebUI (default)**: `acdso-launcher` or `python start.py` or `acdso-tui`
- **Terminal TUI fallback (SSH / headless)**: `acdso-launcher --terminal` or `acdso-tui --terminal`
- **CLI Pipeline**: `python run_acdso.py --file data.csv --predict target --simple`
