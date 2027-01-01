//! Native cross-platform launcher library shared by `acdso-launcher` (CLI) and `acdso-gui`
//! (Windows GUI subsystem binary with zero console window flash).
//!
//! Design invariants:
//! - Zero link-time Python DLL dependency (`< 20 ms` cold startup).
//! - Strict Zero-Touch PATH invariant: never mutates Windows Registry (`HKCU`/`HKLM`)
//!   or global shell profiles; all Python/PYTHONPATH settings are strictly process-scoped.
//! - Zero visible Windows console popups: `acdso-gui.exe` compiles under
//!   `windows_subsystem = "windows"`, detached WebUI launches prefer sibling `pythonw.exe`,
//!   and child processes use `CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP` (never combining
//!   `CREATE_NO_WINDOW` with the mutually exclusive `DETACHED_PROCESS` flag).
//! - Automatic dependency bootstrapping: supports `--bootstrap-deps` (invoked by Windows
//!   MSI `BootstrapAcdsoDeps`, macOS `.pkg` `postinstall`, and Linux `.deb`/`.rpm` post-install
//!   hooks) and auto-installs missing packages from `docs/requirements.txt` into an isolated
//!   virtual environment on first launch when needed.
//! - Single-instance WebUI launch: probes `/api/health` with a 400ms timeout; if ACDSO is
//!   already serving, opens the browser immediately; otherwise spawns Waitress in the
//!   background, waits for `/api/health` to return HTTP 200 with `"ok":true`, and launches
//!   the OS default browser.

use std::env;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode, Stdio};
use std::thread;
use std::time::{Duration, Instant};

const VERSION: &str = env!("CARGO_PKG_VERSION");
const DEFAULT_HOST: &str = "127.0.0.1";
const DEFAULT_PORT: u16 = 5000;
const HEALTH_PROBE_TIMEOUT_MS: u64 = 400;
const STARTUP_WAIT_SECS: u64 = 20;

#[derive(Debug, Clone, PartialEq, Eq)]
enum LaunchMode {
    Help,
    Version,
    HealthCheck,
    BootstrapDeps {
        check_only: bool,
        quiet: bool,
    },
    WebUi {
        host: String,
        port: u16,
        no_browser: bool,
        no_auto_install: bool,
        file: Option<String>,
    },
    TerminalTui {
        file: Option<String>,
        fallback: bool,
        no_auto_install: bool,
    },
    CliPassthrough(Vec<String>),
}

fn print_help() {
    println!(
        "ACDSO Native Launcher v{VERSION}\n\
         \n\
         USAGE:\n\
         \x20   acdso-launcher [OPTIONS]\n\
         \x20   acdso-launcher --file <DATA> --predict <COL> [CLI_FLAGS...]\n\
         \n\
         OPTIONS:\n\
         \x20   --web, --tui          Launch the ACDSO WebUI in your default browser (default)\n\
         \x20   --host <HOST>         Bind interface for WebUI (default: 127.0.0.1)\n\
         \x20   --port <PORT>         Bind port for WebUI (default: 5000)\n\
         \x20   --no-browser          Start WebUI server without opening a browser tab\n\
         \x20   --bootstrap-deps      Auto-install docs/requirements.txt into isolated venv\n\
         \x20   --no-auto-install     Skip automatic missing-package installation on launch\n\
         \x20   --terminal            Launch the interactive terminal TUI fallback (SSH/headless)\n\
         \x20   --fallback            Use stdlib terminal UI when combined with --terminal\n\
         \x20   --health-check        Print JSON runtime diagnostics and exit 0\n\
         \x20   --version, -V         Print version and exit\n\
         \x20   --help, -h            Show this help message and exit\n\
         \n\
         Any other CLI flags (e.g. --file, --predict, --target, --task, --autonomous)\n\
         are forwarded directly to run_acdso.py using the discovered Python runtime."
    );
}

fn parse_args(args: &[String]) -> Result<LaunchMode, String> {
    if args.is_empty() {
        return Ok(LaunchMode::WebUi {
            host: DEFAULT_HOST.to_string(),
            port: DEFAULT_PORT,
            no_browser: false,
            no_auto_install: false,
            file: None,
        });
    }

    let mut host = DEFAULT_HOST.to_string();
    let mut port = DEFAULT_PORT;
    let mut no_browser = false;
    let mut no_auto_install = false;
    let mut bootstrap_deps = false;
    let mut check_only = false;
    let mut quiet = false;
    let mut terminal = false;
    let mut fallback = false;
    let mut file: Option<String> = None;
    let mut saw_web_flag = false;

    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        match a {
            "-h" | "--help" => return Ok(LaunchMode::Help),
            "-V" | "--version" => return Ok(LaunchMode::Version),
            "--health-check" => return Ok(LaunchMode::HealthCheck),
            "--bootstrap-deps" => {
                bootstrap_deps = true;
                i += 1;
            }
            "--check-only" => {
                check_only = true;
                i += 1;
            }
            "-q" | "--quiet" => {
                quiet = true;
                i += 1;
            }
            "--no-auto-install" => {
                no_auto_install = true;
                i += 1;
            }
            "--web" | "--tui" => {
                saw_web_flag = true;
                i += 1;
            }
            "--no-browser" => {
                no_browser = true;
                saw_web_flag = true;
                i += 1;
            }
            "--terminal" => {
                terminal = true;
                i += 1;
            }
            "--fallback" => {
                fallback = true;
                terminal = true;
                i += 1;
            }
            "--host" => {
                let val = args
                    .get(i + 1)
                    .ok_or_else(|| "Missing value for --host".to_string())?;
                host = val.clone();
                saw_web_flag = true;
                i += 2;
            }
            "--port" => {
                let val = args
                    .get(i + 1)
                    .ok_or_else(|| "Missing value for --port".to_string())?;
                port = val
                    .parse::<u16>()
                    .map_err(|_| format!("Invalid port value: {val}"))?;
                if port == 0 {
                    return Err("Port must be between 1 and 65535".to_string());
                }
                saw_web_flag = true;
                i += 2;
            }
            "--file" | "-f" => {
                if let Some(val) = args.get(i + 1) {
                    file = Some(val.clone());
                    i += 2;
                } else {
                    return Ok(LaunchMode::CliPassthrough(args.to_vec()));
                }
            }
            _ => {
                // Unrecognized pipeline flag -> delegate straight to run_acdso.py
                return Ok(LaunchMode::CliPassthrough(args.to_vec()));
            }
        }
    }

    if bootstrap_deps {
        return Ok(LaunchMode::BootstrapDeps { check_only, quiet });
    }

    if terminal {
        return Ok(LaunchMode::TerminalTui {
            file,
            fallback,
            no_auto_install,
        });
    }

    // If ONLY --file was passed without --web/--tui/--port/--no-browser, treat as CLI passthrough
    if file.is_some() && !saw_web_flag {
        return Ok(LaunchMode::CliPassthrough(args.to_vec()));
    }

    Ok(LaunchMode::WebUi {
        host,
        port,
        no_browser,
        no_auto_install,
        file,
    })
}

/// Locate the ACDSO application root containing `run_acdso.py` / `start.py`.
fn resolve_app_root(exe_path: &Path) -> PathBuf {
    if let Ok(env_root) = env::var("ACDSO_HOME") {
        let p = PathBuf::from(env_root);
        if p.join("run_acdso.py").is_file() {
            return p;
        }
    }

    // Check executable directory and up to 4 ancestors (covers installed bundle AND target/release/)
    let mut cur = exe_path.parent().map(Path::to_path_buf);
    for _ in 0..5 {
        if let Some(dir) = cur {
            if dir.join("run_acdso.py").is_file() {
                return dir;
            }
            if dir.join("app").join("run_acdso.py").is_file() {
                return dir.join("app");
            }
            cur = dir.parent().map(Path::to_path_buf);
        } else {
            break;
        }
    }

    if let Ok(cwd) = env::current_dir() {
        if cwd.join("run_acdso.py").is_file() {
            return cwd;
        }
    }

    exe_path
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from("."))
}

/// Discover a working Python executable strictly process-scoped (never mutating PATH/Registry).
fn resolve_python(app_root: &Path, exe_path: &Path) -> Option<PathBuf> {
    if let Ok(explicit) = env::var("ACDSO_PYTHON") {
        let p = PathBuf::from(explicit);
        if p.is_file() {
            return Some(p);
        }
    }

    let mut candidates: Vec<PathBuf> = Vec::new();
    let exe_dir = exe_path.parent().unwrap_or(app_root);

    if cfg!(windows) {
        candidates.push(exe_dir.join("runtime").join("python.exe"));
        candidates.push(exe_dir.join("runtime").join("Scripts").join("python.exe"));
        candidates.push(app_root.join("runtime").join("python.exe"));
        candidates.push(app_root.join(".venv").join("Scripts").join("python.exe"));
        candidates.push(app_root.join("venv").join("Scripts").join("python.exe"));
        if let Ok(local_app) = env::var("LOCALAPPDATA") {
            candidates.push(
                PathBuf::from(local_app)
                    .join("ACDSO")
                    .join("venv")
                    .join("Scripts")
                    .join("python.exe"),
            );
        }
        if let Ok(tmp) = env::var("TEMP") {
            candidates.push(
                PathBuf::from(tmp)
                    .join("acdso_v311")
                    .join("Scripts")
                    .join("python.exe"),
            );
        }
    } else {
        candidates.push(exe_dir.join("runtime").join("bin").join("python3"));
        candidates.push(exe_dir.join("runtime").join("bin").join("python"));
        candidates.push(app_root.join("runtime").join("bin").join("python3"));
        candidates.push(app_root.join(".venv").join("bin").join("python3"));
        candidates.push(app_root.join("venv").join("bin").join("python3"));
        if let Ok(home) = env::var("HOME") {
            candidates.push(
                PathBuf::from(&home)
                    .join(".acdso")
                    .join("venv")
                    .join("bin")
                    .join("python3"),
            );
            candidates.push(
                PathBuf::from(home)
                    .join(".acdso")
                    .join("venv")
                    .join("bin")
                    .join("python"),
            );
        }
    }

    for cand in candidates {
        if cand.is_file() {
            return Some(cand);
        }
    }

    // Fallback: look up python3 / python on process PATH (read-only lookup)
    let names: &[&str] = if cfg!(windows) {
        &["python.exe", "python3.exe"]
    } else {
        &["python3", "python"]
    };
    if let Some(path_os) = env::var_os("PATH") {
        for dir in env::split_paths(&path_os) {
            for name in names {
                let p = dir.join(name);
                if p.is_file() {
                    return Some(p);
                }
            }
        }
    }

    None
}

/// Prefer sibling `pythonw.exe` on Windows so detached background servers never allocate a console.
fn resolve_windowless_python(python: &Path) -> PathBuf {
    #[cfg(target_os = "windows")]
    {
        if let Some(name) = python.file_name().and_then(|n| n.to_str()) {
            if name.eq_ignore_ascii_case("python.exe") {
                let pythonw = python.with_file_name("pythonw.exe");
                if pythonw.is_file() {
                    return pythonw;
                }
            }
        }
    }
    python.to_path_buf()
}

fn env_flag_enabled(var: &str) -> bool {
    env::var(var)
        .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes"))
        .unwrap_or(false)
}

/// Invoke `packaging/bootstrap_deps.py` to auto-install `docs/requirements.txt`
/// into an isolated virtual environment (never mutating PATH or Registry).
fn run_bootstrap_deps(
    python: &Path,
    app_root: &Path,
    check_only: bool,
    quiet: bool,
    gui_subsystem: bool,
) -> Result<(), String> {
    if env_flag_enabled("ACDSO_SKIP_AUTO_INSTALL") {
        return Ok(());
    }

    let script = app_root.join("packaging").join("bootstrap_deps.py");
    if !script.is_file() {
        return Ok(());
    }

    let effective_py = if gui_subsystem {
        resolve_windowless_python(python)
    } else {
        python.to_path_buf()
    };

    let mut cmd = Command::new(&effective_py);
    cmd.arg("-B")
        .arg(&script)
        .arg("--app-root")
        .arg(app_root)
        .current_dir(app_root);
    if check_only {
        cmd.arg("--check-only");
    }
    if quiet || gui_subsystem {
        cmd.arg("--quiet");
    }
    if gui_subsystem {
        cmd.stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
    }
    apply_process_scoped_python_env(&mut cmd, app_root);
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }

    let status = cmd
        .status()
        .map_err(|e| format!("Failed invoking bootstrap_deps.py: {e}"))?;
    if status.success() {
        Ok(())
    } else {
        Err(format!("Dependency bootstrap exited with status {status}"))
    }
}

/// Ensure core runtime dependencies exist before launching WebUI/TUI/CLI,
/// re-resolving Python if bootstrap created an isolated venv.
fn ensure_runtime_ready(
    app_root: &Path,
    exe_path: &Path,
    auto_install: bool,
    gui_subsystem: bool,
) -> Result<PathBuf, String> {
    let py = resolve_python(app_root, exe_path).ok_or_else(|| {
        format!(
            "Could not locate Python runtime under {} or PATH.",
            app_root.display()
        )
    })?;

    if auto_install && !env_flag_enabled("ACDSO_SKIP_AUTO_INSTALL") {
        if let Err(err) = run_bootstrap_deps(&py, app_root, false, gui_subsystem, gui_subsystem) {
            eprintln!("[acdso-launcher] Warning: {err}");
        }
        if let Some(updated) = resolve_python(app_root, exe_path) {
            return Ok(updated);
        }
    }

    Ok(py)
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

/// Probe `http://<host>:<port>/api/health` with a strict 400ms timeout.
fn probe_acdso_health(host: &str, port: u16) -> bool {
    let connect_host = if host == "0.0.0.0" || host == "::" || host == "localhost" {
        "127.0.0.1"
    } else {
        host
    };
    let Ok(addr) = format!("{connect_host}:{port}").parse::<SocketAddr>() else {
        return false;
    };
    let timeout = Duration::from_millis(HEALTH_PROBE_TIMEOUT_MS);
    let Ok(mut stream) = TcpStream::connect_timeout(&addr, timeout) else {
        return false;
    };
    let _ = stream.set_read_timeout(Some(timeout));
    let _ = stream.set_write_timeout(Some(timeout));

    let req = format!(
        "GET /api/health HTTP/1.1\r\nHost: {connect_host}:{port}\r\nConnection: close\r\n\r\n"
    );
    if stream.write_all(req.as_bytes()).is_err() {
        return false;
    }

    let mut buf = [0u8; 4096];
    let mut resp = String::new();
    loop {
        match stream.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => {
                resp.push_str(&String::from_utf8_lossy(&buf[..n]));
                if resp.len() >= 8192 {
                    break;
                }
            }
            Err(_) => break,
        }
    }

    is_healthy_response(&resp)
}

fn is_healthy_response(http_text: &str) -> bool {
    let first_line = http_text.lines().next().unwrap_or("");
    if !first_line.contains(" 200 ") {
        return false;
    }
    let compact: String = http_text
        .chars()
        .filter(|c| !c.is_ascii_whitespace())
        .collect();
    compact.contains("\"ok\":true") && compact.contains("\"runner_present\":")
}

/// Probe `preferred..=preferred+20` for an already-healthy ACDSO WebUI instance
/// so double-clicking the launcher reuses an active instance even when `preferred`
/// (e.g. 5000) is occupied by another application.
fn find_running_acdso_port(host: &str, preferred: u16) -> Option<u16> {
    let bind_host = if host == "localhost" {
        "127.0.0.1"
    } else {
        host
    };
    for offset in 0..=20u16 {
        if let Some(p) = preferred.checked_add(offset) {
            if p == 0 {
                continue;
            }
            // Fast skip: if port is freely bindable, nothing is listening on it
            if TcpListener::bind((bind_host, p)).is_ok() {
                continue;
            }
            if probe_acdso_health(host, p) {
                return Some(p);
            }
        }
    }
    None
}

/// Pick `preferred` if bindable, otherwise scan up to `preferred + 20`, then OS ephemeral port.
fn find_available_port(host: &str, preferred: u16) -> u16 {
    let bind_host = if host == "localhost" {
        "127.0.0.1"
    } else {
        host
    };
    for offset in 0..=20u16 {
        if let Some(p) = preferred.checked_add(offset) {
            if p > 0 && TcpListener::bind((bind_host, p)).is_ok() {
                return p;
            }
        }
    }
    TcpListener::bind((bind_host, 0))
        .and_then(|l| l.local_addr())
        .map(|a| a.port())
        .unwrap_or(preferred)
}

fn build_webui_url(host: &str, port: u16) -> String {
    let display_host = if host == "0.0.0.0" || host == "::" {
        "127.0.0.1"
    } else {
        host
    };
    format!("http://{display_host}:{port}/")
}

fn open_browser(url: &str) -> Result<(), String> {
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        Command::new("rundll32")
            .args(["url.dll,FileProtocolHandler", url])
            .creation_flags(CREATE_NO_WINDOW)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| format!("Failed to open browser via rundll32: {e}"))?;
        Ok(())
    }

    #[cfg(target_os = "macos")]
    {
        Command::new("open")
            .arg(url)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| format!("Failed to open browser via open: {e}"))?;
        Ok(())
    }

    #[cfg(all(unix, not(target_os = "macos")))]
    {
        Command::new("xdg-open")
            .arg(url)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| format!("Failed to open browser via xdg-open: {e}"))?;
        Ok(())
    }
}

fn apply_process_scoped_python_env(cmd: &mut Command, app_root: &Path) {
    let src_dir = app_root.join("src");
    let mut paths: Vec<PathBuf> = Vec::new();
    if src_dir.is_dir() {
        paths.push(src_dir);
    }
    if let Some(existing) = env::var_os("PYTHONPATH") {
        paths.extend(env::split_paths(&existing));
    }
    if let Ok(joined) = env::join_paths(paths) {
        cmd.env("PYTHONPATH", joined);
    }
    cmd.env("PYTHONDONTWRITEBYTECODE", "1");
    cmd.env("PYTHONUTF8", "1");
    cmd.env("PYTHONIOENCODING", "utf-8");
}

fn spawn_webui_server(
    python: &Path,
    app_root: &Path,
    host: &str,
    port: u16,
    detached: bool,
    gui_subsystem: bool,
) -> Result<std::process::Child, String> {
    let start_py = app_root.join("start.py");
    if !start_py.is_file() {
        return Err(format!("Cannot find start.py under {}", app_root.display()));
    }

    let effective_py = if detached || gui_subsystem {
        resolve_windowless_python(python)
    } else {
        python.to_path_buf()
    };

    let mut cmd = Command::new(&effective_py);
    cmd.arg("-B")
        .arg(&start_py)
        .arg("--host")
        .arg(host)
        .arg("--port")
        .arg(port.to_string())
        .arg("--no-browser")
        .current_dir(app_root);
    apply_process_scoped_python_env(&mut cmd, app_root);

    if detached {
        cmd.stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        #[cfg(target_os = "windows")]
        {
            use std::os::windows::process::CommandExt;
            // Win32 CreateProcess forbids combining CREATE_NO_WINDOW with DETACHED_PROCESS.
            // Use CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP for guaranteed headless execution.
            const CREATE_NO_WINDOW: u32 = 0x0800_0000;
            const CREATE_NEW_PROCESS_GROUP: u32 = 0x0000_0200;
            cmd.creation_flags(CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP);
        }
    } else if gui_subsystem {
        cmd.stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        #[cfg(target_os = "windows")]
        {
            use std::os::windows::process::CommandExt;
            const CREATE_NO_WINDOW: u32 = 0x0800_0000;
            cmd.creation_flags(CREATE_NO_WINDOW);
        }
    }

    cmd.spawn()
        .map_err(|e| format!("Failed to start ACDSO WebUI server: {e}"))
}

fn run_health_check(app_root: &Path, exe_path: &Path) -> ExitCode {
    let py = resolve_python(app_root, exe_path);
    let start_ok = app_root.join("start.py").is_file();
    let runner_ok = app_root.join("run_acdso.py").is_file();
    let reqs_ok = app_root.join("docs").join("requirements.txt").is_file()
        || app_root.join("requirements.txt").is_file();
    let bootstrap_ok = app_root
        .join("packaging")
        .join("bootstrap_deps.py")
        .is_file();
    let py_str = py
        .as_ref()
        .map(|p| format!("\"{}\"", json_escape(&p.to_string_lossy())))
        .unwrap_or_else(|| "null".to_string());
    let webui_running = probe_acdso_health(DEFAULT_HOST, DEFAULT_PORT);

    println!(
        "{{\"ok\":true,\"launcher\":\"acdso-launcher\",\"version\":\"{ver}\",\
         \"app_root\":\"{root}\",\"python\":{py},\"start_py_present\":{start_ok},\
         \"runner_present\":{runner_ok},\"requirements_present\":{reqs_ok},\
         \"bootstrapper_present\":{bootstrap_ok},\"default_port_healthy\":{webui_running},\
         \"zero_touch_path\":true,\"zero_console_popups\":true}}",
        ver = json_escape(VERSION),
        root = json_escape(&app_root.to_string_lossy()),
        py = py_str,
    );
    ExitCode::SUCCESS
}

#[cfg(target_os = "windows")]
fn hide_standalone_console_window() {
    use std::ffi::c_void;
    const SW_HIDE: i32 = 0;

    extern "system" {
        fn GetConsoleWindow() -> *mut c_void;
        fn GetConsoleProcessList(lpdw_process_list: *mut u32, dw_process_count: u32) -> u32;
    }
    #[link(name = "user32")]
    extern "system" {
        fn ShowWindow(h_wnd: *mut c_void, n_cmd_show: i32) -> i32;
    }

    // Only hide the console when launched standalone (e.g. double-clicking the CLI binary),
    // never hiding a user's existing PowerShell/cmd terminal window.
    unsafe {
        let mut pids = [0u32; 4];
        let count = GetConsoleProcessList(pids.as_mut_ptr(), pids.len() as u32);
        if count == 1 {
            let hwnd = GetConsoleWindow();
            if !hwnd.is_null() {
                let _ = ShowWindow(hwnd, SW_HIDE);
            }
        }
    }
}

/// Entrypoint shared by `acdso-launcher` (`gui_subsystem = false`) and `acdso-gui` (`gui_subsystem = true`).
pub fn run_cli(gui_subsystem: bool) -> ExitCode {
    let raw_args: Vec<String> = env::args().skip(1).collect();
    let exe_path = env::current_exe().unwrap_or_else(|_| PathBuf::from("acdso-launcher"));
    let app_root = resolve_app_root(&exe_path);

    let mode = match parse_args(&raw_args) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("[acdso-launcher] {e}");
            return ExitCode::from(2);
        }
    };

    match mode {
        LaunchMode::Help => {
            print_help();
            ExitCode::SUCCESS
        }
        LaunchMode::Version => {
            println!("acdso-launcher {VERSION}");
            ExitCode::SUCCESS
        }
        LaunchMode::HealthCheck => run_health_check(&app_root, &exe_path),
        LaunchMode::BootstrapDeps { check_only, quiet } => {
            let Some(python) = resolve_python(&app_root, &exe_path) else {
                eprintln!(
                    "[acdso-launcher] Could not locate Python runtime under {} or PATH.",
                    app_root.display()
                );
                return ExitCode::from(1);
            };
            match run_bootstrap_deps(&python, &app_root, check_only, quiet, gui_subsystem) {
                Ok(()) => ExitCode::SUCCESS,
                Err(e) => {
                    eprintln!("[acdso-launcher] {e}");
                    ExitCode::from(1)
                }
            }
        }
        LaunchMode::WebUi {
            host,
            port,
            no_browser,
            no_auto_install,
            file: _file,
        } => {
            #[cfg(target_os = "windows")]
            if !gui_subsystem && !no_browser {
                hide_standalone_console_window();
            }

            // Single-instance reuse: if ACDSO is already healthy on port..=port+20, just open browser
            if let Some(existing_port) = find_running_acdso_port(&host, port) {
                let url = build_webui_url(&host, existing_port);
                println!("[acdso-launcher] ACDSO WebUI already running at {url}");
                if !no_browser {
                    if let Err(e) = open_browser(&url) {
                        eprintln!("[acdso-launcher] Warning: {e}");
                    }
                }
                return ExitCode::SUCCESS;
            }

            let python =
                match ensure_runtime_ready(&app_root, &exe_path, !no_auto_install, gui_subsystem) {
                    Ok(p) => p,
                    Err(e) => {
                        eprintln!("[acdso-launcher] {e}");
                        return ExitCode::from(1);
                    }
                };

            let chosen_port = find_available_port(&host, port);
            let url = build_webui_url(&host, chosen_port);

            if no_browser {
                // Foreground server mode (handy for automation/daemons)
                match spawn_webui_server(
                    &python,
                    &app_root,
                    &host,
                    chosen_port,
                    false,
                    gui_subsystem,
                ) {
                    Ok(mut child) => match child.wait() {
                        Ok(status) => {
                            let code = status.code().unwrap_or(1).clamp(0, 255) as u8;
                            ExitCode::from(code)
                        }
                        Err(e) => {
                            eprintln!("[acdso-launcher] Failed waiting for server: {e}");
                            ExitCode::from(1)
                        }
                    },
                    Err(e) => {
                        eprintln!("[acdso-launcher] {e}");
                        ExitCode::from(1)
                    }
                }
            } else {
                // Desktop / MSI Finish mode: spawn detached server, wait for /api/health, open browser, exit cleanly
                let mut child = match spawn_webui_server(
                    &python,
                    &app_root,
                    &host,
                    chosen_port,
                    true,
                    gui_subsystem,
                ) {
                    Ok(c) => c,
                    Err(e) => {
                        eprintln!("[acdso-launcher] {e}");
                        return ExitCode::from(1);
                    }
                };

                let deadline = Instant::now() + Duration::from_secs(STARTUP_WAIT_SECS);
                let mut ready = false;
                while Instant::now() < deadline {
                    if probe_acdso_health(&host, chosen_port) {
                        ready = true;
                        break;
                    }
                    if let Ok(Some(status)) = child.try_wait() {
                        eprintln!(
                            "[acdso-launcher] WebUI server exited early with status {status}"
                        );
                        return ExitCode::from(1);
                    }
                    thread::sleep(Duration::from_millis(150));
                }

                if !ready {
                    eprintln!("[acdso-launcher] Timed out waiting for ACDSO WebUI at {url}");
                    return ExitCode::from(1);
                }

                println!("[acdso-launcher] Opening ACDSO WebUI at {url}");
                if let Err(e) = open_browser(&url) {
                    eprintln!("[acdso-launcher] Warning: {e}");
                }
                ExitCode::SUCCESS
            }
        }
        LaunchMode::TerminalTui {
            file,
            fallback,
            no_auto_install,
        } => {
            let python =
                match ensure_runtime_ready(&app_root, &exe_path, !no_auto_install, gui_subsystem) {
                    Ok(p) => p,
                    Err(e) => {
                        eprintln!("[acdso-launcher] {e}");
                        return ExitCode::from(1);
                    }
                };
            let mut cmd = Command::new(python);
            cmd.arg("-B")
                .arg("-m")
                .arg("acdso.tui")
                .arg("--terminal")
                .current_dir(&app_root);
            if fallback {
                cmd.arg("--fallback");
            }
            if let Some(f) = file {
                cmd.arg("--file").arg(f);
            }
            apply_process_scoped_python_env(&mut cmd, &app_root);
            match cmd.status() {
                Ok(status) => ExitCode::from(status.code().unwrap_or(1).clamp(0, 255) as u8),
                Err(e) => {
                    eprintln!("[acdso-launcher] Failed launching terminal TUI: {e}");
                    ExitCode::from(1)
                }
            }
        }
        LaunchMode::CliPassthrough(pass_args) => {
            let python = match ensure_runtime_ready(&app_root, &exe_path, true, gui_subsystem) {
                Ok(p) => p,
                Err(e) => {
                    eprintln!("[acdso-launcher] {e}");
                    return ExitCode::from(1);
                }
            };
            let runner = app_root.join("run_acdso.py");
            let mut cmd = Command::new(python);
            cmd.arg("-B")
                .arg(&runner)
                .args(&pass_args)
                .current_dir(&app_root);
            apply_process_scoped_python_env(&mut cmd, &app_root);
            #[cfg(target_os = "windows")]
            if gui_subsystem {
                use std::os::windows::process::CommandExt;
                const CREATE_NO_WINDOW: u32 = 0x0800_0000;
                cmd.creation_flags(CREATE_NO_WINDOW);
            }
            match cmd.status() {
                Ok(status) => ExitCode::from(status.code().unwrap_or(1).clamp(0, 255) as u8),
                Err(e) => {
                    eprintln!("[acdso-launcher] Failed launching run_acdso.py: {e}");
                    ExitCode::from(1)
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vec_str(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn test_parse_default_opens_webui() {
        assert_eq!(
            parse_args(&[]).unwrap(),
            LaunchMode::WebUi {
                host: "127.0.0.1".into(),
                port: 5000,
                no_browser: false,
                no_auto_install: false,
                file: None,
            }
        );
    }

    #[test]
    fn test_parse_tui_bootstrap_and_port_flags() {
        assert_eq!(
            parse_args(&vec_str(&[
                "--tui",
                "--port",
                "5056",
                "--no-browser",
                "--no-auto-install"
            ]))
            .unwrap(),
            LaunchMode::WebUi {
                host: "127.0.0.1".into(),
                port: 5056,
                no_browser: true,
                no_auto_install: true,
                file: None,
            }
        );
        assert_eq!(
            parse_args(&vec_str(&[
                "--terminal",
                "--fallback",
                "--file",
                "data.csv"
            ]))
            .unwrap(),
            LaunchMode::TerminalTui {
                file: Some("data.csv".into()),
                fallback: true,
                no_auto_install: false,
            }
        );
        assert_eq!(
            parse_args(&vec_str(&["--bootstrap-deps", "--check-only", "--quiet"])).unwrap(),
            LaunchMode::BootstrapDeps {
                check_only: true,
                quiet: true,
            }
        );
        assert_eq!(
            parse_args(&vec_str(&["--health-check"])).unwrap(),
            LaunchMode::HealthCheck
        );
    }

    #[test]
    fn test_parse_cli_passthrough_and_invalid_port() {
        let mode = parse_args(&vec_str(&["--file", "tips.csv", "--predict", "tip"])).unwrap();
        assert!(matches!(mode, LaunchMode::CliPassthrough(_)));
        assert!(parse_args(&vec_str(&["--port", "0"])).is_err());
        assert!(parse_args(&vec_str(&["--port", "notanumber"])).is_err());
    }

    #[test]
    fn test_health_response_validation() {
        let good = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n\r\n{\"ok\": true, \"runner_present\": true}";
        assert!(is_healthy_response(good));
        let other_service = "HTTP/1.1 200 OK\r\n\r\n{\"status\":\"healthy\"}";
        assert!(!is_healthy_response(other_service));
        let err_500 =
            "HTTP/1.1 500 Internal Server Error\r\n\r\n{\"ok\":true,\"runner_present\":true}";
        assert!(!is_healthy_response(err_500));
    }

    #[test]
    fn test_build_webui_url_normalizes_wildcard_host() {
        assert_eq!(build_webui_url("0.0.0.0", 5000), "http://127.0.0.1:5000/");
        assert_eq!(build_webui_url("127.0.0.1", 5056), "http://127.0.0.1:5056/");
    }

    #[test]
    fn test_json_escape_handles_windows_paths() {
        assert_eq!(
            json_escape(r"C:\Users\demo\acdso"),
            r"C:\\Users\\demo\\acdso"
        );
    }

    #[test]
    fn test_resolve_windowless_python_returns_input_when_missing_sibling() {
        let p = Path::new("/nonexistent/acdso/python.exe");
        assert_eq!(resolve_windowless_python(p), p.to_path_buf());
    }
}
