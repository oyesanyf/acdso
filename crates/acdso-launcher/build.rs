//! Embed the ACDSO multi-resolution application icon into `acdso-launcher.exe` on Windows.
//!
//! Zero external crate dependencies: locates the Windows SDK `rc.exe` (or `llvm-rc`)
//! on Windows hosts, compiles a minimal resource script pointing at
//! `packaging/assets/acdso.ico`, and passes the resulting `.res` object to the linker.
//! Clean no-op on non-Windows targets.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn main() {
    let manifest_dir = match env::var_os("CARGO_MANIFEST_DIR") {
        Some(dir) => PathBuf::from(dir),
        None => return,
    };
    let ico_path = manifest_dir
        .join("..")
        .join("..")
        .join("packaging")
        .join("assets")
        .join("acdso.ico");

    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed={}", ico_path.display());

    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if target_os != "windows" {
        return;
    }
    if !ico_path.is_file() {
        println!(
            "cargo:warning=ACDSO icon not found at {}; building without embedded Win32 icon",
            ico_path.display()
        );
        return;
    }

    let out_dir = match env::var_os("OUT_DIR") {
        Some(d) => PathBuf::from(d),
        None => return,
    };
    let canonical_ico = fs::canonicalize(&ico_path).unwrap_or(ico_path);
    let ico_str = canonical_ico
        .to_string_lossy()
        .trim_start_matches(r"\\?\")
        .replace('\\', "/");

    let rc_path = out_dir.join("acdso_icon.rc");
    let res_path = out_dir.join("acdso_icon.res");
    let rc_body = format!("1 ICON \"{ico_str}\"\n");
    if fs::write(&rc_path, rc_body).is_err() {
        return;
    }

    let target_env = env::var("CARGO_CFG_TARGET_ENV").unwrap_or_default();
    if target_env == "msvc" {
        if let Some(rc_exe) = find_windows_rc_exe() {
            let status = Command::new(&rc_exe)
                .args(["/nologo", "/fo"])
                .arg(&res_path)
                .arg(&rc_path)
                .status();
            if let Ok(st) = status {
                if st.success() && res_path.is_file() {
                    println!(
                        "cargo:rustc-link-arg-bin=acdso-launcher={}",
                        res_path.display()
                    );
                    println!("cargo:rustc-link-arg-bin=acdso-gui={}", res_path.display());
                    return;
                }
            }
        }
        println!("cargo:warning=Windows rc.exe unavailable; skipping embedded Win32 icon");
    } else if target_env == "gnu" {
        let obj_path = out_dir.join("acdso_icon.o");
        let status = Command::new("windres")
            .arg(&rc_path)
            .arg("-O")
            .arg("coff")
            .arg("-o")
            .arg(&obj_path)
            .status();
        if let Ok(st) = status {
            if st.success() && obj_path.is_file() {
                println!(
                    "cargo:rustc-link-arg-bin=acdso-launcher={}",
                    obj_path.display()
                );
                println!("cargo:rustc-link-arg-bin=acdso-gui={}", obj_path.display());
            }
        }
    }
}

fn find_windows_rc_exe() -> Option<PathBuf> {
    // 1. Direct PATH lookup (`rc.exe` or `llvm-rc.exe`)
    for tool in ["rc.exe", "llvm-rc.exe"] {
        if Command::new(tool).arg("/?").output().is_ok() {
            return Some(PathBuf::from(tool));
        }
    }

    // 2. Standard Windows 10/11 SDK locations
    let kits_root = Path::new(r"C:\Program Files (x86)\Windows Kits\10\bin");
    if let Ok(entries) = fs::read_dir(kits_root) {
        let mut versions: Vec<PathBuf> = entries
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.is_dir())
            .collect();
        versions.sort();
        versions.reverse();
        let arch = if env::var("CARGO_CFG_TARGET_ARCH").as_deref() == Ok("aarch64") {
            "arm64"
        } else {
            "x64"
        };
        for ver_dir in versions {
            let cand = ver_dir.join(arch).join("rc.exe");
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    None
}
