//! Pure Windows GUI-subsystem entrypoint (`acdso-gui.exe`) with zero console window creation/flash.

#![cfg_attr(target_os = "windows", windows_subsystem = "windows")]

use std::process::ExitCode;

fn main() -> ExitCode {
    acdso_launcher::run_cli(true)
}
