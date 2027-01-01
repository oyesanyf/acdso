//! CLI entrypoint for `acdso-launcher` (synchronous CLI / CI / terminal passthrough).

use std::process::ExitCode;

fn main() -> ExitCode {
    acdso_launcher::run_cli(false)
}
