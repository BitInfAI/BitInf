//! Binary entry point for the BitInf desktop shell.

#![cfg_attr(
    all(not(debug_assertions), target_os = "windows"),
    windows_subsystem = "windows"
)]

use std::process::ExitCode;

use bitinf_desktop::{cli::Args, run};
use clap::Parser;

fn main() -> ExitCode {
    let args = Args::parse();
    match run(args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("bitinf-desktop: {error}");
            ExitCode::from(2)
        }
    }
}
