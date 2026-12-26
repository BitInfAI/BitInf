//! Command line front end for the compatibility harness.

use std::env;
use std::ffi::OsString;
use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;

use bitinf_compat::{
    load_cases, record_case, replay, write_cases, CommandLine, Mismatch, ReplayReport,
};

const USAGE: &str = "\
usage:
  bitinf-compat replay --binary PATH [--report REPORT.json] CASES.jsonl
  bitinf-compat record --binary PATH --id ID [--input TEXT] CASES.jsonl -- [ARGS...]

replay runs every case against PATH and compares stdout, stderr and the exit code
byte for byte. Exit status: 0 when every case passes, 1 on a mismatch, 2 when
the command line or an input file is invalid.
";

fn main() -> ExitCode {
    match run() {
        Ok(code) => code,
        Err(message) => {
            eprintln!("bitinf-compat: {message}");
            ExitCode::from(2)
        }
    }
}

fn run() -> Result<ExitCode, String> {
    let mut args = env::args_os().skip(1);
    let Some(command) = args.next() else {
        return Err(USAGE.to_string());
    };
    match command.to_str() {
        Some("replay") => replay_cli(args.collect()),
        Some("record") => record_cli(args.collect()),
        Some("-h" | "--help" | "help") => {
            print!("{USAGE}");
            Ok(ExitCode::SUCCESS)
        }
        _ => Err(format!("unknown command {command:?}\n{USAGE}")),
    }
}

fn replay_cli(args: Vec<OsString>) -> Result<ExitCode, String> {
    let mut binary = None;
    let mut cases_path = None;
    let mut report_path = None;
    let mut iter = args.into_iter();
    while let Some(arg) = iter.next() {
        match arg.to_str() {
            Some("--binary") => {
                binary = Some(PathBuf::from(iter.next().ok_or("--binary needs a path")?));
            }
            Some("--report") => {
                report_path = Some(PathBuf::from(iter.next().ok_or("--report needs a path")?));
            }
            Some(flag) if flag.starts_with("--") => {
                return Err(format!("unknown replay option {flag}"));
            }
            _ => {
                if cases_path.is_some() {
                    return Err("replay takes exactly one CASES.jsonl file".to_string());
                }
                cases_path = Some(PathBuf::from(arg));
            }
        }
    }
    let binary = binary.ok_or("replay needs --binary PATH")?;
    let cases_path = cases_path.ok_or("replay needs CASES.jsonl")?;
    let cases = load_cases(&cases_path).map_err(|error| error.to_string())?;
    let report = replay(&binary, &cases);
    if let Some(report_path) = report_path {
        let json = serde_json::to_string_pretty(&report).map_err(|error| error.to_string())?;
        fs::write(&report_path, format!("{json}\n"))
            .map_err(|error| format!("{}: {error}", report_path.display()))?;
    }
    print_report(&report);
    Ok(if report.all_passed() {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(1)
    })
}

fn record_cli(args: Vec<OsString>) -> Result<ExitCode, String> {
    let mut binary = None;
    let mut id = None;
    let mut input = Vec::new();
    let mut cases_path = None;
    let mut child_args = Vec::new();
    let mut iter = args.into_iter();
    while let Some(arg) = iter.next() {
        match arg.to_str() {
            Some("--binary") => {
                binary = Some(PathBuf::from(iter.next().ok_or("--binary needs a path")?));
            }
            Some("--id") => {
                let value = iter.next().ok_or("--id needs a value")?;
                id = Some(
                    value
                        .into_string()
                        .map_err(|_| "--id must be UTF-8".to_string())?,
                );
            }
            Some("--input") => {
                let value = iter.next().ok_or("--input needs a value")?;
                input = value
                    .into_string()
                    .map_err(|_| "--input must be UTF-8".to_string())?
                    .into_bytes();
            }
            Some("--") => {
                for part in iter.by_ref() {
                    child_args.push(
                        part.into_string()
                            .map_err(|_| "recorded arguments must be UTF-8".to_string())?,
                    );
                }
                break;
            }
            Some(flag) if flag.starts_with("--") => {
                return Err(format!("unknown record option {flag}"));
            }
            _ => {
                if cases_path.is_some() {
                    return Err("record takes exactly one CASES.jsonl file".to_string());
                }
                cases_path = Some(PathBuf::from(arg));
            }
        }
    }
    let binary = binary.ok_or("record needs --binary PATH")?;
    let id = id.ok_or("record needs --id ID")?;
    let cases_path = cases_path.ok_or("record needs CASES.jsonl")?;
    let case = record_case(id, &binary, CommandLine::Args(child_args), &input)
        .map_err(|error| error.to_string())?;
    let mut cases = if cases_path.exists() {
        load_cases(&cases_path).map_err(|error| error.to_string())?
    } else {
        Vec::new()
    };
    if cases.iter().any(|existing| existing.id == case.id) {
        return Err(format!(
            "case id {:?} already exists in {}",
            case.id,
            cases_path.display()
        ));
    }
    cases.push(case.clone());
    write_cases(&cases_path, &cases).map_err(|error| error.to_string())?;
    println!(
        "recorded {} (exit {}, {} stdout bytes, {} stderr bytes) in {}",
        case.id,
        case.exit_code,
        case.stdout.len(),
        case.stderr.len(),
        cases_path.display()
    );
    Ok(ExitCode::SUCCESS)
}

fn print_report(report: &ReplayReport) {
    for result in &report.results {
        if result.passed {
            println!("PASS {}", result.id);
            continue;
        }
        let actual_exit = result
            .actual_exit_code
            .map_or_else(|| "none".to_string(), |code| code.to_string());
        println!(
            "FAIL {} (exit expected {}, actual {})",
            result.id, result.expected_exit_code, actual_exit
        );
        for mismatch in &result.mismatches {
            match mismatch {
                Mismatch::Spawn { message } => println!("  spawn: {message}"),
                Mismatch::ExitCode { expected, actual } => {
                    println!("  exit_code: expected {expected}, actual {actual}");
                }
                Mismatch::Output {
                    stream,
                    expected_len,
                    actual_len,
                    first_difference,
                    expected_preview,
                    actual_preview,
                    ..
                } => {
                    println!(
                        "  {stream}: differs at byte {first_difference} (expected {expected_len} bytes, actual {actual_len})"
                    );
                    println!("    expected: {expected_preview}");
                    println!("    actual:   {actual_preview}");
                }
            }
        }
    }
    println!(
        "{} passed, {} failed, {} total",
        report.passed, report.failed, report.total
    );
}
