//! CLI runner for `.case` files in `acvus-typeck-model-next`.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use acvus_typeck_model_next::case::check_case_str;

fn main() -> ExitCode {
    let mut trace = false;
    let mut targets: Vec<PathBuf> = Vec::new();

    for arg in env::args().skip(1) {
        if arg == "--trace" {
            trace = true;
        } else {
            targets.push(PathBuf::from(arg));
        }
    }

    if targets.is_empty() {
        let default_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("cases");
        targets.push(default_dir);
    }

    let mut files = Vec::new();
    for target in &targets {
        collect_case_files(target, &mut files);
    }
    files.sort();

    if files.is_empty() {
        eprintln!("no `.case` files found in {targets:?}");
        return ExitCode::FAILURE;
    }

    let mut passed = 0usize;
    let mut failed = 0usize;
    for path in &files {
        let src = match fs::read_to_string(path) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("FAIL {}: {e}", path.display());
                failed += 1;
                continue;
            }
        };
        match check_case_str(&src) {
            Ok(report) => {
                if trace {
                    println!("=== TRACE {} ===", path.display());
                    for ev in &report.outcome.trace {
                        println!("  {ev:?}");
                    }
                }
                if report.is_ok() {
                    println!("PASS {}", path.display());
                    passed += 1;
                } else {
                    println!("FAIL {}", path.display());
                    for err in &report.errors {
                        println!("  - {err}");
                    }
                    failed += 1;
                }
            }
            Err(parse_err) => {
                println!("FAIL {} (parse/type-resolve): {parse_err}", path.display());
                failed += 1;
            }
        }
    }

    println!("\nSummary: {passed} passed, {failed} failed ({} total)", files.len());
    if failed == 0 {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

fn collect_case_files(path: &Path, out: &mut Vec<PathBuf>) {
    if path.is_file() {
        if path.extension().is_some_and(|ext| ext == "case") {
            out.push(path.to_path_buf());
        }
        return;
    }
    let Ok(entries) = fs::read_dir(path) else {
        return;
    };
    let mut sorted: Vec<PathBuf> = entries.filter_map(|e| e.ok().map(|d| d.path())).collect();
    sorted.sort();
    for child in sorted {
        collect_case_files(&child, out);
    }
}
