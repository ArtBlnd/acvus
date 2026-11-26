//! Integration test runner executing every `.case` file under `cases/`.

use std::fs;
use std::path::{Path, PathBuf};

use acvus_typeck_model_next::case::check_case_str;

#[test]
fn all_cases_hold() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("cases");
    let mut files = Vec::new();
    collect_cases(&dir, &mut files);
    files.sort();
    assert!(!files.is_empty(), "expected `.case` files under {}", dir.display());

    let mut failures = Vec::new();
    for path in &files {
        let rel = path.strip_prefix(&dir).unwrap_or(path);
        let src = fs::read_to_string(path)
            .unwrap_or_else(|e| panic!("failed reading {}: {e}", path.display()));
        match check_case_str(&src) {
            Ok(report) => {
                if !report.is_ok() {
                    failures.push(format!(
                        "{}:\n  {}",
                        rel.display(),
                        report.errors.join("\n  ")
                    ));
                }
            }
            Err(parse_err) => {
                failures.push(format!("{} (parse): {parse_err}", rel.display()));
            }
        }
    }

    assert!(
        failures.is_empty(),
        "{} of {} case(s) failed:\n\n{}",
        failures.len(),
        files.len(),
        failures.join("\n\n")
    );
}

fn collect_cases(path: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(path) else {
        return;
    };
    let mut sorted: Vec<PathBuf> = entries.filter_map(|e| e.ok().map(|d| d.path())).collect();
    sorted.sort();
    for child in sorted {
        if child.is_dir() {
            collect_cases(&child, out);
        } else if child.extension().is_some_and(|ext| ext == "case") {
            out.push(child);
        }
    }
}
