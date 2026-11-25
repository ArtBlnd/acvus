//! Prints what the checker does with a program: the verdict, the types,
//! the rejections, and the complete trace of each solve (`trace`).
//!
//! ```text
//! trace [--order N] [--result] (PROGRAM | --file PATH | -)
//! ```
//!
//! `--order N` takes the N-th of the orders G3 leaves open instead of the
//! order written; `--result` leaves the trace out; `-` reads the program
//! from standard input.

use std::io::Read;
use std::process::ExitCode;

use acvus_typeck_next::{check_traced, check_with};

const USAGE: &str = "usage: trace [--order N] [--result] (PROGRAM | --file PATH | -)";

struct Asked {
    order: Option<u64>,
    result_only: bool,
    program: String,
}

fn asked() -> Result<Asked, String> {
    let mut order = None;
    let mut result_only = false;
    let mut program = None;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--order" => {
                let n = args.next().ok_or("--order takes a number")?;
                order = Some(n.parse().map_err(|_| format!("--order takes a number, not `{n}`"))?);
            }
            "--result" => result_only = true,
            "--file" => {
                let path = args.next().ok_or("--file takes a path")?;
                program = Some(std::fs::read_to_string(&path).map_err(|e| format!("{path}: {e}"))?);
            }
            "-" => {
                let mut text = String::new();
                std::io::stdin().read_to_string(&mut text).map_err(|e| e.to_string())?;
                program = Some(text);
            }
            text if program.is_none() => program = Some(text.to_string()),
            extra => return Err(format!("unexpected argument `{extra}`")),
        }
    }
    let program = program.ok_or("no program given")?;
    Ok(Asked { order, result_only, program })
}

fn main() -> ExitCode {
    let asked = match asked() {
        Ok(asked) => asked,
        Err(error) => {
            eprintln!("{error}\n{USAGE}");
            return ExitCode::from(2);
        }
    };
    let checked = match asked.result_only {
        true => check_with(&asked.program, asked.order),
        false => check_traced(&asked.program, asked.order),
    };
    let report = match checked {
        Ok(report) => report,
        Err(error) => {
            eprintln!("the program does not read: {error}");
            return ExitCode::from(2);
        }
    };
    for line in &report.trace {
        println!("{line}");
    }
    println!("==== result");
    println!("{}", if report.passes() { "PASS" } else { "REJECT" });
    for (name, sig) in &report.signatures {
        println!("fn {name}: {sig}");
    }
    for (name, ty) in &report.types {
        println!("{name}: {ty}");
    }
    for rejection in &report.rejections {
        println!("{rejection}");
    }
    if report.passes() { ExitCode::SUCCESS } else { ExitCode::from(1) }
}
