//! Everyday programs — a value into a variable, a literal into a place
//! with a written type, into a container and out again, a call through a
//! reference, a method call, a lambda called twice, branches joined, an
//! error passed on with `?`, a `fn` with `_` — one to a line of
//! `everyday.txt`. Each passes, under any order (G3).

use acvus_typeck_next::check_with;

#[test]
fn every_everyday_program_passes() {
    let programs: Vec<&str> = include_str!("everyday.txt").lines().filter(|l| !l.trim().is_empty()).collect();
    assert!(programs.len() >= 150);
    let mut failed = Vec::new();
    for program in programs {
        for order in [None, Some(1), Some(2)] {
            let report = check_with(program, order).unwrap_or_else(|e| panic!("{e}\n{program}"));
            if !report.passes() {
                let causes: Vec<String> = report.rejections.iter().map(|r| format!("{:?} at {:?}", r.cause, r.at)).collect();
                failed.push(format!("under order {order:?}: {program}\n    {}", causes.join("\n    ")));
                break;
            }
        }
    }
    assert!(failed.is_empty(), "{} programs do not pass:\n{}", failed.len(), failed.join("\n"));
}
