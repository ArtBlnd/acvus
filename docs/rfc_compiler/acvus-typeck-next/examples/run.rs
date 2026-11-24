//! Prints the verdict of the program read from standard input.

use std::io::Read;

fn main() {
    let mut src = String::new();
    std::io::stdin().read_to_string(&mut src).expect("standard input is text");
    let seed = std::env::args().nth(1).and_then(|s| s.parse().ok());
    match acvus_typeck_next::check_with(&src, seed) {
        Err(error) => println!("syntax: {error}"),
        Ok(report) => {
            println!("{}", if report.passes() { "pass" } else { "reject" });
            for (name, ty) in &report.types {
                println!("  {name}: {ty}");
            }
            for (name, sig) in &report.signatures {
                println!("  fn {sig}  ({name})");
            }
            for rejection in &report.rejections {
                println!("  {rejection}");
            }
        }
    }
}
