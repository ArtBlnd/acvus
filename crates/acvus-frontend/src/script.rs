//! A script, drawn: a function whose parameters are the inputs it reads, and
//! whose result is its tail's value and each value it returns.

use acvus_ast::Script;
use acvus_utils::Interner;

use crate::body::Drawer;
use crate::{Drawn, Names};

/// Draws `script`, which sees `names` from outside it.
pub fn draw_script(interner: &Interner, names: &Names, script: &Script) -> Drawn {
    let mut drawer = Drawer::new(interner, names);
    drawer.uses(&script.uses);
    let frame = drawer.open();
    for stmt in &script.stmts {
        drawer.stmt(stmt);
    }
    let given = match &script.tail {
        Some(tail) => drawer.expr(tail),
        None => drawer.unit(),
    };
    let inputs = drawer.inputs();
    drawer.close(frame, given, &inputs);
    drawer.finish(frame)
}
