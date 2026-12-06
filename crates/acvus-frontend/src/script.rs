//! A script, drawn: a function whose parameters are the inputs it reads, and
//! whose result is what its tail and each `return` give.

use acvus_ast::Script;
use acvus_utils::Interner;

use crate::body::Drawer;
use crate::{Drawn, Names, inputs};

/// Draws `script`, which sees `names` from outside it.
pub fn draw_script(interner: &Interner, names: &Names, script: &Script) -> Drawn {
    let mut drawer = Drawer::new(interner, names);
    drawer.uses(&script.uses);
    let result = drawer.open(None);
    let parameters = drawer.inputs(inputs::read_in(&script.stmts, script.tail.as_deref()));
    for stmt in &script.stmts {
        drawer.stmt(stmt);
    }
    let given = match &script.tail {
        Some(tail) => drawer.expr(tail),
        None => drawer.unit(),
    };
    let function = drawer.close(given, &parameters);
    drawer.finish(function, result)
}
