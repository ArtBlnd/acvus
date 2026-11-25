//! The trace of a solve: every vertex made, relation recorded, property
//! settled, rule made pending and applied, component judged and rejection
//! given, in the order the solver did them.
//!
//! A vertex is written `v12‹text›`: its number and the piece of program
//! text it was made for. The text is the vertex's own, whatever it has
//! been merged with since, so a line reads the same wherever in the solve
//! it stands; that two vertices are one is its own line (`same`).
//!
//! Nothing here is read by the solver. `Graph::trace` is `None` unless a
//! trace was asked for (`check::check_traced`, the `trace` binary).

use crate::graph::{ClassCtor, Decision, Graph, Kind, V};
use crate::order::{Domain, Head, Position};
use crate::reject::Cause;

#[derive(Clone, Debug)]
pub enum Event {
    /// §1.2: a vertex is made, a type vertex or a scheme vertex.
    Vertex { v: V, kind: Kind },
    /// §1.2: the text or a declaration writes a head on the vertex.
    Head { v: V, head: Head },
    /// T5: a domain is registered on the vertex.
    Domain { v: V, domain: Domain },
    /// §1.2: `child` is the child vertex of `parent` at `position`.
    Child { parent: V, position: Position, child: V },
    /// S2: a general lower bound.
    Lower { lower: V, upper: V },
    /// §1.2: a parameter upper bound.
    ParamUpper { arg: V, upper: V },
    /// B4: the edge of `as _`.
    As { operand: V, result: V },
    /// S1: the two are one vertex from here on.
    Same { a: V, b: V },
    /// S3: the constructor of the vertex's class, as the vertex has it.
    Ctor { v: V, value: ClassCtor },
    /// S3: a source of constructor comes to the class of the vertex:
    /// what the sources of the class give with it, and what the vertex had
    /// its constructor settled as before, if it had.
    Source { v: V, ctor: crate::order::Ctor, class: ClassCtor, settled: Option<ClassCtor> },
    /// S2-1: two lower-bound classes become one: what the sources of each
    /// gave, and what a vertex of each had its constructor settled as.
    Classes { a: V, b: V, sources: [Option<ClassCtor>; 2], settled: [Option<ClassCtor>; 2] },
    /// S6: everything the decision of the vertex is taken from, at once —
    /// the heads written on it, its lower bounds and `as _` operands with
    /// their decisions, its upper bounds with theirs where the lower
    /// bounds give no head, and its domains.
    Inputs {
        v: V,
        written: Vec<Head>,
        lowers: Vec<(V, Option<Decision>)>,
        uppers: Option<Vec<(V, Option<Decision>)>>,
        domains: Vec<Domain>,
    },
    /// S6: the decision of the vertex.
    Decided { v: V, decision: Decision },
    /// A relation a decision is read from came to a vertex after its
    /// decision. `breaks`: the vertex was decided to a head (G2).
    Late { what: &'static str, on: V, decision: Decision, breaks: bool },
    /// S4-3: the full decision of the vertex.
    Full { v: V, ok: bool },
    /// A rule begins to be pending.
    Pending { id: usize, rule: String },
    /// A pending rule is applied: what it settled on.
    Applied { id: usize, outcome: String },
    /// S7 or one of the three rules of S9 judges these.
    Judged { by: &'static str, members: Vec<String> },
    /// R1: a rejection.
    Rejected { cause: Cause, at: Vec<String>, because: Vec<String> },
}

fn label(g: &Graph, v: V) -> String {
    format!("v{}\u{2039}{}\u{203a}", v.0, g.own_name(v))
}

/// A `Debug` text with each `V(n)` in it written as the vertex's label.
fn with_labels(g: &Graph, text: &str) -> String {
    let mut out = String::new();
    let mut rest = text;
    while let Some(at) = rest.find("V(") {
        let digits: String = rest[at + 2..].chars().take_while(char::is_ascii_digit).collect();
        let closed = rest[at + 2 + digits.len()..].starts_with(')');
        match digits.parse::<u32>() {
            Ok(id) if closed && id < g.made() => {
                out.push_str(&rest[..at]);
                out.push_str(&label(g, V(id)));
                rest = &rest[at + 3 + digits.len()..];
            }
            _ => {
                out.push_str(&rest[..at + 2]);
                rest = &rest[at + 2..];
            }
        }
    }
    out.push_str(rest);
    g.own_text(&out)
}

/// The events as lines of text.
pub fn render(g: &Graph, events: &[Event]) -> Vec<String> {
    let v = |v: &V| label(g, *v);
    let line = |event: &Event| match event {
        Event::Vertex { v: made, kind } => format!("vertex   {} {kind:?}", v(made)),
        Event::Head { v: on, head } => format!("head     {} := {head:?}", v(on)),
        Event::Domain { v: on, domain } => format!("domain   {} := {domain:?}", v(on)),
        Event::Child { parent, position, child } => {
            format!("child    {} at {position:?} of {}", v(child), v(parent))
        }
        Event::Lower { lower, upper } => format!("lower    {} \u{2264} {}", v(lower), v(upper)),
        Event::ParamUpper { arg, upper } => format!("upper    {} under the parameter {}", v(arg), v(upper)),
        Event::As { operand, result } => format!("as       {} \u{2192} {}", v(operand), v(result)),
        Event::Same { a, b } => format!("same     {} = {}", v(a), v(b)),
        Event::Ctor { v: of, value } => format!("ctor     {} = {value:?}", v(of)),
        Event::Source { v: of, ctor, class, settled } => {
            let late = match settled {
                Some(settled) if settled != class => format!("  LATE: the vertex has its constructor as {settled:?}"),
                _ => String::new(),
            };
            format!("source   {} brings {ctor:?} to its class: the sources give {class:?}{late}", v(of))
        }
        Event::Classes { a, b, sources, settled } => {
            let together = match sources {
                [None, other] | [other, None] => other.clone(),
                [Some(ClassCtor::Absent), other] | [other, Some(ClassCtor::Absent)] => other.clone(),
                [Some(x), Some(y)] if x == y => Some(x.clone()),
                _ => Some(ClassCtor::Conflict),
            };
            let late = settled.iter().flatten().any(|had| Some(had) != together.as_ref());
            let late = if late { format!("  LATE: settled before as {settled:?}") } else { String::new() };
            format!(
                "classes  of {} and {} are one: their sources gave {:?} and {:?}, together {together:?}{late}",
                v(a),
                v(b),
                sources[0],
                sources[1]
            )
        }
        Event::Inputs { v: of, written, lowers, uppers, domains } => {
            let decided = |d: &Option<Decision>| match d {
                Some(decision) => format!("{decision:?}"),
                None => "UNDECIDED".to_string(),
            };
            let pairs = |pairs: &[(V, Option<Decision>)]| {
                pairs.iter().map(|(of, d)| format!("{} = {}", v(of), decided(d))).collect::<Vec<_>>().join(", ")
            };
            let uppers = match uppers {
                Some(uppers) => format!(" upper [{}]", pairs(uppers)),
                None => String::new(),
            };
            format!("inputs   {} written {written:?} lower [{}]{uppers} domain {domains:?}", v(of), pairs(lowers))
        }
        Event::Decided { v: of, decision } => format!("decide   {} = {decision:?}", v(of)),
        Event::Late { what, on, decision, breaks } => {
            let mark = if *breaks { "LATE    " } else { "late    " };
            format!("{mark} {what} comes to {}, which already has the decision {decision:?}", v(on))
        }
        Event::Full { v: of, ok } => format!("full     {} = {ok}", v(of)),
        Event::Pending { id, rule } => format!("pending  #{id} {}", with_labels(g, rule)),
        Event::Applied { id, outcome } => format!("apply    #{id} => {}", with_labels(g, outcome)),
        Event::Judged { by, members } => {
            let members: Vec<String> = members.iter().map(|m| with_labels(g, m)).collect();
            format!("judge    {by}: {}", members.join(", "))
        }
        Event::Rejected { cause, at, because } => {
            let names = |sites: &[String]| sites.iter().map(|s| g.own_text(s)).collect::<Vec<_>>().join(", ");
            format!("REJECT   {cause:?} at [{}] because of [{}]", names(at), names(because))
        }
    };
    events.iter().map(line).collect()
}
