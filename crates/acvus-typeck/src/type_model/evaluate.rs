//! Choosing a where clause on the graph: the edges that read what a
//! [`Choice`] asks for, and the drawing of what it chose.
//!
//! The choosing is in `choose.rs` and draws nothing. Here each variable it
//! asks for is read by an `apply` edge from it ([`Mapping::Evaluate`]), one
//! layer at a time; at a use of a function of generics a variable of a
//! generic of the use is read as what is given for it. What the chosen
//! alternative says of the variables that were not read is drawn on them,
//! and where none holds they are the error.

use super::*;

/// A where clause being chosen on the graph.
pub struct Evaluation<S>
where
    S: TypeSystem,
{
    choice: Choice<S>,
    /// What an alternative says of these is not checked but drawn.
    draw_on: Vec<ClassId>,
    /// At a use of a function of generics: a variable read that is of a
    /// generic of the use is read as what is given for it.
    instance: Option<Instance>,
    /// The variable the edges of the evaluation are to.
    to: ClassId,
    /// The variable the choice asked for, whose layer is read next.
    reading: Option<ClassId>,
}

impl<S> Evaluation<S>
where
    S: TypeSystem,
{
    pub fn new(
        alternatives: Vec<Vec<Atom<S>>>,
        draw_on: Vec<ClassId>,
        instance: Option<Instance>,
        to: ClassId,
    ) -> Self {
        Self {
            choice: Choice::new(alternatives, draw_on.clone()),
            draw_on,
            instance,
            to,
            reading: None,
        }
    }

    pub fn to(&self) -> ClassId {
        self.to
    }
}

/// Begins choosing a where clause: reads what it asks for first, or draws
/// what it comes to where it asks for nothing.
pub(super) fn start<S, D>(mut evaluation: Evaluation<S>, draw: &mut D)
where
    S: TypeSystem,
    D: Draw<Lift<S>>,
{
    let outcome = evaluation.choice.advance();
    let to = evaluation.to;
    if conclude(evaluation, outcome, draw) == Quotient::Error {
        draw.below(to, Quotient::Error);
    }
}

/// One step of choosing: `read` is the layer of the variable asked for.
pub(super) fn evaluate<S, D>(
    evaluation: &Evaluation<S>,
    read: &Quotient<S>,
    draw: &mut D,
) -> Quotient<S>
where
    S: TypeSystem,
    D: Draw<Lift<S>>,
{
    let mut evaluation = evaluation.clone();
    // A variable of a generic this use gives is read as what is given.
    if let (Quotient::Generic(generic), Some(instance)) = (read, &evaluation.instance)
        && let Some(given) = generic.names.iter().find_map(|name| instance.of(*name))
    {
        let to = evaluation.to;
        draw.apply(Mapping::Evaluate(evaluation), given, to);
        return Quotient::Never;
    }
    let var = evaluation
        .reading
        .take()
        .expect("a layer is read of the variable asked for");
    let outcome = evaluation.choice.took(var, read.clone());
    conclude(evaluation, outcome, draw)
}

/// What a step of choosing comes to on the graph: the next variable read,
/// nothing, the chosen alternative drawn on what it is drawn on, or the
/// error where none holds.
fn conclude<S, D>(mut evaluation: Evaluation<S>, outcome: Outcome<S>, draw: &mut D) -> Quotient<S>
where
    S: TypeSystem,
    D: Draw<Lift<S>>,
{
    match outcome {
        Outcome::Read(next) => {
            evaluation.reading = Some(next);
            let to = evaluation.to;
            draw.apply(Mapping::Evaluate(evaluation), next, to);
            Quotient::Never
        }
        Outcome::Open => Quotient::Never,
        Outcome::Chosen(chosen) => {
            draw_chosen(&evaluation.draw_on, chosen, draw);
            Quotient::Never
        }
        // No alternative holds: what the clause would have said of is the
        // error, where the use is.
        Outcome::None => {
            for var in &evaluation.draw_on {
                draw.below(*var, Quotient::Error);
            }
            Quotient::Error
        }
    }
}

/// Draws what the chosen alternative says of each variable of `draw_on`.
fn draw_chosen<S, D>(draw_on: &[ClassId], chosen: Chosen<S>, draw: &mut D)
where
    S: TypeSystem,
    D: Draw<Lift<S>>,
{
    let Chosen { atoms, instead, .. } = chosen;
    // A variable of the candidate that is of its generic is, at this use,
    // the variable that was taken for the generic.
    let at_use = |var: ClassId| {
        instead
            .iter()
            .find(|(of, _)| *of == var)
            .map(|(_, taken)| *taken)
    };
    let in_use = |layer: Layer<S>| Layer {
        places: layer
            .places
            .into_iter()
            .map(|(place, vars)| {
                let vars = vars.iter().map(|var| at_use(var).unwrap_or(var)).collect();
                (place, vars)
            })
            .collect(),
        ..layer
    };
    for atom in atoms {
        let Subject::Var(var) = atom.subject() else {
            continue;
        };
        if !draw_on.contains(&var) {
            continue;
        }
        match atom {
            Atom::Within(_, Domain::Within(layer)) => {
                draw.above(var, Domain::Within(in_use(layer)));
            }
            Atom::Within(_, domain) => draw.above(var, domain),
            Atom::AtLeast(_, Quotient::Is(layer)) => draw.below(var, Quotient::Is(in_use(layer))),
            Atom::AtLeast(_, quotient) => draw.below(var, quotient),
            // The candidate's variables are of another phase: what they are
            // is taken across, or, where one is of a generic, the variable
            // taken for it is.
            // Where it is of a generic of the candidate, it is one type with
            // what was taken for the generic: the generic is invariant.
            Atom::Below(_, declared) => match at_use(declared) {
                Some(taken) => {
                    draw.bound_between([var, taken], [var, taken]);
                }
                None => draw.expect(Demand::Identity, var, declared),
            },
            Atom::Above(_, declared) => match at_use(declared) {
                Some(taken) => {
                    draw.bound_between([taken], [var]);
                }
                None => draw.apply(Mapping::Identity, declared, var),
            },
            // A value that is held is not read, so its stack is not known
            // here: what it is adjusted to is drawn by the drawing of the
            // use, which knows its stack (a literal's is empty).
            Atom::Adjusted(..) => {}
        }
    }
}

impl<S> Clone for Evaluation<S>
where
    S: TypeSystem,
{
    fn clone(&self) -> Self {
        Self {
            choice: self.choice.clone(),
            draw_on: self.draw_on.clone(),
            instance: self.instance.clone(),
            to: self.to,
            reading: self.reading,
        }
    }
}
