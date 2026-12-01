//! What one graph lets another apply.
//!
//! A graph is solved by itself, and its classes are its own. A function is a
//! type, and what a unit lets another apply is that type as it is, carried
//! with no class named: what its parameters and its result are, and what it
//! requires. [`Typing::export`] reads it from the class the function is, and
//! [`Typing::import`] draws it in another graph as a function there.
//!
//! What a function requires may be a call of something by its name. The
//! functions of that name are not carried: they are whatever the graph the
//! function is drawn in has by it.

use std::collections::HashMap;

use acvus_utils::{Astr, QualifiedRef};

use super::{Constraint, Constructor, Exact, Indexed, Mutability, Typing};
use crate::ClassId;

/// A function as it is carried from one graph to another.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Exported {
    pub parameters: Vec<Shape>,
    pub result: Shape,
    /// What the function requires: what was left where it was written, and
    /// its `where` clauses.
    pub requires: Vec<Required>,
}

/// One thing a function requires, of shapes and not of classes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Required {
    Identity {
        below: Shape,
        above: Vec<Shape>,
    },
    Join {
        below: Shape,
        above: Vec<Shape>,
    },
    Adjustment {
        below: Shape,
        above: Vec<Shape>,
    },
    Call {
        callee: Callee,
        arguments: Vec<Shape>,
        result: Shape,
    },
}

/// What a required call calls.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Callee {
    /// Whatever the graph the function is drawn in has by this name.
    Named(QualifiedRef),
    /// What this is: a variable of the function, as in `T(..) -> ..`.
    Is(Shape),
}

/// A type that names no class of any graph.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Shape {
    /// A variable of the function: the same number is the same variable.
    Variable(usize),
    Never,
    Exact(Exact, Vec<Shape>),
    Ref(Mutability, Box<Shape>),
    Object(Vec<(Astr, Shape)>),
    Enum(QualifiedRef, Vec<(Astr, Shape)>),
    ErrorVariants(Vec<(Astr, Shape)>),
}

/// A function that was drawn from what another graph exported: the classes
/// it is here.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Imported {
    /// The class of the function: what is applied.
    pub function: ClassId,
    pub parameters: Vec<ClassId>,
    pub result: ClassId,
    /// What each requirement gives, in their order: of a call what the call
    /// gives, of anything else its lower end. What an application chose for
    /// a requirement is read at the class that application has in the place
    /// of this one.
    pub requirements: Vec<ClassId>,
}

/// Why a function is not carried to another graph.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NotExported {
    /// This class is not a function: nothing has said it is one yet, or it
    /// is something else.
    NotAFunction(ClassId),
    /// This class of it is refused.
    Refused(ClassId),
    /// This class of it is a brand, which is of a scope of its own graph.
    Brand(ClassId),
    /// It requires a call of this class, which is neither a variable of the
    /// function nor of a name that was given: there is nothing to carry it
    /// as.
    Unnamed(ClassId),
}

impl Typing {
    /// The function `function` is, as another graph is to have it. It is
    /// read as the graph has it now: export what is solved.
    ///
    /// A class of it that has no value is a variable of what is exported,
    /// whatever it was made as: a graph that is solved down to its variables
    /// is solved.
    ///
    /// `name_of` gives the name a class that the function requires a call of
    /// stands for, where it stands for one. A required call of a class that
    /// has no name and no value is a call of a variable.
    ///
    /// # Errors
    /// The class is not a function, a class of it is refused or is a brand,
    /// or it requires a call of what cannot be carried.
    pub fn export<F>(&mut self, function: ClassId, mut name_of: F) -> Result<Exported, NotExported>
    where
        F: FnMut(ClassId) -> Option<QualifiedRef>,
    {
        let not_a_function = NotExported::NotAFunction(function);
        let (value, parts) = self.solver.quotient(function).ok_or(not_a_function)?;
        let Some(Constructor::Exact(Exact::Fn(arity))) = value.constructor() else {
            return Err(not_a_function);
        };
        let constraints = value
            .requires()
            .map(|requires| requires.constraints.clone())
            .unwrap_or_default();
        let parts = parts.to_vec();
        if parts.len() != arity + 1 {
            return Err(not_a_function);
        }

        let mut variables = HashMap::new();
        let mut shapes = |typing: &mut Self, ids: &[ClassId]| -> Result<Vec<Shape>, NotExported> {
            ids.iter()
                .map(|id| typing.shape(*id, &mut variables))
                .collect()
        };
        let parameters = shapes(self, &parts[..arity])?;
        let result = shapes(self, &parts[arity..])?.remove(0);
        let mut requires = Vec::with_capacity(constraints.len());
        for constraint in &constraints {
            requires.push(match constraint {
                Constraint::Identity { below, above } => Required::Identity {
                    below: shapes(self, &[*below])?.remove(0),
                    above: shapes(self, above)?,
                },
                Constraint::Join { below, above } => Required::Join {
                    below: shapes(self, &[*below])?.remove(0),
                    above: shapes(self, above)?,
                },
                Constraint::Adjustment { below, above } => Required::Adjustment {
                    below: shapes(self, &[*below])?.remove(0),
                    above: shapes(self, above)?,
                },
                Constraint::Call {
                    callees,
                    arguments,
                    result,
                } => {
                    // One name for all it may call, or the one variable it
                    // is a call of.
                    let mut names: Vec<QualifiedRef> = Vec::with_capacity(callees.len());
                    let mut unnamed = Vec::new();
                    for callee in callees {
                        match name_of(*callee) {
                            Some(name) if !names.contains(&name) => names.push(name),
                            Some(_) => {}
                            None => unnamed.push(*callee),
                        }
                    }
                    let callee = match (names.as_slice(), unnamed.as_slice()) {
                        ([name], []) => Callee::Named(*name),
                        ([], [variable]) if self.solver.quotient(*variable).is_none() => {
                            Callee::Is(shapes(self, &[*variable])?.remove(0))
                        }
                        (_, [unnamed, ..]) => return Err(NotExported::Unnamed(*unnamed)),
                        _ => return Err(NotExported::Unnamed(callees[0])),
                    };
                    Required::Call {
                        callee,
                        arguments: shapes(self, arguments)?,
                        result: shapes(self, &[*result])?.remove(0),
                    }
                }
            });
        }
        Ok(Exported {
            parameters,
            result,
            requires,
        })
    }

    fn shape(
        &mut self,
        id: ClassId,
        variables: &mut HashMap<ClassId, usize>,
    ) -> Result<Shape, NotExported> {
        let class = self.solver.find(id);
        let Some((value, parts)) = self.solver.quotient(id) else {
            let next = variables.len();
            return Ok(Shape::Variable(*variables.entry(class).or_insert(next)));
        };
        let constructor = value.constructor().ok_or(NotExported::Refused(id))?;
        let parts = parts.to_vec();
        let mut shapes = Vec::with_capacity(parts.len());
        for part in parts {
            shapes.push(self.shape(part, variables)?);
        }
        let mut by_name = |typing: &Self, set| -> Vec<(Astr, Shape)> {
            let names = typing.context.names(set);
            names.iter().copied().zip(shapes.drain(..)).collect()
        };
        Ok(match constructor {
            Constructor::Never => Shape::Never,
            Constructor::Exact(Exact::Brand(_)) => return Err(NotExported::Brand(id)),
            Constructor::Indexed(Indexed::Object(set)) => Shape::Object(by_name(self, set)),
            Constructor::Indexed(Indexed::Enum(name, set)) => Shape::Enum(name, by_name(self, set)),
            Constructor::Indexed(Indexed::ErrorVariants(set)) => {
                Shape::ErrorVariants(by_name(self, set))
            }
            Constructor::Indexed(Indexed::Ref(mutability)) => {
                let refers_to = shapes.pop().expect("a reference refers to something");
                Shape::Ref(mutability, Box::new(refers_to))
            }
            Constructor::Exact(exact) => Shape::Exact(exact, shapes),
        })
    }

    /// Draws `exported` here as a function, to be applied as any other.
    ///
    /// `named` gives the functions this graph has by a name, for the calls
    /// `exported` requires by name: whoever applies it chooses among those.
    pub fn import<F>(&mut self, exported: &Exported, mut named: F) -> Imported
    where
        F: FnMut(QualifiedRef) -> Vec<ClassId>,
    {
        let mut variables = HashMap::new();
        let mut classes = |typing: &mut Self, shapes: &[Shape]| -> Vec<ClassId> {
            shapes
                .iter()
                .map(|shape| typing.drawn(shape, &mut variables))
                .collect()
        };
        let parameters = classes(self, &exported.parameters);
        let result = classes(self, std::slice::from_ref(&exported.result))[0];
        let function = self.function_class();
        let mut requirements = Vec::with_capacity(exported.requires.len());
        for required in &exported.requires {
            requirements.push(match required {
                Required::Identity { below, above } => {
                    let below = classes(self, std::slice::from_ref(below))[0];
                    for end in classes(self, above) {
                        self.identity_in(function, below, end);
                    }
                    below
                }
                Required::Join { below, above } => {
                    let below = classes(self, std::slice::from_ref(below))[0];
                    let above = classes(self, above);
                    self.join_in(function, below, &above);
                    below
                }
                Required::Adjustment { below, above } => {
                    let below = classes(self, std::slice::from_ref(below))[0];
                    for end in classes(self, above) {
                        self.adjust_in(function, below, end);
                    }
                    below
                }
                Required::Call {
                    callee,
                    arguments,
                    result,
                } => {
                    let callees = match callee {
                        Callee::Named(name) => named(*name),
                        Callee::Is(shape) => classes(self, std::slice::from_ref(shape)),
                    };
                    let arguments = classes(self, arguments);
                    let gives = classes(self, std::slice::from_ref(result))[0];
                    self.require(function, &callees, &arguments, gives);
                    gives
                }
            });
        }
        self.function_of(function, &parameters, result);
        Imported {
            function,
            parameters,
            result,
            requirements,
        }
    }

    fn drawn(&mut self, shape: &Shape, variables: &mut HashMap<usize, ClassId>) -> ClassId {
        let mut named = |typing: &mut Self, fields: &[(Astr, Shape)]| -> Vec<(Astr, ClassId)> {
            fields
                .iter()
                .map(|(name, field)| (*name, typing.drawn(field, variables)))
                .collect()
        };
        match shape {
            Shape::Variable(number) => {
                if let Some(class) = variables.get(number) {
                    return *class;
                }
                let class = self.variable();
                variables.insert(*number, class);
                class
            }
            Shape::Never => self.never(),
            Shape::Object(fields) => {
                let fields = named(self, fields);
                self.object(fields)
            }
            Shape::Enum(name, variants) => {
                let variants = named(self, variants);
                self.variants(*name, variants)
            }
            Shape::ErrorVariants(variants) => {
                let variants = named(self, variants);
                self.error_variants(variants)
            }
            Shape::Ref(mutability, refers_to) => {
                let refers_to = self.drawn(refers_to, variables);
                self.value(Indexed::Ref(*mutability), vec![refers_to])
            }
            Shape::Exact(exact, parts) => {
                let parts = parts
                    .iter()
                    .map(|part| self.drawn(part, variables))
                    .collect();
                self.value(*exact, parts)
            }
        }
    }
}
