//! What one graph lets another apply.
//!
//! A graph is solved by itself, and its classes are its own. A candidate that
//! is to be applied in another graph is carried there as what its parameters
//! and its result are, with no class named: [`Typing::export`] reads that
//! from one graph, and [`Typing::import`] draws it in another as a candidate
//! that is declared.

use std::collections::HashMap;

use acvus_utils::{Astr, QualifiedRef};

use super::{Constructor, Exact, Indexed, Mutability, Typing};
use crate::ClassId;

/// A candidate as it is carried from one graph to another.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Exported {
    pub parameters: Vec<Shape>,
    pub result: Shape,
    /// What the candidate requires of its variables: its `where` clauses.
    pub requirements: Vec<Required>,
}

/// One thing a candidate requires of its variables: that something of this
/// name takes `arguments` and gives `result`.
///
/// What is of that name is not carried: it is whatever the graph the
/// candidate is drawn in has by it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Required {
    pub name: QualifiedRef,
    pub arguments: Vec<Shape>,
    pub result: Shape,
}

/// A type that names no class of any graph.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Shape {
    /// A variable of the candidate: the same number is the same variable.
    Variable(usize),
    Never,
    Exact(Exact, Vec<Shape>),
    Ref(Mutability, Box<Shape>),
    Object(Vec<(Astr, Shape)>),
    Enum(QualifiedRef, Vec<(Astr, Shape)>),
    ErrorVariants(Vec<(Astr, Shape)>),
}

/// A candidate that was drawn from what another graph exported: the classes
/// it is here.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Imported {
    /// The class whose signature the candidate is: what is applied.
    pub candidate: ClassId,
    pub parameters: Vec<ClassId>,
    pub result: ClassId,
    /// What each requirement gives, in their order. What an application
    /// chose for a requirement is read at the class that application has in
    /// the place of this one.
    pub requirements: Vec<ClassId>,
}

/// Why a candidate is not carried to another graph.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NotExported {
    /// This class of it is refused.
    Refused(ClassId),
    /// This class of it is a brand, which is of a scope of its own graph.
    Brand(ClassId),
}

impl Typing {
    /// The candidate of `parameters` and `result`, as another graph is to
    /// have it. It is read as the graph has it now: export what is solved.
    ///
    /// A class of it that has no value is a variable of what is exported,
    /// whatever it was made as: a graph that is solved down to its variables
    /// is solved.
    ///
    /// # Errors
    /// A class of it is refused, or is a brand.
    pub fn export(
        &mut self,
        parameters: &[ClassId],
        result: ClassId,
    ) -> Result<Exported, NotExported> {
        self.export_requiring(parameters, result, &[])
    }

    /// As [`Typing::export`], of a candidate that requires each of
    /// `requirements` of its variables: the name of what is required, its
    /// arguments, and what it gives.
    ///
    /// # Errors
    /// A class of it is refused, or is a brand.
    pub fn export_requiring(
        &mut self,
        parameters: &[ClassId],
        result: ClassId,
        requirements: &[(QualifiedRef, Vec<ClassId>, ClassId)],
    ) -> Result<Exported, NotExported> {
        let mut variables = HashMap::new();
        let parameters = parameters
            .iter()
            .map(|parameter| self.shape(*parameter, &mut variables))
            .collect::<Result<Vec<Shape>, NotExported>>()?;
        let result = self.shape(result, &mut variables)?;
        let mut required = Vec::with_capacity(requirements.len());
        for (name, arguments, gives) in requirements {
            let arguments = arguments
                .iter()
                .map(|argument| self.shape(*argument, &mut variables))
                .collect::<Result<Vec<Shape>, NotExported>>()?;
            required.push(Required {
                name: *name,
                arguments,
                result: self.shape(*gives, &mut variables)?,
            });
        }
        Ok(Exported {
            parameters,
            result,
            requirements: required,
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

    /// Draws `exported` here as a candidate, to be applied as any other.
    ///
    /// `named` gives the candidates this graph has by a name, for what
    /// `exported` requires: whoever applies it chooses among those.
    pub fn import<F>(&mut self, exported: &Exported, mut named: F) -> Imported
    where
        F: FnMut(QualifiedRef) -> Vec<ClassId>,
    {
        let mut variables = HashMap::new();
        let parameters: Vec<ClassId> = exported
            .parameters
            .iter()
            .map(|parameter| self.drawn(parameter, &mut variables))
            .collect();
        let result = self.drawn(&exported.result, &mut variables);
        if exported.requirements.is_empty() {
            return Imported {
                candidate: self.candidate(&parameters, result),
                parameters,
                result,
                requirements: Vec::new(),
            };
        }
        let candidate = self.candidate_class();
        let mut requirements = Vec::with_capacity(exported.requirements.len());
        for required in &exported.requirements {
            let arguments: Vec<ClassId> = required
                .arguments
                .iter()
                .map(|argument| self.drawn(argument, &mut variables))
                .collect();
            let gives = self.drawn(&required.result, &mut variables);
            let candidates = named(required.name);
            self.require(candidate, &candidates, &arguments, gives);
            requirements.push(gives);
        }
        self.candidate_of(candidate, &parameters, result);
        Imported {
            candidate,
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
