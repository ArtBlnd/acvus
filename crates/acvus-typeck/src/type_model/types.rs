//! The type system of Acvus, as the solver is given it.

use super::decide::decide;
use super::{Advanced, Axiom, Context, Generalize, Instantiate, Quotient, TypeDomain};
use crate::{ClassId, Decided, Generalized, Held, Instantiated, Read, Stage, TypeModel};

/// The Acvus type system.
///
/// | The solver's | is |
/// |---|---|
/// | domain | [`TypeDomain`]: what is known of what has no value |
/// | quotient | [`Quotient`]: one type, or what was refused |
/// | signature | [`Generalize`]: a query of what is above, then its result |
/// | instance | [`Instantiate`]: a query of what is below, then its result |
/// | where clause | a stack of [`Axiom`]s: empty, the classes are one as they are |
/// | context | [`Context`]: what constructors and domains name |
///
/// Each of the three things the solver asks is said where its subject is:
/// the quotient of a class in the module `decide`, and the other two in
/// [`Instantiate::advance`] and [`Generalize::advance`].
pub struct Types;

impl TypeModel for Types {
    type Domain = TypeDomain;
    type Quotient = Quotient;
    type Signature = Generalize;
    type Instance = Instantiate;
    type WhereClause = Vec<Axiom>;
    type Context = Context;

    fn decide<'g, N, B, R>(
        nodes: N,
        below: B,
        said: Option<Vec<Axiom>>,
        read: &mut R,
        stage: Stage,
        context: &mut Context,
    ) -> Option<Decided<Quotient>>
    where
        N: Iterator<Item = Held<'g, Types>>,
        B: Iterator<Item = ClassId>,
        R: Read<'g, Types>,
    {
        decide(nodes, below, said, read, stage, context)
    }

    fn instantiate<'g, S, R>(
        so_far: Instantiate,
        signatures: S,
        holes: &[ClassId],
        read: &mut R,
        stage: Stage,
        context: &mut Context,
    ) -> Instantiated<Types>
    where
        S: Iterator<Item = (ClassId, &'g Generalize)>,
        R: Read<'g, Types>,
    {
        let Advanced {
            so_far,
            holes,
            said,
        } = so_far.advance(signatures, holes, read, stage, context);
        match so_far {
            Instantiate::Result { .. } | Instantiate::Open { .. } => Instantiated::Ready {
                so_far,
                where_clauses: said,
            },
            Instantiate::Query { .. } => Instantiated::Pending {
                so_far,
                holes,
                where_clauses: said,
            },
        }
    }

    fn generalize<'g, I, A, R>(
        so_far: Generalize,
        instances: I,
        _: A,
        read: &mut R,
        stage: Stage,
        _: &mut Context,
    ) -> Generalized<Generalize>
    where
        I: Iterator<Item = &'g Instantiate>,
        A: Iterator<Item = ClassId>,
        R: Read<'g, Types>,
    {
        match so_far.advance(instances, read, stage) {
            result @ Generalize::Result { .. } => Generalized::Ready(result),
            query @ Generalize::Query { .. } => Generalized::Pending(query),
        }
    }
}
