//! The type system of Acvus, as the solver is given it.

use super::decide::decide;
use super::{Advanced, Axiom, Context, Generalize, Instantiate, Quotient, TypeDomain};
use crate::{
    ClassId, Decided, Generalized, Held, Instantiated, ReadAbove, ReadBelow, Stage, TypeModel,
};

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

    fn decide<'g, N, R>(
        nodes: N,
        said: Option<Vec<Axiom>>,
        read: &mut R,
        stage: Stage,
        context: &mut Context,
    ) -> Option<Decided<Quotient>>
    where
        N: Iterator<Item = Held<'g, Types>>,
        R: ReadBelow<'g, Types>,
    {
        decide(nodes, said, read, stage, context)
    }

    fn instantiate<'g, S, R>(
        so_far: Instantiate,
        signatures: S,
        read: &mut R,
        stage: Stage,
        context: &mut Context,
    ) -> Instantiated<Types>
    where
        S: Iterator<Item = (ClassId, &'g Generalize)>,
        R: ReadBelow<'g, Types>,
    {
        let Advanced { so_far, said } = so_far.advance(signatures, read, stage, context);
        match so_far {
            Instantiate::Result { .. } => Instantiated::Ready {
                so_far,
                where_clauses: said,
            },
            Instantiate::Query { .. } => Instantiated::Pending {
                so_far,
                where_clauses: said,
            },
        }
    }

    fn generalize<'g, R>(
        so_far: Generalize,
        read: &mut R,
        stage: Stage,
        _: &mut Context,
    ) -> Generalized<Generalize>
    where
        R: ReadAbove<'g, Types>,
    {
        match so_far.advance(read, stage) {
            result @ Generalize::Result { .. } => Generalized::Ready(result),
            query @ Generalize::Query { .. } => Generalized::Pending(query),
        }
    }
}
