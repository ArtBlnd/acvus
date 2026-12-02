//! The type system of Acvus, as the solver is given it.

use super::decide::decide;
use super::{Context, Quotient, TypeDomain};
use crate::{
    ClassId, Decided, Generalized, Held, Instantiated, ReadAbove, ReadBelow, Stage, TypeModel,
};

/// The Acvus type system.
///
/// | The solver's | is |
/// |---|---|
/// | domain | [`TypeDomain`]: what is known of what has no value |
/// | quotient | [`Quotient`]: one type, or what was refused |
/// | signature | nothing: no class is given one |
/// | instance | nothing: no class is given one |
/// | where clause | nothing: none is said |
/// | context | [`Context`]: what constructors and domains name |
///
/// The quotient of a class is said in the module `decide`. Nothing is
/// instantiated and nothing is generalized.
pub struct Types;

impl TypeModel for Types {
    type Domain = TypeDomain;
    type Quotient = Quotient;
    type Signature = ();
    type Instance = ();
    type WhereClause = ();
    type Context = Context;

    fn decide<'g, N, R>(
        nodes: N,
        _: Option<()>,
        read: &mut R,
        stage: Stage,
        context: &mut Context,
    ) -> Option<Decided<Quotient>>
    where
        N: Iterator<Item = Held<'g, Types>>,
        R: ReadBelow<'g, Types>,
    {
        decide(nodes, read, stage, context)
    }

    fn instantiate<'g, S, R>(
        (): (),
        _: S,
        _: &mut R,
        _: Stage,
        _: &mut Context,
    ) -> Instantiated<Types>
    where
        S: Iterator<Item = (ClassId, &'g ())>,
        R: ReadBelow<'g, Types>,
    {
        Instantiated::Ready {
            so_far: (),
            where_clauses: Vec::new(),
        }
    }

    fn generalize<'g, R>((): (), _: &mut R, _: Stage, _: &mut Context) -> Generalized<()>
    where
        R: ReadAbove<'g, Types>,
    {
        Generalized::Ready(())
    }
}
