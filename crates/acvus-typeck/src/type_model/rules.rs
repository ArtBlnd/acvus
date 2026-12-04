//! What a rule of the type system draws, as the solver draws it.

use std::collections::BTreeMap;
use std::marker::PhantomData;

use super::*;

/// [`Rules`] as the solver's [`Draw`]: a rule that is put is a `gather` edge
/// of one variable, and so is what it takes across a phase.
pub(super) struct DrawRules<'d, S, D>
where
    S: TypeSystem,
    D: Draw<Lift<S>>,
{
    pub(super) draw: &'d mut D,
    pub(super) _system: PhantomData<fn() -> S>,
}

impl<S, D> Rules<RuleOf<S>> for DrawRules<'_, S, D>
where
    S: TypeSystem,
    D: Draw<Lift<S>>,
{
    fn bound_between<L, U>(&mut self, lowers: L, uppers: U) -> ClassId
    where
        L: IntoIterator<Item = ClassId>,
        U: IntoIterator<Item = ClassId>,
    {
        self.draw.bound_between(lowers, uppers)
    }

    fn rule(
        &mut self,
        rule: RuleOf<S>,
        operands: BTreeMap<OperandOf<S>, ClassId>,
        of: ClassId,
        to: ClassId,
    ) {
        self.draw
            .gather(Mapping::Rule { rule, operands }, [of], [to]);
    }

    fn apply(&mut self, lower: ClassId, upper: ClassId) {
        self.draw.gather(Mapping::Identity, [lower], [upper]);
    }
}
