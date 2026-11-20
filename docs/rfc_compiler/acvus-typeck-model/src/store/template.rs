//! Templates: a signature written as classes ([`Classes::write`]), and a body of
//! the store made anew where it lies ([`anew`]).

use std::collections::{BTreeMap, BTreeSet};

use crate::primitive::class::Origin;
use crate::primitive::constraint::ConstraintOf;
use crate::primitive::ty::Ty;
use crate::primitive::{ClassId, ItemId, ScopeId};

use super::Store;
use super::classes::Classes;

impl<C> Classes<C>
where
    C: ConstraintOf,
{
    /// Writes `ty` as classes in `scope`, by `by`: each node an external class,
    /// and each hole an undecided one.
    ///
    /// `written` holds the classes already written for one signature, so that
    /// one type, a hole included, is one class wherever the signature writes
    /// it.
    pub fn write(&mut self, scope: ScopeId, ty: &Ty, by: ItemId, written: &mut BTreeMap<Ty, ClassId>) -> ClassId {
        if let Some(&class) = written.get(ty) {
            return class;
        }
        let class = match ty {
            Ty::Hole(_) => self.new_undecided(scope),
            Ty::Node(shape) => {
                let shape = shape.map(|part| self.write(scope, part, by, written));
                self.new_decided(scope, shape, BTreeSet::from([by]), Origin::External)
            }
        };
        written.insert(ty.clone(), class);
        class
    }

}

/// A body made anew: the scope the copy lies in, and every id of a class of the
/// body with the class it became.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Anew {
    pub scope: ScopeId,
    pub classes: BTreeMap<ClassId, ClassId>,
}

/// Makes the body `body` of `store` anew within the scope `within`.
///
/// | Of the body | In what is made |
/// |---|---|
/// | a class that lies in it, at any depth | a class made anew, holding what the original holds |
/// | a class that lies outside it | that same class |
/// | a constraint with an end in it | one recorded between what its ends became |
/// | a scope within it | a scope within the copy's, in the same place |
/// | a brand a class of it has as its head | a brand made anew, by the same item |
/// | a closure whose body lies within it | a closure named anew, of what its body became |
/// | a copy said of a scope within it | the same said of what that scope became |
///
/// The body is not changed. The closure the body itself is of is not named
/// anew, and nothing is said of the copy's own scope: whoever makes the copy
/// says what it is a copy of.
#[expect(unused_variables, reason = "the body is not written")]
pub fn anew<C>(store: &mut Store<C>, body: ScopeId, within: ScopeId) -> Anew
where
    C: ConstraintOf,
{
    todo!()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::primitive::ClassId;
    use crate::primitive::Name;
    use crate::primitive::class::State;
    use crate::primitive::constraint::Constraint;
    use crate::primitive::id::Arena;
    use crate::primitive::ty::{Mutability, Shape};

    fn node(shape: Shape<Ty>) -> Ty {
        Ty::Node(Box::new(shape))
    }

    /// `push<T>(&mut Option<T>, T)` written as the body `body`, with its two
    /// parameters.
    fn push(store: &mut Store<Constraint>, body: ScopeId, items: &mut Arena<ItemId, &'static str>) -> [ClassId; 2] {
        let declared = items.push("extern fn push");
        let t = Ty::Hole(Name::new("T"));
        let first = node(Shape::Ref(Mutability::Exclusive, node(Shape::Option(t.clone()))));
        let mut written = BTreeMap::new();
        let first = store.classes.write(body, &first, declared, &mut written);
        let second = store.classes.write(body, &t, declared, &mut written);
        [first, second]
    }

    #[test]
    fn a_signature_writes_one_class_for_each_type_it_writes() {
        let mut store = Store::<Constraint>::default();
        let mut items = Arena::default();
        let body = store.scopes.child(store.scopes.root());
        let [first, second] = push(&mut store, body, &mut items);
        let Shape::Ref(Mutability::Exclusive, option) = shape_in(&store, first) else {
            panic!("the first parameter is `&mut Option<T>`");
        };
        assert_eq!(shape_in(&store, option), Shape::Option(second));
        assert!(!store.classes.lend_ref(second).get_class().state.is_decided());
        assert!(store.classes.lend_ref(first).get_class().state.is_external());
        assert_eq!(store.classes.verify(), Ok(()));
    }

    fn shape_in(store: &Store<Constraint>, class: ClassId) -> Shape<ClassId> {
        let State::Decided(decided) = &store.classes.lend_ref(class).get_class().state else {
            panic!("{class:?} is decided");
        };
        decided.shape.clone()
    }
}
