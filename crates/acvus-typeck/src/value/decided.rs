//! What a class that is decided is decided to, apart from its parts.

use super::{Context, Exact, FailureId, Indexed, TypeError};

/// What a class that is decided is decided to, apart from its parts.
///
/// The order is that of each constructor by itself, with the bottom type
/// below all of them. Above two types of different constructors there is
/// no type of either constructor; there is a failure.
///
/// A failure is a type. Deciding a class always ends in a type, and a
/// failure is the one it ends in when its bounds do not agree; a class
/// above it is decided like any other. Joined with any type a failure is
/// itself, so a class above a class that failed is that same failure and
/// not a second one: one disagreement is one failure, wherever it is
/// carried to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Decided {
    /// `!`, the bottom type. It is of no constructor and has no part.
    Never,
    Exact(Exact),
    Indexed(Indexed),
    /// The bounds of the class do not agree on a type. What they were and
    /// why they do not agree is the entry this names.
    Failed(FailureId),
}

impl Decided {
    /// The least type above both. A failure joined with anything is that
    /// failure, and two failures are the one that was entered first.
    ///
    /// Joining more than two this way, two at a time, depends on the order
    /// when one of them is a failure and two others have no join: whether
    /// the failure is reached before the two are. [`Decided::join_all`] does
    /// not.
    ///
    /// # Errors
    /// The constructors differ. What is above both is then a failure, and
    /// this does not make it: a failure holds the class it is the failure
    /// of, which whoever is deciding that class has and this does not.
    pub fn join(self, other: Decided, context: &mut Context) -> Result<Decided, TypeError> {
        match (self, other) {
            (Decided::Failed(a), Decided::Failed(b)) => Ok(Decided::Failed(a.min(b))),
            (Decided::Failed(failed), _) | (_, Decided::Failed(failed)) => {
                Ok(Decided::Failed(failed))
            }
            (Decided::Never, decided) | (decided, Decided::Never) => Ok(decided),
            (Decided::Exact(a), Decided::Exact(b)) => a.join(b).map(Decided::Exact),
            (Decided::Indexed(a), Decided::Indexed(b)) => a.join(b, context).map(Decided::Indexed),
            (Decided::Exact(_), Decided::Indexed(_)) | (Decided::Indexed(_), Decided::Exact(_)) => {
                Err(TypeError::DifferentConstructors)
            }
        }
    }

    /// The least type above every one of `types`, in whatever order they
    /// are given; the bottom type when there is none.
    ///
    /// A failure among them is what they join to, whether or not the rest
    /// agree: a class above a failed class does not fail a second time.
    ///
    /// # Errors
    /// None of them is a failure, and two of them are of different
    /// constructors.
    pub fn join_all<I>(types: I, context: &mut Context) -> Result<Decided, TypeError>
    where
        I: IntoIterator<Item = Decided>,
    {
        let mut failed: Option<FailureId> = None;
        let mut joined = Ok(Decided::Never);
        for decided in types {
            match decided {
                Decided::Failed(id) => {
                    failed = Some(failed.map_or(id, |earlier| earlier.min(id)));
                }
                Decided::Never | Decided::Exact(_) | Decided::Indexed(_) => {
                    joined = joined.and_then(|joined| joined.join(decided, context));
                }
            }
        }
        match failed {
            Some(id) => Ok(Decided::Failed(id)),
            None => joined,
        }
    }
}

#[cfg(test)]
mod tests {
    use acvus_utils::{Interner, QualifiedRef};

    use super::super::{Failure, Mutability, Scalar};
    use super::*;

    const U8: Decided = Decided::Exact(Exact::Scalar(Scalar::U8));
    const SLICE: Decided = Decided::Exact(Exact::Slice);

    /// Two failures, the one entered first first.
    fn two_failures(context: &mut Context) -> [Decided; 2] {
        [(); 2].map(|()| {
            let failure = Failure::new(
                TypeError::DifferentConstructors,
                Vec::new(),
                Vec::new(),
                Vec::new(),
            );
            Decided::Failed(context.fail(failure))
        })
    }

    #[test]
    fn a_failure_joined_with_a_type_is_that_failure() {
        let mut context = Context::default();
        let [failed, _] = two_failures(&mut context);
        for decided in some_types(&mut context) {
            assert_eq!(failed.join(decided, &mut context), Ok(failed));
            assert_eq!(decided.join(failed, &mut context), Ok(failed));
        }
    }

    #[test]
    fn two_failures_join_at_the_one_entered_first() {
        let mut context = Context::default();
        let [first, second] = two_failures(&mut context);

        assert_eq!(first.join(second, &mut context), Ok(first));
        assert_eq!(second.join(first, &mut context), Ok(first));
    }

    #[test]
    fn types_with_no_join_and_a_failure_join_at_the_failure_in_every_order() {
        let mut context = Context::default();
        let [first, second] = two_failures(&mut context);
        let orders = [
            [U8, SLICE, second, first],
            [second, U8, first, SLICE],
            [first, second, SLICE, U8],
            [SLICE, first, U8, second],
        ];

        for order in orders {
            assert_eq!(
                Decided::join_all(order, &mut context),
                Ok(first),
                "{order:?}"
            );
        }
    }

    #[test]
    fn joining_all_of_some_types_is_joining_them_two_at_a_time() {
        let mut context = Context::default();
        let types = some_types(&mut context);

        assert_eq!(Decided::join_all([], &mut context), Ok(Decided::Never));
        for a in &types {
            for b in &types {
                assert_eq!(
                    Decided::join_all([*a, *b], &mut context),
                    a.join(*b, &mut context),
                    "{a:?}, {b:?}",
                );
            }
        }
    }

    /// A few types of every kind, with sets that overlap.
    fn some_types(context: &mut Context) -> Vec<Decided> {
        let interner = Interner::new();
        let [a, b, c] = ["a", "b", "c"].map(|name| interner.intern(name));
        let [ab, bc, only_a] =
            [vec![a, b], vec![b, c], vec![a]].map(|names| context.name_set(names));
        let named = QualifiedRef::root(a);
        vec![
            Decided::Never,
            Decided::Exact(Exact::Scalar(Scalar::U8)),
            Decided::Exact(Exact::Scalar(Scalar::I32)),
            Decided::Exact(Exact::Tuple(2)),
            Decided::Exact(Exact::Struct(named)),
            Decided::Indexed(Indexed::Ref(Mutability::Mut)),
            Decided::Indexed(Indexed::Ref(Mutability::Shared)),
            Decided::Indexed(Indexed::Object(ab)),
            Decided::Indexed(Indexed::Object(bc)),
            Decided::Indexed(Indexed::Object(only_a)),
            Decided::Indexed(Indexed::Enum(named, ab)),
            Decided::Indexed(Indexed::Enum(named, bc)),
            Decided::Indexed(Indexed::ErrorVariants(ab)),
        ]
    }

    #[test]
    fn the_bottom_type_joined_with_a_type_is_that_type() {
        let mut context = Context::default();
        for decided in some_types(&mut context) {
            assert_eq!(Decided::Never.join(decided, &mut context), Ok(decided));
            assert_eq!(decided.join(Decided::Never, &mut context), Ok(decided));
        }
    }

    #[test]
    fn a_type_joined_with_itself_is_itself() {
        let mut context = Context::default();
        for decided in some_types(&mut context) {
            assert_eq!(decided.join(decided, &mut context), Ok(decided));
        }
    }

    #[test]
    fn a_type_of_an_exact_constructor_and_one_of_an_indexed_one_have_no_join() {
        let mut context = Context::default();
        let unit = Decided::Exact(Exact::Scalar(Scalar::Unit));
        let reference = Decided::Indexed(Indexed::Ref(Mutability::Shared));

        assert_eq!(
            unit.join(reference, &mut context),
            Err(TypeError::DifferentConstructors),
        );
        assert_eq!(
            reference.join(unit, &mut context),
            Err(TypeError::DifferentConstructors),
        );
    }

    #[test]
    fn joining_does_not_depend_on_the_order_of_the_types() {
        let mut context = Context::default();
        let types = some_types(&mut context);
        for a in &types {
            for b in &types {
                assert_eq!(
                    a.join(*b, &mut context),
                    b.join(*a, &mut context),
                    "{a:?}, {b:?}",
                );
                for c in &types {
                    let left = a
                        .join(*b, &mut context)
                        .and_then(|ab| ab.join(*c, &mut context));
                    let right = b
                        .join(*c, &mut context)
                        .and_then(|bc| a.join(bc, &mut context));
                    assert_eq!(left, right, "{a:?}, {b:?}, {c:?}");
                }
            }
        }
    }
}
