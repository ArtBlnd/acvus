//! The types of one constructor that are above one another.

use acvus_utils::QualifiedRef;

use super::{Context, JoinError, NameSetId};

/// Whether a reference is the only one to what it refers to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Mutability {
    /// `&mut`, which is below `&`.
    Mut,
    /// `&`.
    Shared,
}

impl Mutability {
    /// The least of the two that is above both: `Shared` if either is.
    pub fn join(self, other: Mutability) -> Mutability {
        match (self, other) {
            (Mutability::Mut, Mutability::Mut) => Mutability::Mut,
            (Mutability::Shared, _) | (_, Mutability::Shared) => Mutability::Shared,
        }
    }
}

/// A constructor together with its index: the types of the constructor are
/// ordered by the index, and two of them have a least type above both.
///
/// What says which constructor it is has to be the same for two types to
/// be of one constructor: the variant here, and for an enum its name.
///
/// A type that is indexed by a set of names has one part for each name of
/// the set, in the order the set has its names in: the type of the field,
/// the type of what the variant holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Indexed {
    /// A reference, indexed by its mutability.
    Ref(Mutability),
    /// A record, indexed by the set of its fields. A record of more fields
    /// is above one of fewer.
    Object(NameSetId),
    /// The enum declared by this name, indexed by the set of its variants
    /// that may be there. More variants are above fewer.
    Enum(QualifiedRef, NameSetId),
    /// The error that names its variants, indexed by the set of them. More
    /// variants are above fewer.
    ErrorVariants(NameSetId),
}

impl Indexed {
    /// The least type above both: the same constructor, at the join of the
    /// two indices. A set that is not in `context` yet is entered.
    ///
    /// # Errors
    /// The constructors differ.
    pub fn join(self, other: Indexed, context: &mut Context) -> Result<Indexed, JoinError> {
        match (self, other) {
            (Indexed::Ref(a), Indexed::Ref(b)) => Ok(Indexed::Ref(a.join(b))),
            (Indexed::Object(a), Indexed::Object(b)) => Ok(Indexed::Object(context.union(a, b))),
            (Indexed::Enum(name, a), Indexed::Enum(other, b)) => {
                if name == other {
                    Ok(Indexed::Enum(name, context.union(a, b)))
                } else {
                    Err(JoinError::DifferentConstructors)
                }
            }
            (Indexed::ErrorVariants(a), Indexed::ErrorVariants(b)) => {
                Ok(Indexed::ErrorVariants(context.union(a, b)))
            }
            (
                Indexed::Ref(_),
                Indexed::Object(_) | Indexed::Enum(..) | Indexed::ErrorVariants(_),
            )
            | (
                Indexed::Object(_),
                Indexed::Ref(_) | Indexed::Enum(..) | Indexed::ErrorVariants(_),
            )
            | (
                Indexed::Enum(..),
                Indexed::Ref(_) | Indexed::Object(_) | Indexed::ErrorVariants(_),
            )
            | (
                Indexed::ErrorVariants(_),
                Indexed::Ref(_) | Indexed::Object(_) | Indexed::Enum(..),
            ) => Err(JoinError::DifferentConstructors),
        }
    }

    /// Whether the structure of a type goes on through this constructor.
    /// It does through every one of these: each is what two types that meet
    /// may differ in.
    pub fn is_structural(self) -> bool {
        match self {
            Indexed::Ref(_)
            | Indexed::Object(_)
            | Indexed::Enum(..)
            | Indexed::ErrorVariants(_) => true,
        }
    }

    /// The name set indexing this constructor, if it is indexed by names.
    pub fn name_set(self) -> Option<NameSetId> {
        match self {
            Indexed::Ref(_) => None,
            Indexed::Object(set) | Indexed::Enum(_, set) | Indexed::ErrorVariants(set) => Some(set),
        }
    }
}

#[cfg(test)]
mod tests {
    use acvus_utils::Interner;

    use super::*;

    #[test]
    fn two_references_join_at_the_shared_one_unless_both_are_mutable() {
        use Mutability::{Mut, Shared};

        assert_eq!(Mut.join(Mut), Mut);
        assert_eq!(Mut.join(Shared), Shared);
        assert_eq!(Shared.join(Mut), Shared);
        assert_eq!(Shared.join(Shared), Shared);
    }

    #[test]
    fn two_records_join_at_the_record_of_the_fields_of_both() {
        let interner = Interner::new();
        let [a, b, c] = ["a", "b", "c"].map(|name| interner.intern(name));
        let mut context = Context::default();
        let ab = Indexed::Object(context.name_set([a, b]));
        let bc = Indexed::Object(context.name_set([b, c]));
        let abc = Indexed::Object(context.name_set([a, b, c]));

        assert_eq!(ab.join(bc, &mut context), Ok(abc));
        assert_eq!(bc.join(ab, &mut context), Ok(abc));
        assert_eq!(ab.join(abc, &mut context), Ok(abc));
    }

    #[test]
    fn two_enums_join_only_when_they_are_declared_by_one_name() {
        let interner = Interner::new();
        let [x, y] = ["X", "Y"].map(|name| interner.intern(name));
        let [color, shape] =
            ["Color", "Shape"].map(|name| QualifiedRef::root(interner.intern(name)));
        let mut context = Context::default();
        let (only_x, only_y) = (context.name_set([x]), context.name_set([y]));
        let both = context.name_set([x, y]);

        assert_eq!(
            Indexed::Enum(color, only_x).join(Indexed::Enum(color, only_y), &mut context),
            Ok(Indexed::Enum(color, both)),
        );
        assert_eq!(
            Indexed::Enum(color, only_x).join(Indexed::Enum(shape, only_x), &mut context),
            Err(JoinError::DifferentConstructors),
        );
    }

    #[test]
    fn two_constructors_have_no_join_whatever_their_indices() {
        let interner = Interner::new();
        let name = interner.intern("a");
        let mut context = Context::default();
        let set = context.name_set([name]);
        let constructors = [
            Indexed::Ref(Mutability::Shared),
            Indexed::Object(set),
            Indexed::Enum(QualifiedRef::root(name), set),
            Indexed::ErrorVariants(set),
        ];

        for (i, left) in constructors.into_iter().enumerate() {
            for (j, right) in constructors.into_iter().enumerate() {
                let joined = if i == j {
                    Ok(left)
                } else {
                    Err(JoinError::DifferentConstructors)
                };
                assert_eq!(
                    left.join(right, &mut context),
                    joined,
                    "{left:?}, {right:?}"
                );
            }
        }
    }
}
