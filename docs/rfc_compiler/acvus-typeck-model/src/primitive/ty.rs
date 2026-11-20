//! Types: constructors, members and parts.

use std::collections::{BTreeMap, BTreeSet};

use super::{BrandId, ClosureId, Name};

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub enum Mutability {
    /// `&`
    Shared,
    /// `&mut`
    Exclusive,
}

impl Mutability {
    /// Exclusive where both are, and shared otherwise: what two references
    /// join as.
    pub fn join(self, other: Self) -> Self {
        match (self, other) {
            (Mutability::Exclusive, Mutability::Exclusive) => Mutability::Exclusive,
            _ => Mutability::Shared,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub enum Scalar {
    I8,
    I16,
    I32,
    I64,
    U8,
    U16,
    U32,
    U64,
    /// Its width is the host's, and it is a type other than the integer of
    /// that width.
    Usize,
    F32,
    F64,
    Bool,
    Char,
}

/// One layer of a type: its constructor and its members, with a `P` at each
/// of its parts.
///
/// The members and parts are held by the constructor they belong to, so no
/// combination of members or parts the constructor does not have can be
/// made. One shape serves several places by its `P`: a type the text writes
/// is `Shape<Ty>`, and the head of a class is `Shape<()>`.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub enum Shape<P> {
    /// `&T`, `&mut T`. Part: the target.
    Ref(Mutability, P),
    /// `(T₁, …, Tₙ)`. Parts: each component.
    Tuple(Vec<P>),
    /// `[T; n]`. Part: the element.
    Array(usize, P),
    /// `[T]`. Part: the element.
    Slice(P),
    /// `Option⟨T⟩`. Part: the payload of `Some`.
    Option(P),
    /// `Result⟨T, E⟩`. Parts: the payloads of `Ok` and `Err`.
    Result(P, P),
    /// `Error{V̄(T̄)}`. Members: its variants. Parts: each payload.
    Error(BTreeMap<Name, P>),
    /// `Error⟨E⟩`. Part: `E`.
    ErrorOf(P),
    /// `Fn(P̄ → R)`. Parts: each parameter, the result.
    Fn(Vec<P>, P),
    /// `λ̄`. Members: its closures. No parts, as each use makes them anew.
    FnValue(BTreeSet<ClosureId>),
    /// `{f̄: T̄}`. Members: its fields. Parts: each field's type.
    Object(BTreeMap<Name, P>),
    /// `E{V̄(T̄)}`. Members: its variants. Parts: each payload.
    Enum(Name, BTreeMap<Name, P>),
    /// `Self⟨T̄⟩`, named by its module. Parts: one type parameter for each
    /// field, in the order the struct declares them.
    Struct(Name, Vec<P>),
    /// `N⟨T̄⟩`, or `N⟨T̄, ι⟩` where the type has a brand. Parts: each argument,
    /// and the brand type of a type that has one.
    Extern(Name, Vec<P>, Option<P>),
    /// A brand, by its name: what stands at the brand of an [`Shape::Extern`]
    /// once it is made. Two of two names are two heads, and do not join.
    Brand(BrandId),
    Scalar(Scalar),
    String,
    Str,
    /// `()`
    Unit,
    /// `!`
    Never,
}

impl<P> Shape<P> {
    /// Each part, with the key that names it, in the order the shape holds
    /// them. Two shapes of one layer give their keys in one order.
    pub fn parts(&self) -> Vec<(PartKey, &P)> {
        let payload = |of: VariantOf, variant: &str| PartKey::Payload(of, Name::new(variant));
        match self {
            Shape::Ref(_, target) => vec![(PartKey::Target, target)],
            Shape::Tuple(components) => components
                .iter()
                .enumerate()
                .map(|(index, component)| (PartKey::Component(index), component))
                .collect(),
            Shape::Array(_, elem) | Shape::Slice(elem) => vec![(PartKey::Elem, elem)],
            Shape::Option(some) => vec![(payload(VariantOf::Option, "Some"), some)],
            Shape::Result(ok, err) => vec![(payload(VariantOf::Result, "Ok"), ok), (payload(VariantOf::Result, "Err"), err)],
            Shape::Error(variants) => variants
                .iter()
                .map(|(variant, payload)| (PartKey::Payload(VariantOf::Error, variant.clone()), payload))
                .collect(),
            Shape::Enum(name, variants) => variants
                .iter()
                .map(|(variant, payload)| (PartKey::Payload(VariantOf::Enum(name.clone()), variant.clone()), payload))
                .collect(),
            Shape::ErrorOf(error) => vec![(PartKey::Arg(0), error)],
            Shape::Fn(params, result) => params
                .iter()
                .enumerate()
                .map(|(index, param)| (PartKey::Param(index), param))
                .chain([(PartKey::Result, result)])
                .collect(),
            Shape::Object(fields) => fields
                .iter()
                .map(|(field, ty)| (PartKey::Field(field.clone()), ty))
                .collect(),
            Shape::Struct(_, args) => args
                .iter()
                .enumerate()
                .map(|(index, arg)| (PartKey::Arg(index), arg))
                .collect(),
            Shape::Extern(_, args, brand) => args
                .iter()
                .enumerate()
                .map(|(index, arg)| (PartKey::Arg(index), arg))
                .chain(brand.iter().map(|brand| (PartKey::Brand, brand)))
                .collect(),
            Shape::FnValue(_)
            | Shape::Scalar(_)
            | Shape::String
            | Shape::Str
            | Shape::Unit
            | Shape::Brand(_)
            | Shape::Never => Vec::new(),
        }
    }

    /// The part `key` names, where the shape has a place for it.
    pub fn part(&self, key: &PartKey) -> Option<&P> {
        self.parts()
            .into_iter()
            .find(|(place, _)| place == key)
            .map(|(_, part)| part)
    }

    /// The same constructor and members, with `f` of each part in its place.
    pub fn map<Q, F>(&self, mut f: F) -> Shape<Q>
    where
        F: FnMut(&P) -> Q,
    {
        match self {
            Shape::Ref(mutability, target) => Shape::Ref(*mutability, f(target)),
            Shape::Tuple(components) => Shape::Tuple(components.iter().map(f).collect()),
            Shape::Array(len, elem) => Shape::Array(*len, f(elem)),
            Shape::Slice(elem) => Shape::Slice(f(elem)),
            Shape::Option(some) => Shape::Option(f(some)),
            Shape::Result(ok, err) => {
                let ok = f(ok);
                Shape::Result(ok, f(err))
            }
            Shape::Error(variants) => Shape::Error(
                variants
                    .iter()
                    .map(|(variant, payload)| (variant.clone(), f(payload)))
                    .collect(),
            ),
            Shape::ErrorOf(error) => Shape::ErrorOf(f(error)),
            Shape::Fn(params, result) => {
                let params = params.iter().map(&mut f).collect();
                Shape::Fn(params, f(result))
            }
            Shape::FnValue(closures) => Shape::FnValue(closures.clone()),
            Shape::Object(fields) => Shape::Object(
                fields
                    .iter()
                    .map(|(field, ty)| (field.clone(), f(ty)))
                    .collect(),
            ),
            Shape::Enum(name, variants) => Shape::Enum(
                name.clone(),
                variants
                    .iter()
                    .map(|(variant, payload)| (variant.clone(), f(payload)))
                    .collect(),
            ),
            Shape::Struct(module, args) => Shape::Struct(module.clone(), args.iter().map(f).collect()),
            Shape::Extern(name, args, brand) => {
                let args = args.iter().map(&mut f).collect();
                Shape::Extern(name.clone(), args, brand.as_ref().map(f))
            }
            Shape::Scalar(scalar) => Shape::Scalar(*scalar),
            Shape::String => Shape::String,
            Shape::Str => Shape::Str,
            Shape::Unit => Shape::Unit,
            Shape::Brand(brand) => Shape::Brand(*brand),
            Shape::Never => Shape::Never,
        }
    }

    /// As [`Shape::map`], `f` being given the key that names each part too.
    pub fn map_keyed<Q, F>(&self, mut f: F) -> Shape<Q>
    where
        F: FnMut(&PartKey, &P) -> Q,
    {
        let mut keys = self.parts().into_iter().map(|(key, _)| key);
        self.map(|part| {
            let key = keys.next().expect("`map` visits the parts `parts` names, in its order");
            f(&key, part)
        })
    }

    /// As [`Shape::map`], where `f` may fail: the first failure, and no shape.
    pub fn try_map<Q, E, F>(&self, f: F) -> Result<Shape<Q>, E>
    where
        F: FnMut(&P) -> Result<Q, E>,
    {
        let parts: Vec<Q> = self.parts().into_iter().map(|(_, part)| part).map(f).collect::<Result<_, _>>()?;
        let mut parts = parts.into_iter();
        Ok(self.map(|_| parts.next().expect("`map` visits the parts `parts` names, in its order")))
    }

    /// Whether `self` and `other` have the same constructor and the same
    /// members. Their parts are not compared.
    pub fn eq_ignore_parts<Q>(&self, other: &Shape<Q>) -> bool {
        self.map(|_| ()) == other.map(|_| ())
    }
}

impl<P> Shape<P>
where
    P: Clone,
{
    /// The head two heads join as, or none where they do not join. `!` is the
    /// least head.
    ///
    /// A place both heads have keeps this head's part: that the two parts are
    /// one type is the judgment of each bound that enters the class, not of
    /// the join.
    pub fn join(&self, other: &Self) -> Option<Self> {
        match (self, other) {
            (Shape::Never, head) | (head, Shape::Never) => Some(head.clone()),
            (Shape::Ref(mine, target), Shape::Ref(theirs, _)) => Some(Shape::Ref(mine.join(*theirs), target.clone())),
            (Shape::Object(mine), Shape::Object(theirs)) => Some(Shape::Object(united(mine, theirs))),
            (Shape::Error(mine), Shape::Error(theirs)) => Some(Shape::Error(united(mine, theirs))),
            (Shape::Enum(name, mine), Shape::Enum(other_name, theirs)) if name == other_name => {
                Some(Shape::Enum(name.clone(), united(mine, theirs)))
            }
            (Shape::FnValue(mine), Shape::FnValue(theirs)) => Some(Shape::FnValue(mine.union(theirs).copied().collect())),
            (mine, theirs) if mine.eq_ignore_parts(theirs) => Some(mine.clone()),
            _ => None,
        }
    }

    /// Whether this head reaches `head` by entering it: their join is `head`.
    pub fn enters(&self, head: &Self) -> bool {
        self.join(head).is_some_and(|joined| joined.eq_ignore_parts(head))
    }
}

fn united<P>(mine: &BTreeMap<Name, P>, theirs: &BTreeMap<Name, P>) -> BTreeMap<Name, P>
where
    P: Clone,
{
    let mut united = mine.clone();
    for (name, part) in theirs {
        united.entry(name.clone()).or_insert_with(|| part.clone());
    }
    united
}

/// A finite term, as the text or a signature writes it.
///
/// It is made into classes where it is recorded, and solving sees only
/// the classes after that: each node a decided class, and each hole one
/// undecided class, however many times the signature writes it.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub enum Ty {
    /// A hole of a signature, `T`.
    Hole(Name),
    Node(Box<Shape<Ty>>),
}

/// The type a variant is of. A pattern writes it with the variant, so the name
/// of a payload says which type has it.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub enum VariantOf {
    /// `Some`.
    Option,
    /// `Ok`, `Err`.
    Result,
    /// A variant of an `Error{V̄(T̄)}`.
    Error,
    /// A variant of the enum of this name.
    Enum(Name),
}

/// The name of a part.
///
/// An undecided class's constraints name its parts before it has a shape, so
/// the names stand apart from the places of a [`Shape`]. A projection names a
/// part by one of these. A key that carries a field or a variant names that
/// member as well.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub enum PartKey {
    /// Named by `*r`.
    Target,
    /// Named by `t.0`.
    Component(usize),
    /// Named by `a[i]`.
    Elem,
    /// Named by `p.f`.
    Field(Name),
    /// The payload of a variant of the type the name says: named by
    /// `if let Some(x) = o`, or by `if let E::V(x) = o`.
    Payload(VariantOf, Name),
    Param(usize),
    Result,
    /// A type parameter of a struct, an argument of an extern-defined type,
    /// or the `E` of `Error⟨E⟩`.
    Arg(usize),
    Brand,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::primitive::id::Arena;

    const SHARED: Mutability = Mutability::Shared;
    const EXCLUSIVE: Mutability = Mutability::Exclusive;

    fn object(fields: &[&str]) -> Shape<u32> {
        Shape::Object(fields.iter().map(|field| (Name::new(*field), 0)).collect())
    }

    #[test]
    fn a_mutability_is_exclusive_only_where_both_are() {
        assert_eq!(EXCLUSIVE.join(EXCLUSIVE), EXCLUSIVE);
        assert_eq!(EXCLUSIVE.join(SHARED), SHARED);
        assert_eq!(SHARED.join(EXCLUSIVE), SHARED);
        assert_eq!(SHARED.join(SHARED), SHARED);
    }

    /// `map_keyed` and `try_map` pair what `parts` gives with what `map` visits
    /// by their order, which is one order for every shape of several parts.
    #[test]
    fn map_and_places_visit_the_parts_of_a_shape_in_one_order() {
        let named = |names: &[&str]| names.iter().zip(0u32..).map(|(name, part)| (Name::new(*name), part)).collect::<BTreeMap<_, _>>();
        let shapes = [
            Shape::Tuple(vec![0, 1, 2]),
            Shape::Result(0, 1),
            Shape::Fn(vec![0, 1], 2),
            Shape::Struct(Name::new("S"), vec![0, 1]),
            Shape::Extern(Name::new("X"), vec![0, 1], Some(2)),
            Shape::Extern(Name::new("X"), vec![0, 1], None),
            Shape::Object(named(&["b", "a"])),
            Shape::Error(named(&["B", "A"])),
            Shape::Enum(Name::new("E"), named(&["B", "A"])),
        ];
        for shape in shapes {
            let keyed = shape.map_keyed(|key, part| (key.clone(), *part));
            assert_eq!(shape.try_map(|part| Ok::<_, ()>(*part)), Ok(shape.clone()));
            assert_eq!(shape.try_map(|part| if *part == 1 { Err(*part) } else { Ok(*part) }), Err(1));
            let places: Vec<(PartKey, u32)> = shape.parts().into_iter().map(|(key, part)| (key, *part)).collect();
            assert_eq!(keyed.parts().into_iter().map(|(_, pair)| pair.clone()).collect::<Vec<_>>(), places);
        }
    }

    #[test]
    fn never_is_the_least_head() {
        let u8_head = Shape::<u32>::Scalar(Scalar::U8);
        assert_eq!(Shape::Never.join(&u8_head), Some(u8_head.clone()));
        assert_eq!(u8_head.join(&Shape::Never), Some(u8_head.clone()));
        assert!(Shape::Never.enters(&u8_head));
        assert!(!u8_head.enters(&Shape::Never));
    }

    #[test]
    fn references_join_as_shared_where_either_is_and_keep_the_first_target() {
        let joined = Shape::Ref(EXCLUSIVE, 1).join(&Shape::Ref(SHARED, 2));
        assert_eq!(joined, Some(Shape::Ref(SHARED, 1)));
        assert!(Shape::Ref(EXCLUSIVE, 1).enters(&Shape::Ref(SHARED, 2)));
        assert!(!Shape::Ref(SHARED, 1).enters(&Shape::Ref(EXCLUSIVE, 2)));
    }

    #[test]
    fn members_are_united_and_enter_only_a_head_that_has_them_all() {
        let (x, x_and_y) = (object(&["x"]), object(&["x", "y"]));
        assert_eq!(x.join(&x_and_y), Some(x_and_y.clone()));
        assert!(x.enters(&x_and_y));
        assert!(!x_and_y.enters(&x));

        let mut closures = Arena::<ClosureId, ()>::default();
        let (first, second) = (closures.push(()), closures.push(()));
        let values = |ids: &[ClosureId]| Shape::<u32>::FnValue(ids.iter().copied().collect());
        assert_eq!(values(&[first]).join(&values(&[second])), Some(values(&[first, second])));
    }

    #[test]
    fn enums_of_two_names_are_two_head_classes() {
        let of = |name: &str| Shape::<u32>::Enum(Name::new(name), BTreeMap::new());
        assert_eq!(of("E").join(&of("F")), None);
        assert_eq!(of("E").join(&of("E")), Some(of("E")));
    }

    #[test]
    fn heads_of_two_head_classes_do_not_join() {
        let scalar = |scalar| Shape::<u32>::Scalar(scalar);
        assert_eq!(scalar(Scalar::U8).join(&scalar(Scalar::U16)), None);
        assert_eq!(Shape::Tuple(vec![1]).join(&Shape::Tuple(vec![1, 2])), None);
        assert_eq!(Shape::Array(1, 1).join(&Shape::Array(2, 1)), None);
        assert_eq!(Shape::Slice(1).join(&Shape::Option(1)), None);
        assert_eq!(Shape::Tuple(vec![1, 2]).join(&Shape::Tuple(vec![3, 4])), Some(Shape::Tuple(vec![1, 2])));
    }
}
