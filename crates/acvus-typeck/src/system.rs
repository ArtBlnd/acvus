//! A type system as it says itself: a list of facts and one-layer rules.
//!
//! [`TypeModel`](crate::TypeModel) is what the solver asks, and says nothing
//! of what a type is. [`TypeSystem`] is the signature above it: what a type
//! system has to say for a `TypeModel` to be made of it, and no more.
//!
//! A type system says two kinds of thing:
//!
//! - **Facts**, which are finite tables: which heads there are and what two
//!   of them are together ([`TypeSystem::join`]), how each place of a head
//!   relates the parts of two types ([`TypeSystem::variance`]), which heads a
//!   range has ([`TypeSystem::meet`], [`TypeSystem::contains`]) and which it
//!   is by default ([`TypeSystem::default`]), which scope is within which
//!   ([`TypeSystem::encloses`]), and which places of a function are its
//!   parameters and its result ([`TypeSystem::signature`]).
//! - **Rules**, each of which looks at one layer of a type and either answers
//!   or puts a rule on the next layer ([`TypeSystem::step`]). A rule such as
//!   "a reference of any depth to `T` goes where a `T` is taken" is not a
//!   table: it has an instance for each depth. Said of one layer, with the
//!   part of the layer as a variable, it is one line, and it is unfolded as
//!   far as the type it is asked of goes.
//!
//! What is the same for every type system is not said here: the bottom and
//! the error, what a parameter of a function is inside the function and what
//! it is at a call, a call, and how the parts of a decided type are bound.
//! Those are of the `TypeModel` that is made of a `TypeSystem`.

use std::collections::BTreeMap;

use crate::graph::ClassId;

/// How a place of a head relates the parts that two types of the head have
/// at it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Variance {
    /// The part of the lower type is below the part of the upper type.
    Covariant,
    /// The two parts are one.
    Invariant,
}

/// One decided layer of a type: its head, and the variable at each of its
/// places.
pub struct Layer<'a, S>
where
    S: TypeSystem,
{
    pub head: &'a S::Head,
    pub places: &'a BTreeMap<S::Place, ClassId>,
}

/// Which places of a function head are its parameters, in their order, and
/// which is its result.
pub struct Signature<S>
where
    S: TypeSystem,
{
    pub parameters: Vec<S::Place>,
    pub result: S::Place,
}

/// What a rule answers of the layer it is asked of.
pub enum Stepped<S>
where
    S: TypeSystem,
{
    /// The variable the rule is put to is at least of this head, with these
    /// variables at its places.
    Is {
        head: S::Head,
        places: BTreeMap<S::Place, ClassId>,
    },
    /// The rule does not hold of the layer.
    Error,
}

/// What a rule draws for the layers after the one it is asked of.
pub trait Rules<S>
where
    S: TypeSystem,
{
    /// A fresh variable.
    fn variable(&mut self) -> ClassId;

    /// `lower` is below `upper`.
    fn bound(&mut self, lower: ClassId, upper: ClassId);

    /// Puts `rule` on `of`: once `of` has its layer, the rule is asked of
    /// it, and what it answers is placed below `to`.
    fn rule(&mut self, rule: S::Rule, of: ClassId, to: ClassId);

    /// Calls `function` with `arguments` for `result`, and places what the
    /// call is below `to`.
    fn call(&mut self, function: ClassId, arguments: &[ClassId], result: ClassId, to: ClassId);
}

/// A type system, as a list of facts and one-layer rules.
///
/// # Laws
///
/// 1. For each constructor, [`join`](Self::join) is commutative,
///    associative and idempotent where it answers, and it answers for no two
///    heads of different constructors.
/// 2. [`meet`](Self::meet) is commutative, associative and idempotent, and a
///    head is in what two ranges meet at exactly where it is in both.
/// 3. [`default`](Self::default) of a range is in the range.
/// 4. [`encloses`](Self::encloses) is a partial order in which the scopes
///    that enclose a scope are a chain.
/// 5. [`step`](Self::step) is a function of the rule and the layer, and
///    every chain of rules it puts is finite.
/// 6. Each function is a function of its arguments and of what they name in
///    the context.
pub trait TypeSystem
where
    Self: Sized,
{
    /// A constructor together with its index.
    type Head: Clone + Eq;

    /// The name of a place of a head: the referent, a field, the nth
    /// element.
    type Place: Clone + Ord;

    /// A set of heads that a variable without a type may come to be: a
    /// literal.
    type Range: Clone;

    /// A lexical scope.
    type Scope: Clone + Eq;

    /// A one-layer rule and what it is given.
    type Rule: Clone;

    /// What heads, ranges, scopes and rules name. It is read.
    type Context;

    // -- Facts ---------------------------------------------------------------

    /// The least head above both, if they are of one constructor.
    fn join(a: &Self::Head, b: &Self::Head, context: &Self::Context) -> Option<Self::Head>;

    /// How `place` of `head` relates the parts of two types of `head`.
    fn variance(head: &Self::Head, place: &Self::Place, context: &Self::Context) -> Variance;

    /// The heads that are in both ranges, if there is any.
    fn meet(a: &Self::Range, b: &Self::Range, context: &Self::Context) -> Option<Self::Range>;

    /// Whether `head` is in `range`.
    fn contains(range: &Self::Range, head: &Self::Head, context: &Self::Context) -> bool;

    /// The head a variable of `range` is where nothing else says.
    fn default(range: &Self::Range, context: &Self::Context) -> Option<Self::Head>;

    /// Whether `outer` is `inner` or a scope `inner` is within.
    fn encloses(outer: &Self::Scope, inner: &Self::Scope, context: &Self::Context) -> bool;

    /// The places of the parameters and of the result of `head`, if it is a
    /// function.
    fn signature(head: &Self::Head, context: &Self::Context) -> Option<Signature<Self>>;

    // -- Rules ---------------------------------------------------------------

    /// Asks `rule` of one layer.
    ///
    /// It answers what the variable the rule was put to is, and draws what
    /// is to hold of the layers after this one with `rules`: for a rule that
    /// goes on, it puts itself, or another rule, on a part of the layer.
    fn step<R>(
        rule: &Self::Rule,
        layer: Layer<'_, Self>,
        rules: &mut R,
        context: &Self::Context,
    ) -> Stepped<Self>
    where
        R: Rules<Self>;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::Graph;

    /// A type system of two scalars and references, with one rule: a value is
    /// brought to a place by taking references off it.
    struct Small;

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum Head {
        U8,
        Str,
        Ref {
            is_mut: bool,
        },
        /// What a rule did at a layer.
        Matched,
        Dereferenced,
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
    enum Place {
        Referent,
        /// Where the rule went on, in what it did at a layer.
        Rest,
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum Range {
        Integer,
    }

    #[derive(Debug, Clone, Copy)]
    enum Rule {
        /// Reads the place a value goes to, and goes on to the value with
        /// what the place is.
        To { value: ClassId, to: ClassId },
        /// Reads the value, knowing whether the place is a reference.
        From { is_place_a_reference: bool },
    }

    impl TypeSystem for Small {
        type Head = Head;
        type Place = Place;
        type Range = Range;
        type Scope = u32;
        type Rule = Rule;
        type Context = ();

        fn join(a: &Head, b: &Head, (): &()) -> Option<Head> {
            match (a, b) {
                (Head::Ref { is_mut: a }, Head::Ref { is_mut: b }) => {
                    Some(Head::Ref { is_mut: *a && *b })
                }
                (a, b) if a == b => Some(*a),
                _ => None,
            }
        }

        fn variance(head: &Head, _: &Place, (): &()) -> Variance {
            match head {
                Head::Ref { is_mut: true } => Variance::Invariant,
                _ => Variance::Covariant,
            }
        }

        fn meet(a: &Range, _: &Range, (): &()) -> Option<Range> {
            Some(*a)
        }

        fn contains(Range::Integer: &Range, head: &Head, (): &()) -> bool {
            *head == Head::U8
        }

        fn default(Range::Integer: &Range, (): &()) -> Option<Head> {
            Some(Head::U8)
        }

        fn encloses(outer: &u32, inner: &u32, (): &()) -> bool {
            outer <= inner
        }

        fn signature(_: &Head, (): &()) -> Option<Signature<Self>> {
            None
        }

        fn step<R>(rule: &Rule, layer: Layer<'_, Self>, rules: &mut R, (): &()) -> Stepped<Self>
        where
            R: Rules<Self>,
        {
            let is_reference = matches!(layer.head, Head::Ref { .. });
            match rule {
                Rule::To { value, to } => {
                    let from = Rule::From {
                        is_place_a_reference: is_reference,
                    };
                    rules.rule(from, *value, *to);
                    Stepped::Is {
                        head: Head::Matched,
                        places: BTreeMap::new(),
                    }
                }
                Rule::From {
                    is_place_a_reference,
                } if is_reference && !is_place_a_reference => {
                    // One reference is taken off, and the rule goes on to
                    // what it referred to.
                    let rest = rules.variable();
                    rules.rule(*rule, layer.places[&Place::Referent], rest);
                    Stepped::Is {
                        head: Head::Dereferenced,
                        places: BTreeMap::from([(Place::Rest, rest)]),
                    }
                }
                Rule::From {
                    is_place_a_reference,
                } if is_reference == *is_place_a_reference => Stepped::Is {
                    head: Head::Matched,
                    places: BTreeMap::new(),
                },
                Rule::From { .. } => Stepped::Error,
            }
        }
    }

    /// What a rule drew, and the graph its variables are of.
    #[derive(Default)]
    struct Drawn {
        graph: Graph,
        rules: Vec<(Rule, ClassId, ClassId)>,
    }

    impl Rules<Small> for Drawn {
        fn variable(&mut self) -> ClassId {
            self.graph.add()
        }

        fn bound(&mut self, _: ClassId, _: ClassId) {}

        fn rule(&mut self, rule: Rule, of: ClassId, to: ClassId) {
            self.rules.push((rule, of, to));
        }

        fn call(&mut self, _: ClassId, _: &[ClassId], _: ClassId, _: ClassId) {}
    }

    const HEADS: [Head; 4] = [
        Head::U8,
        Head::Str,
        Head::Ref { is_mut: true },
        Head::Ref { is_mut: false },
    ];

    #[test]
    fn the_join_of_heads_is_a_semilattice_for_each_constructor() {
        let join = |a: &Head, b: &Head| Small::join(a, b, &());
        for a in &HEADS {
            assert_eq!(join(a, a), Some(*a));
            for b in &HEADS {
                assert_eq!(join(a, b), join(b, a));
                for c in &HEADS {
                    let left = join(a, b).and_then(|ab| join(&ab, c));
                    let right = join(b, c).and_then(|bc| join(a, &bc));
                    assert_eq!(left, right);
                }
            }
        }
        assert_eq!(join(&Head::U8, &Head::Str), None);
    }

    #[test]
    fn the_default_of_a_range_is_in_the_range() {
        let default = Small::default(&Range::Integer, &()).expect("an integer has a default");
        assert!(Small::contains(&Range::Integer, &default, &()));
    }

    #[test]
    fn a_rule_takes_one_reference_off_and_goes_on_to_the_referent() {
        let mut drawn = Drawn::default();
        let referent = drawn.graph.add();
        let places = BTreeMap::from([(Place::Referent, referent)]);
        let layer = Layer {
            head: &Head::Ref { is_mut: false },
            places: &places,
        };
        let rule = Rule::From {
            is_place_a_reference: false,
        };

        let stepped = Small::step(&rule, layer, &mut drawn, &());

        let Stepped::Is { head, places } = stepped else {
            panic!("a reference is taken off for a place that is none");
        };
        assert_eq!(head, Head::Dereferenced);
        // It went on: the same rule is on the referent, for a fresh variable.
        let [(Rule::From { .. }, of, to)] = drawn.rules.as_slice() else {
            panic!("the rule goes on once");
        };
        assert_eq!(*of, referent);
        assert_eq!(places[&Place::Rest], *to);
    }

    #[test]
    fn a_rule_of_two_things_reads_one_and_goes_on_to_the_other() {
        let mut drawn = Drawn::default();
        let [value, to] = [(); 2].map(|()| drawn.graph.add());
        let places = BTreeMap::new();
        // The place is a reference: the rule goes on to the value knowing so.
        let layer = Layer {
            head: &Head::Ref { is_mut: false },
            places: &places,
        };

        let stepped = Small::step(&Rule::To { value, to }, layer, &mut drawn, &());

        assert!(matches!(stepped, Stepped::Is { .. }));
        let [(rule, of, target)] = drawn.rules.as_slice() else {
            panic!("the rule goes on once");
        };
        assert!(matches!(
            rule,
            Rule::From {
                is_place_a_reference: true
            }
        ));
        assert_eq!((*of, *target), (value, to));
    }

    #[test]
    fn a_rule_that_does_not_hold_of_a_layer_is_an_error() {
        let places = BTreeMap::new();
        let layer = Layer {
            head: &Head::U8,
            places: &places,
        };
        let rule = Rule::From {
            is_place_a_reference: true,
        };

        let stepped = Small::step(&rule, layer, &mut Drawn::default(), &());

        assert!(matches!(stepped, Stepped::Error));
    }
}
