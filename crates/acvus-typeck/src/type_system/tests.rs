//! The constructors of the language hold their laws, and a program is typed
//! with them.

use std::collections::BTreeSet;
use std::fmt::Debug;

use acvus_utils::{Astr, Interner};

use super::*;
use crate::system::Constructor;
use crate::typing::{Generic, Lower, Reason, Type, Types, Typing};

// -- The laws of a constructor -----------------------------------------------------

/// The indices of `of` with its join and its meet are a lattice.
fn is_a_lattice<C>(of: &C, indices: &[C::Index])
where
    C: Constructor,
    C::Index: Debug,
{
    for a in indices {
        assert_eq!(of.join(a, a), *a, "the join is idempotent");
        assert_eq!(of.meet(a, a), *a, "the meet is idempotent");
        for b in indices {
            assert_eq!(of.join(a, b), of.join(b, a), "the join is commutative");
            assert_eq!(of.meet(a, b), of.meet(b, a), "the meet is commutative");
            assert_eq!(of.join(a, &of.meet(a, b)), *a, "the join absorbs the meet");
            assert_eq!(of.meet(a, &of.join(a, b)), *a, "the meet absorbs the join");
            for c in indices {
                let (ab, bc) = (of.join(a, b), of.join(b, c));
                assert_eq!(of.join(&ab, c), of.join(a, &bc), "the join is associative");
                let (ab, bc) = (of.meet(a, b), of.meet(b, c));
                assert_eq!(of.meet(&ab, c), of.meet(a, &bc), "the meet is associative");
            }
        }
    }
}

/// Sets of the names `a`, `b`, `c`: none, each, and all.
fn fields(interner: &Interner) -> Vec<record::Fields> {
    let [a, b, c] = ["a", "b", "c"].map(|name| interner.intern(name));
    let sets: [&[Astr]; 5] = [&[], &[a], &[b], &[a, b], &[a, b, c]];
    let of = |names: &[Astr]| record::Fields(names.iter().copied().collect::<BTreeSet<Astr>>());
    sets.into_iter().map(of).collect()
}

#[test]
fn each_constructor_is_a_lattice() {
    let interner = Interner::new();
    is_a_lattice(&Scalar::U8, &[()]);
    let exclusive = [reference::Exclusive(false), reference::Exclusive(true)];
    is_a_lattice(&Reference, &exclusive);
    let origins: Vec<lifetime::Origins> = [&[][..], &[0], &[1], &[0, 1], &[0, 1, 2]]
        .into_iter()
        .map(|origins| lifetime::Origins(origins.iter().map(|at| lifetime::Origin(*at)).collect()))
        .collect();
    is_a_lattice(&Lifetime, &origins);
    is_a_lattice(&Tuple(2), &[()]);
    is_a_lattice(&Sequence::Array(3), &[()]);
    is_a_lattice(&Sequence::Slice, &[()]);
    is_a_lattice(&Record, &fields(&interner));
    let variants: Vec<enumeration::Variants> = fields(&interner)
        .into_iter()
        .map(|fields| enumeration::Variants(fields.0))
        .collect();
    is_a_lattice(&Enum, &variants);
    is_a_lattice(&Closed::Option, &[()]);
    is_a_lattice(&Closed::Result, &[()]);
    is_a_lattice(&Function(1), &[()]);
    is_a_lattice(&Nominal(0), &[()]);
}

/// The sum says of each constructor what the constructor says of itself.
#[test]
fn the_sum_is_a_lattice_at_each_constructor() {
    let interner = Interner::new();
    let unit = [Index::Unit];
    let exclusive = [false, true].map(|is| Index::Reference(reference::Exclusive(is)));
    let fields: Vec<Index> = fields(&interner).into_iter().map(Index::Record).collect();
    is_a_lattice(&Kind::Scalar(Scalar::Str), &unit);
    is_a_lattice(&Kind::Reference(Reference), &exclusive);
    is_a_lattice(&Kind::Tuple(Tuple(0)), &unit);
    is_a_lattice(&Kind::Sequence(Sequence::Slice), &unit);
    is_a_lattice(&Kind::Record(Record), &fields);
    let variants: Vec<Index> = (super::tests::fields(&interner).into_iter())
        .map(|fields| Index::Enum(enumeration::Variants(fields.0)))
        .collect();
    is_a_lattice(&Kind::Enum(Enum), &variants);
    is_a_lattice(&Kind::Closed(Closed::Option), &unit);
    is_a_lattice(&Kind::Function(Function(2)), &unit);
    is_a_lattice(&Kind::Nominal(Nominal(7)), &unit);
}

/// A shared reference is above an exclusive one; what an exclusive one is
/// to is held fixed, and what a shared one is to varies; and a reference
/// alone is a layer of the stack.
#[test]
fn a_reference_is_exclusive_or_shared_and_is_stacked() {
    let (shared, exclusive) = (reference::Exclusive(false), reference::Exclusive(true));
    assert_eq!(Reference.join(&exclusive, &shared), shared);
    assert_eq!(Reference.meet(&exclusive, &shared), exclusive);
    let (referent, lifetime) = (reference::Part::Referent, reference::Part::Lifetime);
    for (lower, upper) in [
        (exclusive, exclusive),
        (exclusive, shared),
        (shared, exclusive),
    ] {
        assert!(Reference.is_invariant(&lower, &upper, &referent));
        assert!(!Reference.is_invariant(&lower, &upper, &lifetime));
    }
    assert!(!Reference.is_invariant(&shared, &shared, &referent));

    let of_reference = Kind::Reference(Reference);
    let index = Index::Reference(shared);
    assert_eq!(
        of_reference.stacked(&index),
        Some(Place::Reference(referent))
    );
    assert_eq!(Kind::Tuple(Tuple(1)).stacked(&Index::Unit), None);
    assert_eq!(Kind::Nominal(Nominal(0)).stacked(&Index::Unit), None);
}

// -- Programs ----------------------------------------------------------------------

/// A program drawn with the language's type system, as a lowerer draws it.
struct Program {
    typing: Typing<Acvus>,
    interner: Interner,
    /// The lends made so far.
    lends: u32,
}

impl Program {
    fn new() -> Self {
        Self {
            typing: Typing::default(),
            interner: Interner::new(),
            lends: 0,
        }
    }

    /// The lifetime of a lend of its own: of the loan it makes.
    fn lent(&mut self) -> Variable {
        let origin = lifetime::Origin(self.lends);
        self.lends += 1;
        self.value(lifetime([origin]))
    }

    /// `&referent`, or `&mut referent`, a lend of its own.
    fn lend(&mut self, is_exclusive: bool, referent: Variable) -> Variable {
        let lifetime = self.lent();
        self.value(reference(is_exclusive, referent, lifetime))
    }

    /// A function declared as `fn(&u8) -> ()`, or `fn(&mut u8) -> ()`: the
    /// lifetime of what it takes is its own, whatever a call lends it.
    fn borrowing(&mut self, is_exclusive: bool) -> Variable {
        self.typing.enter();
        let (byte, lifetime) = (self.of(Scalar::U8), self.typing.variable());
        let taken = self.value(reference(is_exclusive, byte, lifetime));
        let given = self.value(tuple([]));
        self.typing.function(super::function([taken], given))
    }

    /// A value of `layer`.
    fn value(&mut self, layer: Layer) -> Variable {
        let variable = self.typing.variable();
        self.typing.bound(layer, variable);
        variable
    }

    fn of(&mut self, of: Scalar) -> Variable {
        self.value(scalar(of))
    }

    /// `let x = given`, with the type written where there is one.
    fn bind(&mut self, given: Variable, written: Option<Layer>) -> Variable {
        let place = self.typing.variable();
        if let Some(written) = written {
            self.typing.bound(written, place);
        }
        self.typing.bound(given, place);
        place
    }

    /// `function(args..)`: what the call gives.
    fn call(&mut self, function: Variable, args: &[Variable]) -> Variable {
        self.call_taken(function, args).0
    }

    /// `function(args..)`: what the call gives, and the parameter each
    /// argument goes to.
    fn call_taken(&mut self, function: Variable, args: &[Variable]) -> (Variable, Vec<Variable>) {
        // What is given goes where the parameter is.
        let taken: Vec<Variable> = args
            .iter()
            .map(|given| {
                let parameter = self.typing.variable();
                self.typing.bound(*given, parameter);
                parameter
            })
            .collect();
        let result = self.typing.variable();
        let called = self.typing.variable();
        self.typing.bound(function, called);
        self.typing
            .bound(super::function(taken.clone(), result), called);
        (result, taken)
    }

    /// A function declared as `fn(takes..) -> gives`, each a layer of its own.
    fn declared(&mut self, takes: Vec<Layer>, gives: Layer) -> Variable {
        self.typing.enter();
        let parameters: Vec<Variable> = takes.into_iter().map(|takes| self.value(takes)).collect();
        let result = self.value(gives);
        self.typing.function(super::function(parameters, result))
    }

    /// `if c { then } else { otherwise }`: what the branch gives.
    fn branch(&mut self, then: Variable, otherwise: Variable) -> Variable {
        let met = self.typing.variable();
        self.typing.bound(then, met);
        self.typing.bound(otherwise, met);
        met
    }

    /// `of.name`: what is read. What is below the references of `of` is at
    /// least a record of the field.
    fn field(&mut self, of: Variable, name: &str) -> Variable {
        let seen = self.typing.below_references(of);
        let read = self.typing.variable();
        let name = self.interner.intern(name);
        self.typing.bound(record([(name, read)]), seen);
        read
    }

    /// `&u8` or `&mut u8`, a value of its own.
    fn reference_to_byte(&mut self, is_exclusive: bool) -> Variable {
        let byte = self.of(Scalar::U8);
        self.lend(is_exclusive, byte)
    }

    fn solve(self) -> Shown {
        Shown {
            types: self.typing.solve().expect("every variable is decided"),
            interner: self.interner,
            generics: Vec::new(),
        }
    }
}

/// The types of a solved program, as the language writes them.
struct Shown {
    types: Types<Acvus>,
    interner: Interner,
    generics: Vec<Generic>,
}

impl Shown {
    /// Why `variable` is the error, where it is.
    fn reasons(&self, variable: Variable) -> Vec<Reason> {
        match self.types.of(variable) {
            Type::Error(error) => error.reasons,
            _ => Vec::new(),
        }
    }

    fn show(&mut self, variable: Variable) -> String {
        match self.types.of(variable) {
            Type::Never => "!".to_string(),
            Type::Error(_) => "Error".to_string(),
            Type::Layer(layer) | Type::Instance { layer, .. } => self.layer(&layer),
            Type::Function { layer, bound, .. } => match bound.len() {
                0 => self.layer(&layer),
                count => format!("forall<{count}> {}", self.layer(&layer)),
            },
            Type::Generic { generic, .. } => {
                let known = self.generics.iter().position(|known| *known == generic);
                let at = known.unwrap_or_else(|| {
                    self.generics.push(generic);
                    self.generics.len() - 1
                });
                format!("T{at}")
            }
        }
    }

    /// The places of `layer`, each named as `name_of` says, with what is
    /// shown of it, in the order of the names' text: the order the language
    /// gives fields and variants.
    fn by_text<F>(&self, layer: &Layer, parts: &[String], name_of: F) -> Vec<(String, String)>
    where
        F: Fn(&Place) -> Astr,
    {
        let mut named: Vec<(String, String)> = (layer.places.keys().zip(parts))
            .map(|(place, part)| {
                (
                    self.interner.resolve(name_of(place)).to_string(),
                    part.clone(),
                )
            })
            .collect();
        named.sort();
        named
    }

    fn layer(&mut self, layer: &Layer) -> String {
        let parts: Vec<String> = layer.places.values().map(|part| self.show(*part)).collect();
        match (&layer.constructor, &layer.index) {
            (Kind::Scalar(of), _) => format!("{of:?}").to_lowercase(),
            (Kind::Reference(_), Index::Reference(reference::Exclusive(true))) => {
                format!("&mut {}", parts[0])
            }
            (Kind::Reference(_), _) => format!("&{}", parts[0]),
            (Kind::Tuple(_), _) => format!("({})", parts.join(", ")),
            (Kind::Sequence(Sequence::Array(length)), _) => format!("[{}; {length}]", parts[0]),
            (Kind::Sequence(Sequence::Slice), _) => format!("[{}]", parts[0]),
            (Kind::Record(_), _) => {
                let fields = self.by_text(layer, &parts, |place| match place {
                    Place::Record(record::Field(name)) => *name,
                    _ => unreachable!("a place of a record is a field"),
                });
                let fields = fields
                    .into_iter()
                    .map(|(name, part)| format!("{name}: {part}"));
                format!("{{{}}}", fields.collect::<Vec<_>>().join(", "))
            }
            (Kind::Enum(_), _) => {
                let variants = self.by_text(layer, &parts, |place| match place {
                    Place::Enum(enumeration::Variant(name)) => *name,
                    _ => unreachable!("a place of an enum is a variant"),
                });
                let variants = variants
                    .into_iter()
                    .map(|(name, part)| format!("{name}({part})"));
                variants.collect::<Vec<_>>().join(" | ")
            }
            (Kind::Closed(Closed::Option), _) => format!("Option<{}>", parts[0]),
            (Kind::Closed(Closed::Result), _) => format!("Result<{}, {}>", parts[0], parts[1]),
            (Kind::Function(Function(count)), _) => {
                format!("fn({}) -> {}", parts[..*count].join(", "), parts[*count])
            }
            (Kind::Lifetime(_), Index::Lifetime(lifetime::Origins(origins))) => {
                let origins: Vec<String> = origins
                    .iter()
                    .map(|origin| format!("'{}", origin.0))
                    .collect();
                format!("'{{{}}}", origins.join(", "))
            }
            (Kind::Lifetime(_), index) => {
                panic!("a lifetime is indexed by its origins, not {index:?}")
            }
            (Kind::Nominal(Nominal(of)), _) if parts.is_empty() => format!("#{of}"),
            (Kind::Nominal(Nominal(of)), _) => format!("#{of}<{}>", parts.join(", ")),
        }
    }
}

/// `let i = 1; let f = 1.5; let b: u8 = 1; let h: f32 = 2.5;`: a literal is
/// its default where nothing says which, and what it is written as where
/// that is one of what it may be.
#[test]
fn a_literal_is_its_default_or_what_it_is_written_as() {
    let mut program = Program::new();
    let integer = |program: &mut Program| {
        let literal = program.typing.variable();
        program
            .typing
            .bound(Lower::one_of(super::integer()), literal);
        literal
    };
    let float = |program: &mut Program| {
        let literal = program.typing.variable();
        program.typing.bound(Lower::one_of(super::float()), literal);
        literal
    };
    let one = integer(&mut program);
    let i = program.bind(one, None);
    let half = float(&mut program);
    let f = program.bind(half, None);
    let byte = integer(&mut program);
    let b = program.bind(byte, Some(scalar(Scalar::U8)));
    let single = float(&mut program);
    let h = program.bind(single, Some(scalar(Scalar::F32)));
    let wide = integer(&mut program);
    let wrong = program.bind(wide, Some(scalar(Scalar::F32)));

    let mut shown = program.solve();
    assert_eq!(shown.show(i), "i32");
    assert_eq!(shown.show(f), "f64");
    assert_eq!(shown.show(b), "u8");
    assert_eq!(shown.show(byte), "u8");
    assert_eq!(shown.show(h), "f32");
    // An integer literal is no float.
    assert_eq!(shown.show(wrong), "Error");
}

/// `[1, 2u8]` is `[u8; 2]`: a list is an array of its length, and its
/// elements are one type.
#[test]
fn a_list_is_an_array_of_its_length() {
    let mut program = Program::new();
    let first = program.typing.variable();
    program.typing.bound(Lower::one_of(integer()), first);
    let second = program.of(Scalar::U8);
    let item = program.typing.variable();
    program.typing.bound(first, item);
    program.typing.bound(second, item);
    let list = program.value(array(2, item));

    let mut shown = program.solve();
    assert_eq!(shown.show(list), "[u8; 2]");
    assert_eq!(shown.show(first), "u8");
}

/// `if c { {a: 1u8} } else { {b: "s"} }` is `{a: u8, b: &str}`: two records
/// that meet are a record of the fields of either.
#[test]
fn two_records_that_meet_are_a_record_of_the_fields_of_either() {
    let mut program = Program::new();
    let (a, b) = (program.interner.intern("a"), program.interner.intern("b"));
    let byte = program.of(Scalar::U8);
    let left = program.value(record([(a, byte)]));
    let text = program.of(Scalar::Str);
    let to_text = program.lend(false, text);
    let right = program.value(record([(b, to_text)]));
    let met = program.typing.variable();
    program.typing.bound(left, met);
    program.typing.bound(right, met);

    let mut shown = program.solve();
    assert_eq!(shown.show(met), "{a: u8, b: &str}");
}

/// A type from outside, `Vec<T>`, with `new: fn() -> Vec<T>` and `push:
/// fn(&mut Vec<T>, T)`: `let v = new(); push(&mut v, 1u8);` has `v` a
/// `Vec<u8>`. A nominal type is at one type each, and an exclusive reference
/// is to one type.
#[test]
fn a_type_from_outside_is_at_the_type_its_uses_say() {
    const VEC: Nominal = Nominal(0);
    let mut program = Program::new();
    // new: fn() -> Vec<T>
    program.typing.enter();
    let generic = program.typing.generic();
    let item = program.typing.variable();
    program.typing.bound(generic, item);
    let made = program.value(nominal(VEC, [item]));
    let new = program.typing.function(function([], made));
    // push: fn(&mut Vec<T>, T) -> ()
    program.typing.enter();
    let generic = program.typing.generic();
    let of = program.typing.variable();
    program.typing.bound(generic, of);
    let vec = program.value(nominal(VEC, [of]));
    let to_vec = program.lend(true, vec);
    let pushed = program.typing.variable();
    program.typing.bound(generic, pushed);
    let unit = program.value(tuple([]));
    let push = program.typing.function(function([to_vec, pushed], unit));

    let fresh = program.call(new, &[]);
    let v = program.bind(fresh, None);
    let to_v = program.lend(true, v);
    let byte = program.of(Scalar::U8);
    let done = program.call(push, &[to_v, byte]);

    let mut shown = program.solve();
    assert_eq!(shown.show(v), "#0<u8>");
    assert_eq!(shown.show(done), "()");
    assert_eq!(shown.show(new), "forall<1> fn() -> #0<T0>");
}

/// `struct P<T> { x: T }` and `struct Q { x: u8 }`: a read of the field `x`
/// is a function that is several, by the type it reads of, and what it
/// gives is what holds of the case: `fn(S) -> U where S: P<A> then U: A or
/// S: Q then U: u8 or S: {x: V} then U: V`. No field is a place of a nominal
/// type.
#[test]
fn a_field_of_a_nominal_type_is_a_function_chosen_by_what_it_reads_of() {
    const P: Nominal = Nominal(1);
    const Q: Nominal = Nominal(2);
    let mut program = Program::new();
    let x = program.interner.intern("x");
    let y = program.interner.intern("y");

    program.typing.enter();
    let read_of = program.typing.generic();
    let gives = program.typing.generic();
    let at = program.typing.variable();
    let of_p = Case::of(nominal(P, [at])).then(gives, at);
    let byte = program.of(Scalar::U8);
    let of_q = Case::of(nominal(Q, [])).then(gives, byte);
    let field = program.typing.variable();
    let of_record = Case::of(record([(x, field)])).then(gives, field);
    program.typing.within(read_of, [of_p, of_q, of_record]);
    let parameter = program.typing.variable();
    program.typing.bound(read_of, parameter);
    let result = program.typing.variable();
    program.typing.bound(gives, result);
    let read_x = program.typing.function(function([parameter], result));

    let flag = program.of(Scalar::Bool);
    let p = program.value(nominal(P, [flag]));
    let of_p = program.call(read_x, &[p]);
    let q = program.value(nominal(Q, []));
    let of_q = program.call(read_x, &[q]);
    let letter = program.of(Scalar::Char);
    let other = program.of(Scalar::I64);
    let named = program.value(record([(x, letter), (y, other)]));
    let of_record = program.call(read_x, &[named]);
    let text = program.of(Scalar::Str);
    let of_none = program.call(read_x, &[text]);

    let mut shown = program.solve();
    assert_eq!(shown.show(of_p), "bool");
    assert_eq!(shown.show(of_q), "u8");
    assert_eq!(shown.show(of_record), "char");
    assert_eq!(shown.show(of_none), "!");
}

// -- The side a variable is decided by --------------------------------------------

/// `if c { &mut a } else { &b }` is a shared reference: what is below a
/// variable is joined, and a shared reference is above an exclusive one.
/// `if c { &mut a } else { y }`, nothing being said of `y`, has `y` what
/// is above it says, an exclusive reference.
#[test]
fn a_branch_is_the_join_of_what_it_gives_and_what_nothing_says_is_what_is_above_it() {
    let mut program = Program::new();
    let (exclusive, shared) = (
        program.reference_to_byte(true),
        program.reference_to_byte(false),
    );
    let both = program.branch(exclusive, shared);
    let x = program.bind(both, None);
    let mut shown = program.solve();
    assert_eq!(shown.show(x), "&u8");

    let mut program = Program::new();
    let exclusive = program.reference_to_byte(true);
    let y = program.typing.variable();
    let both = program.branch(exclusive, y);
    let x = program.bind(both, None);
    let mut shown = program.solve();
    assert_eq!(shown.show(x), "&mut u8");
    assert_eq!(shown.show(y), "&mut u8");
}

/// `f(&mut a)`, `f: fn(&u8)`: an exclusive reference goes where a shared one
/// is taken. `take(&a)`, `take: fn(&mut u8)`: a shared one does not, and the
/// parameter the call takes it to exceeds what `take` takes.
#[test]
fn an_argument_goes_where_what_it_is_below_is_taken() {
    let mut program = Program::new();
    let f = program.borrowing(false);
    let given = program.reference_to_byte(true);
    let (result, taken) = program.call_taken(f, &[given]);
    let mut shown = program.solve();
    assert_eq!(shown.show(result), "()");
    assert_eq!(shown.show(taken[0]), "&u8");

    let mut program = Program::new();
    let take = program.borrowing(true);
    let given = program.reference_to_byte(false);
    let (_, taken) = program.call_taken(take, &[given]);
    let mut shown = program.solve();
    assert_eq!(shown.show(given), "&u8");
    assert_eq!(shown.show(taken[0]), "Error");
    assert!(matches!(
        shown.reasons(taken[0]).as_slice(),
        [Reason::Exceeds { .. }]
    ));
}

/// `|h| { g(h); k(h) }`, `g: fn(&mut u8)`, `k: fn(&u8)`: nothing is below
/// `h`, so it is the meet of what it goes to, an exclusive reference. With
/// `k: fn(str)` and `g: fn(u8)` no type is below both: no candidate.
#[test]
fn a_parameter_given_to_two_functions_is_the_meet_of_what_they_take() {
    let mut program = Program::new();
    let g = program.borrowing(true);
    let k = program.borrowing(false);
    program.typing.enter();
    let h = program.typing.variable();
    let (first, second) = (program.call(g, &[h]), program.call(k, &[h]));
    let unit = program.value(tuple([]));
    program.typing.function(function([h], unit));
    let mut shown = program.solve();
    assert_eq!(shown.show(h), "&mut u8");
    assert_eq!(shown.show(first), "()");
    assert_eq!(shown.show(second), "()");

    let mut program = Program::new();
    let g = program.declared(vec![scalar(Scalar::U8)], tuple([]));
    let s = program.declared(vec![scalar(Scalar::Str)], tuple([]));
    program.typing.enter();
    let h = program.typing.variable();
    program.call(g, &[h]);
    program.call(s, &[h]);
    let unit = program.value(tuple([]));
    program.typing.function(function([h], unit));
    let mut shown = program.solve();
    assert_eq!(shown.show(h), "Error");
    assert!(matches!(
        shown.reasons(h).as_slice(),
        [Reason::NoCandidate { .. }]
    ));
}

/// `let p = &&mut {a: 1u8}; p.a`: what is read of is what is below its
/// references. `|x| (x.a, x.b)`: a parameter is at least a record of each
/// field read of it.
#[test]
fn a_field_is_read_of_what_is_below_the_references_and_says_what_that_is_at_least() {
    let mut program = Program::new();
    let a = program.interner.intern("a");
    let one = program.of(Scalar::U8);
    let r = program.value(record([(a, one)]));
    let inner = program.lend(true, r);
    let p = program.lend(false, inner);
    let read = program.field(p, "a");
    let mut shown = program.solve();
    assert_eq!(shown.show(p), "&&mut {a: u8}");
    assert_eq!(shown.show(read), "u8");

    let mut program = Program::new();
    program.typing.enter();
    let x = program.typing.variable();
    let (first, second) = (program.field(x, "a"), program.field(x, "b"));
    let pair = program.value(tuple([first, second]));
    program.typing.function(function([x], pair));
    let mut shown = program.solve();
    assert_eq!(shown.show(x), "{a: T0, b: T1}");
}

/// `|o| o.m(o)`: what `o` is would have itself as a part. It is not decided.
#[test]
fn what_would_have_itself_as_a_part_is_not_decided() {
    let mut program = Program::new();
    program.typing.enter();
    let o = program.typing.variable();
    let m = program.field(o, "m");
    let called = program.call(m, &[o]);
    program.typing.function(function([o], called));
    assert!(program.typing.solve().is_err());
}

// -- Enums, and the scalars of the language ----------------------------------------

/// `if c { A(1u8) } else { B("s") }`: an enum of the variants of either,
/// each with what it holds.
#[test]
fn two_variants_that_meet_are_an_enum_of_both() {
    let mut program = Program::new();
    let (a, b) = (program.interner.intern("A"), program.interner.intern("B"));
    let byte = program.of(Scalar::U8);
    let first = program.value(enumeration([(a, byte)]));
    let text = program.of(Scalar::Str);
    let to_text = program.lend(false, text);
    let second = program.value(enumeration([(b, to_text)]));
    let both = program.branch(first, second);
    let mut shown = program.solve();
    assert_eq!(shown.show(both), "A(u8) | B(&str)");
}

/// `if c { Some(&mut a) } else { Some(&b) }` is `Option<&u8>`: what a
/// variant holds varies with the enum. `Option` and `Result` are of two
/// constructors, with no type above both.
#[test]
fn an_option_holds_what_its_values_hold_and_is_no_result() {
    let mut program = Program::new();
    let exclusive = program.reference_to_byte(true);
    let first = program.value(option(exclusive));
    let shared = program.reference_to_byte(false);
    let second = program.value(option(shared));
    let both = program.branch(first, second);
    let mut shown = program.solve();
    assert_eq!(shown.show(both), "Option<&u8>");

    let mut program = Program::new();
    let byte = program.of(Scalar::U8);
    let some = program.value(option(byte));
    let (ok, err) = (program.of(Scalar::U8), program.of(Scalar::Str));
    let result = program.value(super::result(ok, err));
    let both = program.branch(some, result);
    let mut shown = program.solve();
    assert_eq!(shown.show(result), "Result<u8, str>");
    assert_eq!(shown.show(both), "Error");
}

/// `get(1)`, `get: fn(usize)`: an integer literal may be a `usize`; and a
/// `String` is a scalar of its own.
#[test]
fn a_literal_may_be_a_usize_and_a_string_is_a_scalar() {
    let mut program = Program::new();
    let get = program.declared(vec![scalar(Scalar::Usize)], tuple([]));
    let literal = program.typing.variable();
    program.typing.bound(Lower::one_of(integer()), literal);
    program.call(get, &[literal]);
    let owned = program.of(Scalar::String);
    let mut shown = program.solve();
    assert_eq!(shown.show(literal), "usize");
    assert_eq!(shown.show(owned), "string");
}

// -- Lifetimes -----------------------------------------------------------------------

impl Shown {
    /// The lifetime of the reference `variable` is.
    fn lifetime_of(&mut self, variable: Variable) -> String {
        let (Type::Layer(layer) | Type::Instance { layer, .. }) = self.types.of(variable) else {
            panic!("a reference is a layer");
        };
        let lifetime = layer.places[&Place::Reference(reference::Part::Lifetime)];
        self.show(lifetime)
    }
}

/// `if c { &a } else { &b }`: the reference is of the loans of both lends.
#[test]
fn references_that_meet_are_of_the_loans_of_each() {
    let mut program = Program::new();
    let (a, b) = (program.of(Scalar::U8), program.of(Scalar::U8));
    let (to_a, to_b) = (program.lend(false, a), program.lend(false, b));
    let met = program.branch(to_a, to_b);
    let mut shown = program.solve();

    assert_eq!(shown.show(met), "&u8");
    assert_eq!(shown.lifetime_of(met), "'{'0, '1}");
    assert_eq!(shown.lifetime_of(to_a), "'{'0}");
}

/// `fn first<'l>(x: &'l u8, y: &u8) -> &'l u8`, called on two lends: what it
/// gives is of the loan of the first alone, as the lifetime the two share
/// says; the second's is the function's own.
#[test]
fn what_a_function_gives_is_of_the_loans_of_what_shares_its_lifetime() {
    let mut program = Program::new();
    program.typing.enter();
    let (l, m) = (program.typing.variable(), program.typing.variable());
    let (x_of, y_of, given_of) = (
        program.of(Scalar::U8),
        program.of(Scalar::U8),
        program.of(Scalar::U8),
    );
    let x = program.value(reference(false, x_of, l));
    let y = program.value(reference(false, y_of, m));
    let given = program.value(reference(false, given_of, l));
    let first = program.typing.function(function([x, y], given));
    let (a, b) = (program.of(Scalar::U8), program.of(Scalar::U8));
    let (to_a, to_b) = (program.lend(false, a), program.lend(false, b));
    let result = program.call(first, &[to_a, to_b]);
    let mut shown = program.solve();

    assert_eq!(shown.show(result), "&u8");
    assert_eq!(shown.lifetime_of(result), "'{'0}");
}
