//! The constructors of the language hold their laws, and a program is typed
//! with them.

use std::collections::BTreeSet;
use std::fmt::Debug;

use acvus_utils::{Astr, Interner};

use super::*;
use crate::system::Constructor;
use crate::typing::{Generic, Type, Types, Typing};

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
    is_a_lattice(&Tuple(2), &[()]);
    is_a_lattice(&Sequence::Array(3), &[()]);
    is_a_lattice(&Sequence::Slice, &[()]);
    is_a_lattice(&Record, &fields(&interner));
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
    is_a_lattice(&Kind::Function(Function(2)), &unit);
    is_a_lattice(&Kind::Nominal(Nominal(7)), &unit);
}

/// A shared reference is above an exclusive one; what an exclusive one is
/// to is one with what another is to, and a reference alone is a layer of
/// the stack.
#[test]
fn a_reference_is_exclusive_or_shared_and_is_stacked() {
    let (shared, exclusive) = (reference::Exclusive(false), reference::Exclusive(true));
    assert_eq!(Reference.join(&exclusive, &shared), shared);
    assert_eq!(Reference.meet(&exclusive, &shared), exclusive);
    let referent = reference::Referent;
    assert_eq!(
        Reference.variance(&exclusive, &referent),
        Variance::Invariant
    );
    assert_eq!(Reference.variance(&shared, &referent), Variance::Covariant);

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
}

impl Program {
    fn new() -> Self {
        Self {
            typing: Typing::default(),
            interner: Interner::new(),
        }
    }

    /// A value of `layer`.
    fn value(&mut self, layer: Layer) -> Variable {
        let variable = self.typing.variable();
        self.typing.is(variable, layer);
        variable
    }

    fn of(&mut self, of: Scalar) -> Variable {
        self.value(scalar(of))
    }

    /// `let x = given`, with the type written where there is one.
    fn bind(&mut self, given: Variable, written: Option<Layer>) -> Variable {
        let place = self.typing.variable();
        if let Some(written) = written {
            self.typing.is(place, written);
        }
        self.typing.flows(given, place);
        place
    }

    /// `function(args..)`: what the call gives.
    fn call(&mut self, function: Variable, args: &[Variable]) -> Variable {
        let taken: Vec<Variable> = args
            .iter()
            .map(|given| {
                let used = self.typing.variable();
                self.typing.flows(*given, used);
                let parameter = self.typing.variable();
                self.typing.flows(parameter, used);
                parameter
            })
            .collect();
        let result = self.typing.variable();
        let called = self.typing.variable();
        self.typing.flows(function, called);
        self.typing.is(called, super::function(taken, result));
        result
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
                let fields = layer.places.keys().zip(&parts).map(|(place, part)| {
                    let Place::Record(record::Field(name)) = place else {
                        unreachable!("a place of a record is a field");
                    };
                    format!("{}: {part}", self.interner.resolve(*name))
                });
                format!("{{{}}}", fields.collect::<Vec<_>>().join(", "))
            }
            (Kind::Function(Function(count)), _) => {
                format!("fn({}) -> {}", parts[..*count].join(", "), parts[*count])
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
        program.typing.is_one_of(literal, super::integer());
        literal
    };
    let float = |program: &mut Program| {
        let literal = program.typing.variable();
        program.typing.is_one_of(literal, super::float());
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
    program.typing.is_one_of(first, integer());
    let second = program.of(Scalar::U8);
    let item = program.typing.variable();
    program.typing.flows(first, item);
    program.typing.flows(second, item);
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
    let to_text = program.value(reference(false, text));
    let right = program.value(record([(b, to_text)]));
    let met = program.typing.variable();
    program.typing.flows(left, met);
    program.typing.flows(right, met);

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
    program.typing.is_generic(item, generic);
    let made = program.value(nominal(VEC, [item]));
    let new = program.typing.function(function([], made));
    // push: fn(&mut Vec<T>, T) -> ()
    program.typing.enter();
    let generic = program.typing.generic();
    let of = program.typing.variable();
    program.typing.is_generic(of, generic);
    let vec = program.value(nominal(VEC, [of]));
    let to_vec = program.value(reference(true, vec));
    let pushed = program.typing.variable();
    program.typing.is_generic(pushed, generic);
    let unit = program.value(tuple([]));
    let push = program.typing.function(function([to_vec, pushed], unit));

    let fresh = program.call(new, &[]);
    let v = program.bind(fresh, None);
    let to_v = program.value(reference(true, v));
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
    program.typing.is_generic(parameter, read_of);
    let result = program.typing.variable();
    program.typing.is_generic(result, gives);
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
