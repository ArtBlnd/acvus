use super::parse;
use super::record::{Failed, run};

/// Every form the text has, written as it is written out.
const EVERY_FORM: &str = "\
a <- b;
a <- Option<b>;
a <- {integer};
a <- {float};
a <- !;
a <- b as _;
a <- Option<{integer}> as _;
a.x <- u8;
b <- a.x.0.*.[].Some.Ok.Err.Error::V.E::V;
o <- {x: p, y: &mut q};
o <- {};
t <- ();
t <- (a,);
t <- (a, [b; 3], [c], String, &str);
r <- Result<ok, Error{A(a), B(Error<i32>)}>;
e <- E{V(a), W(())};
n <- Vec<Vec<a>>;
n <- ParseError;
s <- (i8, i16, i32, i64, u8, u16, u32, u64, usize, f32, f64, bool, char);
pass a to p;
first: pass a.x to p;
exit e.Err to w;
declare p = Option<t>;
declare q = &mut {x: u8};
row as_slice<T>: &Vec<T> -> &[T];
row wrap<T, U>: (T, U) -> Pair<T, U>;
row unit: () -> u8;
row push<T>: &mut Vec<T>, T -> ();
row now: -> u64;
row map<T, U>: Option<T>, Fn(T) -> U -> Option<U>;
row open<B>: u8 -> Handle<u8, T; B>;
declare g = Fn() -> Fn(u8, &str) -> F<; b>;
struct Point {x, y};
struct Unit {};
module Point [x, y] { new <- fn (a, b) -> r { x <- a; r <- Point<x, y>; }; x <- u8; };
module Empty [] { };
call Point::new(a, b.x) to p.0;
f <- fn () -> r { };
f <- fn (x: &Vec<a>, y, z: u8) -> r { };
f.x <- fn [a, b] (x, y) -> r { a <- Option<x>; first: r <- y; g <- fn [x] () -> s { s <- x; }; call g() to r; };
call f(a, b.x) to w.0;
call f() to w;
call a.x::push(b) to w;
call v::len() to n;
assert a: Option<u8>;
assert a: X<X<u8; #0>; #12>;
assert a.x.*: &mut {x: (), y: Error{V(E)}};
assert accepted;
assert refused ..;
assert refused Mismatch, ..;
assert refused Mismatch, NoChange, EmptyDomain, Occurs, NotHeld, UndecidedClass;
assert refused Mismatch names;
assert refused Mismatch names first, second;
assert first takes;
assert first takes Deref, Lend, LendMut, Reborrow, Never, DropFields, AddVariants, Unsize, as_slice;
assert first at r.x.* takes Deref;
";

#[test]
fn what_is_written_out_is_read_back_as_the_same_program() {
    let program = parse(EVERY_FORM).expect("the text is a program");
    assert_eq!(program.statements.len() + program.assertions.len(), EVERY_FORM.lines().count());
    assert_eq!(program.to_string(), EVERY_FORM);
    assert_eq!(parse(&program.to_string()), Ok(program));
}

#[test]
fn white_space_and_comments_are_not_of_the_program() {
    let spaced = "// a line\n  a<-b ;// the rest\n\n\tpass   a\n to p;";
    assert_eq!(parse(spaced), parse("a <- b; pass a to p;"));
}

#[test]
fn a_text_that_is_no_program_is_refused_with_where() {
    let error = |text: &str| parse(text).expect_err("the text is no program");
    assert!(error("a <- b;\na <- ;").contains("2:6"), "{}", error("a <- b;\na <- ;"));
    assert!(error("a <- {x: b, x: c};").contains("`x` is written twice"));
    assert!(error("A <- b;").contains("1:1"));
    assert!(error("assert refused Wrong;").contains("`Wrong` is no cause of a refusal"));
    assert!(error("assert first takes Wrong;").contains("`Wrong` is no adjustment"));
    assert!(error("a <- [b; 99999999999999999999999];").contains("too large"));
}

/// Solves `text` in every order the tests of the law take, and holds it to what
/// it asserts.
fn holds(text: &str) {
    assert_eq!(run(text, 24), Ok(()), "\n{text}");
}

#[test]
fn a_part_is_written_through_a_reference() {
    // `let o = {x: return}; let r = &mut o; r.x = 2u8;`
    holds(
        "p <- !;
         o <- {x: p};
         r <- &mut o;
         write: r.x <- u8;
         assert o: {x: u8};
         assert write at r.x takes Deref;",
    );
}

#[test]
fn a_part_is_read_through_each_reference_above_it() {
    holds(
        "o <- {x: u8};
         r <- &&&o;
         read: v <- r.x;
         assert v: u8;
         assert read at r.x takes Deref, Deref, Deref;",
    );
}

#[test]
fn arguments_that_do_not_join_in_a_hole_are_refused_naming_each_passing() {
    // `h(a, b)` with `h(T, T)`.
    holds(
        "a <- u8;
         b <- u16;
         first: pass a to t;
         second: pass b to t;
         assert refused Mismatch, UndecidedClass;
         assert refused Mismatch names first, second;",
    );
}

#[test]
fn a_literal_as_underscore_takes_no_head_from_what_it_is_passed_to() {
    // `let x = 0; f(x);` and `let x = 0 as _; f(x);`, with `f(u8)`.
    holds(
        "declare p = u8;
         x <- {integer};
         pass x to p;
         assert x: u8;",
    );
    holds(
        "declare p = u8;
         x <- {integer} as _;
         pass x to p;
         assert x: i32;
         assert refused NoChange;",
    );
}

#[test]
fn exits_unite_the_variants_of_what_they_exit_with() {
    // `let v = parse()?; read()?; Ok(v)`
    holds(
        "parse <- Result<u8, ParseError>;
         v <- parse.Ok;
         body <- Result<any, w>;
         exit parse.Err to w;
         read <- Result<u16, IoError>;
         exit read.Err to w;
         body <- Result<v, other>;
         assert body: Result<u8, Error{IoError(IoError), ParseError(ParseError)}>;",
    );
}

#[test]
fn a_class_only_parts_are_named_on_takes_the_head_they_make() {
    holds(
        "a.x <- u8;
         b <- a;
         b.y <- {integer};
         assert a: {x: u8};
         assert b: {x: u8, y: i32};",
    );
    holds("x <- a.E::V; assert a: E{V(!)};");
}

#[test]
fn a_part_a_declared_type_has_no_place_for_is_refused_where_it_is_written() {
    holds("declare p = u8; b <- p.x; assert refused NotHeld;");
}

#[test]
fn a_program_that_does_not_come_to_what_it_asserts_says_what_it_came_to() {
    assert_eq!(
        run("a <- u8; assert a: u16;", 2),
        Err(Failed::Differs("in order 0, `assert a: u16;` does not hold: `a` is `u8`".to_owned()))
    );
    assert_eq!(
        run("a <- u8; a <- u16;", 2),
        Err(Failed::Differs("in order 0, `assert accepted;` does not hold: refused by {Mismatch, UndecidedClass}".to_owned()))
    );
    assert_eq!(run("a <- u8; a <- u16; assert refused Mismatch, ..;", 2), Ok(()));
    assert_eq!(run("a <- u8; a <- u16; assert refused ..;", 2), Ok(()));
    assert_eq!(
        run("a <- u8; assert refused ..;", 2),
        Err(Failed::Differs("in order 0, `assert refused ..;` does not hold: accepted".to_owned()))
    );
}

#[test]
fn what_cannot_be_recorded_is_said_before_anything_is_solved() {
    assert_eq!(run("declare p = u8; declare p = u16;", 1), Err(Failed::Unread("`p` is declared twice".to_owned())));
    assert_eq!(run("declare p = Option<p>;", 1), Err(Failed::Unread("`p` is declared as a type that names it".to_owned())));
    assert_eq!(run("row f: a -> u8;", 1), Err(Failed::Unread("a row names the class `a`".to_owned())));
    assert_eq!(run("row f: {integer} -> u8;", 1), Err(Failed::Unread("a row holds a literal".to_owned())));
    // What stands at a brand is a class in a program and a hole in a row, and a
    // brand by its number in neither.
    let a_brand_is_written = Err(Failed::Unread("a brand is written: a call makes one, and an assertion alone writes it".to_owned()));
    assert_eq!(run("a <- F<; #0>;", 1), a_brand_is_written);
    assert_eq!(run("row f: u8 -> F<; #0>;", 1), a_brand_is_written);
    assert_eq!(run("a <- F<; B>;", 1), Err(Failed::Unread("`B` is written at a brand, and a program has no hole".to_owned())));
    assert_eq!(run("row f<T>: u8 -> F<; B>;", 1), Err(Failed::Unread("`B` is written at a brand, and is no hole of the row".to_owned())));
    assert_eq!(run("row f: u8 -> F<; b>;", 1), Err(Failed::Unread("a row names the class `b`".to_owned())));
    assert!(matches!(run("a <- F<; u8>;", 1), Err(Failed::Unread(_))));
}

#[test]
fn a_shared_reference_read_through_is_not_passed_as_an_exclusive_one() {
    // `put(&mut r)` with `r: &u8`, to `put(&mut u8)` and to `put(&u8)`.
    let program = |given: &str, expected: &str| format!("x <- u8; r <- &x; m <- &mut r; declare p = {given}; passed: pass m to p; {expected}");
    holds(&program("&mut u8", "assert refused NoChange;"));
    holds(&program("&u8", "assert passed takes Deref, Reborrow;"));
}

#[test]
fn a_part_read_through_a_reference_that_refers_to_itself_lies_nowhere() {
    holds("r <- &r; v <- r.x; assert refused NotHeld, ..;");
}

/// A head outside a literal's domain is passed over where the literal is decided,
/// as another may be asked of it. Where none is, that is what is refused; where
/// one of its domain is asked too and no one head will do, it has no type.
#[test]
fn a_literal_asked_only_heads_outside_its_domain_is_refused_for_its_domain() {
    holds("declare n = f64; one <- {integer}; pass one to n; assert refused EmptyDomain, ..;");
    holds("declare n = f64; one <- {integer}; n <- one; assert refused EmptyDomain, ..;");
    holds("declare n = String; one <- {integer}; pass one to n; assert refused EmptyDomain, ..;");
    holds("declare n = f64; declare m = u8; one <- {integer}; pass one to n; pass one to m; assert refused UndecidedClass;");
}

#[test]
fn a_literal_made_one_type_with_a_head_outside_its_domain_is_refused() {
    holds("o <- {f: {integer}}; o <- {f: String}; assert refused EmptyDomain, ..;");
}

#[test]
fn variants_are_passed_to_more_variants_and_to_no_fewer() {
    holds("declare p = E{A(u8), B(u16)}; a <- E{A(u8)}; first: pass a to p; assert first takes AddVariants;");
    holds("declare p = E{A(u8)}; a <- E{A(u8)}; first: pass a to p; assert first takes;");
    holds("declare p = E{A(u8)}; a <- E{A(u8), B(u16)}; pass a to p; assert refused NoChange;");
    holds("declare p = Error{A(u8), B(u16)}; a <- Error{A(u8)}; first: pass a to p; assert first takes AddVariants;");
    holds("declare p = Error{A(u8)}; a <- Error{A(u8), B(u16)}; pass a to p; assert refused NoChange;");
}

#[test]
fn a_row_is_taken_only_where_the_argument_is_what_it_writes_at_every_depth() {
    let rows = "row f: Wrap<Option<u8>> -> u8; declare p = u8;";
    holds(&format!("{rows} a <- Wrap<Option<u16>>; pass a to p; assert refused NoChange;"));
}

/// A row is looked for only where the language gives nothing. Between `Vec<u8>`
/// and `Vec<u16>` it gives that the one goes, its part being the other's, and
/// the part differs: the way ends there, and no row is taken to change the part.
#[test]
fn a_way_goes_on_through_a_row_only_where_the_language_gives_nothing() {
    let rows = "row make: u8 -> Vec<u8>; row widen: Vec<u8> -> Vec<u16>; u <- u8;";
    holds(&format!("{rows} declare p = Vec<u16>; pass u to p; assert refused NoChange;"));
}

/// Two rows that lead to one another would be gone through without end.
#[test]
fn no_row_is_taken_twice_on_one_way() {
    holds("row there: A -> B; row back: B -> A; declare p = C; a <- A; pass a to p; assert refused NoChange;");
}

// Calls.

#[test]
fn a_call_is_refused_of_what_is_no_function() {
    holds("f <- u8; u <- u8; call f(u) to w; assert refused NoChange, ..;");
}

// Declared functions of several parameters.

#[test]
fn a_value_is_passed_through_no_row_of_two_parameters_or_of_none() {
    holds("row two: char, char -> u8; declare p = u8; a <- char; pass a to p; assert refused NoChange;");
    holds("row none: -> u8; declare p = u8; a <- char; pass a to p; assert refused NoChange;");
}

// A call by name.

const NAMED: &str = "row len<T>: &Vec<T> -> usize; row push<T>: &mut Vec<T>, T -> ();
    row into_inner<T>: Vec<T> -> T; row len: &String -> usize;";

#[test]
fn a_receiver_goes_to_the_first_parameter_as_an_argument_is_passed() {
    let called = |program: &str| holds(&format!("{NAMED} v <- Vec<u8>; {program}"));
    called("r <- &v; x <- u8; call r::push(x) to n; assert refused NoChange;");
    called("r <- &v; call r::into_inner() to n; assert refused NoChange;");
}

#[test]
fn the_function_of_a_name_is_the_one_the_receiver_goes_to() {
    holds(&format!("{NAMED} v <- Vec<u8>; call v::nope() to n; assert refused NoChange;"));
    holds(&format!("{NAMED} v <- u8; call v::len() to n; assert refused NoChange;"));
    holds("row twice<T>: T -> u8; row twice: char -> u16; v <- char; call v::twice() to n; assert refused NoChange;");
}

#[test]
fn a_call_by_name_of_another_count_of_arguments_is_refused() {
    holds(&format!("{NAMED} v <- Vec<u8>; call v::push() to n; assert refused Mismatch, ..;"));
}

#[test]
fn a_function_of_a_name_is_told_from_another_below_the_head_of_the_receiver() {
    let rows = "row first: &Vec<u8> -> u8; row first: &Vec<char> -> char;";
    holds(&format!("{rows} v <- Vec<bool>; call v::first() to n; assert refused NoChange;"));
}

/// A receiver is decided by what enters it and not by the functions of the name:
/// a literal nothing else enters is `i32`, and it is that the function is found
/// by.
#[test]
fn a_literal_receiver_is_decided_before_the_function_is_found_and_not_by_it() {
    holds("row plus: u8, u8 -> u8; u <- {integer}; w <- u8; call u::plus(w) to n; assert u: i32; assert refused NoChange, ..;");
}

// The fields of a struct.

#[test]
fn a_field_of_a_struct_is_its_type_parameter_at_the_place_the_struct_declares() {
    let point = |program: &str| holds(&format!("struct Point {{x, y}}; {program}"));
    point("p <- Point<u8, char>; a <- p.x; b <- p.y; assert a: u8; assert b: char;");
    point("v <- p.x; p <- Point<u8, char>; assert v: u8;");
    point("p <- Point<u8, char>; r <- &p; rr <- &r; c: b <- rr.y; assert b: char; assert c at rr.y takes Deref, Deref;");
    point("p <- Point<t, char>; p.x <- u8; assert p: Point<u8, char>;");
    point("p <- Point<u8, char>; p.x <- bool; assert refused ..;");
    point("p <- Point<u8, char>; a <- p.z; assert refused NotHeld;");
    point("p <- Point<u8, char>; a <- p.0; assert refused NotHeld;");
    point("p <- Other<u8>; a <- p.x; assert refused NotHeld;");
}

#[test]
fn a_struct_declared_twice_or_with_one_field_twice_is_no_program() {
    let unread = |text: &str| match run(text, 1) {
        Err(Failed::Unread(why)) => why,
        other => panic!("`{text}` is read: {other:?}"),
    };
    assert!(unread("struct P {x}; struct P {y};").contains("the struct `P` is declared twice"));
    assert!(unread("struct P {x, x};").contains("the struct `P` has the field `x` twice"));
}

#[test]
fn a_field_of_a_struct_found_through_a_reference_decided_already_takes_the_way_there() {
    holds(
        "struct Point {x, y}; o <- {f: a}; o <- {f: &Point<u8, char>};
         c: b <- a.y; assert b: char; assert c at a.y takes Deref;",
    );
}

// A module.

#[test]
fn a_module_that_is_not_declared_or_is_declared_twice_is_no_program() {
    let unread = |text: &str| match run(text, 1) {
        Err(Failed::Unread(why)) => why,
        other => panic!("`{text}` is read: {other:?}"),
    };
    assert!(unread("u <- u8; call Nope::new(u) to p;").contains("`Nope` is no module"));
    assert!(unread("f <- fn () -> r { call Nope::new() to r; };").contains("`Nope` is no module"));
    assert!(unread("module P [x] { }; module P [y] { };").contains("the struct `P` is declared twice"));
}

// A function type used as a function type.

/// What the type given takes is passed to what the function takes, and what the
/// function gives is one type with what the type given gives.
#[test]
fn a_function_type_is_passed_to_a_function_type() {
    holds("declare g = Fn(&u8) -> u8; declare p = Fn(&u8) -> u8; pass g to p; assert accepted;");
    holds("declare g = Fn(&u8) -> u8; declare p = Fn(&mut u8) -> u8; pass g to p; assert accepted;");
    holds("declare g = Fn(&mut u8) -> u8; declare p = Fn(&u8) -> u8; pass g to p; assert refused NoChange, ..;");
    holds("declare g = Fn(u8) -> &mut u8; declare p = Fn(u8) -> &u8; pass g to p; assert refused Mismatch, ..;");
    holds("declare g = Fn(u8) -> u8; declare p = Fn(u8, u8) -> u8; pass g to p; assert refused Mismatch, ..;");
}

#[test]
fn a_value_of_a_function_type_is_called_with_arguments_passed_to_its_parameters() {
    let called = |program: &str| holds(&format!("declare g = Fn(&u8) -> u8; u <- u8; {program}"));
    called("a <- &u; c: call g(a) to r; assert r: u8; assert c takes;");
    called("a <- &mut u; call g(a) to r; assert r: u8;");
    called("n <- nothing as _; call g(n) to r; assert r: u8;");
    called("call g(u) to r; assert refused NoChange, ..;");
    called("a <- &u; call g(a, a) to r; assert refused Mismatch, ..;");
}

/// The variable's head has parts of its own, each bound to the declared part and
/// with no head until classes are next decided. An argument is passed to the
/// head such a part is to have, and is not made one type with it as with a hole.
#[test]
fn a_variable_a_declared_function_type_enters_is_called_as_the_declared_one_is() {
    let called = |program: &str| holds(&format!("declare d = Fn(&u8) -> u8; g <- d; u <- u8; {program}"));
    called("a <- &u; call g(a) to r; assert r: u8;");
    called("a <- &mut u; c: call g(a) to r; assert r: u8;");
    called("n <- nothing as _; call g(n) to r; assert r: u8;");
    called("call g(u) to r; assert refused NoChange, ..;");
}
