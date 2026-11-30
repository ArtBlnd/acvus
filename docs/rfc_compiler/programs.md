# programs

A program is written in one of three kinds of source: a template, a script and a module.

The sources of a graph are compiled together. A template and a script are each one function, and a module declares functions. Each function stands at a name the embedding gives it, a path of any depth, and a unit reaches another by that name. A run starts at a function the embedding chooses, at the types the embedding declares for its inputs and result (host).

A function says as much of its signature as it wants fixed, and its body says the rest. What is written stays as written whatever the body becomes; what is left open follows the body, and each use asks of it what the body asks. A template and a script write no signature, so each is used as a lambda is. A `fn` writes as much as its author chooses, from nothing to the whole signature, and is used accordingly.

A name is written whole, as `core::add`, or brought in by a `use` at the head of the unit, which the whole unit then sees; a template writes its `use`s as `%` lines at its head. A unit sees the names it writes and the ones it brings in, so what a domain declares, and what it leaves out, is what a program can name.

## 1. Template (`acvt`)

Text with values interpolated in `{{ }}`, each formatted by `core::display`, and control lines that begin with `%`. Its lambdas are a script's. Its parameters are the inputs it reads, each `$name` a parameter of that name, passed by name. It leaves with the `String` it builds, so a `return` or a `?` leaves the lambda it is written in.

```acvt
You talk with {{ $user }}.
% match $focus
% Focus::User =>
Keep to {{ $user }}.
% Focus::Char =>
Keep to your own character.
% Focus::Custom(name) =>
Keep to {{ name }}.
% end
```

## 2. Script (`acvus`)

Statements and a tail, and lambdas in full. Its parameters are the inputs it reads, passed by name, as a template's are, and its result is its tail's value, which a caller reads with its effect. A script may declare `fn`s of its own, each as a module's is (§3).

```acvus
@big = 0;
let s = 0;
for x in &@xs {
    s = s + *x;
    if *x > 4 {
        @big = @big + 1;
    };
}
(s, @big)
```

## 3. Module (`acvum`)

A module declares `fn`s, or a `struct` with its `impl` blocks. An `acvum` file holds modules: each `struct` with its `impl` blocks is one, and each free `fn` is one. A module works on what its functions are given, so contexts `@x` are a template's and a script's.

A `fn` and a method write a type where their author wants it fixed, and `_` where the body is to decide. What the body leaves open becomes a type parameter of the signature, and what the body asks of it becomes a requirement, as if written in a `where`. A type parameter the declaration writes is held to what its `where` states. So a `fn` written in full is used by its signature, as an extern fn is, and one written with `_` alone is used as a lambda is.

A `where` states requirements as signatures of functions over the declaration's type parameters, and each use meets them at the types it chooses. A `bound` names a set of requirements, with `use`s of its own at its head, and a `where` or another bound may write that name in their place: `Num<T>` is every requirement `Num` states, at `T`. A bound is the requirements it states, so a type meets it wherever its calls are admitted. An `impl` block states its struct's requirements in its own `where` too, so each block reads whole by itself.

A `struct` names its fields, and may write their types, its type parameters and a `where`. A field written without a type has a type parameter of its own, which each method takes as a part of its own signature left open: what one method's body asks of it is that method's requirement. The fields belong to the `impl` blocks: there they are named and the struct's values made, and elsewhere a value of it is held whole and used through its methods. `Self` is the struct, and a field may hold `Self`.

`fn`s and methods that reach one another by calls, with something left to their bodies, are decided together, and a call among them takes the callee's parameters and result as they stand.

`impl` blocks are Rust's. A method's receiver is written `self`, `&self` or `&mut self`, and a method call's receiver is adjusted as types §6 states.

```acvum
struct A { x, y }

impl A {
    fn new(x: _, y: _) -> Self { Self { x, y } }
    fn inc(&self) -> _ { self.y + 1u8 }
}
```

```acvum
use core::add;

bound Adds<T> {
    fn add(&T, &u32) -> u32,
}

struct B<T>
where
    Adds<T>,
{
    x: T,
    y: u32,
}

impl<T> B<T>
where
    Adds<T>,
{
    fn x(&self, b: T) -> _ { add(&b, &self.y) }
}
```

## 4. Inputs

An input `$x` is a parameter of the function its source is (§1, §2), read as it is given.
