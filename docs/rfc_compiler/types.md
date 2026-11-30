# types

## 1. Transparency

A use sees what it uses as far as that is written. An extern fn is seen by its declaration, and a context by the type the host declares for it. A `fn` is seen by what it writes, and where it leaves its signature open, by what its body asks there (programs §3). A lambda, a template and a script are seen by their text, afresh at each use. Every position of a program has one type, decided once.

A type a declaration writes stands at each use as it is written. A type parameter is fresh at each use, and a value that passes into it is its lower bound and keeps its own type.

A type is the same along every path. What differs along a path is which parts of a value have been written (ownership §4).

A transparent type is a type whose elements the language knows: an object, an enum, `Error`, a tuple, an array, an `Option` and a `Result`. Every other type is opaque in its parts.

The meaning of a transparent type is its parts', so it has an impl of a generic function (extern fn §6) where the function's meaning maps one to one onto its parts and every part has an impl of it. An enum, `Option` and `Result` hold one variant, so there the result's variant follows from the value's: the function takes the type in one parameter, and its result is that argument's variant. `clone` is such a function at every transparent type. Where the function's meaning instead combines its parts' answers, by a combination the language defines, it has an impl where every part's impl states a law (extern fn §3) that the combination keeps, and that impl states the law in turn. `eq` is such a function: a structure's equality is its parts' taken together, and equivalences taken together are an equivalence, so a structure has an impl of `eq` where every part's `eq` is declared an equivalence.

## 2. Where values meet

An object's fields, and an enum's variants, are ordered by their names' text, so the order is a fact of the type, the same wherever the type is written; a variant's tag is its place in that order.

Values meet where they pass into one position: a place and what is assigned to it, the branches of an `if` or a `match`, and a body's result with its tail, its `return`s and its `?` exits. The position's type is the least type above every value that enters it: a shared reference is above an exclusive one, an object of more fields above one of fewer, an enum or an `Error` of more variants above one of fewer, and a function value of more closures above one of fewer. Values of two constructors have no type above both, and the program is refused where they meet. A part that varies with its whole is decided where the parts meet in turn, and a part held fixed, the target of a `&mut` and every part of a function type, a struct or an extern-defined type, is one type with the part it meets.

`Option` and `Result` are primitive types, closed like an extern enum. A variant is written with its enum's name, and `Some`, `None`, `Ok` and `Err` alone. `Error` is the language's enum, and `?` makes its variants (control flow).

A function value's members are its closures. A lambda expression gives a function value whose one member is the closure of that lambda, so where function values meet, the function value has the closures of each. Where function values, or values of one function type, meet, their effects and their flows join: the joined function is once where either is (functions §3), and may be split where both sides may, at one cost (effects §6), so a joined function is assumed to do all that either side does. Declared facts (extern fn §3) belong to a declaration, and a joined function carries none.

## 3. Coercion and brand types

A change is what a value undergoes where it passes into a position, made of coercions and conversions; the change made of none is the empty change. A coercion is a change the language gives: `&mut T → &T`, which changes the mutability; `! → U`, which changes the node; an object to one with some of its fields, and an enum, or an `Error`, to one with more variants, which change the members; `&[T; n] → &[T]` and `&mut [T; n] → &mut [T]`, which change the target's constructor; a function value to one with more closures, which changes the members; and a function value to a function type, at which each of its closures is used. A conversion is a declared function `S → T` (§7). A coercion may be made wherever a value passes into a position.

A change acts on the whole value at a position. It changes the value's node and members, and each part of the value keeps its type: it is one type with the corresponding part of what the value passes into. An object coerced to one with some of its fields holds each of them, and the others end where it is coerced (ownership §6).

A brand type names a storage (ownership §6) and is a part of an extern-defined type. A struct or a transparent type is branded through its parts. Each type carries at most one brand type, and two brand types are two storages, each its own. The compiler makes every brand type. A declaration may brand its result by the brand type of a parameter, to one value or to several. A brand type in the result of a declaration or a body that no parameter's type carries is made anew at each use, in the scope the use lies in, and it stays in that scope: the program is refused where a type outside the scope would carry it. A scope is the text of a body or a lambda, or one iteration of a loop, and scopes nest. A type belongs to the scope it is made in, and two types that are made one belong to the innermost scope that holds both.

## 4. Bottom and references

`!` is the bottom type, below every type. A type that holds a part of type `!` is a type of its own. An expression that gives no value has type `!`: it passes into any type, and where it meets other values it decides nothing of their type.

A reference may refer to a reference, as `&&T` does, and a use reads through as many references as stand above what it reaches (§6). In the IR, a reference refers to a value itself: a lend `&ₘ p` is held as a reference to the place's value with every reference above it taken off, and its mutability is the least of `m` and the mutabilities of the references taken off.

## 5. Defaults

A position's type comes from what enters it. Where nothing enters, it is the one type the position passes into, and where it passes into none, its default: `i32` for an unsuffixed integer literal, `f64` for an unsuffixed float, and `!` for every other type. A default is taken last, once nothing more can be decided. An effect nothing constrains is opaque, a function type's flows that nothing decides are every flow (as a declaration's default is, extern fn §4), a function value's loans that nothing decides are none, and how often it may be called is many (functions §3). A type a use must settle (extern fn §1) is settled by the use, and the program is refused where the use leaves it open.

## 6. Deciding by type

What a `for` iterates, what `?` unwraps, and which declaration a name or a method call reaches are decided by a type, wherever in the program that type becomes known. Solving only adds what it learns, and makes each of its decisions once, so the outcome, and the position of every refusal, are the same in whatever order the program is checked. A program is refused at each position whose decisions fail, and at each position left undecided.

A call reaches the one candidate its arguments decide. Each argument fits a candidate's parameter by the closest change: as it is, then by a coercion, then by a conversion. A candidate that fits every argument as closely as any other does is the one reached; where several remain, an unsuffixed literal among the arguments takes its default to decide between them, and the program is refused where that leaves more than one. The call's result is the result the candidate writes, and a requirement of the candidate is met as a call is (programs §3).

A method call's receiver is its first argument. Its adjustment is the first of the receiver as written, its `&` and its `&mut` that reaches a candidate. A field `x.f` is read through as many references as stand above the object that has it.

## 7. Conversions

A conversion is a declared function `S → T`, and an auto-conversion is a chain of conversions, `S → U → T` from the conversions `S → U` and `U → T`. It is made where a value passes into a type that is written, once the value's node is known, and it changes the value whole. The change there is one stage of coercion followed by one chain of conversions, and exactly one such change goes from the value's node to the written one; where none goes, or several do, the program is refused there, and the refusal names the conversions that left it open. A qualified name reaches one declaration, so a conversion can always be decided by writing one.

`e as _` gives `e`'s type as it is decided, and lets the position it passes into choose the change. What that position asks stays with it, and `e` is decided by what enters it.

## 8. Specialization

An extern-defined type, whole and concrete, its brand type its one variable, may carry `#` at its root, the mark that it can always be specialized. It is written in a declaration's signature as any concrete type is, at the root of a type: `Vec<#F<A>>`, `F<#A>` and a marked tuple, object or enum are not types. An extern fn gives every value of `#F<A>`.

The mark is ordered, marked below unmarked, and joins as an effect does (§2): where a marked type and an unmarked one meet, the meeting is unmarked. A value an extern fn gives marked starts marked. Each use that takes it unmarked raises it: a declaration's type variable standing for it, an extern-defined type's argument included; an unmarked type it meets; a conversion from the unmarked type taken from it. A declaration's parameter written `#F<A>` fixes it marked, as `eq` fixes an effect, and a value raised past it passes elsewhere. The mark is decided apart from types: it is known once no value can still meet in it, and a decision that reads it waits until then. So a value is unmarked from where it is given whenever any of its uses takes it so, the one change of its representation is there, and the mark is coerced nowhere else.

A declaration taking `#F<A>` is an overload beside one taking `F<A>`, reached as any overload is (§6), and means what that one means: the same function, specialized. A registry makes one by making the same function concrete at the marked type, which keeps that by construction; an author who writes one by hand keeps it (extern fn). A registry's pair differs only in marks, so it is one declaration whose positions of the named type share one mark, joined as any mark is: the call reaches it, and which of the two it is follows from that mark once known, marked where every use takes the values marked. A backend may hold a value of `#F<A>` in a representation of its own, and takes the unmarked one where a value is given unmarked. So a backend that treats `#F<A>` as `F<A>` throughout keeps every program's meaning.

`#` specializes a whole type, and a type argument keeps the generic type's representation. Specializing at a type argument would let a generic type change its representation for one argument, as C++'s `vector<bool>` does: the specialized type would then be another type at that argument, a part of it could be lent only through a stand-in, and generic code would meet a type that behaves otherwise. `#` is chosen where an extern fn gives it and kept where every use takes it so, it stands at a type's root, a reference to it lends it whole, and its overloads mean what the unmarked ones mean, so the specialization changes a representation and keeps every meaning.
