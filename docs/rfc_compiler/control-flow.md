# control flow

Control flow means what it means in Rust: blocks, `if`, `match`, `while`, `for`, `break`, `continue` and `return`, and a block that ends in a diverging statement has type `!` (types §4).

Where Rust decides a construct by a trait, the language decides it by a type, as types §6 states:

- `for` iterates by the kind its source's type gives: a reference to an array or a `Vec` iterates by reference (`&mut` for a mutable one), an array or a range by value.
- `?` applies to a `Result` or an `Option`, whose type may become known after the `?` (types §6). What `e?` puts into the result's error follows from the error's type: a type with a name, an enum, a struct or an extern-defined type, becomes the variant of `Error` of that name; an `Error`, or `!`, passes as it is; and any other type is held by `Error`.
