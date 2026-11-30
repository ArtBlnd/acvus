# patterns

## 1. Patterns

Patterns mean what they mean in Rust.

## 2. Variants

A pattern reads the type of the value it matches, and that type comes from the values that enter it (types §2). A pattern that binds a variant's payload, as `x` in `if let Some(x) = o`, gives the payload the type the variant holds, and the variant is one the matched type has: a pattern naming a variant that type lacks is refused.

## 3. Exhaustiveness

Exhaustiveness is read off the type of the value matched: the variants it may hold are those of its type. Where the compiler sees every one of them, a `match` covers them all, and elsewhere it has a `_` arm.

## 4. A scrutinee of type `!`

A scrutinee of type `!` reaches no arm. Its patterns bind no value, each decides nothing of its type (types §4), and exhaustiveness asks nothing of it.
