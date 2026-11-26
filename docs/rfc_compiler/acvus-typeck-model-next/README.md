# `acvus-typeck-model-next`

Executable formal model of the Acvus type system ([`DEFINITION.md`](./DEFINITION.md)), covering all five orthogonal dimensions (`T1`–`T6`, `S1`–`S9`, `B1`–`B8`, `P1`–`P10`, `R1`) and global invariants (`G1`–`G4`).

## Architecture

The crate is structured into four strictly layered modules, with large recursive and rule-evaluation algorithms decomposed into focused single-responsibility submodules:

- **`src/store/`** — Domain-agnostic quotient and graph primitives:
  - `id.rs`: Typed `Id` handles and dense `Arena<I, T>` with scoped truncation.
  - `union_find.rs`: Weighted disjoint-set forest with associative/commutative `Merge` payloads.
  - `occurs.rs`: Incremental zero/positive-edge cycle detector for `S7` occurs checks with exact cycle provenance extraction (`R1`).
  - `scheduler.rs`: Path-based single-edge dependency scheduler and minimal strongly connected component extractor with strict one-shot completion (`G2`, `S4`, `S5`, `S9`).
- **`src/primitive/`** — Dimension 1 (`T1`–`T6`) and refusal taxonomy (`R1`):
  - `ty.rs`: Type constructors, separated-sum heads (`!` + per-constructor join-semilattices), child positions, variances (`T4`), and closed types.
  - `domain.rs`: Vertex classification (`TypeVertex` vs `SchemeVertex`), literal/brand domains, intersections, and default heads (`T5`).
  - `scope.rs`: Lexical scope tree, allocation-free scope join (`outer`), and existential brand ownership (`T6`).
  - `refusal.rs`: Nine refusal categories (`R1`) with site and full-input cause provenance.
- **`src/theory/`** — Dimensions 2–4 (`S1`–`S9`, `B1`–`B8`, `P1`–`P10`), decomposed along orthogonal dimension boundaries:
  - `core/` — Dimension 2 (`S1`–`S9`, independent of boundary conversions, candidates, closures, and declarations):
    - `mod.rs`: `CoreDelegate` and `ParamUpperAction` interface decoupling Dimension 2 from Dimensions 3–4.
    - `graph.rs`: Pure `ConstraintGraph`, vertices, lower-bound classes, monotone states, `Part+` proper-descendant guard wiring, and incremental occurs check (`S2`–`S5`, `S7`).
    - `unify.rs`: Weighted vertex and lower-bound class quotient unification (`S1`, `S2-1`).
    - `decide.rs`: Fixpoint driver and single-vertex 3-stage head decision (`S3`, `S4`, `S6`).
    - `propagate.rs`: `S8` structural propagation across covariant/invariant child positions and `B4` one-way `as _` propagation.
    - `scc.rs`: Unified cyclic strongly connected component resolution (`S9-1` equivalence merge + Stage-2 `S7`, `S9-2` finite alternative elimination, `S9-3` deadlock refusal, `S4` failure absorption).
    - `tree.rs`: Structural induction between `Type` trees and vertex subgraphs (`instantiate_type`, `read_type`, and `T2-1`/`P7-3` `substitute_inferred_type`).
  - `boundary/` — Dimension 3 (`B1`–`B8`):
    - `coercion.rs`: Builtin polymorphic coercion signatures (`B1-1`), single-constructor index coercions (`B1-2`), and written-position constructor compatibility (`B8-2`).
    - `conversion.rs`: Declared conversion simple-path search (`B2`) and partial-information conversion reachability (`B7-2`).
    - `autoderef.rs`: `e?` error propagation (`B5`), `x.f` auto-dereference (`B6`), and `x.f(..)` receiver reference adjustment (`B6`).
    - `call.rs`: Unified candidate dominance selector, `B7` candidate selection, `B8` argument grade selection, and `B2` declared conversion execution.
  - `poly/` — Dimension 4 (`P1`–`P10`):
    - `decl.rs`: Boundary declarations (`extern type`, `enum`, `struct`, `impl`, `context`, `extern fn`, `fn`), `P6` completeness/opacity, `P8` `struct`–`impl` `where` forwarding, `P9` `where` finiteness, and `B2` conversion finiteness.
    - `monomorph.rs`: `TypeVertex` monomorphization (`P1-1`, `P1-2`, `P1-3`), polymorphic `target_connect`, and value/scheme call dispatch (`P3`).
    - `scheme.rs`: Undirected-graph `LambdaScheme` partitioning (`P2`), quotient-driven transitive capture guarding (`P4`), and recursive closure sharing (`P5`).
    - `where_check.rs`: Transitive `where` requirement checking at calls and struct constructions (`P10`).
  - `solve.rs`: Unified external rule table (`ExtRuleKind`) and `Solver` implementing `CoreDelegate`.
- **`src/case/`** — Core `.case` specification language (`lalrpop`) and verifiers:
  - `grammar.lalrpop`, `ast.rs`, `parse.rs`: Conflict-free LR(1) grammar and post-parse type resolution.
  - `lower/{mod,fn_group,visit,ctx,pat,place,lambda,expr}.rs`: Recursive `fn`/`impl` binding-group solving (`P7`), modular statement/pattern/place/lambda/expression lowering, and `G3` statement-order permutation.
  - `verify.rs`: Post-solve independent graph invariant checker, assertion evaluator, and `G3` order-independence verifier.

## `.case` Language Quick Reference

```text
//@ check_orders: 4

extern type Vec<T>;
extern type Handle<; B>;
#[conversion] extern fn as_slice<T>(v: &Vec<T>) -> &[T];

enum Color { Red(()), Rgb((u8, u8, u8)) }
context log: &str;

struct Boxed<T> where eq(&T, &T) -> bool {
    value: T,
}

fn id() -> _ {
    |x| x
}

let poly = |x| x;
let a = poly(1u8);
let b = poly(true);

assert accepted;
assert scheme(poly);
assert typeof(a) == u8;
assert typeof(b) == bool;
assert fn_sig(id) == <X>() -> Fn(X) -> X;
```

Refusal assertions support exact or subset refusal checking with optional `'label:` site and cause attribution (`R1`):

```text
'call: take_u8('lit: 256);
assert refused DomainViolation at 'lit causes ['call];
```

## Running Tests & CLI

```bash
# Run unit tests + all 53 `.case` files (Appendix §8 + Dimensions 1–4 + Counterexamples + G3 checks)
cargo test -p acvus-typeck-model-next

# Run the standalone `.case` checker across `cases/` (or specific `.case` paths)
cargo run -p acvus-typeck-model-next --bin check

# Print the full solver decision/rule trace for a specific `.case` file
cargo run -p acvus-typeck-model-next --bin check -- --trace docs/rfc_compiler/acvus-typeck-model-next/cases/appendix/09_as_underscore_local_split.case
```
