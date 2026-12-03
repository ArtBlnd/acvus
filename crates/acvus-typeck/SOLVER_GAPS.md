# What the type model asks of the solver that the solver does not give yet

The type model (`src/type_model/`) instantiates a function of generics at
each use, choosing the where clauses of its body there. It does so on the
solver as it is (`SOLVER_DEFINITION.md`), by three workarounds. Each rests
on a property of the solver or of the model; each property is written
below with the tests that fail where it breaks. Together they say what the
solver is to give for the workarounds to go: this is what is to be moved
into the solver once the rest of the type system is in.

The solver gives a type model two things to say of other variables: an
edge, with two ends, that waits for its source (`bound`, `apply`,
`expect`), and the parts of a quotient, which wait for the line of the
variable they are parts of. It decides a group from the join of what is
below it and the meet of what is above it, and a group that cannot be
decided yet is made one with every undecided variable above it (S4).

Two things are not given:

- **Relations of more than two variables.** A call, a where clause and a
  copy relate many variables at once, and wake on some of them. The
  variables past the two ends of an edge are carried in the edge's data
  (`Mapping`, `Constraint`, `Choice`) as `ClassId`s.
- **Groups decided together and kept apart.** A group either grows into
  one class with what is above it, and what was below what inside it is
  lost, or is decided alone. What is to be decided together but kept apart
  (the groups of a function's boundary) has no place, and is gathered by
  hand (`Boundary`). The prefixes a group should grow by are the
  down-closed sets: from a variable, add what is directly above, then
  close downward over what is undecided.

A thought experiment says the same: were a `ClassId` to live only as long
as one step of the solver, everything that stores one past a step would not
compile. What stores one is a position in a type (the places of a
layer, which is harmless: the solver gives parts that meaning), a relation
of many variables, or a set of groups.

## The workarounds and what they rest on

### G1. A use's `k` gathers its boundary as a quotient

`copy.rs`. A use of a function of generics draws a `Copy` edge from each
parameter's group to a variable `k` of its own; `k` gathers what each
says (`Quotient::Boundary`) and, once decided, draws the copy.

Rests on: `k` is told of groups by `Copy` edges alone and tells nothing but
by `After` edges, so what it gathers never meets a type. Checked by every
test: such a join panics (`quotient.rs`).

The solver is to give: the groups of a boundary, decided together and kept
apart, as one step.

### G2. A `Copy` edge follows the boundary through the graph

`copy.rs`, `describe`. Each edge, once its group is decided, draws the same
edge from each variable that the group's where clauses speak of.

Rests on: a group with a generic below it is decided only once everything
the generic reaches is in it (S4, and `settle` answering `Next` for a
generic), so its quotient has every bound and where clause that reaches
it. Tests: `a_bound_met_anywhere_in_a_lambda_is_held_at_each_use`.

The solver is to give: the down-closed set of what is to be decided
together, with the edges inside it.

### G3. Two groups said with one quotient are copied as one

Open. `k` is told of a group by each of its variables the boundary speaks
of, and copies it once. It tells one group from another by their quotients
(`Boundary::add`). This is wrong: two groups related by an edge and said
with one quotient are copied as one, and the edge goes from the copy to
itself, which waits for itself. Seen in `let k = take_u8; |x| k(x)` used:
what `take_u8` gives, what `k(x)` gives and what the lambda gives are
three groups, each `()`, copied as one; the call drawn again at the use is
an `apply` from that copy to itself, and the use is left undecided. Test,
ignored: `a_use_copies_two_groups_of_one_type_apart`.

Copying each variable apart is not right either: a group is said by more
than one of its variables (a clause speaks of what the function gives, and
so does the use), and what the clause draws on and what the use takes
would be two copies of one group. So what is wanted is to tell one group
from another as the solver does.

A candidate, not tried: the solver's `find`, asked when a `Copy` edge is
taken. The group is decided then, and a decided group is never merged
with another (the solver merges only undecided groups, `merge_undecided`),
so what is found would not change. Whether this is the thing wanted, or
one case of something wider, is to be seen with the rest.

### G4. A where clause is chosen one variable at a time, its state carried on an edge

`choose.rs`, `evaluate.rs`. `Choice` asks for a variable, an `Evaluate`
edge from it reads its layer, and the choice goes on, its state in the
edge's data. A call of a value is such a clause too (`Atom::Applies`): the
callee and the operands are its variables, and the call is drawn where the
callee is read as a function. A rule holds no variable for this: its
operands are given with the edge (`Rule::Operand`), so that the type model
takes a call to another use by taking its operands.

Rests on: a variable whose quotient depends on which alternative a where
clause comes to says nothing, and a clause that reads one is not chosen
there but where it is copied. Tests:
`a_clause_on_what_a_clause_gives_is_chosen_after_it_at_each_use` fails
where it is read as holding.

The solver is to give: a relation of many variables that wakes as they
are decided.

Seen: the one at a time is in an order, and what the answer is may be
known before the order gets there. `|x| if true { x } else { "s" + x }`
reads `"s"` first, which no candidate takes, and is the error;
`|x| if true { x } else { x + "s" }` reads `x` first, which waits for what
the clause holds (G8), and is left undecided. One program, two outcomes, by
the order of the operands. Tests: `a_clause_that_breaks_on_a_string_read_first_is_the_error`,
and, ignored, `a_clause_that_breaks_on_a_string_read_second_is_the_error`.

So a relation woken by one of its variables at a time, in an order, can
wait where one woken by any of them would not. With G8, what it is woken
by is two things: which variables (any of them, not the next), and how
much of each (what is known of it, not only that it is decided).

### G5. What is held waits by an edge that carries nothing

`Mapping::After`. What a clause draws on is decided after it is chosen,
and what a use gives after its copy is drawn.

Rests on: the variable an edge is to waits for the edge. This is the
solver's already; nothing is to be moved. `Mapping::ErrorOnly`, which
carries the error and nothing else, is of the same kind: where a call drawn
at a use breaks, the use is the error, by an edge. Tests: without the edges from a
clause's choosing, four tests stop at S9 (a decided variable drawn on);
without the edge from `k` to what a use gives, eight give the wrong type.

### G6. Two calls of one generic are not met where they are drawn

Seen. `let w = |f| f(|x| f(x));`, which HM refuses where it is drawn
(`f: α -> β` and `f: (α -> β) -> γ`, so `α = α -> β`), is taken: `f` is
`T0 where one of [callable with 1], one of [callable with 1]`. `w(w)` ends,
and is left undecided at the use. It was feared not to end; it does.

Each call of a value is a where clause on the callee's group, chosen at a
use; two calls of one generic are two clauses, and nothing relates their
operands where they are drawn. So what HM finds where a function is drawn
is found here at its uses, if it is used.

A call of a value is a clause of one alternative: nothing is chosen, and
it says that the callee is a function of these operands. Said as that, a
domain of a function layer above the callee, two calls would meet, and
their operands be related by `wire`, where they are drawn. But that domain
speaks of variables of the body, which E3 argues no domain of a generic's
group does. Not tried.

Tests: `a_function_given_itself_through_a_lambda_ends_and_is_not_decided_at_the_use`,
and, ignored, `a_function_given_itself_through_a_lambda_is_refused_where_it_is_drawn`.

### G7. The occurs check is a wait that does not end

A call of a value holds its arguments until it is drawn, and is drawn
once the callee's group is decided. An argument that waits for the
callee's group is one whose line has the group in it: the callee itself
(`|f| f(f)`), or what has it as a part (`|f| f((f, 1u8))`). Its type has
the callee's in it, and the callee takes it: a function that takes
itself, which no type is. The waiting does not end, and the group is left
undecided. `|f, g| f((g, 1u8))` waits for nothing of `f`, and is decided.

So the graph tells the two apart, by what waits for what, where what is
decided cannot: the occurs check is the solver's, and needs no identity
given to the type model. This was written here before as needing it, by
an argument that looked only at what deciding a group is given; it was
wrong.

What is left is how it is said: a group left undecided, and not the
error. And it holds of what a call of a value holds, its arguments; of
what a where clause holds, a wait that does not end may be a program that
has a type (G8). Tests: `a_lambda_that_calls_its_parameter_with_itself_is_left_undecided`,
`..._with_what_has_it_inside_is_left_undecided`, and
`..._with_what_has_another_inside_is_decided`.

### G8. What a where clause holds may wait for what it reads

Seen. `|x| if true { x } else { x + 1 }` is left undecided where it is
drawn. The clause of `x + 1` holds what it gives until it is chosen, and
reads `x`. `x`'s group, of a generic, grows to the top of its line, which
has the `if` in it; what the clause gives is below the `if`, so the group
waits for it (I2), and it waits for the clause, which waits for the group.
What the clause would read is that `x` is a generic, which says nothing,
so the clause would choose nothing there: what it waits for to learn that
is all of `x`'s group, where only that a generic is below it is wanted.
Test, ignored: `a_group_of_a_generic_and_of_what_a_clause_makes_is_chosen_at_each_use`.

So a wait that does not end is not always an error: of what a call of a
value holds (its arguments), it is the occurs check (G7); of what a where
clause holds (what it gives), it may be a program that has a type.

The solver is to give: a relation woken by what is known of a group
before it is decided (that a generic is below it, which joins keep), and
not only once it is.

## Under examination

What is below is narrowed on purpose, to see whether anything is left that
neither the identity of groups (G3, G7) nor when a relation may draw on its
ends (G4) accounts for. Each says how far it is known: seen in a program,
argued, or supposed.

### E1. A generic's quotient was put on another group

Closed. Three places took a generic's quotient by `Identity` to another
group, which then took bounds that were the generic's.

- A value given to a call of a known function value
  (`let k = take_u8; |x| k(x)`): the value was not held, and was taken
  across. Held, as every argument of a call of a value now is, the bound
  is on the generic's group. Its not being held was to keep `f(f)` from
  waiting for itself, which is the occurs check (G7). Tests:
  `a_generic_given_to_a_known_function_value_is_bounded_by_what_it_takes`,
  `a_lambda_that_calls_its_parameter_with_what_it_gave_is_decided`.
- A generic of a candidate that no argument stands for (`make<T>(u8) -> T`):
  the declaration's generic was taken to each use. It is a fresh variable
  at each use, which bounds nothing, and nothing is drawn of it; the choice
  reads the candidate's variables of what it draws on to know which are
  generics. Test:
  `a_generic_of_a_candidate_that_no_argument_stands_for_is_fresh_at_each_use`.
- The outer generics of a copy (`copy.rs`, `others`): the use of an inner
  function that gives an outer generic copies its group, and what the use
  says of it is said of the copy. This is E2, below, and not closed.

### E2. What a use of an inner function says of an outer generic comes after the generic's group is decided

Seen, and structural. `|x| { let g = |y| x; take_u8(g(1u8)); x }` leaves
`x` as `T0`, and the use given `"s"` gives `&str`. The use of `g` copies
`g`'s boundary once its groups are decided; the outer generic's group is
among them, as what `g` gives is above `x`. For what the use says of it to
be said of it, the group would wait for the use, which waits for the
group. No order of waiting has it: the copy of a function tells what is
the function's own (its generics) from what it shares (an outer generic)
only once both are decided. HM has it by the levels of generalization: an
inner `let` generalizes only what is of its own level. Test, ignored:
`a_bound_an_inner_lambda_gives_an_outer_generic_reaches_it`.

What a decided generic's group says downward is any type (`within` gives
`Any`): a variable drawn below it once it is decided is bounded by
nothing. That is the same lateness, from below.

### E3. What the domains of a generic's group speak of is taken to a use as it is

Closed. A domain comes above a generic's group by a level, which speaks of
no variable; by a where clause's `Within`, of a candidate's declaration;
or by `expect`, from a declaration or from the fresh variables `across`
makes of one, which are decided from the declaration alone. A variable
above the group that is undecided when the group grows is merged into it
(S4), and one decided before it would have the group, which is below it,
decided first (I2). So what a domain speaks of is the same at every use,
and a copy takes it as it is. Test:
`a_bound_a_generic_takes_from_a_declaration_is_kept_apart_at_each_use`.

### E4. Instantiation reads `σ` from what the rule draws

Closed: a contract, now written (`Rules`). A rule reaches a part of what it
reads by `expect(operand, part)` and `apply(part, operand)` alone, as a
part is of another phase; so which argument is given for which generic is
what is given by `expect` to the parameter it is the type of, and what the
use gives is each `apply`. Not a matter of the identity of groups, nor of
when a relation draws.

### E5. One kind, two meanings: a generic and what a clause makes a variable

Closed as to the representation. `Quotient::Generic` with names is what a
generic reached (the `∀` of a scheme); with none, what a where clause makes
a variable (the `∃` of a scheme). The three places that tell them apart
do so by whether there are names, and alike: deciding a group (`fallback`
makes the second), copying it (a name is what the use gives, no name a
fresh variable), and choosing (`Choice::is_dependent` reads the second as
saying nothing). A group of both is copied as a generic, its clauses with
it, which is what it is.

Trying one, a group of both, found G8.

### E6. One where clause is chosen more than once at a use

Seen in the code. A clause is narrowed by the bound of each group it is
in; the narrowed and the unnarrowed are not equal, and each is chosen at a
use. Their outcomes are argued to be one: an alternative struck by a bound
breaks at any use that keeps the bound. Only more work.

Supposed: the identity of a clause across groups. Telling groups apart
(G3) would not give it: the clauses differ, each narrowed by its group's
bound.

### E7. Where what breaks is the error

Closed: a matter of what is reported, and each is reported where the
drawing keeps it, by expression.

- A call of what is not a function, by a known function or a value: the
  call's own variable. What the call gives is what it is put below, so that
  one error is not taken further. Test:
  `a_call_of_what_is_not_a_function_is_the_error_at_the_call`.
- A value a known function does not take: the value.
- What breaks a generic's bound at a use: what is given, by
  `Demand::Instance`; the copy is bounded too, which is not reported.
- A where clause that no alternative of holds: what it holds and the
  choosing's variable where it is drawn; the use, where it is copied, as
  is what a call drawn at a use breaks.

## What would have made each simple

For each that is open, what would have made it simple, and what is above
that, and above that again. The tops come to two places, which are what
the thought experiment of a `ClassId` that lives one step found too: sets
of groups, and relations of many variables.

| | What would have made it simple | Above that | Above that |
|---|---|---|---|
| G3 | the group of a variable, at a copy | a scheme is a part of the graph, groups and the relations among them, and instantiation renames it | the solver gives the groups to be decided together and kept apart (a partition) |
| E2 | a copy knows what is the function's own and what it shares, before either is decided | a group has a scope from when it is drawn, the outer one where two are merged | partitions by scope; a scheme is its scope's |
| G6 | a call of a value drawn as a structure, a function layer above the callee | instantiation renames all a scheme speaks of, its domains with it | as G3 |
| G4 | a relation woken by any of its variables | a relation is the solver's, with its own state, not carried on edges | relations of many variables |
| G8 | a relation that reads what is known so far | a relation says what monotone fact it waits for (that a generic is below), and is woken once it holds | monotone relations over partial knowledge (propagators) |
| E6 | a clause is one thing that many groups speak of | as G4 | as G4 |

The two are not made one here. What they have in common is that the
solver's units are small: a decision is of one group, not of a partition,
and a relation is of two ends, not of many.

### Premise A: partitions by scope

The solver gives, as one step, the groups of a scope, each apart, with the
edges among them. A group's scope is given when it is drawn; where two are
merged, the outer. Scopes are decided deepest first: a scope's partition
once every instantiation drawn in it is. A copy is of the scope of the use
it is drawn at, which the use carries from the AST.

Lemmas.

- A1. Each group is of one scope's partition.
- A2. Which scope a group is of is known before it is decided: given when
  drawn, and lowered only by merging.
- A3. The scheme of a lambda is its scope's partition. Instantiation
  renames its groups and the relations among them, and speaks of the
  groups of outer scopes as they are.
- A4. A group of an inner scope alone has no undecided group of an outer
  generic below it: it would have grown into it and been merged, and be
  of the outer scope. So an inner partition waits for no outer one, and
  deepest first is an order that can be kept.

Conclusions.

- G3 is gone: a partition gives its groups as groups (A1).
- E2 is gone: what an inner use says of an outer group is drawn on the
  group itself (A2, A3), and the outer scope is decided once the use is
  drawn (deepest first, A4). Checked against the solver as it is: where
  what the inner function gives is the outer group, the group waits for
  the function's line, as a part waits for its value's, and the call is
  drawn before it; where the outer group is reached only by a clause of
  the inner body (`|x| { let g = |y| x + y; g(1u8) }`), nothing makes it
  wait, and which is first is not fixed. Hence deepest first is part of
  the premise; its contrapositive: a scope decided before the uses drawn
  in it has E2 again.
- G6 may be drawn as a structure: what the domain of a function layer
  above the callee speaks of is of the scheme, and renamed with it (A3),
  and two calls meet where they are drawn.

### Premise B: relations of many variables

The solver keeps relations: a set of variables and a state. A relation is
woken whenever what is known of any of its variables grows (what is
joined below, what is met above), and may draw.

Lemmas.

- B1. What is known only grows: the join below grows, the meet above
  shrinks.
- B2. A decision of a relation that is monotone in what is known is not
  undone by knowing more.
- B3. A relation's state is its own, so many groups may speak of one.

Conclusions.

- G4 is gone: a relation woken by any variable reads `"s"` whichever side
  it is on, and has no alternative left, which is monotone (an alternative
  is only ever struck out).
- G8 is gone: that a generic is below a group is kept by joins (B1). A
  clause that reads it may decide then not to choose there, and let go of
  what it holds. Checked against `holds`: of a generic, "does not hold"
  and "holds" are monotone as the bound shrinks, "not yet" is not; but
  what the clause does on "not yet" is safe, as the clause is the
  generic's group's and is chosen again at each use. The cost: what a
  bound that is not yet whole would have chosen where the lambda is drawn
  is chosen at the uses alone (`a_bound_in_the_lambda_chooses_the_operator_in_the_lambda`
  expects the body's `1` to be `u8`; it would be what each use makes it).
  Uses give the same types; what the body shows differs. Its
  contrapositive: to choose in the body where a generic is read is to have
  G8's wait.
- E6 is gone: one clause is one relation (B3).

What these rest on that is not shown: that a scope is the lexical scope of
the AST (a scope found in solving is outside the premise), and that the
two premises do not ask the solver for orders that conflict.

## What is not for the type checker

Which variable of the body is which at a use is not the type checker's to
say: lowering instantiates a function itself, from the function's quotient
and what each use gives. Kept for lowering, it put identity into
quotients (a map at a recorded variable, the members of a group); it is
gone.
