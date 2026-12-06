# functions

## 1. Declarations

How a function is declared depends on the kind of source (programs §1-3).

## 2. Lambda

`move |…| -> e` moves each captured name into the closure when the closure is made. A lambda without `move` captures each name by reference for as long as the closure lives.

A lambda expression gives a function value whose one member is the closure of that lambda (types §2). It is evaluated once, and its environment captured once, where it is written, and how each name is captured follows from how the body uses it.

Each use of a function value uses each of its closures afresh: the lambda's own text is decided anew at the use, and its captures are the enclosing body's own, shared by every use, so a capture the lambda writes is decided by the writes of every use together. Each use runs code specialized to it over the one environment. A lambda's parameters, and every part of a type, hold one function type, so a function value that passes there is used at that type, each of its closures once.

## 3. Once and many rules

A closure whose body moves a captured value out is called once; every other closure may be called many times. An extern fn's closure parameter is called once or many times, as its declared function type states. A call of a closure called once takes it. A call of one called many times lends it, so whoever holds it keeps it: exclusively where it holds what it captured mutably, and shared otherwise.

## 4. Recursion

Recursion goes through `fn`s, which scripts and modules declare (programs §2, §3), and a lambda may reach itself too. The calls among a graph's units, and within them, are seen whole. What a cycle of calls reaches is decided together, as programs §3 states for `fn`s: a call inside the cycle takes the callee's parameters and result as they stand, so a lambda's recursion is at one type, and a recursion that wants more is a `fn` that writes its signature.
