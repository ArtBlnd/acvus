# context

A context is a value, or an object, of a fixed type that is filled whenever the program runs.

## 1. What "filled" means

A program may take a context's value and put a value back.

"Filled" holds wherever the page is seen beyond the program: at every call whose effect may read or write the context, and on every path on which the run ends. Between those points a context may be empty after a take. What a run that traps or runs forever leaves in a context is left open.

## 2. Opacity

A context's type is the one the host declares for it, and every use sees it as declared (types §1).

## 3. Take, lend, and commit

A context is a place outside the body, on a page the host owns. What the page does beyond the program is the host's, as a syscall's is. A context is close to a typed vIOMMU.

A program reaches the page directly. It reads a context of a copy type by copying it, takes its value out, lends it in place (`&` or `&mut`), and commits a value into it; a commit into a filled context drops what it held, as an assignment does. Each context is a place of its own, apart from every other, so a lend is the one use of it tracked as a loan. A call whose effect may read or write a context is an access of it and meets its loans as any access does (ownership §5): a call whose effect declares the contexts it touches is an access of those, and an opaque one of every context.

Between those calls, the page is the program's alone. A read, take, lend or commit there carries no effect of its own, and is ordered against work on the same place alone. Promoting a context to a plain value over such a stretch removes its page operations there; it is an optimization a transformation may take.

A context may be declared volatile. Each read, take, lend and commit of a volatile context is an effect, ordered as effects are (effects §2), and each stays where the program writes it. Against them, an effect, or what depends on their values, keeps its order, and pure work passes them freely.

A value stored into a context outlives the run, so its type has no positions (ownership §5). Its type may be branded, by a brand type fresh for each context: each context is storage of its own, apart from every other (types §3).
