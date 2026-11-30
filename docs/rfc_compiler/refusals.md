# refusals

The checker is where a program is refused, and a program it admits stays admitted: an implementation that cannot run it has reached its own limit (undefined behaviour §3).

A refusal speaks in the program's terms. It names what the program wrote, where it wrote it, and the demand that failed. A part the program left open is told by the value that left it open ("the length of `xs` is not settled yet").

The user's distinctions decide the structure. Where the user wrote three different things, they are told three different things, even when one check finds all three. Where the user sees one fact, the compiler keeps one path for it, even when it arises from different constructs. A new construct brings its own message, and shares the tracking path of the fact it shows.
