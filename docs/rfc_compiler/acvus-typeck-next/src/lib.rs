//! The primitives under the type system that
//! `docs/rfc_compiler/acvus-typeck-model/DEFINITION.md` defines.
//!
//! Section numbers (§) in this crate refer to that document. Nothing built on
//! the primitives lives here: the rule for parts, the three shapes of an SCC,
//! calls, lambdas, declarations, brands, `as` and `e?` are layers above.
//!
//! | primitive | module |
//! |---|---|
//! | the order of heads (§3) | [`order`] |
//! | nodes, what is recorded at them, and the two phases of recording (§4) | [`store`] |
//! | the decision of a node (§5.1, §5.3) | [`store::Store::decide`] |
//! | the decision of a node that chooses an alternative (§5.7, §5.8) | [`store::Store::choose`] |
//! | what is recorded after the text, and a graph as a value (§4, §7) | [`recording`] |
//!
//! [`unwritable`] holds the programs these primitives refuse to compile.

pub mod order;
pub mod recording;
pub mod store;
pub mod unwritable;

#[doc(hidden)]
pub mod sample;
