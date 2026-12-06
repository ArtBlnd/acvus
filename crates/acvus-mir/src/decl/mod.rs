//! What the compiler is told of what is outside a program, as MIR's
//! analyses read it: the facts each extern function declares (extern-fn
//! §3-4), by the name a call reaches it by, and the lifetimes each
//! extern-defined type declares (ownership §5).
//!
//! What a declaration's types are is the front end's: a call carries its
//! function type, whose flows say what its result takes (extern-fn §4).

pub mod declared;

use acvus_utils::QualifiedRef;
use rustc_hash::FxHashMap;

use crate::ty::LifetimesOf;

pub use declared::{DeclaredFacts, Ends};

/// Which of a `#` pair a call of a declaration with specialized types is
/// (types §8): the uniform declaration, or its `#` counterpart, as its
/// shared mark settled.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PairMember {
    Uniform,
    Specialized,
}

/// What the embedder and the extern registries hand the compiler.
#[derive(Debug, Clone, Default)]
pub struct RawDeclarations {
    /// The facts of each function a call may reach: a declaration, or an
    /// impl of a generic function.
    pub functions: Vec<(QualifiedRef, DeclaredFacts)>,
    /// Each extern-defined type with how many lifetimes it declares, each a
    /// position of its values (ownership §5).
    pub user_types: Vec<(QualifiedRef, usize)>,
}

/// The declarations, as the analyses read them.
#[derive(Debug, Clone, Default)]
pub struct Declarations {
    functions: FxHashMap<QualifiedRef, DeclaredFacts>,
    user_types: FxHashMap<QualifiedRef, usize>,
}

impl Declarations {
    pub fn new(raw: RawDeclarations) -> Declarations {
        Declarations {
            functions: raw.functions.into_iter().collect(),
            user_types: raw.user_types.into_iter().collect(),
        }
    }

    /// The facts a call of `function` reaches: a call names the
    /// declaration it reached, an impl where it reached one, and that
    /// declaration states them.
    ///
    /// # Panics
    /// `function` is not declared: a call names a declared function.
    pub(crate) fn call_facts(&self, function: QualifiedRef) -> &DeclaredFacts {
        self.functions
            .get(&function)
            .unwrap_or_else(|| panic!("the call names {function:?}, which is not declared"))
    }
}

impl LifetimesOf for Declarations {
    /// # Panics
    /// `id` names no declared type: a type term names only declared types.
    fn lifetimes_of(&self, id: QualifiedRef) -> usize {
        *self
            .user_types
            .get(&id)
            .expect("a user-defined type names a declared type")
    }
}
