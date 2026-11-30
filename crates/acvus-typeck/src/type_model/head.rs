//! The separated-sum join-semilattice of Acvus type heads.

use acvus_utils::{Astr, QualifiedRef};

use super::{Context, Exact, Indexed, NameSetId};
use crate::{ClassId, Same};

/// Why two type heads do not have a least upper bound.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JoinError {
    /// Two heads belong to different constructors, and no constructor is above both.
    DifferentConstructors,
    /// Two occurrences of the same constructor carry different numbers of parts.
    ArityMismatch,
}

/// The constructor head of a monotype in Acvus.
///
/// Forms a separated-sum join-semilattice with [`TypeHead::Bottom`] as the
/// least element below every [`Exact`] and [`Indexed`] head.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TypeHead {
    /// `!`, the bottom type below every type head.
    Bottom,
    /// A constructor above only itself and [`TypeHead::Bottom`].
    Exact(Exact),
    /// A constructor ordered by an index join-semilattice.
    Indexed(Indexed),
}

impl TypeHead {
    /// The least head above both `self` and `other`.
    ///
    /// # Errors
    /// The two heads belong to incompatible constructors.
    pub fn join(self, other: TypeHead, context: &mut Context) -> Result<TypeHead, JoinError> {
        match (self, other) {
            (TypeHead::Bottom, head) | (head, TypeHead::Bottom) => Ok(head),
            (TypeHead::Exact(a), TypeHead::Exact(b)) => a.join(b).map(TypeHead::Exact),
            (TypeHead::Indexed(a), TypeHead::Indexed(b)) => {
                a.join(b, context).map(TypeHead::Indexed)
            }
            (TypeHead::Exact(_), TypeHead::Indexed(_))
            | (TypeHead::Indexed(_), TypeHead::Exact(_)) => Err(JoinError::DifferentConstructors),
        }
    }

    /// Joins a non-empty sequence of `(head, parts)` pairs, merging parts by
    /// position for positional constructors and by name for name-set-indexed
    /// constructors (`Object`, `Enum`, `ErrorVariants`).
    ///
    /// [`TypeHead::Bottom`] carries no parts and is absorbed by any non-bottom
    /// head.
    ///
    /// # Errors
    /// Any two heads have incompatible constructors or mismatched part counts.
    pub fn join_with_parts(
        entries: &[(TypeHead, &[ClassId])],
        context: &mut Context,
    ) -> Result<(TypeHead, Vec<Same>), JoinError> {
        let mut head = TypeHead::Bottom;
        for (entry_head, _) in entries {
            head = head.join(*entry_head, context)?;
        }

        match head {
            TypeHead::Bottom => {
                for (_, parts) in entries {
                    if !parts.is_empty() {
                        return Err(JoinError::ArityMismatch);
                    }
                }
                Ok((TypeHead::Bottom, Vec::new()))
            }
            TypeHead::Indexed(indexed) if indexed.name_set().is_some() => {
                let Some(joined_set) = indexed.name_set() else {
                    unreachable!("checked above");
                };
                let joined_names = context.names(joined_set);
                let mut buckets: Vec<Vec<ClassId>> = vec![Vec::new(); joined_names.len()];
                for (entry_head, parts) in entries {
                    match entry_head {
                        TypeHead::Bottom => {
                            if !parts.is_empty() {
                                return Err(JoinError::ArityMismatch);
                            }
                        }
                        TypeHead::Indexed(entry_indexed) => {
                            let Some(entry_set) = entry_indexed.name_set() else {
                                return Err(JoinError::DifferentConstructors);
                            };
                            let entry_names = context.names(entry_set);
                            if entry_names.len() != parts.len() {
                                return Err(JoinError::ArityMismatch);
                            }
                            for (name, part) in entry_names.iter().zip(*parts) {
                                let index = joined_names
                                    .binary_search(name)
                                    .expect("union contains every name of each input set");
                                buckets[index].push(*part);
                            }
                        }
                        TypeHead::Exact(_) => return Err(JoinError::DifferentConstructors),
                    }
                }
                let merged = buckets
                    .into_iter()
                    .map(|bucket| Same::of(bucket).expect("each name came from at least one input"))
                    .collect();
                Ok((head, merged))
            }
            TypeHead::Exact(_) | TypeHead::Indexed(_) => {
                let mut expected_len: Option<usize> = match head {
                    TypeHead::Exact(exact) => exact.fixed_arity(),
                    TypeHead::Indexed(Indexed::Ref(_)) => Some(1),
                    TypeHead::Bottom | TypeHead::Indexed(_) => unreachable!("handled above"),
                };
                let mut buckets: Vec<Vec<ClassId>> = Vec::new();
                for (entry_head, parts) in entries {
                    if *entry_head == TypeHead::Bottom {
                        if !parts.is_empty() {
                            return Err(JoinError::ArityMismatch);
                        }
                        continue;
                    }
                    match expected_len {
                        Some(len) if len != parts.len() => return Err(JoinError::ArityMismatch),
                        Some(_) => {}
                        None => expected_len = Some(parts.len()),
                    }
                    if buckets.is_empty() && !parts.is_empty() {
                        buckets.resize_with(parts.len(), Vec::new);
                    }
                    for (bucket, part) in buckets.iter_mut().zip(*parts) {
                        bucket.push(*part);
                    }
                }
                let merged = buckets
                    .into_iter()
                    .map(|bucket| Same::of(bucket).expect("each position has at least one part"))
                    .collect();
                Ok((head, merged))
            }
        }
    }

    /// Whether this head is a reference (`&` or `&mut`).
    pub fn is_ref(self) -> bool {
        matches!(self, TypeHead::Indexed(Indexed::Ref(_)))
    }

    /// The declaration name of a nominal type (`struct`, `extern`, `enum`),
    /// used by error-wrapping (`?`) to build a named `Error` variant.
    pub fn nominal_name(self) -> Option<QualifiedRef> {
        match self {
            TypeHead::Exact(Exact::Struct(name) | Exact::Extern(name))
            | TypeHead::Indexed(Indexed::Enum(name, _)) => Some(name),
            _ => None,
        }
    }

    /// The name set indexing this head, if any.
    pub fn name_set(self) -> Option<NameSetId> {
        match self {
            TypeHead::Indexed(indexed) => indexed.name_set(),
            TypeHead::Bottom | TypeHead::Exact(_) => None,
        }
    }

    /// Looks up the part position of `name` in a name-set-indexed head.
    pub fn named_part_index(self, name: Astr, context: &Context) -> Option<usize> {
        let set = self.name_set()?;
        context.names(set).binary_search(&name).ok()
    }
}
