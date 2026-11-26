//! Typed identifiers and dense arenas.

use std::marker::PhantomData;

/// Private token ensuring only [`Arena`] (or internal minting helpers) creates
/// typed identifiers.
pub struct Mint(pub(crate) ());

/// An index-backed identifier issued by an [`Arena`].
pub trait Id
where
    Self: Copy + Eq + Ord,
{
    fn mint(index: u32, mint: Mint) -> Self;
    fn index(self) -> usize;
}

#[macro_export]
macro_rules! define_id {
    ($($(#[$doc:meta])* $vis:vis $name:ident),* $(,)?) => { $(
        $(#[$doc])*
        #[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
        $vis struct $name(u32);

        impl $crate::store::id::Id for $name {
            fn mint(index: u32, _: $crate::store::id::Mint) -> Self {
                Self(index)
            }

            fn index(self) -> usize {
                self.0 as usize
            }
        }
    )* };
}

pub use define_id;

/// A dense grow-only arena indexed by `I`.
#[derive(Clone, Debug)]
pub struct Arena<I, T> {
    items: Vec<T>,
    marker: PhantomData<fn() -> I>,
}

impl<I, T> Default for Arena<I, T> {
    fn default() -> Self {
        Self {
            items: Vec::new(),
            marker: PhantomData,
        }
    }
}

impl<I, T> Arena<I, T>
where
    I: Id,
{
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push(&mut self, item: T) -> I {
        let id = Self::id_at(self.items.len());
        self.items.push(item);
        id
    }

    pub fn get(&self, id: I) -> &T {
        &self.items[id.index()]
    }

    pub fn get_mut(&mut self, id: I) -> &mut T {
        &mut self.items[id.index()]
    }

    pub fn len(&self) -> usize {
        self.items.len()
    }

    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    pub fn truncate(&mut self, len: usize) {
        self.items.truncate(len);
    }

    pub fn ids(&self) -> impl Iterator<Item = I> + use<I, T> {
        (0..self.items.len()).map(Self::id_at)
    }

    pub fn iter(&self) -> impl Iterator<Item = (I, &T)> {
        self.items
            .iter()
            .enumerate()
            .map(|(index, item)| (Self::id_at(index), item))
    }

    pub(crate) fn id_at(index: usize) -> I {
        let raw = u32::try_from(index).expect("arena capacity must fit in u32");
        I::mint(raw, Mint(()))
    }
}
