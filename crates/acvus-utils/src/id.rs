use std::marker::PhantomData;

// -- Global unique Id -------------------------------------------------

/// Declares a globally-unique, opaque Id type with its own atomic counter.
///
/// `Id::new()` is the only way to create a valid Id - guaranteed unique
/// within the process lifetime. No way to extract or forge the inner value.
///
/// Internally stores index + 1 as `NonZero<usize>` for niche optimization
/// (`Option<Id>` is the same size as `Id`).
///
/// ```ignore
/// acvus_utils::declare_id!(pub NodeId);
///
/// let a = NodeId::alloc();
/// let b = NodeId::alloc();
/// assert_ne!(a, b);
/// ```
#[macro_export]
macro_rules! declare_id {
    ($vis:vis $name:ident) => {
        #[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize)]
        $vis struct $name(std::num::NonZero<usize>);

        impl $name {
            /// # Panics
            /// Every `usize` id is taken.
            pub fn alloc() -> Self {
                static NEXT: $crate::NextIdUsize = $crate::NextIdUsize::new();
                let id = NEXT
                    .take()
                    .unwrap_or_else(|| panic!("{}::alloc: every usize id is taken", stringify!($name)));
                $name(id)
            }

            /// Raw numeric index for display purposes only.
            pub fn index(self) -> usize {
                self.0.get() - 1
            }
        }

        impl std::fmt::Debug for $name {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                write!(f, "{}({})", stringify!($name), self.0.get() - 1)
            }
        }
    };
}

macro_rules! next_id {
    ($name:ident, $atomic:ty, $int:ty) => {
        /// A process-wide counter of ids from 1. Once every id is taken it
        /// answers `None` and stays at its last value, so no id is handed
        /// out twice.
        pub struct $name($atomic);

        impl $name {
            #[allow(clippy::new_without_default, reason = "a counter is a `static`, made in a const context")]
            pub const fn new() -> Self {
                Self(<$atomic>::new(0))
            }

            #[cfg(test)]
            const fn after(taken: $int) -> Self {
                Self(<$atomic>::new(taken))
            }

            pub fn take(&self) -> Option<std::num::NonZero<$int>> {
                use std::sync::atomic::Ordering;
                let taken = self
                    .0
                    .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |taken| taken.checked_add(1))
                    .ok()?;
                std::num::NonZero::<$int>::MIN.checked_add(taken)
            }
        }
    };
}
next_id!(NextId32, std::sync::atomic::AtomicU32, u32);
next_id!(NextIdUsize, std::sync::atomic::AtomicUsize, usize);

// -- Local indexed Id -------------------------------------------------

/// Declares a local, sequential Id type usable as an index.
///
/// Unlike `declare_id!`, these Ids are not globally unique - they are
/// sequential within a single `LocalFactory` instance. The factory is
/// consumed to produce a `LocalVec` that can only be indexed by this Id type.
///
/// Internally stores index + 1 as `NonZero<u32>` for niche optimization
/// (`Option<Id>` is the same size as `Id`), so the indices it holds are
/// `0..=u32::MAX - 1`. `LocalIdOps::try_from_raw` refuses an index outside
/// them; `LocalIdOps::from_raw` panics on one.
///
/// ```ignore
/// acvus_utils::declare_local_id!(pub ValueId);
///
/// let mut factory = LocalFactory::<ValueId>::new();
/// let v0 = factory.next();
/// let v1 = factory.next();
/// let mut vec = factory.into_vec(|| 0i32);
/// vec[v0] = 42;
/// vec[v1] = 99;
/// assert_eq!(vec[v0], 42);
/// ```
#[macro_export]
macro_rules! declare_local_id {
    ($vis:vis $name:ident) => {
        $crate::__declare_local_id_deriving!(
            [Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord] $vis $name
        );
    };
}

/// Declares a local id type as `declare_local_id!` does, without an order:
/// two ids are the same id or they are not, and neither is less than the
/// other.
///
/// For ids whose numbering says nothing, so that nothing comes to depend on
/// it: such ids are not sorted, have no least, and are no key of an ordered
/// map.
///
/// ```ignore
/// acvus_utils::declare_unordered_local_id!(pub ClassId);
/// ```
#[macro_export]
macro_rules! declare_unordered_local_id {
    ($vis:vis $name:ident) => {
        $crate::__declare_local_id_deriving!([Clone, Copy, PartialEq, Eq, Hash] $vis $name);
    };
}

/// A local id type that derives the traits named. What `declare_local_id!`
/// and `declare_unordered_local_id!` expand to, and not for use by itself.
#[doc(hidden)]
#[macro_export]
macro_rules! __declare_local_id_deriving {
    ([$($derived:ident),*] $vis:vis $name:ident) => {
        #[derive($($derived),*)]
        $vis struct $name(std::num::NonZero<u32>);

        impl std::fmt::Debug for $name {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                write!(f, "{}({})", stringify!($name), self.0.get() - 1)
            }
        }

        impl $crate::LocalIdOps for $name {
            fn try_from_raw(index: usize) -> Option<Self> {
                let index = u32::try_from(index).ok()?;
                std::num::NonZero::<u32>::MIN.checked_add(index).map(Self)
            }
            fn from_raw(index: usize) -> Self {
                match <Self as $crate::LocalIdOps>::try_from_raw(index) {
                    Some(id) => id,
                    None => panic!(
                        "{} index {} exceeds the local id space (at most u32::MAX - 1)",
                        stringify!($name),
                        index,
                    ),
                }
            }
            fn to_raw(self) -> usize { (self.0.get() - 1) as usize }
        }
    };
}

/// Sealed trait for local id types. Only implementable via
/// `declare_local_id!` and `declare_unordered_local_id!`.
///
/// These methods are intentionally not meant for direct use - use
/// `LocalFactory` and `LocalVec` instead.
pub trait LocalIdOps: Copy + Eq + std::hash::Hash + std::fmt::Debug {
    /// The id of `index`, or `None` when `index` is above `u32::MAX - 1`.
    /// For an index read from outside the process, such as a recorded
    /// identity.
    #[doc(hidden)]
    fn try_from_raw(index: usize) -> Option<Self>;
    /// The id of `index`; panics when `index` is above `u32::MAX - 1`. For
    /// an index the process produced itself: a factory's next id, or an
    /// index below a factory's `len`.
    #[doc(hidden)]
    fn from_raw(index: usize) -> Self;
    #[doc(hidden)]
    fn to_raw(self) -> usize;
}

/// Sequential allocator for local ids. Consume with `into_vec` to get
/// an indexable collection.
#[derive(Debug, Clone)]
pub struct LocalFactory<I: LocalIdOps> {
    next: usize,
    _phantom: PhantomData<I>,
}

impl<I: LocalIdOps> Default for LocalFactory<I> {
    fn default() -> Self {
        Self::new()
    }
}

impl<I: LocalIdOps> LocalFactory<I> {
    pub fn new() -> Self {
        Self {
            next: 0,
            _phantom: PhantomData,
        }
    }

    /// Allocate the next sequential id. Panics once the id type's space
    /// (`u32::MAX` ids) is exhausted.
    pub fn next(&mut self) -> I {
        let id = I::from_raw(self.next);
        self.next += 1;
        id
    }

    /// How many ids have been allocated.
    pub fn len(&self) -> usize {
        self.next
    }

    /// Produce a `LocalVec` sized to hold all allocated ids, initialized with `default`.
    pub fn build_vec<V>(&self, default: impl Fn() -> V) -> LocalVec<I, V> {
        LocalVec {
            data: (0..self.next).map(|_| default()).collect(),
            _phantom: PhantomData,
        }
    }
}

/// Vec-like container indexed exclusively by a local id type.
/// Can only be created from a `LocalFactory`.
pub struct LocalVec<I: LocalIdOps, V> {
    data: Vec<V>,
    _phantom: PhantomData<I>,
}

impl<I: LocalIdOps, V> LocalVec<I, V> {
    pub fn len(&self) -> usize {
        self.data.len()
    }

    /// Appends `value` and returns the id of its slot, which is the id a
    /// `LocalFactory` hands out after `len` ids. For a collection that grows
    /// after it is built and takes its ids from its own length; a factory
    /// that goes on allocating beside it hands out the same ids again.
    ///
    /// # Panics
    /// The id type's space (`u32::MAX` ids) is exhausted.
    pub fn push(&mut self, value: V) -> I {
        let id = I::from_raw(self.data.len());
        self.data.push(value);
        id
    }

    pub fn iter(&self) -> impl Iterator<Item = &V> {
        self.data.iter()
    }

    pub fn iter_mut(&mut self) -> impl Iterator<Item = &mut V> {
        self.data.iter_mut()
    }
}

impl<I: LocalIdOps, V> std::ops::Index<I> for LocalVec<I, V> {
    type Output = V;
    fn index(&self, id: I) -> &V {
        &self.data[id.to_raw()]
    }
}

impl<I: LocalIdOps, V> std::ops::IndexMut<I> for LocalVec<I, V> {
    fn index_mut(&mut self, id: I) -> &mut V {
        &mut self.data[id.to_raw()]
    }
}

impl<I: LocalIdOps, V: std::fmt::Debug> std::fmt::Debug for LocalVec<I, V> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LocalVec")
            .field("len", &self.data.len())
            .finish()
    }
}

impl<I: LocalIdOps, V: Clone> Clone for LocalVec<I, V> {
    fn clone(&self) -> Self {
        Self {
            data: self.data.clone(),
            _phantom: PhantomData,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{LocalFactory, LocalIdOps, NextId32, NextIdUsize};

    #[test]
    fn a_counter_hands_out_ids_from_one() {
        let next = NextId32::new();
        assert_eq!(next.take().map(|id| id.get()), Some(1));
        assert_eq!(next.take().map(|id| id.get()), Some(2));
    }

    #[test]
    fn a_counter_at_its_last_id_refuses_rather_than_wrap() {
        let next = NextId32::after(u32::MAX - 1);
        assert_eq!(next.take().map(|id| id.get()), Some(u32::MAX));
        assert_eq!(next.take(), None);
        assert_eq!(next.take(), None, "the counter stays at its last value");

        let next = NextIdUsize::after(usize::MAX - 1);
        assert_eq!(next.take().map(|id| id.get()), Some(usize::MAX));
        assert_eq!(next.take(), None);
    }

    crate::declare_local_id!(TestId);

    #[test]
    fn a_pushed_slot_takes_the_id_after_the_last() {
        let mut factory = LocalFactory::<TestId>::new();
        let built = factory.next();
        let mut vec = factory.build_vec(|| 'a');

        let first = vec.push('b');
        let second = vec.push('c');

        assert_eq!((first.to_raw(), second.to_raw()), (1, 2));
        assert_eq!((vec[built], vec[first], vec[second]), ('a', 'b', 'c'));
        assert_eq!(vec.len(), 3);
    }

    crate::declare_unordered_local_id!(UnorderedId);

    /// Whether `T` has an order. The method of `Ordered` itself is the one
    /// called where `T` has one, and the method of the trait otherwise.
    struct Ordered<T>(std::marker::PhantomData<T>);

    impl<T> Ordered<T>
    where
        T: PartialOrd,
    {
        fn has_an_order(&self) -> bool {
            true
        }
    }

    trait Unordered {
        fn has_an_order(&self) -> bool {
            false
        }
    }

    impl<T> Unordered for Ordered<T> {}

    #[test]
    fn an_unordered_id_is_a_local_id_that_has_no_order() {
        let mut factory = LocalFactory::<UnorderedId>::new();
        let [first, second] = [(); 2].map(|()| factory.next());
        let mut vec = factory.build_vec(|| 'a');
        vec[second] = 'b';

        assert_ne!(first, second);
        assert_eq!((vec[first], vec[second]), ('a', 'b'));
        assert_eq!(format!("{second:?}"), "UnorderedId(1)");
        assert!(!Ordered::<UnorderedId>(std::marker::PhantomData).has_an_order());
        assert!(Ordered::<TestId>(std::marker::PhantomData).has_an_order());
    }

    #[test]
    fn the_last_index_below_the_boundary_is_an_id() {
        let last = (u32::MAX - 1) as usize;
        let id = TestId::try_from_raw(last).expect("u32::MAX - 1 is in the space");
        assert_eq!(id.to_raw(), last);
        assert_eq!(TestId::from_raw(last).to_raw(), last);
    }

    #[test]
    fn the_boundary_index_is_refused() {
        assert_eq!(TestId::try_from_raw(u32::MAX as usize), None);
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn an_index_above_u32_is_refused() {
        assert_eq!(TestId::try_from_raw(u32::MAX as usize + 1), None);
        assert_eq!(TestId::try_from_raw(1 << 32), None);
    }

    #[test]
    #[should_panic(expected = "TestId index 4294967295 exceeds the local id space")]
    fn from_raw_panics_at_the_boundary() {
        TestId::from_raw(u32::MAX as usize);
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    #[should_panic(expected = "TestId index 4294967296 exceeds the local id space")]
    fn from_raw_panics_above_u32_rather_than_colliding() {
        TestId::from_raw(1 << 32);
    }
}
