//! Which ids have which classes as parts.

use super::ClassId;

/// The parts of each id: ids, in the order of the places they are at.
///
/// They are given once and never changed, and whoever reads one finds its
/// class. So merging two classes changes nothing here.
#[derive(Default)]
pub(super) struct Parts {
    of: Vec<Box<[ClassId]>>,
}

impl Parts {
    /// Adds the id after the last that was added, with no parts.
    pub(super) fn add(&mut self) {
        self.of.push(Box::default());
    }

    /// The parts of `id`, in the order of their places.
    pub(super) fn of(&self, id: ClassId) -> &[ClassId] {
        &self.of[id.index()]
    }

    /// Gives `id` its parts.
    ///
    /// # Panics
    /// `id` has parts already.
    pub(super) fn set(&mut self, id: ClassId, parts: Vec<ClassId>) {
        assert!(
            self.of[id.index()].is_empty(),
            "{id:?} is given its parts once"
        );
        self.of[id.index()] = parts.into();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A few ids with no parts.
    fn ids<const N: usize>(parts: &mut Parts) -> [ClassId; N] {
        let mut next = 0;
        [(); N].map(|()| {
            parts.add();
            next += 1;
            ClassId(next - 1)
        })
    }

    #[test]
    fn the_parts_of_an_id_are_in_the_order_they_were_given() {
        let mut parts = Parts::default();
        let [a, b, holder] = ids(&mut parts);

        parts.set(holder, vec![b, a, b]);

        assert_eq!(parts.of(holder), [b, a, b]);
        assert!(parts.of(a).is_empty());
    }

    #[test]
    #[should_panic(expected = "is given its parts once")]
    fn an_id_is_given_its_parts_once() {
        let mut parts = Parts::default();
        let [a, b] = ids(&mut parts);
        parts.set(a, vec![b]);

        parts.set(a, vec![b]);
    }
}
