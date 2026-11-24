//! G3: the orders the definition leaves open — statements within a block,
//! and which of the steps whose dependencies are settled is taken next.

/// The default takes the first of what is offered; a seed takes a
/// pseudo-random one, so that a property test can vary the order.
#[derive(Clone, Debug, Default)]
pub struct Schedule {
    state: Option<u64>,
}

impl Schedule {
    pub fn seeded(seed: u64) -> Self {
        Self { state: Some(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1) }
    }

    fn next(&mut self) -> Option<u64> {
        let state = self.state.as_mut()?;
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        Some(*state)
    }

    /// An index below `len`, which is not zero.
    pub fn pick(&mut self, len: usize) -> usize {
        self.next().map_or(0, |n| (n % len as u64) as usize)
    }

    pub fn shuffle<T>(&mut self, items: &mut [T]) {
        for i in (1..items.len()).rev() {
            let Some(n) = self.next() else {
                return;
            };
            items.swap(i, (n % (i as u64 + 1)) as usize);
        }
    }
}
