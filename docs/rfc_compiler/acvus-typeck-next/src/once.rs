//! G2: a property is a total function settled at most once.
//!
//! Axioms: `get` is `None` until the first `set`; after `set(v)` every `get`
//! is `Some(v)`; a second `set` does not change the value and is reported.

#[derive(Clone, Debug, Default)]
pub struct Once<T>(Option<T>);

/// The value a second `set` tried to store.
#[derive(Debug)]
pub struct AlreadySet<T>(pub T);

impl<T> Once<T> {
    pub const fn new() -> Self {
        Self(None)
    }

    pub fn get(&self) -> Option<&T> {
        self.0.as_ref()
    }

    pub fn is_set(&self) -> bool {
        self.0.is_some()
    }

    pub fn set(&mut self, value: T) -> Result<(), AlreadySet<T>> {
        if self.0.is_some() {
            return Err(AlreadySet(value));
        }
        self.0 = Some(value);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::Once;

    #[test]
    fn the_first_value_stays() {
        let mut cell = Once::new();
        assert!(cell.get().is_none());
        assert!(cell.set(1).is_ok());
        assert!(cell.set(2).is_err());
        assert_eq!(cell.get(), Some(&1));
    }
}
