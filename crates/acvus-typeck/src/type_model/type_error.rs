//! Why types are not one type.

/// One way types fail to have a type above them all.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TypeError {
    /// Two types are of different constructors, and no type of either
    /// constructor is above both.
    DifferentConstructors,
}
