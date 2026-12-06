//! Records with no name: `{a: T, b: U}`.

use std::collections::BTreeSet;

use acvus_utils::Astr;

use crate::system::Constructor;

/// The constructor of records.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Record;

/// The names of the fields of a record.
///
/// Two records that meet are a record of the fields of either: the join is
/// the names of both, and the meet those they share. A field one of them
/// has not is what the other has at it.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Fields(pub BTreeSet<Astr>);

/// A field of a record, by its name.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Field(pub Astr);

impl Constructor for Record {
    type Index = Fields;
    type Place = Field;

    fn join(&self, a: &Fields, b: &Fields) -> Fields {
        Fields(&a.0 | &b.0)
    }

    fn meet(&self, a: &Fields, b: &Fields) -> Fields {
        Fields(&a.0 & &b.0)
    }

    /// A field is a hole of the record: what is there is related as the
    /// bound between the records says.
    fn is_invariant(&self, _: &Fields, _: &Fields, _: &Field) -> bool {
        false
    }
}
