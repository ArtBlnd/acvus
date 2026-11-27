//! The domain of a class that is still to be decided: the types it may be
//! decided to.

use super::{Decided, Exact, Scalar, TypeError};

/// The types a class that is still to be decided may be decided to.
///
/// A domain says something of the class before its type is known, and a
/// class may be told of more than one. The domains are ordered by how much
/// they say: one domain is above another when every type in it is in the
/// other too. [`Domain::Any`] says nothing and is below every domain.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Domain {
    /// Every type.
    Any,
    /// The integer types: what an integer literal without a suffix may be.
    Integer,
    /// The floating-point types: what a floating-point literal without a
    /// suffix may be.
    Fp,
}

impl Domain {
    /// The domain of a class that is in both `self` and `other`: the least
    /// domain above both, which holds exactly the types in both.
    ///
    /// # Errors
    /// The two have nothing in common.
    pub fn join(self, other: Domain) -> Result<Domain, TypeError> {
        match (self, other) {
            (Domain::Any, domain) | (domain, Domain::Any) => Ok(domain),
            (Domain::Integer, Domain::Integer) => Ok(Domain::Integer),
            (Domain::Fp, Domain::Fp) => Ok(Domain::Fp),
            (Domain::Integer, Domain::Fp) | (Domain::Fp, Domain::Integer) => {
                Err(TypeError::DisjointDomains(Domain::Integer, Domain::Fp))
            }
        }
    }

    /// Whether `decided` is one of the types of the domain.
    pub fn admits(self, decided: Decided) -> bool {
        match (self, decided) {
            (Domain::Any, _) => true,
            (Domain::Integer, Decided::Exact(Exact::Scalar(scalar))) => scalar.is_integer(),
            (Domain::Fp, Decided::Exact(Exact::Scalar(scalar))) => scalar.is_float(),
            (Domain::Integer | Domain::Fp, _) => false,
        }
    }

    /// The type a class of this domain is decided to when nothing else
    /// decides it.
    pub fn default(self) -> Decided {
        match self {
            Domain::Any => Decided::Never,
            Domain::Integer => Decided::Exact(Exact::Scalar(Scalar::I32)),
            Domain::Fp => Decided::Exact(Exact::Scalar(Scalar::F64)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const EVERY_DOMAIN: [Domain; 3] = [Domain::Any, Domain::Integer, Domain::Fp];

    #[test]
    fn the_default_of_a_domain_is_a_type_of_the_domain() {
        for domain in EVERY_DOMAIN {
            assert!(domain.admits(domain.default()), "{domain:?}");
        }
    }

    #[test]
    fn a_domain_of_numbers_admits_those_numbers_and_nothing_else() {
        let scalar = |scalar| Decided::Exact(Exact::Scalar(scalar));

        assert!(Domain::Integer.admits(scalar(Scalar::U8)));
        assert!(Domain::Integer.admits(scalar(Scalar::Usize)));
        assert!(!Domain::Integer.admits(scalar(Scalar::F64)));
        assert!(!Domain::Integer.admits(scalar(Scalar::Bool)));
        assert!(!Domain::Integer.admits(Decided::Exact(Exact::Slice)));
        assert!(Domain::Fp.admits(scalar(Scalar::F32)));
        assert!(!Domain::Fp.admits(scalar(Scalar::I32)));
        assert!(Domain::Any.admits(Decided::Exact(Exact::Slice)));
    }

    #[test]
    fn any_joined_with_a_domain_is_that_domain() {
        for domain in EVERY_DOMAIN {
            assert_eq!(Domain::Any.join(domain), Ok(domain));
            assert_eq!(domain.join(Domain::Any), Ok(domain));
        }
    }

    #[test]
    fn a_domain_joined_with_itself_is_itself() {
        for domain in EVERY_DOMAIN {
            assert_eq!(domain.join(domain), Ok(domain));
        }
    }

    #[test]
    fn no_type_is_both_an_integer_and_a_floating_point() {
        let disjoint = Err(TypeError::DisjointDomains(Domain::Integer, Domain::Fp));

        assert_eq!(Domain::Integer.join(Domain::Fp), disjoint);
        assert_eq!(Domain::Fp.join(Domain::Integer), disjoint);
    }

    #[test]
    fn joining_does_not_depend_on_the_order_of_the_domains() {
        for a in EVERY_DOMAIN {
            for b in EVERY_DOMAIN {
                assert_eq!(a.join(b), b.join(a), "{a:?}, {b:?}");
                for c in EVERY_DOMAIN {
                    assert_eq!(
                        a.join(b).and_then(|ab| ab.join(c)),
                        b.join(c).and_then(|bc| a.join(bc)),
                        "{a:?}, {b:?}, {c:?}",
                    );
                }
            }
        }
    }
}
