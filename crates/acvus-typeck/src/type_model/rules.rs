//! What a rule of the type system draws, as the solver draws it.

use std::marker::PhantomData;

use super::*;

/// [`Rules`] as the solver's [`Draw`]: a rule that is put is an `apply` edge.
///
/// Where the layer read is a function of generics (`binders`), what the rule
/// takes across a phase is taken at this use: the edges are held until the
/// rule has read the layer, and then drawn as [`Instance`]s, each generic
/// standing for what is given where its parameter is taken.
pub(super) struct DrawRules<'d, S, D>
where
    S: TypeSystem,
    D: Draw<Lift<S>>,
{
    pub(super) draw: &'d mut D,
    pub(super) binders: Option<&'d [(Name, ClassId)]>,
    pub(super) held: Vec<Crossing>,
    pub(super) _system: PhantomData<fn() -> S>,
}

/// An edge across a phase that a rule drew while it read a function of
/// generics.
pub(super) enum Crossing {
    Apply { lower: ClassId, upper: ClassId },
    Expect { lower: ClassId, upper: ClassId },
}

impl<S, D> DrawRules<'_, S, D>
where
    S: TypeSystem,
    D: Draw<Lift<S>>,
{
    /// Draws the held edges as instances, once `σ` is known: a generic
    /// stands for what was given where its parameter is taken.
    pub(super) fn finish(self) {
        let Some(binders) = self.binders else {
            return;
        };
        let mut sigma = Vec::new();
        for crossing in &self.held {
            if let Crossing::Expect { lower, upper } = crossing
                && let Some((name, _)) = binders.iter().find(|(_, parameter)| parameter == upper)
            {
                sigma.push((*name, *lower));
            }
        }
        // The use's `k`: each parameter's group, and what the function
        // gives, are said to it, and it copies them once all are. What the
        // copy breaks is the error at the use: at what it gives.
        let k = self.draw.variable();
        let given = self.held.iter().find_map(|crossing| match crossing {
            Crossing::Apply { upper, .. } => Some(*upper),
            Crossing::Expect { .. } => None,
        });
        let at = given.unwrap_or_else(|| self.draw.variable());
        for (_, parameter) in binders {
            let copy = CopyOf {
                sigma: sigma.clone(),
                source: *parameter,
                seen: Vec::new(),
                to: k,
                gives: None,
                at,
            };
            self.draw.apply(Mapping::Copy(copy), *parameter, k);
        }
        for crossing in &self.held {
            if let Crossing::Apply { lower, upper } = crossing {
                let copy = CopyOf {
                    sigma: sigma.clone(),
                    source: *lower,
                    seen: Vec::new(),
                    to: k,
                    gives: Some(*upper),
                    at,
                };
                self.draw.apply(Mapping::Copy(copy), *lower, k);
                // What the use gives is decided after the copy is drawn.
                self.draw.apply(Mapping::After, k, *upper);
            }
        }
        for crossing in self.held {
            match crossing {
                Crossing::Apply { lower, upper } => {
                    let instance = Instance {
                        sigma: sigma.clone(),
                        to: upper,
                    };
                    self.draw.apply(Mapping::Instance(instance), lower, upper);
                }
                Crossing::Expect { lower, upper } => {
                    let instance = Instance {
                        sigma: sigma.clone(),
                        to: lower,
                    };
                    self.draw.expect(Demand::Instance(instance), lower, upper);
                }
            }
        }
    }
}

impl<S, D> Rules<RuleOf<S>> for DrawRules<'_, S, D>
where
    S: TypeSystem,
    D: Draw<Lift<S>>,
{
    fn bound_between<L, U>(&mut self, lowers: L, uppers: U) -> ClassId
    where
        L: IntoIterator<Item = ClassId>,
        U: IntoIterator<Item = ClassId>,
    {
        self.draw.bound_between(lowers, uppers)
    }

    fn rule(&mut self, rule: RuleOf<S>, of: ClassId, to: ClassId) {
        self.draw.apply(Mapping::Rule(rule), of, to);
    }

    fn apply(&mut self, lower: ClassId, upper: ClassId) {
        if self.binders.is_some() {
            self.held.push(Crossing::Apply { lower, upper });
        } else {
            self.draw.apply(Mapping::Identity, lower, upper);
        }
    }

    fn expect(&mut self, lower: ClassId, upper: ClassId) {
        if self.binders.is_some() {
            self.held.push(Crossing::Expect { lower, upper });
        } else {
            self.draw.expect(Demand::Identity, lower, upper);
        }
    }
}
