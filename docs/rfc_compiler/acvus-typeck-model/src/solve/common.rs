//! The common part of a use's candidates: their least general generalization,
//! by anti-unification (*Common part*; Plotkin 1970, Reynolds 1970).

use std::collections::BTreeMap;

use crate::primitive::Name;
use crate::primitive::class::Candidate;
use crate::primitive::ty::Ty;

/// The common part of some candidates: a signature each is an instance of.
pub(super) struct Common {
    pub parameters: Vec<Ty>,
    pub result: Ty,
    /// The hole of each class made where the candidates differ, with what each
    /// candidate writes there, in their order. Where they differ by the same
    /// types the class is one, so its hole is.
    pub differing: Vec<(Name, Vec<Ty>)>,
}

/// What `written`, one type of each candidate at one place, have in common:
/// the type they all are, the constructor and members they share over what
/// their parts have in common, or else a hole, the same wherever the
/// candidates write these same types.
fn general(written: &[&Ty], named: &str, differing: &mut BTreeMap<Vec<Ty>, (usize, Name)>) -> Ty {
    let Some((first, rest)) = written.split_first() else {
        unreachable!("a use has a candidate");
    };
    if rest.iter().all(|other| other == first) {
        return (*first).clone();
    }
    let shapes: Option<Vec<_>> = written
        .iter()
        .map(|ty| match ty {
            Ty::Node(shape) => Some(&**shape),
            Ty::Hole(_) => None,
        })
        .collect();
    if let Some(shapes) = shapes
        && let Some((first, rest)) = shapes.split_first()
        && rest.iter().all(|other| other.eq_ignore_parts(first))
    {
        let parts: Vec<Vec<&Ty>> = shapes.iter().map(|shape| shape.parts().into_iter().map(|(_, part)| part).collect()).collect();
        let mut place = 0;
        let shape = first.map(|_| {
            let here: Vec<&Ty> = parts.iter().map(|of_one| of_one[place]).collect();
            place += 1;
            general(&here, named, differing)
        });
        return Ty::Node(Box::new(shape));
    }
    let tuple: Vec<Ty> = written.iter().map(|ty| (*ty).clone()).collect();
    let made = differing.len();
    let (_, hole) = differing.entry(tuple).or_insert_with(|| (made, Name::new(format!("?{named}.{made}"))));
    Ty::Hole(hole.clone())
}

/// The common part of `candidates`. The holes of the classes it puts where
/// they differ are named after `named`, which tells one use from another.
pub(super) fn common(candidates: &[Candidate], named: &str) -> Common {
    let mut differing = BTreeMap::new();
    let count = candidates.first().map_or(0, |candidate| candidate.parameters.len());
    let parameters = (0..count)
        .map(|place| {
            let written: Vec<&Ty> = candidates.iter().map(|candidate| &candidate.parameters[place]).collect();
            general(&written, named, &mut differing)
        })
        .collect();
    let results: Vec<&Ty> = candidates.iter().map(|candidate| &candidate.result).collect();
    let result = general(&results, named, &mut differing);
    let mut differing: Vec<(usize, Name, Vec<Ty>)> = differing.into_iter().map(|(written, (made, hole))| (made, hole, written)).collect();
    differing.sort_by_key(|(made, _, _)| *made);
    Common {
        parameters,
        result,
        differing: differing.into_iter().map(|(_, hole, written)| (hole, written)).collect(),
    }
}
