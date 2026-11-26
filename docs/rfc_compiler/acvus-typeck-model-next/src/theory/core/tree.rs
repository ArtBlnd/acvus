//! Recursive structural induction between [`Type`] trees and [`ConstraintGraph`]
//! vertex subgraphs: signature materialization, solved-type extraction, and
//! body-only `_` substitution (`P7-3`, `T2-1`).

use std::collections::{BTreeMap, BTreeSet};

use crate::primitive::domain::VertexKind;
use crate::primitive::ty::{Head, PartKey, Type, VariantOf};
use crate::primitive::{Name, OriginId, RigidId, ScopeId};
use crate::theory::core::graph::{ConstraintGraph, DecisionStage, VertexDecision, VertexId};

impl ConstraintGraph {
    /// Materializes a signature or written [`Type`] tree into vertices in `scope`.
    pub fn instantiate_type(
        &mut self,
        ty: &Type,
        scope: ScopeId,
        origin: OriginId,
        type_param_map: &mut BTreeMap<Name, VertexId>,
        fresh_brand_params: &BTreeSet<Name>,
        infer_slots: &mut Vec<VertexId>,
    ) -> VertexId {
        match ty {
            Type::Param(name) => {
                if let Some(&existing) = type_param_map.get(name) {
                    return existing;
                }
                let v = self.new_vertex(scope, VertexKind::TypeVertex, origin);
                if fresh_brand_params.contains(name) {
                    let brand_id = self.scopes.new_brand(scope);
                    self.write_head(v, Head::Brand(brand_id), origin);
                }
                type_param_map.insert(name.clone(), v);
                v
            }
            Type::Infer => {
                let v = self.new_vertex(scope, VertexKind::TypeVertex, origin);
                infer_slots.push(v);
                v
            }
            _ => {
                let head = ty.head().expect("non-Param, non-Infer Type has a head");
                let v = self.new_vertex(scope, VertexKind::TypeVertex, origin);
                for key in head.parts() {
                    if let Some(child_ty) = ty.child(&key) {
                        let child_v = self.instantiate_type(
                            child_ty,
                            scope,
                            origin,
                            type_param_map,
                            fresh_brand_params,
                            infer_slots,
                        );
                        self.link_parent_child(v, key, child_v, origin);
                    }
                }
                self.write_head(v, head, origin);
                v
            }
        }
    }

    /// Extracts the closed [`Type`] tree of a decided vertex `v`, returning
    /// `None` if `v` or any descendant failed, remained undecided, or cycles.
    pub fn read_type(&self, v: VertexId) -> Option<Type> {
        let mut visiting = BTreeSet::new();
        self.read_type_inner(v, &mut visiting)
    }

    fn read_type_inner(&self, v: VertexId, visiting: &mut BTreeSet<VertexId>) -> Option<Type> {
        let root = self.find_vertex(v);
        if !visiting.insert(root) {
            return None;
        }
        let VertexDecision::Decided { ref head, .. } = self.vertices.get(root).decision else {
            visiting.remove(&root);
            return None;
        };
        let head = head.clone();
        let out = assemble_type_from_head(&head, None, |key| {
            let child_v = *self.vertices.get(root).children.get(key)?;
            self.read_type_inner(child_v, visiting)
        });
        visiting.remove(&root);
        out
    }
}

/// Substitutes `_` vertices after body-only solving of a `fn` or method (`P7-3`).
///
/// Every unwritten `_` vertex equivalence class with no lower bounds, no upper
/// bounds, and no registered domain constraints generalizes to a shared fresh
/// type parameter; vertices with a domain take its default (`Stage 3`), and all
/// others take their decided type (`P7-3`).
pub fn substitute_inferred_type(
    graph: &ConstraintGraph,
    sig_ty: &Type,
    sig_vertex: VertexId,
    own_rigids: &BTreeSet<RigidId>,
    extra_type_params: &mut Vec<Name>,
    gen_map: &mut BTreeMap<VertexId, Name>,
) -> Option<Type> {
    match sig_ty {
        Type::Param(name) => Some(Type::Param(name.clone())),
        Type::Infer => {
            read_generalized_vertex_type(graph, sig_vertex, own_rigids, extra_type_params, gen_map)
        }
        _ => {
            let root = graph.find_vertex(sig_vertex);
            let head = sig_ty.head()?;
            assemble_type_from_head(&head, Some(own_rigids), |key| {
                let cv = *graph.vertices.get(root).children.get(key)?;
                if let Some(sub_sig) = sig_ty.child(key) {
                    substitute_inferred_type(
                        graph,
                        sub_sig,
                        cv,
                        own_rigids,
                        extra_type_params,
                        gen_map,
                    )
                } else {
                    read_generalized_vertex_type(graph, cv, own_rigids, extra_type_params, gen_map)
                }
            })
        }
    }
}

fn read_generalized_vertex_type(
    graph: &ConstraintGraph,
    v_raw: VertexId,
    own_rigids: &BTreeSet<RigidId>,
    extra_type_params: &mut Vec<Name>,
    gen_map: &mut BTreeMap<VertexId, Name>,
) -> Option<Type> {
    let root = graph.find_vertex(v_raw);
    if let Some(existing) = gen_map.get(&root) {
        return Some(Type::Param(existing.clone()));
    }
    let vdata = graph.vertices.get(root);
    let VertexDecision::Decided { ref head, stage } = vdata.decision else {
        return None;
    };

    let no_external_bounds = vdata
        .general_lowers
        .iter()
        .chain(&vdata.as_underscore_lowers)
        .chain(&vdata.general_uppers)
        .chain(&vdata.param_uppers)
        .all(|&(other, _)| graph.find_vertex(other) == root);

    if stage == DecisionStage::Stage3Default
        && *head == Head::Never
        && vdata.written_heads.is_empty()
        && vdata.domain.is_unconstrained_entries()
        && no_external_bounds
    {
        let fresh_name = Name::new(format!("__G{}", extra_type_params.len()));
        extra_type_params.push(fresh_name.clone());
        gen_map.insert(root, fresh_name.clone());
        return Some(Type::Param(fresh_name));
    }

    assemble_type_from_head(head, Some(own_rigids), |key| {
        let cv = *graph.vertices.get(root).children.get(key)?;
        read_generalized_vertex_type(graph, cv, own_rigids, extra_type_params, gen_map)
    })
}

pub(crate) fn assemble_type_from_head<F>(
    head: &Head,
    own_rigids: Option<&BTreeSet<RigidId>>,
    mut resolve_child: F,
) -> Option<Type>
where
    F: FnMut(&PartKey) -> Option<Type>,
{
    match head {
        Head::Never => Some(Type::Never),
        Head::Unit => Some(Type::Unit),
        Head::Scalar(s) => Some(Type::Scalar(*s)),
        Head::String => Some(Type::String),
        Head::Str => Some(Type::Str),
        Head::Brand(b) => Some(Type::Brand(*b)),
        Head::Rigid(id, name) => Some(match own_rigids {
            Some(own) if own.contains(id) => Type::Param(name.clone()),
            _ => Type::Rigid(*id, name.clone()),
        }),
        Head::Scheme(cs) => Some(Type::Scheme(cs.clone())),
        Head::Ref(m) => Some(Type::Ref(*m, Box::new(resolve_child(&PartKey::Target)?))),
        Head::Tuple(n) => {
            let mut items = Vec::with_capacity(*n);
            for i in 0..*n {
                items.push(resolve_child(&PartKey::Component(i))?);
            }
            Some(Type::Tuple(items))
        }
        Head::Array(len) => Some(Type::Array(*len, Box::new(resolve_child(&PartKey::Elem)?))),
        Head::Slice => Some(Type::Slice(Box::new(resolve_child(&PartKey::Elem)?))),
        Head::Option => Some(Type::Option(Box::new(resolve_child(&PartKey::Payload(
            VariantOf::Option,
            Name::new("Some"),
        ))?))),
        Head::Result => {
            let ok = resolve_child(&PartKey::Payload(VariantOf::Result, Name::new("Ok")))?;
            let err = resolve_child(&PartKey::Payload(VariantOf::Result, Name::new("Err")))?;
            Some(Type::Result(Box::new(ok), Box::new(err)))
        }
        Head::VariantError(vs) => {
            let mut map = BTreeMap::new();
            for v in vs {
                let t = resolve_child(&PartKey::Payload(VariantOf::VariantError, v.clone()))?;
                map.insert(v.clone(), t);
            }
            Some(Type::VariantError(map))
        }
        Head::AnonError => Some(Type::AnonError(Box::new(resolve_child(&PartKey::Arg(0))?))),
        Head::Fn(n) => {
            let mut params = Vec::with_capacity(*n);
            for i in 0..*n {
                params.push(resolve_child(&PartKey::Param(i))?);
            }
            let ret = resolve_child(&PartKey::Result)?;
            Some(Type::Fn(params, Box::new(ret)))
        }
        Head::Object(fs) => {
            let mut map = BTreeMap::new();
            for f in fs {
                map.insert(f.clone(), resolve_child(&PartKey::Field(f.clone()))?);
            }
            Some(Type::Object(map))
        }
        Head::Enum(ename, vs) => {
            let mut map = BTreeMap::new();
            for v in vs {
                let t = resolve_child(&PartKey::Payload(
                    VariantOf::Enum(ename.clone()),
                    v.clone(),
                ))?;
                map.insert(v.clone(), t);
            }
            Some(Type::Enum(ename.clone(), map))
        }
        Head::Struct(sname, arity) => {
            let mut args = Vec::with_capacity(*arity);
            for i in 0..*arity {
                args.push(resolve_child(&PartKey::Arg(i))?);
            }
            Some(Type::Struct(sname.clone(), args))
        }
        Head::Extern {
            name,
            arity,
            branded,
        } => {
            let mut args = Vec::with_capacity(*arity);
            for i in 0..*arity {
                args.push(resolve_child(&PartKey::Arg(i))?);
            }
            let brand = if *branded {
                Some(Box::new(resolve_child(&PartKey::Brand)?))
            } else {
                None
            };
            Some(Type::Extern {
                name: name.clone(),
                args,
                brand,
            })
        }
    }
}
