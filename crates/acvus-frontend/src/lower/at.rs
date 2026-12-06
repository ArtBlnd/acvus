//! What a solved unit is at one instance: the MIR type of each of its
//! variables there.
//!
//! The solved types of a unit are read in normal form ([`Type`]): a type is
//! one layer with a variable at each place, and a generic is a generic of a
//! function, whatever any one use of the function makes it. An instance of
//! the function says what each of its generics is ([`Type::Instance`]). The
//! view holds what each generic is at the instance being lowered, as a MIR
//! type, and reads every variable of the unit through it: this is the one
//! place the lowerer reads the solved types.
//!
//! A reference to a reference is one reference in the IR (types §4): the
//! references of a stack are one, of the least of their mutabilities.

use std::collections::HashMap;

use acvus_ast::AstId;
use acvus_mir::ir::cfg::Builder;
use acvus_mir::ty::{
    Calls, Concrete, Effect, EffectTerm, FloatTy, Holds, IntTy, LenTerm, Lifetimes, Mutability, Ty,
    TyKind, Types as MirTypes,
};
use acvus_typeck::type_system::{
    Acvus, Closed, Index, Kind, Layer, Place, Scalar, Sequence, reference,
};
use acvus_typeck::{Generic, Type, Types, Variable};

use super::lambdas::Lambdas;
use crate::Unit;

/// A table MIR types are interned in and read from: the module's, through
/// its builder or not.
pub(crate) trait Table {
    fn intern(&mut self, kind: TyKind<Concrete>) -> Ty;
    fn types(&self) -> &MirTypes<Concrete>;

    fn kind(&self, ty: Ty) -> &TyKind<Concrete> {
        self.types().kind(ty)
    }
}

impl Table for MirTypes<Concrete> {
    fn intern(&mut self, kind: TyKind<Concrete>) -> Ty {
        MirTypes::intern(self, kind)
    }

    fn types(&self) -> &MirTypes<Concrete> {
        self
    }
}

impl Table for Builder<'_> {
    fn intern(&mut self, kind: TyKind<Concrete>) -> Ty {
        Builder::intern(self, kind)
    }

    fn types(&self) -> &MirTypes<Concrete> {
        Builder::types(self)
    }
}

/// A unit at one instance.
#[derive(Clone)]
pub(crate) struct At<'a> {
    pub types: &'a Types<Acvus>,
    pub unit: &'a Unit,
    pub lambdas: &'a Lambdas<'a>,
    /// What each generic is at this instance.
    env: HashMap<Generic, Ty>,
    /// The effect of a function value of the unit.
    pub effect: Effect,
    /// The type of the value of each lambda that binds generics, made at
    /// this instance: of the set of signatures it is used at.
    pub closures: HashMap<AstId, Ty>,
}

impl<'a> At<'a> {
    /// The unit at the instance whose function, `function`, takes
    /// `parameters` and gives `result`: what the host declares of it. Each
    /// generic of the function is what stands at its place there.
    pub fn entry<T>(
        (types, unit, lambdas): (&'a Types<Acvus>, &'a Unit, &'a Lambdas<'a>),
        effect: Effect,
        parameters: &[Ty],
        result: Ty,
        table: &T,
    ) -> Self
    where
        T: Table,
    {
        let mut at = At {
            types,
            unit,
            lambdas,
            env: HashMap::new(),
            effect,
            closures: HashMap::new(),
        };
        let layer = match types.of(unit.function) {
            Type::Function { layer, .. } | Type::Layer(layer) => layer,
            _ => panic!("a unit is a function"),
        };
        let places: Vec<Variable> = layer.places.values().copied().collect();
        let (result_of, parameters_of) = places.split_last().expect("a function has a result");
        assert_eq!(
            parameters_of.len(),
            parameters.len(),
            "the host declares each parameter of the unit"
        );
        for (variable, ty) in parameters_of.iter().zip(parameters) {
            at.bind(*variable, *ty, table);
        }
        at.bind(*result_of, result, table);
        at
    }

    /// This unit at the instance `mapping` makes of a function written at
    /// this one: each generic the function binds is what its variable is
    /// here.
    pub fn within<T>(&self, mapping: &[(Generic, Variable)], table: &mut T) -> Self
    where
        T: Table,
    {
        let mut at = self.clone();
        for (generic, variable) in mapping {
            let ty = self.ty(*variable, table);
            at.env.insert(*generic, ty);
        }
        at
    }

    /// Says that `variable` is `ty`: each generic in its type is what stands
    /// at its place in `ty`.
    fn bind<T>(&mut self, variable: Variable, ty: Ty, table: &T)
    where
        T: Table,
    {
        let layer = match self.types.of(variable) {
            Type::Generic { generic, .. } => {
                let bound = *self.env.entry(generic).or_insert(ty);
                assert_eq!(bound, ty, "a generic is one type at an instance");
                return;
            }
            Type::Layer(layer) | Type::Instance { layer, .. } | Type::Function { layer, .. } => {
                layer
            }
            Type::Never | Type::Error(_) => return,
        };
        let parts: Vec<Variable> = layer.places.values().copied().collect();
        match (&layer.constructor, table.kind(ty)) {
            (Kind::Reference(_), TyKind::Ref(_, target)) => {
                // A reference to a reference is the one reference it is in
                // the IR: what is under the inner one is under this one.
                let referent = referent_of(&layer);
                let is_stacked = matches!(
                    self.types.of(referent),
                    Type::Layer(Layer {
                        constructor: Kind::Reference(_),
                        ..
                    })
                );
                let under = if is_stacked { ty } else { *target };
                self.bind(referent, under, table);
            }
            (Kind::Tuple(_), TyKind::Tuple(items)) => {
                let items = items.to_vec();
                for (part, item) in parts.iter().zip(items) {
                    self.bind(*part, item, table);
                }
            }
            (Kind::Function(_), TyKind::Fn { params, ret, .. }) => {
                let (params, ret) = (params.to_vec(), *ret);
                let (result, taken) = parts.split_last().expect("a function has a result");
                for (part, param) in taken.iter().zip(params) {
                    self.bind(*part, param, table);
                }
                self.bind(*result, ret, table);
            }
            (Kind::Sequence(_), TyKind::Array(item, _) | TyKind::Slice(item))
            | (Kind::Closed(Closed::Option), TyKind::Option(item)) => {
                let item = *item;
                self.bind(parts[0], item, table);
            }
            (Kind::Closed(Closed::Result), TyKind::Result(ok, err)) => {
                let (ok, err) = (*ok, *err);
                self.bind(parts[0], ok, table);
                self.bind(parts[1], err, table);
            }
            _ => {}
        }
    }

    /// The MIR type of `variable` at this instance.
    ///
    /// # Panics
    /// `variable` is the error, or a generic this instance does not say:
    /// neither is in a unit that is lowered.
    pub fn ty<T>(&self, variable: Variable, table: &mut T) -> Ty
    where
        T: Table,
    {
        match self.types.of(variable) {
            Type::Never => table.intern(TyKind::Never),
            Type::Generic { generic, .. } => *self
                .env
                .get(&generic)
                .unwrap_or_else(|| panic!("the instance says what {generic:?} is")),
            Type::Layer(layer) => {
                let ty = self.layer(&layer, self.effect.clone(), table);
                self.holding(variable, ty, table)
            }
            Type::Instance { layer, .. } => {
                let ty = self.layer(&layer, self.effect.clone(), table);
                self.holding(variable, ty, table)
            }
            Type::Function { layer, bound, .. } => {
                let lambda = self.lambdas.of_type(self.types, variable);
                if !bound.is_empty() {
                    // A lambda of generics is a value at each signature it is
                    // used at.
                    let lambda = lambda.expect("a function of generics as a value is a lambda");
                    return *self.closures.get(&lambda.id).unwrap_or_else(|| {
                        panic!(
                            "the lambda {:?} is lowered before its value is read",
                            lambda.id
                        )
                    });
                }
                let ty = self.layer(&layer, self.effect.clone(), table);
                self.holding(variable, ty, table)
            }
            Type::Error(_) => panic!("no variable of a unit that is lowered is the error"),
        }
    }

    /// `ty`, the function type `variable` is, holding what the captures of
    /// the lambda it is of hold, where it is of one.
    fn holding<T>(&self, variable: Variable, ty: Ty, table: &mut T) -> Ty
    where
        T: Table,
    {
        let Some(lambda) = self.lambdas.of_type(self.types, variable) else {
            return ty;
        };
        let TyKind::Fn {
            params,
            ret,
            effect,
            lifetimes,
            calls,
            ..
        } = table.kind(ty).clone()
        else {
            return ty;
        };
        table.intern(TyKind::Fn {
            params,
            ret,
            effect,
            lifetimes,
            calls,
            holds: lambda.holds,
        })
    }

    /// The MIR type of the function `variable` is at this instance, which
    /// has the effect `effect`.
    pub fn function_ty<T>(&self, variable: Variable, effect: Effect, table: &mut T) -> Ty
    where
        T: Table,
    {
        match self.types.of(variable) {
            Type::Layer(layer) | Type::Instance { layer, .. } | Type::Function { layer, .. } => {
                self.layer(&layer, effect, table)
            }
            _ => panic!("what is called is a function"),
        }
    }

    /// The MIR type of `layer` at this instance; a function type has
    /// `effect`.
    fn layer<T>(&self, layer: &Layer, effect: Effect, table: &mut T) -> Ty
    where
        T: Table,
    {
        if let (Kind::Reference(_), Index::Reference(reference::Exclusive(is_exclusive))) =
            (&layer.constructor, &layer.index)
        {
            // The lifetime of a reference is the borrow checker's to find
            // again: the IR's reference is of its mutability and its target.
            let target = self.ty(referent_of(layer), table);
            return reference_to(*is_exclusive, target, table);
        }
        let parts: Vec<Ty> = layer
            .places
            .values()
            .map(|part| self.ty(*part, table))
            .collect();
        let kind = match (&layer.constructor, &layer.index) {
            (Kind::Scalar(scalar), _) => scalar_kind(*scalar),
            (Kind::Tuple(_), _) if parts.is_empty() => TyKind::Unit,
            (Kind::Tuple(_), _) => TyKind::Tuple(parts.into()),
            (Kind::Sequence(Sequence::Array(length)), _) => {
                let length = usize::try_from(*length).expect("an array's length is a usize");
                TyKind::Array(parts[0], LenTerm::Known(length))
            }
            (Kind::Sequence(Sequence::Slice), _) => TyKind::Slice(parts[0]),
            (Kind::Closed(Closed::Option), _) => TyKind::Option(parts[0]),
            (Kind::Closed(Closed::Result), _) => TyKind::Result(parts[0], parts[1]),
            (Kind::Function(_), _) => {
                let (ret, params) = parts.split_last().expect("a function has a result");
                TyKind::Fn {
                    params: params.into(),
                    ret: *ret,
                    effect: EffectTerm::Known(effect),
                    lifetimes: Lifetimes::default(),
                    calls: Calls::Many,
                    holds: Holds::Nothing,
                }
            }
            (other, _) => panic!("{other:?} is not lowered yet"),
        };
        table.intern(kind)
    }
}

/// `&target`, or `&mut target` where `is_exclusive`: where `target` is a
/// reference, the one reference of the least of the two mutabilities.
fn reference_to<T>(is_exclusive: bool, target: Ty, table: &mut T) -> Ty
where
    T: Table,
{
    let own = if is_exclusive {
        Mutability::Mut
    } else {
        Mutability::Shared
    };
    let kind = match table.kind(target) {
        TyKind::Ref(under, target) => {
            let least = match (own, *under) {
                (Mutability::Mut, Mutability::Mut) => Mutability::Mut,
                _ => Mutability::Shared,
            };
            TyKind::Ref(least, *target)
        }
        _ => TyKind::Ref(own, target),
    };
    table.intern(kind)
}

/// What the reference `layer` is to.
fn referent_of(layer: &Layer) -> Variable {
    layer.places[&Place::Reference(reference::Part::Referent)]
}

fn scalar_kind(scalar: Scalar) -> TyKind<Concrete> {
    match scalar {
        Scalar::Bool => TyKind::Bool,
        Scalar::Char => TyKind::Char,
        Scalar::I8 => TyKind::Int(IntTy::I8),
        Scalar::I16 => TyKind::Int(IntTy::I16),
        Scalar::I32 => TyKind::Int(IntTy::I32),
        Scalar::I64 => TyKind::Int(IntTy::I64),
        Scalar::U8 => TyKind::Int(IntTy::U8),
        Scalar::U16 => TyKind::Int(IntTy::U16),
        Scalar::U32 => TyKind::Int(IntTy::U32),
        Scalar::U64 => TyKind::Int(IntTy::U64),
        Scalar::Usize => TyKind::Int(IntTy::Usize),
        Scalar::F32 => TyKind::Float(FloatTy::F32),
        Scalar::F64 => TyKind::Float(FloatTy::F64),
        Scalar::Str => TyKind::Str,
        Scalar::String => TyKind::String,
    }
}
