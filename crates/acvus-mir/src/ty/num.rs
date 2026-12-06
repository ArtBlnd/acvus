use super::kind::TyKind;
use super::Phase;

/// The width and signedness of an integer type: `i8` to `i64`, `u8` to
/// `u64`, and `usize` (operators §1).
///
/// `usize` is an integer type of its own, whose width the host gives. What
/// is reasoned of its values here is reasoned at the widest a host gives, 64
/// bits: a range that holds there holds at every host.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum IntTy {
    I8,
    I16,
    I32,
    I64,
    U8,
    U16,
    U32,
    U64,
    Usize,
}

impl IntTy {
    pub const ALL: [IntTy; 9] = [
        IntTy::I8,
        IntTy::I16,
        IntTy::I32,
        IntTy::I64,
        IntTy::U8,
        IntTy::U16,
        IntTy::U32,
        IntTy::U64,
        IntTy::Usize,
    ];

    pub fn bits(self) -> u32 {
        match self {
            IntTy::I8 | IntTy::U8 => 8,
            IntTy::I16 | IntTy::U16 => 16,
            IntTy::I32 | IntTy::U32 => 32,
            IntTy::I64 | IntTy::U64 | IntTy::Usize => 64,
        }
    }

    pub fn bytes(self) -> usize {
        self.bits() as usize / 8
    }

    pub fn signed(self) -> bool {
        matches!(self, IntTy::I8 | IntTy::I16 | IntTy::I32 | IntTy::I64)
    }

    pub fn name(self) -> &'static str {
        match self {
            IntTy::I8 => "i8",
            IntTy::I16 => "i16",
            IntTy::I32 => "i32",
            IntTy::I64 => "i64",
            IntTy::U8 => "u8",
            IntTy::U16 => "u16",
            IntTy::U32 => "u32",
            IntTy::U64 => "u64",
            IntTy::Usize => "usize",
        }
    }

    pub fn min(self) -> i128 {
        if self.signed() {
            -(1i128 << (self.bits() - 1))
        } else {
            0
        }
    }

    pub fn max(self) -> i128 {
        if self.signed() {
            (1i128 << (self.bits() - 1)) - 1
        } else {
            (1i128 << self.bits()) - 1
        }
    }

    /// Whether `value` is representable in this type.
    pub fn holds(self, value: i128) -> bool {
        (self.min()..=self.max()).contains(&value)
    }

    /// The value the low `bits()` of `bits` spell, sign- or zero-extended
    /// to `i128`.
    pub fn read(self, bits: u64) -> i128 {
        match self {
            IntTy::I8 => bits as u8 as i8 as i128,
            IntTy::I16 => bits as u16 as i16 as i128,
            IntTy::I32 => bits as u32 as i32 as i128,
            IntTy::I64 => bits as i64 as i128,
            IntTy::U8 => bits as u8 as i128,
            IntTy::U16 => bits as u16 as i128,
            IntTy::U32 => bits as u32 as i128,
            IntTy::U64 | IntTy::Usize => bits as i128,
        }
    }
}

impl From<acvus_ast::IntWidth> for IntTy {
    fn from(width: acvus_ast::IntWidth) -> IntTy {
        match width {
            acvus_ast::IntWidth::I8 => IntTy::I8,
            acvus_ast::IntWidth::I16 => IntTy::I16,
            acvus_ast::IntWidth::I32 => IntTy::I32,
            acvus_ast::IntWidth::I64 => IntTy::I64,
            acvus_ast::IntWidth::U8 => IntTy::U8,
            acvus_ast::IntWidth::U16 => IntTy::U16,
            acvus_ast::IntWidth::U32 => IntTy::U32,
            acvus_ast::IntWidth::U64 => IntTy::U64,
        }
    }
}

/// The width of a float type: `f32` or `f64`, each IEEE's (operators §1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum FloatTy {
    F32,
    F64,
}

impl FloatTy {
    pub const ALL: [FloatTy; 2] = [FloatTy::F32, FloatTy::F64];

    pub fn name(self) -> &'static str {
        match self {
            FloatTy::F32 => "f32",
            FloatTy::F64 => "f64",
        }
    }

    /// `x`, an `f64`, as the nearest value of this type, held as an `f64`:
    /// every `f32` is one.
    pub fn round(self, x: f64) -> f64 {
        match self {
            FloatTy::F32 => f64::from(x as f32),
            FloatTy::F64 => x,
        }
    }

    /// `n` as the nearest value of this type, held as an `f64`, rounded once:
    /// Rust's `n as f32` and `n as f64`.
    pub fn of_int(self, n: i128) -> f64 {
        match self {
            FloatTy::F32 => f64::from(n as f32),
            FloatTy::F64 => n as f64,
        }
    }
}

/// The type an `as` cast names, at either end of it (operators §5).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CastTy {
    Int(IntTy),
    Float(FloatTy),
    Char,
    Bool,
}

impl CastTy {
    pub const NAMES: &'static str = "i8, i16, i32, i64, u8, u16, u32, u64, usize, f32, f64, char or bool";

    pub fn of_name(name: &str) -> Option<CastTy> {
        match name {
            "char" => Some(CastTy::Char),
            "bool" => Some(CastTy::Bool),
            _ => IntTy::ALL
                .into_iter()
                .find(|k| k.name() == name)
                .map(CastTy::Int)
                .or_else(|| FloatTy::ALL.into_iter().find(|k| k.name() == name).map(CastTy::Float)),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            CastTy::Int(k) => k.name(),
            CastTy::Float(k) => k.name(),
            CastTy::Char => "char",
            CastTy::Bool => "bool",
        }
    }

    pub fn of_kind<V: Phase>(kind: &TyKind<V>) -> Option<CastTy> {
        match kind {
            TyKind::Int(k) => Some(CastTy::Int(*k)),
            TyKind::Float(k) => Some(CastTy::Float(*k)),
            TyKind::Char => Some(CastTy::Char),
            TyKind::Bool => Some(CastTy::Bool),
            _ => None,
        }
    }

    /// The numeric type whose word this type's word is. A `char` is a
    /// Unicode scalar value, which is its `u32`, and every cast Rust admits
    /// at either end of a `char` has the value of the same cast through
    /// `u32`. A `bool` is `0` or `1`, which is its `u8`.
    pub fn word(self) -> WordTy {
        match self {
            CastTy::Int(k) => WordTy::Int(k),
            CastTy::Float(k) => WordTy::Float(k),
            CastTy::Char => WordTy::Int(IntTy::U32),
            CastTy::Bool => WordTy::Int(IntTy::U8),
        }
    }

    /// Whether `self as to` is a cast Rust admits: every pair of numbers,
    /// a `char` or a `bool` to any integer, `u8` to `char`, and nothing to
    /// `bool`.
    pub fn admits(self, to: CastTy) -> bool {
        match (self, to) {
            (_, CastTy::Bool) => false,
            (_, CastTy::Char) => self == CastTy::Int(IntTy::U8),
            (CastTy::Char | CastTy::Bool, CastTy::Float(_)) => false,
            (CastTy::Char | CastTy::Bool, CastTy::Int(_)) | (CastTy::Int(_) | CastTy::Float(_), _) => true,
        }
    }
}

impl<V: Phase> From<CastTy> for TyKind<V> {
    fn from(cast: CastTy) -> TyKind<V> {
        match cast {
            CastTy::Int(k) => TyKind::Int(k),
            CastTy::Float(k) => TyKind::Float(k),
            CastTy::Char => TyKind::Char,
            CastTy::Bool => TyKind::Bool,
        }
    }
}

/// The type a word is read and written at: the integer types and the float
/// types. A `char` has no word of its own (`CastTy::word`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum WordTy {
    Int(IntTy),
    Float(FloatTy),
}
