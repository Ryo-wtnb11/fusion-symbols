//! Closed-form CU(1) coefficients.

use super::HalfInt;
use crate::category::{BraidingStyle, EnumerationError, FusionCategory, FusionStyle, RBlock};
use crate::exact::SignedSqrtRational;
use malachite_base::num::basic::traits::One;
use malachite_q::Rational;

/// An irrep of `CU(1)`, TensorKitSectors' `CU1Irrep(j, s)`, stored as
/// `twice_charge = 2j` and `s`.
///
/// Valid labels (`cu1irrep.jl` constructor): `(0, 0)` = `0+`, `(0, 1)` =
/// `0-`, and `(j, 2)` for `j > 0`. Fields are private so only those exist.
/// `Ord` is TensorKitSectors' `isless`: by charge, then `0+` before `0-`.
/// `Display` is `(j, s)`: `(0, 0)`, `(0, 1)`, `(1/2, 2)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CU1Irrep {
    twice_charge: u32,
    s: u8,
}

/// An invalid label or fusion label overflow.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum CU1Error {
    /// `(twice_charge, s)` is not a `CU1Irrep`: `s` must be `0` or `1` for
    /// `twice_charge == 0` and `2` otherwise (`cu1irrep.jl` constructor).
    InvalidLabel {
        /// The requested twice charge.
        twice_charge: u32,
        /// The requested `s`.
        s: u8,
    },
    /// A fusion channel `2(j + k)` of [`CU1::fusion`] above `u32::MAX`.
    LabelOverflow {
        /// The exact twice charge.
        twice_charge: u64,
    },
}

impl std::fmt::Display for CU1Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            CU1Error::InvalidLabel { twice_charge, s } => write!(
                f,
                "not a CU(1) irrep: twice_charge {twice_charge}, s {s} (s ∈ {{0, 1}} for charge 0, s = 2 otherwise)"
            ),
            CU1Error::LabelOverflow { twice_charge } => write!(
                f,
                "CU(1) twice charge {twice_charge} exceeds u32::MAX"
            ),
        }
    }
}

impl std::error::Error for CU1Error {}

impl std::fmt::Display for CU1Irrep {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "({}, {})", self.charge(), self.s)
    }
}

impl CU1Irrep {
    /// The unit `0+`, TensorKitSectors `CU1Irrep(0, 0)`.
    const VACUUM: Self = Self {
        twice_charge: 0,
        s: 0,
    };
    /// The pseudoscalar `0-`, TensorKitSectors `CU1Irrep(0, 1)`.
    const PSEUDOSCALAR: Self = Self {
        twice_charge: 0,
        s: 1,
    };

    /// TensorKitSectors `CU1Irrep(j, s)` with half-integer charge `j`.
    ///
    /// # Errors
    ///
    /// [`CU1Error::InvalidLabel`] for an `s` the charge does not admit.
    pub fn new(j: HalfInt, s: u8) -> Result<Self, CU1Error> {
        let twice_charge = j.doubled();
        let valid = if twice_charge == 0 { s <= 1 } else { s == 2 };
        if valid {
            Ok(Self { twice_charge, s })
        } else {
            Err(CU1Error::InvalidLabel { twice_charge, s })
        }
    }

    /// TensorKitSectors `CU1Irrep(j)` with its default `s`: `0+` for
    /// `twice_charge == 0`, the two-dimensional irrep otherwise. Infallible:
    /// every `u32` is a label with that `s`.
    const fn from_twice_charge(twice_charge: u32) -> Self {
        Self {
            twice_charge,
            s: if twice_charge == 0 { 0 } else { 2 },
        }
    }

    fn from_exact(twice_charge: u64) -> Result<Self, CU1Error> {
        match u32::try_from(twice_charge) {
            Ok(q) => Ok(Self::from_twice_charge(q)),
            Err(_) => Err(CU1Error::LabelOverflow { twice_charge }),
        }
    }

    /// The half-integer charge `j`.
    pub const fn charge(self) -> HalfInt {
        HalfInt::from_doubled(self.twice_charge)
    }

    /// TensorKitSectors' `s`: `0` for `0+`, `1` for `0-`, `2` for `j > 0`.
    pub const fn s(self) -> u8 {
        self.s
    }
}

/// Allocation-free iterator over the fusion channels of two `CU(1)` irreps
/// (see [`CU1::fusion`]).
#[derive(Clone, Debug)]
pub struct CU1Fusion(std::iter::Take<std::array::IntoIter<CU1Irrep, 3>>);

impl Iterator for CU1Fusion {
    type Item = (CU1Irrep, u32);

    fn next(&mut self) -> Option<(CU1Irrep, u32)> {
        self.0.next().map(|c| (c, 1))
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.0.size_hint()
    }
}

impl DoubleEndedIterator for CU1Fusion {
    fn next_back(&mut self) -> Option<(CU1Irrep, u32)> {
        self.0.next_back().map(|c| (c, 1))
    }
}

impl ExactSizeIterator for CU1Fusion {}

/// Closed-form CU(1) = U(1) ⋊ C = O(2).
///
/// Every value follows TensorKitSectors.jl 0.3.9 (git `67d342a1`)
/// `src/irreps/cu1irrep.jl` (`CU1Irrep`: constructor, `dual`, `⊗`, `dim`,
/// `Nsymbol`, `Fsymbol`, `Rsymbol`, `frobenius_schur_phase`), with the generic
/// `src/sectors.jl:twist_from_Rsymbol` for the twist, which `CU1Irrep` does
/// not override. Never "simplify" a sign or branch of [`CU1::f_symbol`]
/// without rereading `cu1irrep.jl:Fsymbol`: the gauge is in its branch order.
///
/// The irreps are `0+` (the unit), `0-` (the pseudoscalar, charge
/// conjugation acting by `-1`) and, for each half-integer `j > 0`, a
/// two-dimensional irrep. Fusion is multiplicity free; every irrep is
/// self-dual; the braiding is bosonic (twist `1`) with
/// `R^{ab}_{0-} = -1` for charged `a`, `b`; the Frobenius–Schur phase is `1`.
///
/// Scalars are `f64`, as TensorKitSectors' `fusionscalartype` and
/// `braidingscalartype` (`Float64`). F and R are the recouplings of
/// TensorKitSectors' `CU1Irrep` fusion tensors (`tests/cu1_values.rs`
/// contracts them densely).
/// One deliberate signed-zero difference: TensorKitSectors' `Rsymbol` returns
/// `-0.0` for an inadmissible `R^{ab}_{0-}` with charged `a` (it negates the
/// zero `N`); here every inadmissible symbol is `+0.0`, as in the other
/// families of this crate.
///
/// Label domain: `twice_charge = 2j` is any `u32`. A consumer with a narrower
/// label encoding validates its own bound.
///
/// Every validated CU(1) label belongs to this category.
///
/// Enumeration (frozen): `0+, 0−`, then the two-dimensional irreps by
/// increasing `twice_charge`; `(twice_charge, 2)` has index
/// `twice_charge + 1`. The count is infinite; indices past
/// `u32::MAX + 1` are [`EnumerationError::Overflow`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CU1;

// N(a, b, c) ∈ {0, 1}; the charge sum is compared in `u64`.
fn n(a: &CU1Irrep, b: &CU1Irrep, c: &CU1Irrep) -> u32 {
    let admissible = match c.s {
        // `(a.s == b.s == 2) | (a.s == b.s)` is `a.s == b.s`.
        0 => a.twice_charge == b.twice_charge && a.s == b.s,
        1 => a.twice_charge == b.twice_charge && ((a.s == 2 && b.s == 2) || a.s != b.s),
        _ => {
            u64::from(c.twice_charge) == u64::from(a.twice_charge) + u64::from(b.twice_charge)
                || c.twice_charge == a.twice_charge.abs_diff(b.twice_charge)
        }
    };
    u32::from(admissible)
}

/// A CU(1) F value: `0`, `±1`, `±1/2` or `±√2/2` (`±√(1/2)`).
#[derive(Clone, Copy)]
enum Exact {
    Zero,
    One(bool),
    Half(bool),
    Root(bool),
}

impl Exact {
    fn value(self) -> SignedSqrtRational {
        let (negative, radicand) = match self {
            Self::Zero => return SignedSqrtRational::zero(),
            Self::One(n) => (n, Rational::ONE),
            Self::Half(n) => (n, Rational::from_signeds(1, 4)),
            Self::Root(n) => (n, Rational::from_signeds(1, 2)),
        };
        let s = if negative {
            -Rational::ONE
        } else {
            Rational::ONE
        };
        SignedSqrtRational::from_prefactor_radical(s, radicand)
    }

    /// `(negative, k)` with `|value| = 2^(-k/2)`; `None` for zero.
    fn sign_and_exponent(self) -> Option<(bool, i32)> {
        match self {
            Self::Zero => None,
            Self::One(n) => Some((n, 0)),
            Self::Root(n) => Some((n, 1)),
            Self::Half(n) => Some((n, 2)),
        }
    }
}

/// `±2^(h/2)` correctly rounded, `+0.0` for `None`: a power of two, or the
/// rounded `√2` scaled by one (exact, as `|h|` is small).
fn round_signed_sqrt_pow2(value: Option<(bool, i32)>) -> f64 {
    let Some((negative, h)) = value else {
        return 0.0;
    };
    let scale = 2f64.powi(h.div_euclid(2));
    let magnitude = if h.rem_euclid(2) == 1 {
        std::f64::consts::SQRT_2 * scale
    } else {
        scale
    };
    if negative {
        -magnitude
    } else {
        magnitude
    }
}

/// The exact F-symbol `F^{abc}_d[e, f]` as a radical, for the exact
/// composition route; the scalar queries round [`f_entry`] directly.
pub(crate) fn exact_f(
    a: &CU1Irrep,
    b: &CU1Irrep,
    c: &CU1Irrep,
    d: &CU1Irrep,
    e: &CU1Irrep,
    f: &CU1Irrep,
) -> SignedSqrtRational {
    f_entry(a, b, c, d, e, f).value()
}

/// The F-symbol `F^{abc}_d[e, f]`, the one authority of the CU(1) F, A and
/// B values; `0` when a vertex is inadmissible.
///
/// `cu1irrep.jl:Fsymbol`, branch for branch: `1` when `a`, `b` or `c` is
/// `0+` or two of them are `0-`; `±1` when one is `0-`; then entries `±1`,
/// `±1/2`, `±√2/2` or `0` for charged `a`, `b`, `c`.
fn f_entry(
    a: &CU1Irrep,
    b: &CU1Irrep,
    c: &CU1Irrep,
    d: &CU1Irrep,
    e: &CU1Irrep,
    f: &CU1Irrep,
) -> Exact {
    if [(a, b, e), (e, c, d), (b, c, f), (a, f, d)]
        .iter()
        .any(|&(a, b, c)| n(a, b, c) == 0)
    {
        return Exact::Zero;
    }
    let (a, b, c, d, e, f) = (*a, *b, *c, *d, *e, *f);
    let (op, om) = (CU1Irrep::VACUUM, CU1Irrep::PSEUDOSCALAR);
    let q = |x: CU1Irrep| i64::from(x.twice_charge);
    if a == op || b == op || c == op {
        return Exact::One(false);
    }
    // `(a == b == om) || (a == c == om) || (b == c == om)`.
    if [a, b, c].iter().filter(|&&x| x == om).count() >= 2 {
        return Exact::One(false);
    }
    let sign = Exact::One;
    if a == om {
        return sign(q(d) != 0 && q(d) == q(c) - q(b));
    }
    if b == om {
        return sign(q(d) == (q(a) - q(c)).abs());
    }
    if c == om {
        return sign(q(d) == q(a) - q(b));
    }
    // From here on a, b, c are charged. `T(sqrt(2) / 2)` in TensorKitSectors.
    let s = Exact::Root(false);
    let m = Exact::Root(true);
    if a == b && b == c {
        return if d == a {
            if q(e) == 0 {
                if q(f) == 0 {
                    if f.s == 1 {
                        Exact::Half(true)
                    } else {
                        Exact::Half(false)
                    }
                } else if e.s == 1 {
                    m
                } else {
                    s
                }
            } else if q(f) == 0 {
                s
            } else {
                Exact::Zero
            }
        } else {
            Exact::One(false)
        };
    }
    if a == b {
        return if d == c {
            if q(f) == q(b) + q(c) && e.s == 1 {
                m
            } else {
                s
            }
        } else {
            Exact::One(false)
        };
    }
    if b == c {
        return if d == a {
            if q(e) != q(a) + q(b) && f.s == 1 {
                m
            } else {
                s
            }
        } else {
            Exact::One(false)
        };
    }
    if a == c {
        return if d == b {
            if q(e) == q(f) {
                Exact::Zero
            } else {
                Exact::One(false)
            }
        } else {
            sign(d.s == 1)
        };
    }
    sign(d == om && q(b) == q(a) + q(c))
}

/// `A^{ab}_c` (`is_b = false`) or `B^{ab}_c`: `√(d_a d_b/d_c)` times the F of
/// the unit-leg sextet, `±2^(h/2)` rounded once; `0 × 0` when absent.
fn ab_symbol(is_b: bool, a: &CU1Irrep, b: &CU1Irrep, c: &CU1Irrep) -> RBlock<f64> {
    if n(a, b, c) == 0 {
        return RBlock::zeros(0);
    }
    let f = ab_f(is_b, a, b, c).sign_and_exponent();
    RBlock::one(round_signed_sqrt_pow2(
        f.map(|(negative, k)| (negative, ab_log2_ratio(a, b, c) - k)),
    ))
}

/// The F entry of [`ab_symbol`]'s unit-leg sextet.
fn ab_f(is_b: bool, a: &CU1Irrep, b: &CU1Irrep, c: &CU1Irrep) -> Exact {
    let one = CU1Irrep::VACUUM;
    if is_b {
        f_entry(a, b, b, a, c, &one)
    } else {
        f_entry(a, a, b, b, &one, c)
    }
}

/// `log2(d_a d_b / d_c)`, every dimension being `1` or `2`.
fn ab_log2_ratio(a: &CU1Irrep, b: &CU1Irrep, c: &CU1Irrep) -> i32 {
    let l = |x: &CU1Irrep| i32::from(x.twice_charge != 0);
    l(a) + l(b) - l(c)
}

/// The exact value of an admissible [`ab_symbol`].
fn ab_exact(is_b: bool, a: &CU1Irrep, b: &CU1Irrep, c: &CU1Irrep) -> SignedSqrtRational {
    let f = ab_f(is_b, a, b, c).value();
    let d = |x: &CU1Irrep| if x.twice_charge == 0 { 1 } else { 2 };
    let ratio = Rational::from_signeds(d(a) * d(b), d(c));
    SignedSqrtRational::from_prefactor_radical(Rational::from(f.sign()), f.radicand() * ratio)
}

/// The CU(1) leaf word `(twice_charge << 2) | s`, widened before the shift:
/// injective, as `s ∈ {0, 1}` at charge 0 and `s = 2` when charged.
fn leaf_word(x: &CU1Irrep) -> i64 {
    (i64::from(x.twice_charge) << 2) | i64::from(x.s)
}

impl FusionCategory for CU1 {
    type Object = CU1Irrep;
    type Scalar = f64;
    type FSymbol = f64;
    type RSymbol = f64;
    type Fusion<'a> = CU1Fusion;
    type Error = CU1Error;
    fn fusion_style(&self) -> FusionStyle {
        FusionStyle::Simple
    }
    fn braiding_style(&self) -> BraidingStyle {
        BraidingStyle::Bosonic
    }
    fn unit(&self) -> CU1Irrep {
        CU1Irrep::VACUUM
    }
    fn contains(&self, a: &CU1Irrep) -> bool {
        CU1Irrep::new(a.charge(), a.s).is_ok()
    }
    fn dual(&self, a: &CU1Irrep) -> CU1Irrep {
        *a
    }
    fn dim(&self, a: &CU1Irrep) -> f64 {
        if a.twice_charge == 0 {
            1.0
        } else {
            2.0
        }
    }
    fn frobenius_schur_phase(&self, _a: &CU1Irrep) -> Result<f64, CU1Error> {
        Ok(1.0)
    }
    fn frobenius_schur_indicator(&self, _a: &CU1Irrep) -> f64 {
        1.0
    }
    fn twist(&self, _a: &CU1Irrep) -> Result<f64, CU1Error> {
        Ok(1.0)
    }
    /// Fusion channels of `a ⊗ b`, each with multiplicity one, in
    /// TensorKitSectors' `CU1IrrepProdIterator` order: `0± ⊗ 0± = 0+` or `0-`
    /// (s added mod 2); `0± ⊗ j = j`; `j ⊗ j = 0+ ⊕ 0- ⊕ 2j`; otherwise
    /// `|j - k| ⊕ (j + k)`.
    ///
    /// # Errors
    ///
    /// [`CU1Error::LabelOverflow`] when `2(j + k)` exceeds
    /// `u32::MAX`.
    fn fusion(&self, a: &CU1Irrep, b: &CU1Irrep) -> Result<CU1Fusion, CU1Error> {
        let (a, b) = (*a, *b);
        let mut channels = [CU1Irrep::VACUUM; 3];
        let len = if a.twice_charge == 0 && b.twice_charge == 0 {
            channels[0] = CU1Irrep {
                twice_charge: 0,
                s: a.s ^ b.s,
            };
            1
        } else if a.twice_charge == 0 {
            channels[0] = b;
            1
        } else if b.twice_charge == 0 {
            channels[0] = a;
            1
        } else {
            let sum = CU1Irrep::from_exact(u64::from(a.twice_charge) + u64::from(b.twice_charge))?;
            if a == b {
                channels = [CU1Irrep::VACUUM, CU1Irrep::PSEUDOSCALAR, sum];
                3
            } else {
                // `|j - k| > 0` and below `j + k`, so it is a charged label.
                channels[0] = CU1Irrep {
                    twice_charge: a.twice_charge.abs_diff(b.twice_charge),
                    s: 2,
                };
                channels[1] = sum;
                2
            }
        };
        Ok(CU1Fusion(channels.into_iter().take(len)))
    }
    /// `false`: the two-dimensional irreps make some admissible F differ from
    /// `1` (`F^{jjj}_j[0+, 0+] = 1/2`).
    fn has_trivial_associator_gauge(&self) -> bool {
        false
    }
    /// `true`: `0+` is self-dual, `0+ ⊗ a = a ⊗ 0+ = a` (multiplicity free),
    /// and [`CU1::f_symbol`] returns exactly `1` for every admissible F with
    /// `a`, `b` or `c` equal to `0+` (`cu1irrep.jl:Fsymbol`'s first branch).
    fn has_canonical_unit(&self) -> bool {
        true
    }
    /// Fusion multiplicity `N^{ab}_c ∈ {0, 1}` (`cu1irrep.jl:Nsymbol`), exact for
    /// every label triple: the charge sum is compared in `u64`, so a fusion that
    /// [`CU1::fusion`] cannot represent still has `N = 0` here.
    fn nsymbol(&self, a: &CU1Irrep, b: &CU1Irrep, c: &CU1Irrep) -> Result<u32, CU1Error> {
        Ok(n(a, b, c))
    }
    #[doc(hidden)]
    fn __fusion_symbols_label_nsymbol(
        &self,
        a: &CU1Irrep,
        b: &CU1Irrep,
        c: &CU1Irrep,
        _: crate::category::sealed::Validated,
    ) -> Option<u32> {
        Some(n(a, b, c))
    }

    /// F-symbol `F^{abc}_d[e, f]`; exact `0.0` when a vertex is inadmissible.
    ///
    /// `cu1irrep.jl:Fsymbol`, branch for branch: `1` when `a`, `b` or `c` is
    /// `0+` or two of them are `0-`; `±1` when one is `0-`; then entries `±1`,
    /// `±1/2`, `±√2/2` or `0` for charged `a`, `b`, `c`.
    fn f_symbol(
        &self,
        a: &CU1Irrep,
        b: &CU1Irrep,
        c: &CU1Irrep,
        d: &CU1Irrep,
        e: &CU1Irrep,
        f: &CU1Irrep,
    ) -> Result<f64, CU1Error> {
        Ok(round_signed_sqrt_pow2(
            f_entry(a, b, c, d, e, f)
                .sign_and_exponent()
                .map(|(n, k)| (n, -k)),
        ))
    }

    /// `A^{ab}_c = √(d_a d_b/d_c)·F^{a a b}_b[0+, c]` (every irrep is
    /// self-dual with `κ = 1`), formed exactly and rounded once.
    fn a_symbol(&self, a: &CU1Irrep, b: &CU1Irrep, c: &CU1Irrep) -> Result<RBlock<f64>, CU1Error> {
        Ok(ab_symbol(false, a, b, c))
    }

    /// `B^{ab}_c = √(d_a d_b/d_c)·F^{a b b}_a[c, 0+]`, formed exactly and
    /// rounded once.
    fn b_symbol(&self, a: &CU1Irrep, b: &CU1Irrep, c: &CU1Irrep) -> Result<RBlock<f64>, CU1Error> {
        Ok(ab_symbol(true, a, b, c))
    }

    /// R-symbol `R^{ab}_c`: `-1.0` when admissible with `c = 0-` and `a`
    /// charged, `1.0` otherwise when admissible, exact `0.0` when not
    /// (`cu1irrep.jl:Rsymbol`).
    fn r_symbol(&self, a: &CU1Irrep, b: &CU1Irrep, c: &CU1Irrep) -> Result<f64, CU1Error> {
        if n(a, b, c) == 0 {
            return Ok(0.0);
        }
        Ok(if c.s == 1 && a.twice_charge > 0 {
            -1.0
        } else {
            1.0
        })
    }

    fn object_count(&self) -> Result<Option<u64>, EnumerationError> {
        Ok(None)
    }
    fn object_at(&self, index: u64) -> Result<CU1Irrep, EnumerationError> {
        match index {
            0 => Ok(CU1Irrep::VACUUM),
            1 => Ok(CU1Irrep::PSEUDOSCALAR),
            _ => u32::try_from(index - 1)
                .map(CU1Irrep::from_twice_charge)
                .map_err(|_| EnumerationError::Overflow),
        }
    }
    fn object_index(&self, a: &CU1Irrep) -> Result<u64, EnumerationError> {
        assert!(self.contains(a), "foreign CU(1) object");
        Ok(match a.twice_charge {
            0 => u64::from(a.s),
            q => u64::from(q) + 1,
        })
    }
    /// F, A and B are exact Radical leaves; R is `±1` or absent.
    #[doc(hidden)]
    fn __fusion_symbols_exact_symbol(
        &self,
        op: crate::category::sealed::ExactOp<'_, '_, CU1Irrep>,
        _: crate::category::sealed::Validated,
    ) -> Result<crate::category::sealed::ExactAnswer, CU1Error> {
        use crate::category::sealed::{
            ExactAnswer, ExactOp, LeafLabel, LeafRef, Query, SymbolKind, Unit, View, LEAF_CU1,
        };
        use crate::exact::radical::RadicalBlock;
        use std::sync::Arc;
        match op {
            ExactOp::Class(SymbolKind::R) | ExactOp::Describe(Query::R(_), _) => {
                crate::category::unit_symbol(self, op)
            }
            ExactOp::Class(_) => Ok(ExactAnswer::RadicalClass { leaves: 1 }),
            ExactOp::Describe(q, buf) => {
                buf.0.push(match q {
                    Query::F(x) => LeafRef::new(
                        LEAF_CU1,
                        crate::lie::RootSystem::A(1),
                        x.map(|x| LeafLabel::inline(leaf_word(x))),
                    ),
                    Query::R(x) | Query::A(x) | Query::B(x) => LeafRef::new(
                        LEAF_CU1,
                        crate::lie::RootSystem::A(1),
                        x.map(|x| LeafLabel::inline(leaf_word(x))),
                    ),
                });
                Ok(ExactAnswer::Unit(Unit::PlusOne))
            }
            ExactOp::Fetch(q, buf) => {
                match q {
                    Query::F([a, b, c, d, e, f]) => buf.f.push(Arc::new(
                        RadicalBlock::from_signed_sqrt(&exact_f(a, b, c, d, e, f)),
                    )),
                    Query::A([a, b, c]) => {
                        buf.r2
                            .push(Arc::new(RadicalBlock::from_signed_sqrt(&ab_exact(
                                false, a, b, c,
                            ))))
                    }
                    Query::B([a, b, c]) => {
                        buf.r2
                            .push(Arc::new(RadicalBlock::from_signed_sqrt(&ab_exact(
                                true, a, b, c,
                            ))))
                    }
                    Query::R(_) => unreachable!("CU(1) R is unit-class"),
                }
                Ok(ExactAnswer::Done)
            }
            ExactOp::View(q, out) => {
                *out = Some(match q {
                    // An absent channel keeps its vertex multiplicities as axes.
                    Query::F([a, b, c, d, e, f]) => {
                        let dims = [(a, b, e), (e, c, d), (b, c, f), (a, f, d)]
                            .map(|(x, y, z)| n(x, y, z) as usize);
                        View::F(if dims.contains(&0) {
                            crate::category::FBlock::zeros(dims)
                        } else {
                            crate::category::FBlock::one(self.f_symbol(a, b, c, d, e, f)?)
                        })
                    }
                    Query::R(_) => unreachable!("CU(1) R is unit-class"),
                    Query::A([a, b, c]) => View::R(self.a_symbol(a, b, c)?),
                    Query::B([a, b, c]) => View::R(self.b_symbol(a, b, c)?),
                });
                Ok(ExactAnswer::Done)
            }
        }
    }
    #[doc(hidden)]
    fn __fusion_symbols_exact_dim(
        &self,
        a: &Self::Object,
        d: &mut crate::category::sealed::DimAcc,
        _: crate::category::sealed::Validated,
    ) -> bool {
        crate::category::small_dim(self, a, d)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn j(twice_charge: u32) -> CU1Irrep {
        CU1Irrep::new(
            HalfInt::from_doubled(twice_charge),
            if twice_charge == 0 { 0 } else { 2 },
        )
        .unwrap()
    }

    const OP: CU1Irrep = CU1Irrep::VACUUM;
    const OM: CU1Irrep = CU1Irrep::PSEUDOSCALAR;

    fn labels() -> Vec<CU1Irrep> {
        [OP, OM].into_iter().chain((1..=5).map(j)).collect()
    }

    #[test]
    fn constructor_admits_exactly_the_charge_and_s_domain() {
        for n in [0, 1, 3, u32::MAX] {
            let charge = HalfInt::from_doubled(n);
            for s in 0..=u8::MAX {
                if (n == 0 && s <= 1) || (n > 0 && s == 2) {
                    let label = CU1Irrep::new(charge, s).unwrap();
                    assert_eq!(
                        (label.charge(), label.twice_charge, label.s()),
                        (charge, n, s)
                    );
                } else {
                    assert!(matches!(
                        CU1Irrep::new(charge, s),
                        Err(CU1Error::InvalidLabel { twice_charge, s: got })
                            if twice_charge == n && got == s
                    ));
                }
            }
        }
        assert_eq!(CU1Irrep::new(HalfInt::new(0, 1).unwrap(), 0), Ok(OP));
        assert_eq!(CU1Irrep::new(HalfInt::new(0, 1).unwrap(), 1), Ok(OM));
    }

    #[test]
    fn order_is_tensorkitsectors_isless() {
        let mut shuffled = vec![j(2), OM, j(1), OP, j(5)];
        shuffled.sort();
        assert_eq!(shuffled, vec![OP, OM, j(1), j(2), j(5)]);
    }

    #[test]
    fn fusion_overflow_is_a_typed_error_and_nsymbol_stays_exact() {
        let max = j(u32::MAX);
        let half = j(u32::MAX / 2);
        let over = j(u32::MAX / 2 + 1);
        // The largest representable channels are labels.
        let channels: Vec<_> = CU1.fusion(&half, &over).unwrap().collect();
        assert_eq!(channels, vec![(j(1), 1), (max, 1)]);
        let channels: Vec<_> = CU1.fusion(&j(1), &j(u32::MAX - 1)).unwrap().collect();
        assert_eq!(channels, vec![(j(u32::MAX - 2), 1), (max, 1)]);
        // One past u32::MAX is the typed error.
        for (a, b, sum) in [
            (j(1), max, u64::from(u32::MAX) + 1),
            (over, over, u64::from(u32::MAX) + 1),
            (max, max, 2 * u64::from(u32::MAX)),
        ] {
            assert_eq!(
                CU1.fusion(&a, &b).map(|_| ()),
                Err(CU1Error::LabelOverflow { twice_charge: sum })
            );
        }
        // The difference channels exist although the sum does not.
        assert_eq!(CU1.nsymbol(&max, &j(1), &j(u32::MAX - 1)).unwrap(), 1);
        assert_eq!(CU1.nsymbol(&max, &max, &OP).unwrap(), 1);
        assert_eq!(CU1.nsymbol(&max, &max, &OM).unwrap(), 1);
        assert_eq!(CU1.nsymbol(&max, &max, &max).unwrap(), 0);
        assert_eq!(CU1.r_symbol(&max, &max, &OM).unwrap(), -1.0);
    }

    #[test]
    fn nsymbol_agrees_with_fusion() {
        for a in labels() {
            for b in labels() {
                let channels: Vec<_> = CU1.fusion(&a, &b).unwrap().map(|(c, _)| c).collect();
                assert_eq!(CU1.fusion(&a, &b).unwrap().len(), channels.len());
                for c in labels() {
                    assert_eq!(CU1.nsymbol(&a, &b, &c).unwrap() == 1, channels.contains(&c));
                }
                let dims: f64 = channels.iter().map(|c| CU1.dim(c)).sum();
                assert_eq!(dims, CU1.dim(&a) * CU1.dim(&b));
            }
        }
    }

    #[test]
    fn derived_quantities_follow_the_generic_tensorkitsectors_formulas() {
        // What: twist is `twist_from_Rsymbol` and the FS phase
        // `sign(F^{a ā a}_a[0+, 0+])` on this provider's own F and R, and the
        // F-moves are orthogonal (real unitary) on every (a, b, c, d) block.
        let all = labels();
        // Every channel of three labels of `all[..5]` (2j ≤ 3).
        let wide: Vec<_> = [OP, OM].into_iter().chain((1..=9).map(j)).collect();
        for &a in &all {
            let twist: f64 = CU1
                .fusion(&a, &a)
                .unwrap()
                .map(|(b, _)| CU1.dim(&b) / CU1.dim(&a) * CU1.r_symbol(&a, &a, &b).unwrap())
                .sum();
            assert_eq!(CU1.twist(&a).unwrap(), twist);
            assert_eq!(
                CU1.frobenius_schur_phase(&a).unwrap(),
                CU1.f_symbol(&a, &CU1.dual(&a), &a, &a, &OP, &OP)
                    .unwrap()
                    .signum()
            );
        }
        for &a in &all[..5] {
            for &b in &all[..5] {
                for &c in &all[..5] {
                    for &d in &wide {
                        let es: Vec<_> = wide
                            .iter()
                            .copied()
                            .filter(|&e| {
                                CU1.nsymbol(&a, &b, &e).unwrap() * CU1.nsymbol(&e, &c, &d).unwrap()
                                    == 1
                            })
                            .collect();
                        let fs: Vec<_> = wide
                            .iter()
                            .copied()
                            .filter(|&f| {
                                CU1.nsymbol(&b, &c, &f).unwrap() * CU1.nsymbol(&a, &f, &d).unwrap()
                                    == 1
                            })
                            .collect();
                        assert_eq!(es.len(), fs.len());
                        for &e1 in &es {
                            for &e2 in &es {
                                let dot: f64 = fs
                                    .iter()
                                    .map(|&f| {
                                        CU1.f_symbol(&a, &b, &c, &d, &e1, &f).unwrap()
                                            * CU1.f_symbol(&a, &b, &c, &d, &e2, &f).unwrap()
                                    })
                                    .sum();
                                let want = if e1 == e2 { 1.0 } else { 0.0 };
                                assert!((dot - want).abs() < 1e-15, "{a:?}{b:?}{c:?}{d:?}");
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn rounded_constants_are_the_rounded_exact_values() {
        for h in -6..=6 {
            for negative in [false, true] {
                let sign = if negative {
                    -Rational::ONE
                } else {
                    Rational::ONE
                };
                let radicand = if h >= 0 {
                    Rational::from(1u64 << h)
                } else {
                    Rational::from_signeds(1, 1i64 << -h)
                };
                let exact = SignedSqrtRational::from_prefactor_radical(sign, radicand).to_f64();
                assert_eq!(
                    round_signed_sqrt_pow2(Some((negative, h))).to_bits(),
                    exact.to_bits(),
                    "{negative} {h}"
                );
            }
        }
        assert_eq!(
            round_signed_sqrt_pow2(None).to_bits(),
            SignedSqrtRational::zero().to_f64().to_bits()
        );
    }

    #[test]
    fn scalar_f_a_b_are_bit_identical_to_the_exact_route() {
        use crate::category::SymbolBlock;
        let all = labels();
        for a in &all {
            for b in &all {
                for c in &all {
                    if n(a, b, c) == 1 {
                        for (is_b, x) in [
                            (false, CU1.a_symbol(a, b, c)),
                            (true, CU1.b_symbol(a, b, c)),
                        ] {
                            assert_eq!(
                                x.unwrap().get([0, 0]).to_bits(),
                                ab_exact(is_b, a, b, c).to_f64().to_bits(),
                                "{is_b} {a:?}{b:?}{c:?}"
                            );
                        }
                    }
                    for d in &all {
                        for e in &all {
                            for f in &all {
                                assert_eq!(
                                    CU1.f_symbol(a, b, c, d, e, f).unwrap().to_bits(),
                                    exact_f(a, b, c, d, e, f).to_f64().to_bits(),
                                    "{a:?}{b:?}{c:?}{d:?}{e:?}{f:?}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    /// Witness: charged `a = b` (dimension 2), `c = 0+`. The selected F
    /// entry is exactly `+1/2`, so `A = B = √(2·2/1)·(1/2) = +1` exactly,
    /// at the leaf and through a product of two leaves; the rounded factors
    /// multiplied in f64 are not.
    #[test]
    fn charged_ab_are_exactly_one() {
        use crate::category::SymbolBlock;
        let a = CU1Irrep::new(HalfInt::from_doubled(1), 2).unwrap();
        let c = CU1Irrep::VACUUM;
        let quarter = Rational::from_signeds(1, 4);
        // A's `F(ā, a, b, b, 0+, c)` and B's `F(a, b, b̄, a, c, 0+)` coincide here.
        assert_eq!(exact_f(&a, &a, &a, &a, &c, &c).signed_square(), quarter);
        let p = crate::product::Product::new((CU1, CU1));
        let [pa, pc] = [a, c].map(|x| (x, x));
        for x in [
            CU1.a_symbol(&a, &a, &c).unwrap().get([0, 0]),
            CU1.b_symbol(&a, &a, &c).unwrap().get([0, 0]),
            p.a_symbol(&pa, &pa, &pc).unwrap().get([0, 0]),
            p.b_symbol(&pa, &pa, &pc).unwrap().get([0, 0]),
        ] {
            assert_eq!(x.to_bits(), 0x3ff0000000000000);
        }
        let float = (2f64.sqrt() * 2f64.sqrt()) * 0.5;
        assert_eq!(float.to_bits(), 0x3ff0000000000001);
    }
}
