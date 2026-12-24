//! Anyon categories in closed form: the level-`k` quantum-group category
//! SU(2)_k ([`SU2k`]).
//!
//! # SU(2)_k
//!
//! Objects are the spins `j = 0, ½, …, k/2`, all self-dual, with the
//! truncated (Verlinde) fusion
//! `j₁ ⊗ j₂ = |j₁ − j₂| ⊕ … ⊕ min(j₁ + j₂, k − j₁ − j₂)`, multiplicity free.
//! With `q = e^{+2πi/(k+2)}` and `[n] = sin(nπ/(k+2)) / sin(π/(k+2))`:
//!
//! - `d_j = [2j+1]`;
//! - `θ_j = e^{2πi h_j}` with `h_j = j(j+1)/(k+2)`;
//! - Frobenius–Schur indicator `κ_j = (−1)^{2j}`;
//! - `F^{j₁j₂j₃}_{j₄}[j₅, j₆] = (−1)^{j₁+j₂+j₃+j₄} √([2j₅+1][2j₆+1]) {j₁ j₂ j₅; j₃ j₄ j₆}_q`
//!   with the Kirillov–Reshetikhin q-6j symbol, real orthogonal;
//! - `R^{j₁j₂}_j = (−1)^{j₁+j₂−j} e^{iπ(h_j − h_{j₁} − h_{j₂})}`.
//!
//! This is the gauge of [`crate::lie`]'s SU(2) (TensorKitSectors `SU2Irrep`)
//! deformed: F tends to the SU(2) F as `k → ∞`. The category is unitary,
//! spherical and braided ([`BraidingStyle::Anyonic`]); its fusion style is
//! [`FusionStyle::Simple`] for every `k`, `k = 1` (the semion) included. The
//! mirror braiding (`q → q̄`) is not provided.
//!
//! The conventions are normative; the crate's
//! `docs/references_categories.md` states them with their sources.
//!
//! # Accuracy
//!
//! Values are `f64` evaluations of these closed forms, not correctly rounded,
//! and may differ between platforms within the accuracy of their `sin`, `cos`
//! and `sqrt`. For every supported level `1 ≤ k ≤ 30`, each F entry is within
//! `1e-14` of the exact value, so F-unitarity, pentagon and hexagon residuals
//! stay below `1e-13`; dimensions, twists and R are within a few ulp. Exact
//! zeros (absent vertices), the unit's F moves and quarter-turn phases (such as
//! `θ_{½} = i` at `k = 1`) are exact. Levels above 30 are refused: the
//! alternating q-6j sum loses accuracy as the spins grow.
//!
//! The AnyonWiki SU(2)_k entries of [`crate::table`] (`k ≤ 6`) are the same
//! categories in AnyonWiki's gauge and object order.
//!
//! # Examples
//!
//! ```
//! use fusion_symbols::{anyon::SU2k, category::{FusionCategory, SymbolBlock}, lie::spin};
//!
//! let su2_3 = SU2k::new(3)?;
//! let one = su2_3.irrep_spin(spin(1))?;
//! // 1 ⊗ 1 = 0 ⊕ 1 at level 3 (spin 2 is truncated away)
//! assert_eq!(su2_3.fusion(&one, &one)?.count(), 2);
//! let golden = (1.0 + 5f64.sqrt()) / 2.0;
//! assert!((su2_3.dim(&one) - golden).abs() < 1e-15);
//! let f = su2_3.f_symbol(&one, &one, &one, &one, &su2_3.unit(), &su2_3.unit())?;
//! assert!((f.get([0, 0, 0, 0]).re - 1.0 / golden).abs() < 1e-15);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

use crate::category::{BraidingStyle, EnumerationError, FusionCategory, FusionStyle};
use crate::lie::HalfInt;
use num_complex::Complex64;
use std::{convert::Infallible, f64::consts::PI, sync::LazyLock};

/// Highest supported level.
const MAX_LEVEL: u32 = 30;
/// `[n]` and `[n]!` for `n = 0..=k+1`.
const TABLE_LEN: usize = MAX_LEVEL as usize + 2;

/// An invalid level or spin.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum SU2kError {
    /// A level outside the supported `1..=30`.
    LevelOutOfRange {
        /// The requested level.
        level: u32,
    },
    /// A spin above `k/2`.
    SpinAboveLevel {
        /// The requested spin.
        spin: HalfInt,
        /// The category's level.
        level: u32,
    },
}

impl std::fmt::Display for SU2kError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::LevelOutOfRange { level } => {
                write!(f, "SU(2)_k level {level} is outside 1..={MAX_LEVEL}")
            }
            Self::SpinAboveLevel { spin, level } => {
                write!(f, "spin {spin} exceeds k/2 for SU(2)_{level}")
            }
        }
    }
}

impl std::error::Error for SU2kError {}

/// A simple object of SU(2)_k: a spin `j ≤ k/2` tagged with its level.
///
/// Category methods panic on an object of another level. `Ord` compares the
/// level, then the spin. `Display` is the spin alone (`1/2`): the level names
/// the category, not the object.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SU2kIrrep {
    level: u8,
    twice_spin: u8,
}

impl std::fmt::Display for SU2kIrrep {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.spin().fmt(f)
    }
}

impl SU2kIrrep {
    /// The spin `j`.
    pub const fn spin(self) -> HalfInt {
        HalfInt::from_doubled(self.twice_spin as u32)
    }

    /// The level `k` of the category this object belongs to.
    pub const fn level(self) -> u32 {
        self.level as u32
    }
}

/// The quantum-group category SU(2)_k at level `1 ≤ k ≤ 30`, with
/// `q = e^{+2πi/(k+2)}` (see the [module documentation](self) for the
/// conventions and the accuracy contract).
///
/// Enumeration (frozen): the spins `0, ½, …, k/2`; the index of spin `j` is
/// `2j`.
///
/// # Panics
/// Every object-taking method except `contains` panics on an object of
/// another level.
///
/// # Examples
///
/// ```
/// use fusion_symbols::{anyon::{SU2k, SU2kError}, category::FusionCategory, lie::spin};
///
/// let semion = SU2k::new(1)?;
/// let s = semion.irrep_spin(spin(1) / 2)?;
/// assert_eq!(semion.twist(&s)?.im, 1.0); // θ = i
/// assert!(matches!(SU2k::new(31), Err(SU2kError::LevelOutOfRange { level: 31 })));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SU2k {
    level: u8,
}

impl SU2k {
    /// SU(2) at level `level`.
    ///
    /// # Errors
    /// [`SU2kError::LevelOutOfRange`] unless `1 ≤ level ≤ 30`.
    pub fn new(level: u32) -> Result<Self, SU2kError> {
        if !(1..=MAX_LEVEL).contains(&level) {
            return Err(SU2kError::LevelOutOfRange { level });
        }
        Ok(Self { level: level as u8 })
    }

    /// The level `k`.
    pub const fn level(&self) -> u32 {
        self.level as u32
    }

    /// The object of spin `spin`.
    ///
    /// # Errors
    /// [`SU2kError::SpinAboveLevel`] when `spin > k/2`.
    pub fn irrep_spin(&self, spin: HalfInt) -> Result<SU2kIrrep, SU2kError> {
        if spin.doubled() > self.level() {
            return Err(SU2kError::SpinAboveLevel {
                spin,
                level: self.level(),
            });
        }
        Ok(self.object(spin.doubled() as u8))
    }

    fn object(&self, twice_spin: u8) -> SU2kIrrep {
        SU2kIrrep {
            level: self.level,
            twice_spin,
        }
    }

    fn k(&self) -> u32 {
        self.level()
    }

    fn table(&self) -> &'static LevelTable {
        &TABLES[usize::from(self.level) - 1]
    }

    /// The doubled spins of validated objects.
    fn labels<const N: usize>(&self, objects: [&SU2kIrrep; N]) -> [u32; N] {
        objects.map(|a| {
            assert!(self.contains(a), "foreign SU(2)_k object");
            u32::from(a.twice_spin)
        })
    }
}

/// `[n]` and `[n]!` of one level, `n = 0..=k+1`.
struct LevelTable {
    q: [f64; TABLE_LEN],
    fact: [f64; TABLE_LEN],
}

// Pure data over the finite domain of supported levels (about 15 KiB).
static TABLES: LazyLock<Vec<LevelTable>> = LazyLock::new(|| {
    (1..=MAX_LEVEL)
        .map(|k| {
            let mut t = LevelTable {
                q: [0.0; TABLE_LEN],
                fact: [1.0; TABLE_LEN],
            };
            for n in 1..=k as usize + 1 {
                t.q[n] = q_number(n as u32, k);
                t.fact[n] = t.fact[n - 1] * t.q[n];
            }
            t
        })
        .collect()
});

/// `[n]` for `1 ≤ n ≤ k + 1`, through `[n] = [k+2−n]` so that the symmetry
/// holds bit for bit and `[1] = [k+1] = 1` exactly.
fn q_number(n: u32, k: u32) -> f64 {
    let m = n.min(k + 2 - n);
    (f64::from(m) * PI / f64::from(k + 2)).sin() / (PI / f64::from(k + 2)).sin()
}

/// `N^c_{ab}` in doubled labels.
fn admissible(a: u32, b: u32, c: u32, k: u32) -> bool {
    (a + b + c).is_multiple_of(2) && a.abs_diff(b) <= c && c <= a + b && a + b + c <= 2 * k
}

/// `F^{abc}_d[e, f]` in doubled labels, given `[n]` and `[n]!` for
/// `n ≤ k + 1`.
fn f_value(q: &[f64], fact: &[f64], k: u32, [a, b, c, d, e, f]: [u32; 6]) -> f64 {
    if !(admissible(a, b, e, k)
        && admissible(e, c, d, k)
        && admissible(b, c, f, k)
        && admissible(a, f, d, k))
    {
        return 0.0;
    }
    // The canonical unit; the sum gives 1 up to rounding.
    if a == 0 || b == 0 || c == 0 {
        return 1.0;
    }
    let sign = if ((a + b + c + d) / 2).is_multiple_of(2) {
        1.0
    } else {
        -1.0
    };
    let idx = |n: u32| n as usize;
    sign * (q[idx(e + 1)] * q[idx(f + 1)]).sqrt() * q6j(fact, k, [a, b, e, c, d, f])
}

/// `{a b e; c d f}_q` (Kirillov–Reshetikhin) in doubled labels, for
/// admissible triangles `(a,b,e), (a,d,f), (c,b,f), (c,d,e)`.
///
/// Terms with `z + 1 ≥ k + 2` contain `[k+2] = 0` and are skipped as exact
/// zeros. Every other factorial argument is at most `k + 1` for admissible
/// labels; indexing past the table would panic and is unreachable.
fn q6j(fact: &[f64], k: u32, [a, b, e, c, d, f]: [u32; 6]) -> f64 {
    let tri = [[a, b, e], [a, d, f], [c, b, f], [c, d, e]];
    let alpha = tri.map(|t| (t[0] + t[1] + t[2]) / 2);
    let beta = [
        (a + b + c + d) / 2,
        (a + c + e + f) / 2,
        (b + d + e + f) / 2,
    ];
    let fac = |n: u32| fact[n as usize];
    let delta = |[x, y, z]: [u32; 3]| {
        (fac((x + y - z) / 2) * fac((x + z - y) / 2) * fac((y + z - x) / 2)
            / fac((x + y + z) / 2 + 1))
        .sqrt()
    };
    let lo = alpha.into_iter().max().unwrap_or(0);
    let hi = beta.into_iter().min().unwrap_or(0).min(k);
    let mut sum = 0.0;
    for z in lo..=hi {
        let den = alpha.iter().map(|&s| fac(z - s)).product::<f64>()
            * beta.iter().map(|&m| fac(m - z)).product::<f64>();
        let term = fac(z + 1) / den;
        sum += if z % 2 == 0 { term } else { -term };
    }
    tri.iter().map(|&t| delta(t)).product::<f64>() * sum
}

/// `e^{iπ m / (4(k+2))}`, reduced exactly; quarter turns are exact.
fn phase(m: i64, k: u32) -> Complex64 {
    let quarter = 2 * i64::from(k + 2);
    let r = m.rem_euclid(4 * quarter);
    if r % quarter == 0 {
        return [
            Complex64::new(1.0, 0.0),
            Complex64::new(0.0, 1.0),
            Complex64::new(-1.0, 0.0),
            Complex64::new(0.0, -1.0),
        ][(r / quarter) as usize];
    }
    let (s, c) = (PI * r as f64 / (2 * quarter) as f64).sin_cos();
    Complex64::new(c, s)
}

/// Allocation-free iterator over the channels of `a ⊗ b`, ascending spin,
/// each with multiplicity one.
#[derive(Clone, Debug)]
pub struct SU2kFusion {
    level: u8,
    next: u8,
    last: u8,
}

impl Iterator for SU2kFusion {
    type Item = (SU2kIrrep, u32);

    fn next(&mut self) -> Option<(SU2kIrrep, u32)> {
        if self.next > self.last {
            return None;
        }
        let c = SU2kIrrep {
            level: self.level,
            twice_spin: self.next,
        };
        self.next += 2;
        Some((c, 1))
    }
}

impl FusionCategory for SU2k {
    type Object = SU2kIrrep;
    type Scalar = Complex64;
    type FSymbol = Complex64;
    type RSymbol = Complex64;
    type Fusion<'a> = SU2kFusion;
    type Error = Infallible;

    fn fusion_style(&self) -> FusionStyle {
        FusionStyle::Simple
    }
    fn braiding_style(&self) -> BraidingStyle {
        BraidingStyle::Anyonic
    }
    fn unit(&self) -> SU2kIrrep {
        self.object(0)
    }
    fn contains(&self, a: &SU2kIrrep) -> bool {
        a.level == self.level && a.twice_spin <= self.level
    }
    fn dual(&self, a: &SU2kIrrep) -> SU2kIrrep {
        self.labels([a]);
        *a
    }
    fn dim(&self, a: &SU2kIrrep) -> f64 {
        let [a] = self.labels([a]);
        self.table().q[a as usize + 1]
    }
    fn frobenius_schur_phase(&self, a: &SU2kIrrep) -> Result<Complex64, Infallible> {
        Ok(self.frobenius_schur_indicator(a))
    }
    fn frobenius_schur_indicator(&self, a: &SU2kIrrep) -> Complex64 {
        let [a] = self.labels([a]);
        Complex64::new(if a % 2 == 0 { 1.0 } else { -1.0 }, 0.0)
    }
    fn twist(&self, a: &SU2kIrrep) -> Result<Complex64, Infallible> {
        let [a] = self.labels([a]);
        let a = i64::from(a);
        Ok(phase(2 * a * (a + 2), self.k()))
    }
    fn fusion(&self, a: &SU2kIrrep, b: &SU2kIrrep) -> Result<SU2kFusion, Infallible> {
        let [a, b] = self.labels([a, b]);
        let last = (a + b).min(2 * self.k() - a - b);
        Ok(SU2kFusion {
            level: self.level,
            next: a.abs_diff(b) as u8,
            last: last as u8,
        })
    }
    fn nsymbol(&self, a: &SU2kIrrep, b: &SU2kIrrep, c: &SU2kIrrep) -> Result<u32, Infallible> {
        let [a, b, c] = self.labels([a, b, c]);
        Ok(u32::from(admissible(a, b, c, self.k())))
    }
    #[doc(hidden)]
    fn __fusion_symbols_label_nsymbol(
        &self,
        a: &SU2kIrrep,
        b: &SU2kIrrep,
        c: &SU2kIrrep,
        _: crate::category::sealed::Validated,
    ) -> Option<u32> {
        let [a, b, c] = self.labels([a, b, c]);
        Some(u32::from(admissible(a, b, c, self.k())))
    }
    fn f_symbol(
        &self,
        a: &SU2kIrrep,
        b: &SU2kIrrep,
        c: &SU2kIrrep,
        d: &SU2kIrrep,
        e: &SU2kIrrep,
        f: &SU2kIrrep,
    ) -> Result<Complex64, Infallible> {
        let labels = self.labels([a, b, c, d, e, f]);
        let t = self.table();
        Ok(Complex64::new(
            f_value(&t.q, &t.fact, self.k(), labels),
            0.0,
        ))
    }
    fn r_symbol(
        &self,
        a: &SU2kIrrep,
        b: &SU2kIrrep,
        c: &SU2kIrrep,
    ) -> Result<Complex64, Infallible> {
        let [a, b, c] = self.labels([a, b, c]);
        let k = self.k();
        if !admissible(a, b, c, k) {
            return Ok(Complex64::new(0.0, 0.0));
        }
        let [a, b, c] = [a, b, c].map(i64::from);
        let casimir = |x: i64| x * (x + 2);
        // (−1)^{(a+b−c)/2} folded into the exponent as a half turn per unit.
        let m = casimir(c) - casimir(a) - casimir(b) + 2 * i64::from(k + 2) * (a + b - c);
        Ok(phase(m, k))
    }
    fn has_canonical_unit(&self) -> bool {
        true
    }
    fn object_count(&self) -> Result<Option<u64>, EnumerationError> {
        Ok(Some(u64::from(self.level()) + 1))
    }
    fn object_at(&self, index: u64) -> Result<SU2kIrrep, EnumerationError> {
        if index <= u64::from(self.level()) {
            Ok(self.object(index as u8))
        } else {
            Err(EnumerationError::OutOfRange)
        }
    }
    fn object_index(&self, a: &SU2kIrrep) -> Result<u64, EnumerationError> {
        let [a] = self.labels([a]);
        Ok(u64::from(a))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::category::SymbolBlock;
    use crate::lie::{GroupId, LieGroup};

    /// As `k → ∞`, `[n] → n` and F tends to the SU(2) F of `lie`
    /// (TensorKitSectors `SU2Irrep`), with an `O((π/k)²)` difference.
    #[test]
    fn f_tends_to_the_su2_f_at_large_level() {
        let k = 4000;
        let q: Vec<f64> = (0..16)
            .map(|n| if n == 0 { 0.0 } else { q_number(n, k) })
            .collect();
        let mut fact = vec![1.0];
        for n in 1..16 {
            fact.push(fact[n - 1] * q[n]);
        }
        let su2 = LieGroup::new(GroupId::su(2).unwrap()).unwrap();
        let mut worst = 0.0f64;
        for flat in 0..5u32.pow(6) {
            let labels: [u32; 6] = std::array::from_fn(|i| flat / 5u32.pow(5 - i as u32) % 5);
            let irreps = labels.map(|x| su2.irrep(&[i64::from(x)]).unwrap());
            let [a, b, c, d, e, f] = &irreps;
            let classical = su2.f_symbol(a, b, c, d, e, f).unwrap();
            let classical = if classical.as_slice().is_empty() {
                0.0
            } else {
                classical.get([0; 4])
            };
            worst = worst.max((f_value(&q, &fact, k, labels) - classical).abs());
        }
        assert!(worst <= 3e-6, "{worst}");
        assert!(worst > 0.0, "the deformation is visible");
    }
}
