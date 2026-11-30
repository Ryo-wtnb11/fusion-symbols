//! Validated ordered root data and their exact character lattices.
//!
//! Coordinates are the Bourbaki Dynkin labels of each root block, followed by
//! integer torus charges. The character lattice contains every root; restricting
//! to it changes admission, never coefficients on surviving representations.
//! Identity preserves the ordered presentation, including B1/C1/A1 and D3/A3.
//! D2 denotes two ordered A1 coordinates within one presentation block.

use malachite_base::num::basic::traits::One;
use malachite_nz::integer::Integer;

use crate::cache::FoldBuild;
use std::cmp::Ordering;
use std::collections::HashSet;
use std::fmt;
use std::hash::{BuildHasher, Hash, Hasher};
use std::sync::{Mutex, PoisonError};

/// Root-system presentation of a compact semisimple Lie algebra.
///
/// The rank is the number of Dynkin labels. This fixes the weight lattice
/// and central-character congruences. `LieGroup` dispatches to the applicable
/// coefficient generator internally.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[non_exhaustive]
pub enum RootSystem {
    /// `A_r`, center `Z_{r+1}`. Simply connected form `SU(r+1)`.
    A(usize),
    /// `B_r`, center `Z2`. Simply connected form `Spin(2r+1)`.
    B(usize),
    /// `C_r`, center `Z2`. Simply connected form `Sp(2r)`.
    C(usize),
    /// `D_r`, center `Z2×Z2` (`r` even) or `Z4` (`r` odd). Simply connected
    /// form `Spin(2r)`. D(2) is the ordered two-A1 presentation; r ≥ 2.
    D(usize),
    /// `G_2`, trivial center.
    G2,
    /// `F_4`, trivial center.
    F4,
    /// `E_6`, center `Z3`.
    E6,
    /// `E_7`, center `Z2`.
    E7,
    /// `E_8`, trivial center.
    E8,
}

impl RootSystem {
    /// The rank — the number of Dynkin labels a weight of this root system
    /// carries.
    pub fn rank(self) -> usize {
        match self {
            RootSystem::A(r) | RootSystem::B(r) | RootSystem::C(r) | RootSystem::D(r) => r,
            RootSystem::G2 => 2,
            RootSystem::F4 => 4,
            RootSystem::E6 => 6,
            RootSystem::E7 => 7,
            RootSystem::E8 => 8,
        }
    }
}

impl fmt::Display for RootSystem {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            RootSystem::A(r) => write!(f, "A{r}"),
            RootSystem::B(r) => write!(f, "B{r}"),
            RootSystem::C(r) => write!(f, "C{r}"),
            RootSystem::D(r) => write!(f, "D{r}"),
            RootSystem::G2 => write!(f, "G2"),
            RootSystem::F4 => write!(f, "F4"),
            RootSystem::E6 => write!(f, "E6"),
            RootSystem::E7 => write!(f, "E7"),
            RootSystem::E8 => write!(f, "E8"),
        }
    }
}

/// Immutable canonical datum. Rows generate the character lattice.
#[derive(Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
struct Datum {
    roots: Box<[RootSystem]>,
    torus_rank: usize,
    // Row-major entries differing from the identity matrix.
    hnf: Box<[(usize, usize, i64)]>,
}

/// A connected compact group in a fixed ordered root/torus presentation.
///
/// The full-rank character lattice lies between the root lattice and the
/// ambient integral weight/charge lattice. Its row Hermite normal form (HNF)
/// fixes equality and hashing independently of the supplied basis. This is
/// presentation identity, not a test for abstract group isomorphism.
/// Classification does not imply an available [`super::LieGroup`] engine.
///
/// Each distinct presentation is stored once per process and kept until the
/// process exits, so cloning or dropping a `GroupId` writes no shared memory.
/// The retained memory is one entry per distinct presentation the process
/// constructs (see the resources guide).
// Interned: equal content implies the same address, so the pointer comparison
// is content equality, and the content hash stored at interning agrees with it.
// Why not a shared `Arc`: every label clone and drop would then be an atomic
// update of one refcount line that all threads using the group contend on. Why
// not hash the address: it also agrees with `Eq`, but hash values would then
// depend on allocation order.
#[derive(Clone)]
pub struct GroupId(&'static Interned);

/// A datum with its content hash under the fixed [`FoldBuild`] hasher.
struct Interned {
    hash: u64,
    datum: Datum,
}

impl PartialEq for Interned {
    fn eq(&self, other: &Self) -> bool {
        self.hash == other.hash && self.datum == other.datum
    }
}

impl Eq for Interned {}

impl Hash for Interned {
    fn hash<H: Hasher>(&self, state: &mut H) {
        state.write_u64(self.hash);
    }
}

impl PartialEq for GroupId {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        std::ptr::eq(self.0, other.0)
    }
}

impl Eq for GroupId {}

impl Hash for GroupId {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        state.write_u64(self.0.hash);
    }
}

impl PartialOrd for GroupId {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for GroupId {
    fn cmp(&self, other: &Self) -> Ordering {
        self.0.datum.cmp(&other.0.datum)
    }
}

impl fmt::Debug for GroupId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("GroupId").field(&self.0.datum).finish()
    }
}

/// Every datum a [`GroupId`] has been built from, each leaked once.
static INTERNED: Mutex<Option<HashSet<&'static Interned>>> = Mutex::new(None);

impl Datum {
    /// The process-wide copy of this datum, stored on first use.
    fn intern(self) -> GroupId {
        let entry = Interned {
            hash: FoldBuild.hash_one(&self),
            datum: self,
        };
        let mut set = INTERNED.lock().unwrap_or_else(PoisonError::into_inner);
        let set = set.get_or_insert_with(HashSet::new);
        if let Some(&interned) = set.get(&entry) {
            return GroupId(interned);
        }
        let interned: &'static Interned = Box::leak(Box::new(entry));
        set.insert(interned);
        GroupId(interned)
    }

    fn contains_roots(&self) -> bool {
        let n = self.roots.iter().map(|r| r.rank()).sum::<usize>() + self.torus_rank;
        let mut root = vec![0; n];
        let mut offset = 0;
        for &system in self.roots.iter() {
            for i in 0..system.rank() {
                root.fill(0);
                for j in 0..system.rank() {
                    root[offset + j] = cartan(system, i, j);
                }
                if !self.contains_coordinates(&root, &[]) {
                    return false;
                }
            }
            offset += system.rank();
        }
        true
    }

    // HNF unit-pivot columns have no entries above the diagonal, so their
    // solution coefficient is the input coordinate. Simple centers need at most
    // two nonunit pivots: keep those on the stack for allocation-free labels.
    fn contains_coordinates(&self, dynkin: &[i64], charges: &[i64]) -> bool {
        let n = dynkin.len() + charges.len();
        let coordinate = |i: usize| {
            if i < dynkin.len() {
                dynkin[i]
            } else {
                charges[i - dynkin.len()]
            }
        };
        let fast = || -> Option<bool> {
            let mut pivots = [(0usize, 0i128); 2];
            let mut used = 0;
            for &(i, j, _) in &self.hnf {
                if i == j {
                    if used == pivots.len() {
                        return None;
                    }
                    pivots[used] = (i, i128::from(coordinate(i)));
                    used += 1;
                }
            }
            let mut entries = self.hnf.iter().peekable();
            for i in 0..n {
                let mut coefficient = i128::from(coordinate(i));
                if let Some(&&(row, col, pivot)) = entries.peek() {
                    if row == i && col == i {
                        let value = pivots[..used].iter().find(|&&(j, _)| j == i)?.1;
                        if value % i128::from(pivot) != 0 {
                            return Some(false);
                        }
                        coefficient = value / i128::from(pivot);
                        entries.next();
                    }
                }
                while let Some(&&(row, col, value)) = entries.peek() {
                    if row != i {
                        break;
                    }
                    let remainder = &mut pivots[..used].iter_mut().find(|(j, _)| *j == col)?.1;
                    *remainder =
                        remainder.checked_sub(coefficient.checked_mul(i128::from(value))?)?;
                    entries.next();
                }
            }
            Some(true)
        };
        fast().unwrap_or_else(|| {
            // Arbitrarily coupled lattices can require larger exact intermediates.
            let mut remainder: Vec<Integer> =
                (0..n).map(|i| Integer::from(coordinate(i))).collect();
            let mut entries = self.hnf.iter().peekable();
            for i in 0..n {
                let pivot = if let Some(&&(row, col, value)) = entries.peek() {
                    if row == i && col == i {
                        entries.next();
                        value
                    } else {
                        1
                    }
                } else {
                    1
                };
                let pivot = Integer::from(pivot);
                if (&remainder[i] % &pivot) != 0 {
                    return false;
                }
                let coefficient = &remainder[i] / &pivot;
                while let Some(&&(row, col, value)) = entries.peek() {
                    if row != i {
                        break;
                    }
                    remainder[col] -= &coefficient * Integer::from(value);
                    entries.next();
                }
            }
            true
        })
    }
}

/// Error from a [`GroupId`] constructor.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum GroupError {
    /// A rank or matrix dimension is outside its family's range.
    ///
    /// ```
    /// use fusion_symbols::lie::{GroupError, GroupId};
    /// for result in [GroupId::so(2), GroupId::sp(3), GroupId::half_spin_plus(10)] {
    ///     assert!(matches!(result, Err(GroupError::UnsupportedRank { .. })));
    /// }
    /// ```
    UnsupportedRank {
        /// Constructor or root family.
        family: &'static str,
        /// Rejected argument.
        value: usize,
    },
    /// `k` is zero or does not divide `n`.
    NotACenterSubgroup {
        /// Matrix dimension of SU(n).
        n: usize,
        /// Requested subgroup order.
        k: usize,
    },
    /// The basis has the wrong shape, is singular, or omits a root.
    InvalidLattice {
        /// Failed invariant.
        reason: &'static str,
    },
    /// A matrix size is unaddressable or a canonical entry does not fit i64.
    SizeOverflow,
}

impl fmt::Display for GroupError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedRank { family, value } => write!(
                f,
                "{family}({value}) is not a supported rank for this family"
            ),
            Self::NotACenterSubgroup { n, k } => write!(
                f,
                "Z{k} is not a subgroup of the SU({n}) center Z{n}: {k} does not divide {n}"
            ),
            Self::InvalidLattice { reason } => write!(f, "invalid character lattice: {reason}"),
            Self::SizeOverflow => {
                f.write_str("character lattice size or entry exceeds its integer range")
            }
        }
    }
}
impl std::error::Error for GroupError {}

impl GroupId {
    /// Validate a square integer row basis and normalize it exactly.
    ///
    /// HNF is upper triangular with positive diagonal and
    /// `0 <= H[i,j] < H[j,j]` for `i < j`. Every Cartan row (a root in
    /// Dynkin coordinates) must belong to the lattice. The empty datum is valid.
    /// Invalid ranks return [`GroupError::UnsupportedRank`]; malformed,
    /// singular, or root-excluding bases return [`GroupError::InvalidLattice`].
    ///
    /// # Examples
    ///
    /// ```
    /// use fusion_symbols::lie::{GroupId, RootSystem};
    ///
    /// // U(2) = (SU(2) × U(1))/Z2: rows over the Dynkin label and the charge.
    /// let u2 = GroupId::new(&[RootSystem::A(1)], 1, &[vec![1, 1], vec![0, 2]])?;
    /// assert_eq!(u2, GroupId::u(2)?);
    /// assert!(GroupId::new(&[RootSystem::A(1)], 0, &[vec![0]]).is_err()); // singular
    /// # Ok::<(), fusion_symbols::lie::GroupError>(())
    /// ```
    pub fn new(
        roots: &[RootSystem],
        torus_rank: usize,
        generators: &[Vec<i64>],
    ) -> Result<Self, GroupError> {
        let n = lattice_size(roots, torus_rank)?;
        let size = n.checked_mul(n).ok_or(GroupError::SizeOverflow)?;
        if generators.len() != n || generators.iter().any(|g| g.len() != n) {
            return Err(GroupError::InvalidLattice {
                reason: "expected a square rank-sized basis",
            });
        }
        let mut h = Vec::new();
        h.try_reserve_exact(size)
            .map_err(|_| GroupError::SizeOverflow)?;
        h.extend(generators.iter().flatten().map(|&x| Integer::from(x)));
        // Unimodular Euclidean row operations preserve exactly the input lattice.
        for j in 0..n {
            for i in j + 1..n {
                while h[i * n + j] != 0 {
                    let q = &h[j * n + j] / &h[i * n + j];
                    for k in j..n {
                        let sub = &q * &h[i * n + k];
                        h[j * n + k] -= sub;
                        h.swap(j * n + k, i * n + k);
                    }
                }
            }
            if h[j * n + j] == 0 {
                return Err(GroupError::InvalidLattice {
                    reason: "singular basis",
                });
            }
            if h[j * n + j] < 0 {
                for k in j..n {
                    h[j * n + k] = -&h[j * n + k];
                }
            }
            for i in 0..j {
                let pivot = &h[j * n + j];
                let mut q = &h[i * n + j] / pivot;
                if (&h[i * n + j] % pivot) < 0 {
                    q -= Integer::ONE;
                }
                if !(q == 0) {
                    for k in j..n {
                        let sub = &q * &h[j * n + k];
                        h[i * n + k] -= sub;
                    }
                }
            }
        }
        let mut hnf = Vec::new();
        let differs = |k: usize, x: &Integer| {
            if k / n == k % n {
                x != &1
            } else {
                x != &0
            }
        };
        hnf.try_reserve_exact(h.iter().enumerate().filter(|(k, x)| differs(*k, x)).count())
            .map_err(|_| GroupError::SizeOverflow)?;
        for (k, x) in h.iter().enumerate() {
            if differs(k, x) {
                hnf.push((
                    k / n,
                    k % n,
                    i64::try_from(x).map_err(|_| GroupError::SizeOverflow)?,
                ));
            }
        }
        let datum = Datum {
            roots: roots.into(),
            torus_rank,
            hnf: hnf.into(),
        };
        // Checked before interning, so a rejected basis retains nothing.
        if !datum.contains_roots() {
            return Err(GroupError::InvalidLattice {
                reason: "character lattice omits a root",
            });
        }
        Ok(datum.intern())
    }

    /// The full weight/charge lattice `P ⊕ Z^t` in the given presentation.
    /// Root containment and full rank are automatic for the identity basis.
    ///
    /// # Examples
    ///
    /// ```
    /// use fusion_symbols::lie::{GroupId, RootSystem};
    ///
    /// // SU(2) × SU(3) × U(1)
    /// let g = GroupId::cover(&[RootSystem::A(1), RootSystem::A(2)], 1)?;
    /// assert_eq!((g.semisimple_rank(), g.torus_rank()), (3, 1));
    /// assert!(g.admits(&[1, 1, 0], &[5])); // every label and charge
    /// # Ok::<(), fusion_symbols::lie::GroupError>(())
    /// ```
    pub fn cover(roots: &[RootSystem], torus_rank: usize) -> Result<Self, GroupError> {
        lattice_size(roots, torus_rank)?;
        Ok(Datum {
            roots: roots.into(),
            torus_rank,
            hnf: Box::new([]),
        }
        .intern())
    }

    /// Standard rank-`rank` torus, with integer charges. Requires rank ≥ 1.
    /// Executes through [`super::LieGroup`] with charges in `-i32::MAX..=i32::MAX`.
    /// Standard tori enumerate in Product order; nonstandard torus lattices do not.
    ///
    /// # Examples
    ///
    /// ```
    /// use fusion_symbols::lie::GroupId;
    ///
    /// let t2 = GroupId::torus(2)?;
    /// assert_eq!((t2.semisimple_rank(), t2.torus_rank()), (0, 2));
    /// assert!(GroupId::torus(0).is_err());
    /// # Ok::<(), fusion_symbols::lie::GroupError>(())
    /// ```
    pub fn torus(rank: usize) -> Result<Self, GroupError> {
        if rank == 0 {
            return Err(GroupError::UnsupportedRank {
                family: "torus",
                value: rank,
            });
        }
        Self::cover(&[], rank)
    }

    /// U(n), with `q ≡ Σ i·aᵢ (mod n)` under `(S,z) ↦ zS`.
    /// Fundamental charge is +1, determinant charge is n; U(1) is a torus.
    /// Executes through [`super::LieGroup`]: U(1) and U(2) in the base build,
    /// N ≥ 3 with `lie-generated`. U(1) enumerates 0,1,−1,…; N ≥ 2 returns
    /// [`EnumerationError::NotEnumerable`](crate::category::EnumerationError::NotEnumerable).
    ///
    /// # Examples
    ///
    /// ```
    /// use fusion_symbols::lie::GroupId;
    ///
    /// let u3 = GroupId::u(3)?;
    /// assert!(u3.admits(&[1, 0], &[1])); // fundamental
    /// assert!(!u3.admits(&[1, 0], &[0]));
    /// assert_eq!(GroupId::u(1)?, GroupId::torus(1)?);
    /// # Ok::<(), fusion_symbols::lie::GroupError>(())
    /// ```
    pub fn u(n: usize) -> Result<Self, GroupError> {
        if n == 0 {
            return Err(GroupError::UnsupportedRank {
                family: "u",
                value: n,
            });
        }
        if n == 1 {
            return Self::torus(1);
        }
        Self::congruence(
            &[RootSystem::A(n - 1)],
            1,
            n,
            (0..n).map(|i| (i, if i + 1 == n { 1 } else { -(i as i128 + 1) })),
        )
    }

    /// Ordered root-system blocks; D(2) retains its two-coordinate presentation.
    pub fn root_systems(&self) -> &[RootSystem] {
        &self.0.datum.roots
    }
    /// Total number of Dynkin coordinates.
    pub fn semisimple_rank(&self) -> usize {
        self.0.datum.roots.iter().map(|r| r.rank()).sum()
    }
    /// Number of integer torus charges.
    pub fn torus_rank(&self) -> usize {
        self.0.datum.torus_rank
    }
    /// Canonical row-HNF basis, in Dynkin-then-charge coordinate order.
    /// Allocates an n×n dense matrix, where n is the total rank.
    pub fn character_lattice(&self) -> Vec<Vec<i64>> {
        let n = self.semisimple_rank() + self.torus_rank();
        let mut rows = vec![vec![0; n]; n];
        for (i, row) in rows.iter_mut().enumerate() {
            row[i] = 1;
        }
        for &(i, j, value) in &self.0.datum.hnf {
            rows[i][j] = value;
        }
        rows
    }

    /// Exact lattice admission. Wrong lengths or negative Dynkin labels return
    /// false; signed torus charges are allowed. This predicate never panics.
    ///
    /// ```
    /// use fusion_symbols::lie::GroupId;
    /// assert!(GroupId::su_quotient(3, 3).unwrap().admits(&[1, 1], &[]));
    /// assert!(!GroupId::su_quotient(3, 3).unwrap().admits(&[1, 0], &[]));
    /// assert!(GroupId::u(3).unwrap().admits(&[0, 1], &[-1]));
    /// ```
    pub fn admits(&self, dynkin: &[i64], charges: &[i64]) -> bool {
        if dynkin.len() != self.semisimple_rank()
            || charges.len() != self.torus_rank()
            || dynkin.iter().any(|&a| a < 0)
        {
            return false;
        }
        self.contains_coordinates(dynkin, charges)
    }

    fn contains_coordinates(&self, dynkin: &[i64], charges: &[i64]) -> bool {
        self.0.datum.contains_coordinates(dynkin, charges)
    }
    pub(super) fn is_cover(&self) -> bool {
        self.0.datum.hnf.is_empty()
    }

    /// SU(n), the A(n−1) cover. Requires n ≥ 2.
    ///
    /// # Examples
    ///
    /// ```
    /// use fusion_symbols::lie::{GroupId, RootSystem};
    ///
    /// assert_eq!(GroupId::su(3)?.root_systems(), [RootSystem::A(2)]);
    /// assert!(GroupId::su(1).is_err());
    /// # Ok::<(), fusion_symbols::lie::GroupError>(())
    /// ```
    pub fn su(n: usize) -> Result<Self, GroupError> {
        if n < 2 {
            return Err(GroupError::UnsupportedRank {
                family: "su",
                value: n,
            });
        }
        Self::cover(&[RootSystem::A(n - 1)], 0)
    }
    /// SU(n)/Z_k; k must divide n. Admission is `Σ i·aᵢ ≡ 0 (mod k)`.
    /// The trivial quotient k=1 equals SU(n); k=n gives PSU(n).
    ///
    /// # Examples
    ///
    /// ```
    /// use fusion_symbols::lie::{GroupError, GroupId};
    ///
    /// let so6 = GroupId::su_quotient(4, 2)?; // SU(4)/Z2 = SO(6)
    /// assert!(so6.admits(&[0, 1, 0], &[])); // the 6
    /// assert!(!so6.admits(&[1, 0, 0], &[])); // the 4
    /// assert_eq!(GroupId::su_quotient(4, 3), Err(GroupError::NotACenterSubgroup { n: 4, k: 3 }));
    /// # Ok::<(), fusion_symbols::lie::GroupError>(())
    /// ```
    pub fn su_quotient(n: usize, k: usize) -> Result<Self, GroupError> {
        if n < 2 {
            return Err(GroupError::UnsupportedRank {
                family: "su",
                value: n,
            });
        }
        if k == 0 || !n.is_multiple_of(k) {
            return Err(GroupError::NotACenterSubgroup { n, k });
        }
        Self::congruence(
            &[RootSystem::A(n - 1)],
            0,
            k,
            (0..n - 1).map(|i| (i, i as i128 + 1)),
        )
    }
    /// Sp(m), the C(m/2) cover. Matrix dimension m must be even and ≥ 2.
    ///
    /// # Examples
    ///
    /// ```
    /// use fusion_symbols::lie::{GroupId, RootSystem};
    ///
    /// assert_eq!(GroupId::sp(4)?.root_systems(), [RootSystem::C(2)]);
    /// assert!(GroupId::sp(3).is_err()); // odd matrix dimension
    /// # Ok::<(), fusion_symbols::lie::GroupError>(())
    /// ```
    pub fn sp(m: usize) -> Result<Self, GroupError> {
        Self::cover(&[RootSystem::C(sp_rank(m)?)], 0)
    }
    /// PSp(m); admission is `Σ_(i odd) aᵢ ≡ 0 (mod 2)`.
    ///
    /// # Examples
    ///
    /// ```
    /// use fusion_symbols::lie::GroupId;
    ///
    /// let psp4 = GroupId::psp(4)?; // Sp(4)/Z2 = SO(5)
    /// assert!(psp4.admits(&[0, 1], &[])); // the 5
    /// assert!(!psp4.admits(&[1, 0], &[])); // the defining 4
    /// # Ok::<(), fusion_symbols::lie::GroupError>(())
    /// ```
    pub fn psp(m: usize) -> Result<Self, GroupError> {
        let r = sp_rank(m)?;
        Self::congruence(&[RootSystem::C(r)], 0, 2, (0..r).step_by(2).map(|i| (i, 1)))
    }
    /// Spin(n), the B((n−1)/2) or D(n/2) cover. Matrix dimension n ≥ 3.
    ///
    /// # Examples
    ///
    /// ```
    /// use fusion_symbols::lie::{GroupId, RootSystem};
    ///
    /// assert_eq!(GroupId::spin(5)?.root_systems(), [RootSystem::B(2)]);
    /// assert_eq!(GroupId::spin(6)?.root_systems(), [RootSystem::D(3)]);
    /// assert!(GroupId::spin(5)?.admits(&[0, 1], &[])); // the spinor 4
    /// # Ok::<(), fusion_symbols::lie::GroupError>(())
    /// ```
    pub fn spin(n: usize) -> Result<Self, GroupError> {
        Self::cover(&[orthogonal(n, "spin")?], 0)
    }
    /// SO(n), n ≥ 3. B_r admits `a_r` even; D_r admits
    /// `a_(r−1)+a_r` even (the retained tensor classes `{0,v}`).
    ///
    /// # Examples
    ///
    /// ```
    /// use fusion_symbols::lie::GroupId;
    ///
    /// let so5 = GroupId::so(5)?;
    /// assert!(so5.admits(&[1, 0], &[])); // the vector 5
    /// assert!(!so5.admits(&[0, 1], &[])); // no spinor
    /// # Ok::<(), fusion_symbols::lie::GroupError>(())
    /// ```
    pub fn so(n: usize) -> Result<Self, GroupError> {
        let root = orthogonal(n, "so")?;
        let r = root.rank();
        let start = if matches!(root, RootSystem::B(_)) {
            r - 1
        } else {
            r - 2
        };
        Self::congruence(&[root], 0, 2, (start..r).map(|i| (i, 1)))
    }

    /// PSO(n), the adjoint form. Odd n already gives SO(n).
    ///
    /// For D_r, odd r, admission is κ=0 mod 4 with
    /// `κ = a_r − a_(r−1) + 2 Σ_(i odd ≤ r−2) aᵢ` and generator `[ω_r]=+1`.
    /// Indeed Q is the even-sum sublattice of Z^r and `4ω_r=(2,…,2)∈Q`;
    /// the class of an integral weight is twice its coordinate sum. Slansky
    /// Table 41 (SO(10)) gives `45↦0, 16↦1, 16bar↦−1, 10↦2`.
    /// Slansky's uniform D formula is +κ for r=1 mod 4 and −κ for r=3 mod 4;
    /// our r-uniform generator agrees with duality's `λ_r↦−λ_r`.
    /// For even r, both `p=a_(r−1)+t` and `q=a_r+t` must be even,
    /// where `t=Σ_(i odd ≤ r−2) aᵢ`.
    ///
    /// # Examples
    ///
    /// ```
    /// use fusion_symbols::lie::GroupId;
    ///
    /// assert_eq!(GroupId::pso(5)?, GroupId::so(5)?);
    /// let pso8 = GroupId::pso(8)?;
    /// assert!(pso8.admits(&[0, 1, 0, 0], &[])); // the adjoint 28
    /// assert!(!pso8.admits(&[1, 0, 0, 0], &[])); // not the vector 8
    /// # Ok::<(), fusion_symbols::lie::GroupError>(())
    /// ```
    pub fn pso(n: usize) -> Result<Self, GroupError> {
        let root = orthogonal(n, "pso")?;
        if matches!(root, RootSystem::B(_)) {
            return Self::so(n);
        }
        let r = root.rank();
        if r % 2 == 1 {
            return Self::congruence(
                &[root],
                0,
                4,
                (0..r - 2)
                    .step_by(2)
                    .map(|i| (i, 2))
                    .chain([(r - 2, -1), (r - 1, 1)]),
            );
        }
        let mut hnf = Vec::new();
        hnf.try_reserve_exact(r)
            .map_err(|_| GroupError::SizeOverflow)?;
        for i in (0..r - 2).step_by(2) {
            hnf.push((i, r - 2, 1));
            hnf.push((i, r - 1, 1));
        }
        hnf.push((r - 2, r - 2, 2));
        hnf.push((r - 1, r - 1, 2));
        Ok(Self::named(&[root], 0, hnf))
    }

    /// G₂, the simply connected (and adjoint) form: the center is trivial.
    /// Infallible, like the other exceptional constructors: the rank is fixed.
    /// G₂ coefficients require `lie-generated`.
    ///
    /// # Examples
    ///
    /// ```
    /// use fusion_symbols::lie::{GroupId, RootSystem};
    ///
    /// let g2 = GroupId::g2();
    /// assert_eq!(g2.root_systems(), [RootSystem::G2]);
    /// assert!(g2.admits(&[1, 0], &[])); // trivial center: every label
    /// ```
    pub fn g2() -> Self {
        Self::named(&[RootSystem::G2], 0, Vec::new())
    }
    /// F₄, the simply connected (and adjoint) form: the center is trivial.
    /// Coefficients require `lie-generated`.
    ///
    /// # Examples
    ///
    /// ```
    /// use fusion_symbols::lie::{GroupId, RootSystem};
    ///
    /// assert_eq!(GroupId::f4().root_systems(), [RootSystem::F4]);
    /// assert_eq!(GroupId::f4().semisimple_rank(), 4);
    /// ```
    pub fn f4() -> Self {
        Self::named(&[RootSystem::F4], 0, Vec::new())
    }
    /// Simply connected E₆ (center `Z3`); quotients come from [`Self::new`].
    /// Coefficients require `lie-generated`.
    ///
    /// # Examples
    ///
    /// ```
    /// use fusion_symbols::lie::GroupId;
    ///
    /// assert_eq!(GroupId::e6().semisimple_rank(), 6);
    /// assert!(GroupId::e6().admits(&[1, 0, 0, 0, 0, 0], &[])); // simply connected: every label
    /// ```
    pub fn e6() -> Self {
        Self::named(&[RootSystem::E6], 0, Vec::new())
    }
    /// Simply connected E₇ (center `Z2`); quotients come from [`Self::new`].
    /// Coefficients require `lie-generated`.
    ///
    /// # Examples
    ///
    /// ```
    /// use fusion_symbols::lie::GroupId;
    ///
    /// assert_eq!(GroupId::e7().semisimple_rank(), 7);
    /// assert!(GroupId::e7().admits(&[0, 0, 0, 0, 0, 0, 1], &[])); // simply connected: every label
    /// ```
    pub fn e7() -> Self {
        Self::named(&[RootSystem::E7], 0, Vec::new())
    }
    /// E₈, the simply connected (and adjoint) form: the center is trivial.
    /// Coefficients require `lie-generated`.
    ///
    /// # Examples
    ///
    /// ```
    /// use fusion_symbols::lie::{GroupId, RootSystem};
    ///
    /// assert_eq!(GroupId::e8(), GroupId::cover(&[RootSystem::E8], 0).unwrap());
    /// assert_eq!(GroupId::e8().semisimple_rank(), 8);
    /// ```
    pub fn e8() -> Self {
        Self::named(&[RootSystem::E8], 0, Vec::new())
    }

    /// Half-spin form retaining `[ω_r]` (`λ_r=+1/2`), Slansky's Ss(n).
    /// Requires n ≥ 8 divisible by 4. With `t=Σ_(i odd ≤ r−2) aᵢ`,
    /// admission is `p=a_(r−1)+t` even; the vector class is excluded.
    ///
    /// Naming is by the retained class: killing `z_(ω_r)` retains ω_r for
    /// r=0 mod 4 but ω_(r−1) for r=2 mod 4, since `(ω_r,ω_r)=r/4`.
    /// Slansky Table 36 labels `[ω_4]` sub-s, consistent with Table 41.
    ///
    /// # Examples
    ///
    /// ```
    /// use fusion_symbols::lie::GroupId;
    ///
    /// let ss8 = GroupId::half_spin_plus(8)?;
    /// assert!(ss8.admits(&[0, 0, 0, 1], &[])); // the retained spinor
    /// assert!(!ss8.admits(&[0, 0, 1, 0], &[])); // the other spinor
    /// assert!(!ss8.admits(&[1, 0, 0, 0], &[])); // the vector
    /// # Ok::<(), fusion_symbols::lie::GroupError>(())
    /// ```
    pub fn half_spin_plus(n: usize) -> Result<Self, GroupError> {
        Self::half_spin(n, false)
    }
    /// Half-spin form retaining `[ω_(r−1)]` (`λ_r=−1/2`), Slansky's Sc(n).
    /// Admission is `q=a_r+Σ_(i odd ≤ r−2) aᵢ` even. Same range and retained-class
    /// naming rationale as [`Self::half_spin_plus`].
    ///
    /// # Examples
    ///
    /// ```
    /// use fusion_symbols::lie::GroupId;
    ///
    /// let sc8 = GroupId::half_spin_minus(8)?;
    /// assert!(sc8.admits(&[0, 0, 1, 0], &[]));
    /// assert!(!sc8.admits(&[0, 0, 0, 1], &[]));
    /// # Ok::<(), fusion_symbols::lie::GroupError>(())
    /// ```
    pub fn half_spin_minus(n: usize) -> Result<Self, GroupError> {
        Self::half_spin(n, true)
    }
    fn half_spin(n: usize, minus: bool) -> Result<Self, GroupError> {
        let root = half_spin_root_system(n)?;
        let r = root.rank();
        Self::congruence(
            &[root],
            0,
            2,
            (0..r - 2)
                .step_by(2)
                .chain([r - 2 + usize::from(minus)])
                .map(|i| (i, 1)),
        )
    }

    // Nonzero central-character coefficients are ordered by coordinate. The
    // final one is ±1 modulo m, so eliminating it gives row-HNF directly.
    fn congruence(
        roots: &[RootSystem],
        torus: usize,
        modulus: usize,
        coefficients: impl DoubleEndedIterator<Item = (usize, i128)> + Clone,
    ) -> Result<Self, GroupError> {
        let n = lattice_size(roots, torus)?;
        if modulus == 1 {
            return Self::cover(roots, torus);
        }
        // Bound the entry storage before traversing the coefficients.
        if n.checked_add(1).ok_or(GroupError::SizeOverflow)?
            > isize::MAX as usize / std::mem::size_of::<(usize, usize, i64)>()
        {
            return Err(GroupError::SizeOverflow);
        }
        let m = i64::try_from(modulus).map_err(|_| GroupError::SizeOverflow)?;
        let Some((p, c)) = coefficients
            .clone()
            .rev()
            .find(|&(_, c)| c.rem_euclid(i128::from(m)) != 0)
        else {
            return Self::cover(roots, torus);
        };
        let inverse = if c.rem_euclid(i128::from(m)) == 1 {
            1
        } else {
            -1
        };
        debug_assert_eq!((c * inverse).rem_euclid(i128::from(m)), 1);
        let entries = coefficients
            .map(|(i, c)| (i, p, (-c * inverse).rem_euclid(i128::from(m)) as i64))
            .filter(|&(i, _, value)| i != p && value != 0);
        let mut hnf = Vec::new();
        hnf.try_reserve_exact(
            entries
                .clone()
                .count()
                .checked_add(1)
                .ok_or(GroupError::SizeOverflow)?,
        )
        .map_err(|_| GroupError::SizeOverflow)?;
        hnf.extend(entries);
        hnf.push((p, p, m));
        Ok(Self::named(roots, torus, hnf))
    }

    fn named(roots: &[RootSystem], torus_rank: usize, hnf: Vec<(usize, usize, i64)>) -> Self {
        let datum = Datum {
            roots: roots.into(),
            torus_rank,
            hnf: hnf.into(),
        };
        // Roots have trivial central character; check the construction at small ranks.
        debug_assert!(
            datum.roots.iter().map(|r| r.rank()).sum::<usize>() + torus_rank > 64
                || datum.contains_roots()
        );
        datum.intern()
    }
}

// Validate root domains and the rank sum; dense sizes are checked only by new.
fn lattice_size(roots: &[RootSystem], torus: usize) -> Result<usize, GroupError> {
    let mut n = torus;
    for &root in roots {
        let (family, valid) = match root {
            RootSystem::A(r) => ("A", r >= 1),
            RootSystem::B(r) => ("B", r >= 1),
            RootSystem::C(r) => ("C", r >= 1),
            RootSystem::D(r) => ("D", r >= 2),
            _ => ("exceptional", true),
        };
        if !valid {
            return Err(GroupError::UnsupportedRank {
                family,
                value: root.rank(),
            });
        }
        n = n.checked_add(root.rank()).ok_or(GroupError::SizeOverflow)?;
    }
    Ok(n)
}

// Row i is α_i expressed in fundamental weights: <α_i, α_j∨>.
// Bourbaki B has its short root last, C its long root last; D branches at r−2.
// E has chain 1–3–4–5–… and node 2 attached to 4; F's first two roots are long,
// and G's first root is short. D2 consists of two disconnected A1 roots.
pub(super) fn cartan(root: RootSystem, i: usize, j: usize) -> i64 {
    if i == j {
        return 2;
    }
    let r = root.rank();
    let adjacent = match root {
        RootSystem::D(_) => {
            (i < r - 2 && j == i + 1)
                || (j < r - 2 && i == j + 1)
                || (r >= 3 && ((i == r - 3 && j == r - 1) || (j == r - 3 && i == r - 1)))
        }
        RootSystem::E6 | RootSystem::E7 | RootSystem::E8 => {
            matches!((i, j), (0, 2) | (2, 0) | (1, 3) | (3, 1))
                || (i >= 2 && j >= 2 && i.abs_diff(j) == 1)
        }
        _ => i.abs_diff(j) == 1,
    };
    if !adjacent {
        return 0;
    }
    match root {
        RootSystem::B(_) if i + 2 == r && j + 1 == r => -2,
        RootSystem::C(_) if i + 1 == r && j + 2 == r => -2,
        RootSystem::F4 if i == 1 && j == 2 => -2,
        RootSystem::G2 if i == 1 && j == 0 => -3,
        _ => -1,
    }
}

/// The centre `P/Q` of the simply connected group of a root system, whose
/// elements are the classes of [`root_class`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Center {
    /// `Z_m`; a class is its residue in `0..m`.
    Cyclic(u32),
    /// `Z2 × Z2`; a class is the two bits `p + 2q`.
    Klein,
}
impl Center {
    pub(crate) fn of(root: RootSystem) -> Self {
        match root {
            // A rank whose Cartan matrix exists has `r² < 2^61` entries.
            RootSystem::A(r) => Self::Cyclic(u32::try_from(r + 1).expect("rank + 1 fits u32")),
            RootSystem::B(_) | RootSystem::C(_) | RootSystem::E7 => Self::Cyclic(2),
            RootSystem::D(r) if !r.is_multiple_of(2) => Self::Cyclic(4),
            RootSystem::D(_) => Self::Klein,
            RootSystem::E6 => Self::Cyclic(3),
            RootSystem::G2 | RootSystem::F4 | RootSystem::E8 => Self::Cyclic(1),
        }
    }
    pub(crate) fn add(self, x: u32, y: u32) -> u32 {
        match self {
            Self::Cyclic(m) => {
                let s = u64::from(x) + u64::from(y);
                (if s >= u64::from(m) {
                    s - u64::from(m)
                } else {
                    s
                }) as u32
            }
            Self::Klein => x ^ y,
        }
    }
    pub(crate) fn neg(self, x: u32) -> u32 {
        match self {
            Self::Cyclic(m) if x != 0 => m - x,
            _ => x,
        }
    }
}

/// The class in `P/Q` of the weight with Dynkin label `a` (Bourbaki
/// numbering), as an element of [`Center::of`]. Its kernel is the root
/// lattice, so `N^c_{ab} = 0` unless `cls(a) + cls(b) = cls(c)`. The
/// classical characters are the admission coefficients of `su_quotient(n, n)`,
/// `so`, `psp` and `pso`; E6 and E7 have `a1 − a3 + a5 − a6 (mod 3)` and
/// `a2 + a5 + a7 (mod 2)`.
pub(crate) fn root_class(root: RootSystem, a: &[i64]) -> u32 {
    let r = a.len();
    let form = |m: i128, c: &dyn Fn(usize) -> i128| {
        a.iter()
            .enumerate()
            .fold(0, |s, (i, &x)| (s + c(i) * i128::from(x)).rem_euclid(m)) as u32
    };
    // `t = Σ_(i odd ≤ r−2) aᵢ` of the D characters, 0-based.
    let t = |i: usize| i + 2 < r && i.is_multiple_of(2);
    match root {
        RootSystem::A(_) => form(r as i128 + 1, &|i| i as i128 + 1),
        RootSystem::B(_) => form(2, &|i| i128::from(i + 1 == r)),
        RootSystem::C(_) => form(2, &|i| i128::from(i.is_multiple_of(2))),
        RootSystem::D(_) if !r.is_multiple_of(2) => form(4, &|i| match r - i {
            1 => 1,
            2 => -1,
            _ => 2 * i128::from(t(i)),
        }),
        RootSystem::D(_) => {
            form(2, &|i| i128::from(t(i) || i + 2 == r))
                + 2 * form(2, &|i| i128::from(t(i) || i + 1 == r))
        }
        RootSystem::E6 => form(3, &|i| [1, 0, -1, 0, 1, -1][i]),
        RootSystem::E7 => form(2, &|i| [0, 1, 0, 0, 1, 0, 1][i]),
        RootSystem::G2 | RootSystem::F4 | RootSystem::E8 => 0,
    }
}

fn sp_rank(m: usize) -> Result<usize, GroupError> {
    if m < 2 || !m.is_multiple_of(2) {
        return Err(GroupError::UnsupportedRank {
            family: "sp",
            value: m,
        });
    }
    Ok(m / 2)
}

/// `B((n-1)/2)` or `D(n/2)`, from the matrix dimension `n ≥ 3`.
fn orthogonal(n: usize, family: &'static str) -> Result<RootSystem, GroupError> {
    match n {
        n if n < 3 => Err(GroupError::UnsupportedRank { family, value: n }),
        n if n % 2 == 1 => Ok(RootSystem::B((n - 1) / 2)),
        n => Ok(RootSystem::D(n / 2)),
    }
}

fn half_spin_root_system(n: usize) -> Result<RootSystem, GroupError> {
    // n = 2r with r even ⇔ n ≡ 0 (mod 4); r ≥ 4 keeps D_r semisimple and the
    // two chiralities distinct.
    if n < 8 || !n.is_multiple_of(4) {
        return Err(GroupError::UnsupportedRank {
            family: "half_spin",
            value: n,
        });
    }
    Ok(RootSystem::D(n / 2))
}

#[cfg(test)]
mod tests {
    use super::{GroupId, RootSystem};
    use std::hash::BuildHasher;

    fn roots_to_rank_8() -> Vec<RootSystem> {
        let mut roots = vec![
            RootSystem::G2,
            RootSystem::F4,
            RootSystem::E6,
            RootSystem::E7,
            RootSystem::E8,
        ];
        for r in 1..=8 {
            roots.extend([RootSystem::A(r), RootSystem::B(r), RootSystem::C(r)]);
            if r >= 2 {
                roots.push(RootSystem::D(r));
            }
        }
        roots
    }

    /// The centre class map has kernel exactly the root lattice: every simple
    /// root is in class 0 (`Q ⊆ ker`), and the fundamental weights generate a
    /// group of order `det C = |P/Q|`.
    #[test]
    fn centre_class_kernel_is_the_root_lattice() {
        use super::{cartan, root_class, Center};
        for root in roots_to_rank_8() {
            let r = root.rank();
            let rows: Vec<Vec<i64>> = (0..r)
                .map(|i| (0..r).map(|j| cartan(root, i, j)).collect())
                .collect();
            for row in &rows {
                assert_eq!(root_class(root, row), 0, "{root:?} {row:?}");
            }
            // Bareiss elimination: exact integer determinant.
            let mut m: Vec<Vec<i128>> = rows
                .iter()
                .map(|w| w.iter().map(|&x| x.into()).collect())
                .collect();
            let mut prev = 1;
            for k in 0..r - 1 {
                assert_ne!(m[k][k], 0, "{root:?}: Cartan leading minors are positive");
                for i in k + 1..r {
                    for j in k + 1..r {
                        m[i][j] = (m[i][j] * m[k][k] - m[i][k] * m[k][j]) / prev;
                    }
                }
                prev = m[k][k];
            }
            let det = m[r - 1][r - 1];
            let center = Center::of(root);
            let generators: Vec<u32> = (0..r)
                .map(|i| root_class(root, &(0..r).map(|j| i64::from(i == j)).collect::<Vec<_>>()))
                .collect();
            let mut group = std::collections::BTreeSet::from([0]);
            loop {
                let next: std::collections::BTreeSet<u32> = group
                    .iter()
                    .flat_map(|&x| generators.iter().map(move |&g| center.add(x, g)))
                    .chain(group.iter().copied())
                    .collect();
                if next == group {
                    break;
                }
                group = next;
            }
            assert_eq!(group.len() as i128, det, "{root:?}");
            for &x in &group {
                assert_eq!(center.add(x, center.neg(x)), 0, "{root:?}");
            }
        }
    }

    /// The class map agrees with the admission of the adjoint and orthogonal
    /// forms, whose kernel is the root lattice too.
    #[test]
    fn centre_class_matches_named_quotient_admission() {
        use super::root_class;
        for r in 2..=5 {
            let forms = [
                (
                    RootSystem::A(r),
                    GroupId::su_quotient(r + 1, r + 1).unwrap(),
                ),
                (RootSystem::B(r), GroupId::so(2 * r + 1).unwrap()),
                (RootSystem::C(r), GroupId::psp(2 * r).unwrap()),
                (RootSystem::D(r + 1), GroupId::pso(2 * r + 2).unwrap()),
            ];
            for (root, group) in forms {
                let n = root.rank();
                for k in 0..3usize.pow(n as u32) {
                    let a: Vec<i64> = (0..n)
                        .map(|i| (k / 3usize.pow(i as u32) % 3) as i64)
                        .collect();
                    assert_eq!(
                        group.admits(&a, &[]),
                        root_class(root, &a) == 0,
                        "{root:?} {a:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn equal_presentations_share_one_datum_and_keep_content_equality_and_hash() {
        // U(2) from its explicit basis and from the named constructor.
        let named = GroupId::u(2).unwrap();
        let explicit = GroupId::new(&[RootSystem::A(1)], 1, &[vec![1, 1], vec![0, 2]]).unwrap();
        assert!(std::ptr::eq(named.0, explicit.0));
        assert_eq!(named, explicit);
        let hasher = std::collections::hash_map::RandomState::new();
        assert_eq!(hasher.hash_one(&named), hasher.hash_one(&explicit));
        // A different lattice over the same roots is a different group.
        let su2_u1 = GroupId::cover(&[RootSystem::A(1)], 1).unwrap();
        assert_ne!(named, su2_u1);
        assert!(!std::ptr::eq(named.0, su2_u1.0));
        // Labels of one group carry the same identity.
        let g = crate::lie::LieGroup::new(GroupId::su(2).unwrap()).unwrap();
        let (a, b) = (g.irrep(&[1]).unwrap(), g.irrep(&[2]).unwrap());
        assert!(std::ptr::eq(a.group.0, b.group.0));
        assert!(std::ptr::eq(a.group.0, GroupId::su(2).unwrap().0));
    }

    #[test]
    fn group_hash_is_the_stored_content_hash_and_separates_lattices() {
        use crate::cache::FoldBuild;
        let u2 = GroupId::u(2).unwrap();
        let su2_u1 = GroupId::cover(&[RootSystem::A(1)], 1).unwrap();
        for g in [&u2, &su2_u1] {
            assert_eq!(g.0.hash, FoldBuild.hash_one(&g.0.datum));
        }
        // Same roots and torus, different HNF: a fixed hasher tells them apart.
        assert_ne!(FoldBuild.hash_one(&u2), FoldBuild.hash_one(&su2_u1));
    }
}
