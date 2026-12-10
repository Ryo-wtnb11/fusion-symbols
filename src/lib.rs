//! Fusion-category and representation data for symmetric tensors: labels,
//! fusion multiplicities, dimensions, duals, Frobenius–Schur data, F/R/A/B
//! symbols and Clebsch–Gordan coefficients (CGC).
//!
//! Families: compact connected Lie groups through [`lie::LieGroup`] — SU(N),
//! SO(N), Spin(N), Sp(2r), G₂, F₄, E₆, E₇, E₈, U(N), tori, their products and
//! central quotients;
//! closed-form [`lie::U1`] and CU(1) = O(2) ([`lie::CU1`]); cyclic groups
//! [`finite::ZN`]; fermion parity
//! [`fermion::FermionParity`]; the closed-form anyon category SU(2)_k
//! ([`anyon::SU2k`]); tabulated unitary multiplicity-free categories
//! ([`table`]); and ordered Deligne products of all of these ([`mod@product`]).
//!
//! Not provided: disconnected groups other than CU(1), and finite
//! non-abelian Rep(G).
//!
//! Lie-group coefficients are computed on demand for any admissible labels;
//! there is no precomputed table or label cutoff. This crate holds only the
//! mathematics: tensors, fusion trees and contraction belong to the consumer.
//!
//! # Quick start
//!
//! Build a group from a [`lie::GroupId`], create irreps from Dynkin labels (and
//! torus charges, or an SU(2) spin), and query symbols through [`category::FusionCategory`].
//! Dynkin labels are the coordinates of the highest weight in the fundamental
//! weights, numbered as in Bourbaki: SU(3) `[1, 0]` is the 3 and `[1, 1]` the
//! adjoint 8. The [Dynkin labels] guide explains them and lists common irreps.
//!
//! ```
//! use fusion_symbols::category::{FusionCategory, SymbolBlock};
//! use fusion_symbols::lie::{GroupId, HalfInt, LieGroup};
//!
//! let su2 = LieGroup::new(GroupId::su(2)?)?;
//! let half = su2.irrep_spin(HalfInt::new(1, 2)?)?;
//! let unit = su2.unit();
//! assert_eq!(su2.nsymbol(&half, &half, &unit)?, 1);
//! let f = su2.f_symbol(&half, &half, &half, &half, &unit, &unit)?;
//! assert_eq!(f.get([0, 0, 0, 0]), -0.5);
//! let r = su2.r_symbol(&half, &half, &unit)?;
//! assert_eq!(r.get([0, 0]), -1.0);
//!
//! // U(2): an SU(2) label followed by a U(1) charge of the same parity.
//! let u2 = LieGroup::new(GroupId::u(2)?)?;
//! let fundamental = u2.irrep_with_charges(&[1], &[1])?;
//! assert_eq!(u2.dim(&fundamental), 2.0);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! Products combine categories factorwise:
//!
//! ```
//! use fusion_symbols::{finite::ZN, category::FusionCategory,
//!     fermion::{FermionParity, FermionParityIrrep}, product::Product};
//! let cat = Product::new((ZN::new(2).unwrap(), FermionParity));
//! let odd = (cat.factors().0.unit(), FermionParityIrrep::ODD);
//! assert_eq!(cat.twist(&odd)?, -1.0);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! # Where to look
//!
//! | You want | Go to |
//! |---|---|
//! | The shared category contract, symbol blocks, CGC and identity residuals | [`category`] |
//! | Classifying a group and its global form | [`lie::GroupId`] |
//! | Any supported Lie group as a category | [`lie::LieGroup`], objects [`lie::LieIrrep`] |
//! | U(1) with `Copy` labels; CU(1) = O(2) | [`lie::U1`], [`lie::CU1`] |
//! | Z_N; fermion parity | [`finite::ZN`]; [`fermion::FermionParity`] |
//! | SU(2)_k anyons in closed form, `1 ≤ k ≤ 30` | [`anyon::SU2k`] |
//! | Fibonacci, Ising and other AnyonWiki categories | [`table::TableCategory`] |
//! | Deligne products, tuples or runtime-length vectors | [`mod@product`] |
//! | Cache budgets, statistics, trimming | [`cache`] |
//!
//! # Features
//!
//! - **base** (`default-features = false`): everything except the items below,
//!   including every rank-one and D₂ Lie factor, tori and U(2), exact SU(2)
//!   values, all closed-form families, rank ≤ 4 [`table`] categories (74),
//!   products and caches. Exact arithmetic uses required Malachite 0.14
//!   dependencies (LGPL-3.0-only); there is no dense linear algebra.
//! - **`lie-generated`** (default): admits A, B, C factors of rank ≥ 2, D
//!   factors of rank ≥ 3 and the exceptional types, that is SU(N ≥ 3),
//!   SO(N ≥ 5), Spin(N ≥ 5), Sp(2r ≥ 4), U(N ≥ 3), G₂, F₄, E₆, E₇, E₈ and
//!   products containing them. Every build compiles the same exact Cartan
//!   engine, so the feature selects capability, never a value. Generation is
//!   sequential; the caller owns parallelism.
//! - **`anyonwiki-unitary`**: the 303 rank 5–7 [`table`] categories (embedded
//!   data only).
//! - **`disk-cache`**: an opt-in SQLite file for generated coefficients
//!   (Cartan-engine CGC channels, Frobenius–Schur phases, F and R blocks),
//!   enabled at run time with `cache::enable_disk_cache`. Adds `rusqlite`
//!   with bundled SQLite (a C compiler is needed to build it); nothing touches
//!   the disk until that call.
//!
//! Public exact values use `malachite_nz::natural::Natural` for dimensions,
//! `malachite_nz::integer::Integer` for signed integers, and
//! `malachite_q::Rational` for rationals. These types are not re-exported;
//! users name them through the Malachite crates directly.
//!
//! # Exactness and conventions
//!
//! Labels, dimensions, duals, Frobenius–Schur indicators and fusion
//! multiplicities are exact. SU(2) values are exact rationals under a square
//! root, rounded once to `f64`. Every simple Lie factor's CGC, F, R, A and B
//! are exact until one rounding to `f64`, as are products of such factors,
//! so they are bit-identical across builds; generation-time
//! gates return typed errors on failure and never alter a value. Closed-form
//! families use `f64`; [`table`] uses [`num_complex::Complex64`].
//! [`anyon::SU2k`] uses `Complex64` values evaluated in `f64` and not correctly
//! rounded, within its documented accuracy. Index order
//! follows TensorKitSectors.jl (`F^{abc}_d[e, f]` with `e ∈ a ⊗ b`,
//! `f ∈ b ⊗ c`; `R^{ab}_c`). Closed forms use TensorKitSectors' gauge (SU(2)_k
//! its q-deformation);
//! [`table`] keeps AnyonWiki's; generated Lie coefficients follow the frozen
//! gauge specifications. A value change is a breaking release, announced in
//! the CHANGELOG.
//!
//! # Documentation
//!
//! - [User guide]: task-oriented — choose a category, build groups and labels,
//!   query symbols and CGC, use products and tables, handle errors and caches.
//! - [Dynkin labels]: numbering, common irreps, dimensions, duals and U(N) charges.
//! - [`docs/overview.md`]: capability boundaries and contracts.
//! - [Caches and reproducibility][guide-resources].
//! - [`docs/gauge.md`] / [`docs/gauge_cartan.md`]: the frozen gauge
//!   specifications.
//! - [`docs/references.md`] and [`docs/references_categories.md`]: algorithm
//!   and data provenance.
//!
//! [User guide]: https://github.com/Ryo-wtnb11/fusion-symbols/blob/main/docs/user-guide/README.md
//! [Dynkin labels]: https://github.com/Ryo-wtnb11/fusion-symbols/blob/main/docs/user-guide/labels.md
//! [`docs/gauge_cartan.md`]: https://github.com/Ryo-wtnb11/fusion-symbols/blob/main/docs/gauge_cartan.md
//! [guide-resources]: https://github.com/Ryo-wtnb11/fusion-symbols/blob/main/docs/user-guide/resources.md
//! [`docs/overview.md`]: https://github.com/Ryo-wtnb11/fusion-symbols/blob/main/docs/overview.md
//! [`docs/references.md`]: https://github.com/Ryo-wtnb11/fusion-symbols/blob/main/docs/references.md
//! [`docs/references_categories.md`]: https://github.com/Ryo-wtnb11/fusion-symbols/blob/main/docs/references_categories.md
//! [`docs/gauge.md`]: https://github.com/Ryo-wtnb11/fusion-symbols/blob/main/docs/gauge.md
#![warn(missing_docs)]

// Per-thread allocation counters for the allocation tests. Test-only, so the
// library allocator contract is unchanged, and per-thread, so concurrently
// running tests do not disturb each other. Only requests that reach Rust's
// System allocator are seen.
#[cfg(all(test, feature = "lie-generated"))]
#[global_allocator]
static TEST_ALLOCATOR: audit_alloc::TrackingAllocator = audit_alloc::TrackingAllocator;

#[cfg(all(test, feature = "lie-generated"))]
mod audit_alloc {
    use std::alloc::{GlobalAlloc, Layout, System};

    std::thread_local! {
        static THREAD_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
        static THREAD_LIVE: std::cell::Cell<isize> = const { std::cell::Cell::new(0) };
        static THREAD_PEAK: std::cell::Cell<isize> = const { std::cell::Cell::new(0) };
    }

    fn count_thread_call() {
        let _ = THREAD_CALLS.try_with(|n| n.set(n.get() + 1));
    }

    fn count_thread_live(delta: isize) {
        let _ = THREAD_LIVE.try_with(|n| {
            n.set(n.get() + delta);
            let _ = THREAD_PEAK.try_with(|p| p.set(p.get().max(n.get())));
        });
    }

    pub(crate) struct TrackingAllocator;

    unsafe impl GlobalAlloc for TrackingAllocator {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            let ptr = unsafe { System.alloc(layout) };
            if !ptr.is_null() {
                count_thread_call();
                count_thread_live(layout.size() as isize);
            }
            ptr
        }

        unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
            let ptr = unsafe { System.alloc_zeroed(layout) };
            if !ptr.is_null() {
                count_thread_call();
                count_thread_live(layout.size() as isize);
            }
            ptr
        }

        unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
            unsafe { System.dealloc(ptr, layout) };
            count_thread_live(-(layout.size() as isize));
        }

        unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
            let new = unsafe { System.realloc(ptr, layout, size) };
            if !new.is_null() {
                count_thread_live(size as isize - layout.size() as isize);
                if size >= layout.size() {
                    count_thread_call();
                }
            }
            new
        }
    }

    /// Successful allocation requests made by the calling thread.
    pub(crate) fn thread_allocation_calls() -> usize {
        THREAD_CALLS.try_with(std::cell::Cell::get).unwrap_or(0)
    }

    /// Bytes allocated minus bytes freed by the calling thread.
    pub(crate) fn thread_live_bytes() -> isize {
        THREAD_LIVE.try_with(std::cell::Cell::get).unwrap_or(0)
    }

    /// Starts a peak scope on the calling thread: returns its live bytes
    /// (signed, since memory freed here may have been allocated elsewhere)
    /// and resets the thread's high-water mark to them.
    pub(crate) fn start_peak() -> isize {
        let live = thread_live_bytes();
        let _ = THREAD_PEAK.try_with(|p| p.set(live));
        live
    }

    /// Highest live bytes of the calling thread since its last
    /// [`start_peak`].
    pub(crate) fn thread_peak_bytes() -> isize {
        THREAD_PEAK.try_with(std::cell::Cell::get).unwrap_or(0)
    }

    /// A peak scope measures only its own requests: it starts at the
    /// thread's signed live bytes, here negative after freeing memory another
    /// thread allocated, and a smaller scope after a larger one does not
    /// inherit the larger peak.
    #[test]
    fn peak_scopes_start_at_the_signed_baseline() {
        let foreign = std::thread::spawn(|| vec![1u8; 1 << 20]).join().unwrap();
        drop(foreign);
        assert!(thread_live_bytes() < 0, "the baseline is negative");
        for size in [1 << 16, 1 << 10] {
            let base = start_peak();
            let scratch: Vec<u8> = Vec::with_capacity(size);
            drop(scratch);
            assert_eq!(thread_peak_bytes() - base, size as isize);
            assert_eq!(thread_live_bytes(), base);
        }
    }
}

pub mod cache;

pub mod lie;

mod exact;
mod primefactor;
// The one conversion from exact values to `f64`, and the gates on rounded
// CGC channels.
mod rounding;

// Width planner and stage runner of `lie::prefill`'s parallel sections.
mod stage;
mod width;

// F and R contractions and block gates of the Cartan engine.
mod frcore;

// Module docs are the files' inner `//!` docs: an outer `///` here would make
// rustdoc resolve their intra-doc links in the crate-root scope.
pub mod anyon;
pub mod category;
pub mod fermion;
pub mod finite;
pub mod table;

pub mod product;

// The README and user guide are compiled as doctests so their examples track
// the public API; they use higher-rank groups, so they run with `lie-generated`.
#[cfg(all(doctest, feature = "lie-generated"))]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;

#[cfg(all(doctest, feature = "lie-generated"))]
#[doc = include_str!("../docs/user-guide/README.md")]
struct UserGuideDoctests;

#[cfg(all(doctest, feature = "lie-generated"))]
#[doc = include_str!("../docs/user-guide/getting-started.md")]
struct UserGuideGettingStartedDoctests;

#[cfg(all(doctest, feature = "lie-generated"))]
#[doc = include_str!("../docs/user-guide/labels.md")]
struct UserGuideLabelsDoctests;

#[cfg(all(doctest, feature = "lie-generated"))]
#[doc = include_str!("../docs/user-guide/resources.md")]
struct UserGuideResourcesDoctests;
