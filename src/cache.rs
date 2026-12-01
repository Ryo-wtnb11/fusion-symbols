//! Bounded, thread-safe coefficient caches, and the process-local policy that
//! bounds them.
//!
//! Coefficient generation is the expensive step, so `fusion-symbols` caches,
//! one tier per data kind: exact SU(2) Wigner 6j symbols keyed by canonical
//! Regge classes; F symbols (SU(2) closed-form scalars and Cartan-engine
//! blocks); R blocks; exact simple-Lie tensor products; and the Cartan engine's
//! CGC construction data (irrep modules, exact channels with their rounded
//! views, highest-weight seeds, norm tables and computed Frobenius–Schur
//! phases). Each tier keys on the presented root system and the
//! ordered labels, has one process-wide limit shared by every group, and is a
//! byte-weighted CLOCK cache whose hits take no lock. Generated duals are owned
//! by their label payloads.
//!
//! # What a consumer needs from this module
//!
//! - **A ceiling.** The sum of [`CoefficientCacheBudgets::limit`] over
//!   [`CoefficientCacheTier::ALL`] bounds *cache-owned entry charge*, not RSS:
//!   each tier is bounded by its own cap.
//! - **A smaller ceiling, if you want one.** [`configure_cache_budgets`],
//!   once, before first use. Shrink-only.
//! - **Observation.** [`tier_stats`] for one tier; iterate
//!   [`CoefficientCacheTier::ALL`] for every tier.
//! - **Warming.** [`crate::lie::prefill`] evaluates a batch of Lie-group
//!   coefficients in one reset epoch on the caller's execution token.
//! - **Release.** [`trim_to`] (one tier, unspecified removal order) and [`reset`] (all
//!   tiers). Both act on process-global state, so **a library must not call
//!   them** — exactly one component in a process owns that policy.
//!
//! ```
//! use fusion_symbols::cache::{cache_budgets, tier_stats, CoefficientCacheTier};
//!
//! use fusion_symbols::category::FusionCategory;
//! use fusion_symbols::lie::{GroupId, LieGroup};
//!
//! let su2 = LieGroup::new(GroupId::su(2)?)?;
//! let one = su2.irrep(&[2])?;
//! let _ = su2.f_symbol(&one, &one, &one, &one, &one, &one)?;
//! let base = [
//!     CoefficientCacheTier::Wigner6j,
//!     CoefficientCacheTier::FSymbol,
//!     CoefficientCacheTier::Cgc,
//! ];
//! let bytes: usize = base.into_iter().map(|tier| tier_stats(tier).bytes).sum();
//! let ceiling: usize = CoefficientCacheTier::ALL
//!     .iter()
//!     .map(|&tier| cache_budgets().limit(tier))
//!     .sum();
//! assert!(bytes <= ceiling);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! The task-oriented version is in the [User Guide].
//!
//! [User Guide]: https://github.com/Ryo-wtnb11/fusion-symbols/blob/main/docs/user-guide/resources.md
//!
//! # Why a cache at all
//!
//! In the tensor-network consumption pattern the same small labels recur many
//! thousands of times, so a warm hit should cost a hash lookup rather than a
//! fresh big-rational Racah sum or Cartan-engine channel. WignerSymbols.jl
//! v2.0.0 caches transparently inside `wigner6j` (per-kind `LRU`
//! dicts keyed by canonical Regge labels); this crate follows that model but
//! bounds the cache by policy — Julia's caches are effectively unbounded in
//! entries.
//!
//! # Why no gauge/version key component (in-process)
//!
//! A canonical Regge class names exactly one exact symbol value, and a Cartan
//! engine key (presented root system and ordered labels) names exactly one
//! value of the frozen gauge. Every value is a deterministic function of its
//! key, so within one process the key is complete: no gauge tag and no
//! algorithm-version tag can change which value it maps to. Global forms only
//! restrict which labels exist and are not part of any key.
//!
//! # What may be persisted to disk
//!
//! The tiers themselves are process-local. With the `disk-cache` feature, an
//! application may additionally enable one SQLite file
//! (`enable_disk_cache`) that serves the *generated* values on a miss:
//! Cartan-engine exact CGC channels, their highest-weight seeds and the
//! irreps' norm tables, computed Frobenius–Schur phases, and Cartan F and R
//! blocks. Only exact CGC data is persisted: a rounded channel is derived
//! from its exact row after a load as after a generation, and is never
//! stored. F and R rows hold their exact blocks, the authority of their
//! rounded views. Loading those costs far less than
//! generating them. The exact SU(2) 6j symbols and the SU(2) F scalar are
//! never persisted, because computing them is cheaper than loading them
//! (about 1 µs against about 10 µs). Irrep modules and products are
//! construction data and stay in memory. A persisted value is identified by the storage schema and this
//! crate's major.minor version: any change that can move a coefficient ships
//! as a breaking release (`docs/gauge.md`, "Status"), so a released version
//! names exactly one value per key. Unreleased builds give no such guarantee
//! and should use a disposable path.
//!
//! # Resource contract (static partition)
//!
//! Every tier is bounded independently by a per-tier entry and retained-charge
//! cap; the documented aggregate caps are their sums. This is a **static
//! partition, not a dynamic shared pool**: a shared budget would couple
//! eviction across tiers whose entries differ wildly in size (big-rational
//! exact symbols, `f64` scalars, irrep modules) and whose hit patterns are
//! unrelated, for no measured benefit. Because each per-tier charged-entry cap
//! is enforced, the aggregate charged-entry bound holds as a corollary rather
//! than needing global enforcement. The charge covers entries currently owned
//! by the cache, including each entry's table node and ring position. It
//! excludes the retained capacity of the slot table and the ring, allocator
//! metadata and RSS, transient or external clones, values returned through
//! public APIs, and the working memory of a generation in flight. Memory of a
//! removed entry is released once concurrent hits finish: at most one
//! reclamation batch per retiring thread stays pending until that thread
//! retires more entries.
//! Per-tier statistics are exposed via [`tier_stats`]; reset ownership is on
//! [`reset`].

use malachite_base::num::logic::traits::SignificantBits;
use std::hash::{BuildHasher, Hash};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, LazyLock, OnceLock};

use crate::category::sealed::{LeafBuf, LeafLabel, LeafRef, SymbolKind, View};
use crate::category::{FBlock, RBlock, SymbolBlock};
use crate::exact::radical::RadicalBlock;
use crate::exact::SignedSqrtRational;
use crate::lie::general::cgc::exact::{ExactCgc, HighestColumn, NormTable};
use crate::lie::general::cgc::{CgcChannel, Ladders};
use crate::lie::general::roots::{Multiplicities, Product, ProductValue};
use crate::lie::su2::{FKey, Regge6j};
use crate::lie::RootSystem;

mod clock;
#[cfg(test)]
use clock::Equivalent;
#[cfg(test)]
pub(crate) use clock::SEARCHES;
#[cfg(feature = "disk-cache")]
pub(crate) mod disk;
#[cfg(feature = "disk-cache")]
pub(crate) use disk::through;
#[cfg(feature = "disk-cache")]
pub use disk::{
    clear_disk_cache, disk_cache_stats, enable_disk_cache, DiskCacheError, DiskCacheStats,
};
mod fingerprint;
use fingerprint::{fold, key_hash, P1, P2, P3};
pub(crate) use fingerprint::{label_hash, FoldBuild, Label};

/// Default entry cap of the Wigner and F tiers. Matches the reference order of
/// magnitude (WignerSymbols.jl uses `10^6`); the retained-charge cap is the real
/// backstop.
const DEFAULT_MAX_ENTRIES: usize = 1 << 20;

/// Default retained-charge cap of the Wigner, F and R tiers. At the ~O(1)-limb
/// sizes typical of small-label TN work an entry charges well under a
/// kilobyte, so 64 MiB holds a large working set while bounding the
/// conservative charge of cache-owned entries, not allocator-live memory or RSS.
const DEFAULT_MAX_BYTES: usize = 64 << 20;

/// Entry cap of the R tier; the retained-charge cap is the real backstop.
const R_MAX_ENTRIES: usize = 1 << 16;

/// Entry cap of the CGC tier; the retained-charge cap is the real backstop.
const CGC_MAX_ENTRIES: usize = 1 << 16;
/// Retained-charge cap of the CGC tier (256 MiB): irrep modules, exact
/// channels and their rounded views are far larger than a symbol. It holds the whole working set of a
/// pentagon through the G2 `N = 2` vertex `27 ⊗ 27 → 27` (about 150 MiB
/// estimated).
const CGC_MAX_BYTES: usize = 256 << 20;

/// Entry cap of the Product tier; the retained-charge cap is the real backstop.
const PRODUCT_MAX_ENTRIES: usize = 1 << 16;

/// Strong and weak reference counts heading every `Arc` allocation; charged
/// with each shared label, product or channel payload so retained bytes stay
/// conservative.
pub(crate) const ARC_COUNTS_BYTES: usize = 2 * std::mem::size_of::<usize>();

/// Process-local retained-charge limits for coefficient-cache tiers.
///
/// [`configure_cache_budgets`] accepts this value once, before the first cache
/// operation or cache-policy observation. Zero keeps computing values but
/// retains none for that tier. [`Default`] is the compiled policy and also the
/// maximum accepted policy; budgets can only shrink it.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CoefficientCacheBudgets {
    /// Exact Wigner 6j retained-charge cap.
    wigner_6j_bytes: usize,
    /// F-symbol retained-charge cap.
    f_symbol_bytes: usize,
    /// R-symbol retained-charge cap.
    r_symbol_bytes: usize,
    /// Exact simple-Lie Product retained-charge cap.
    product_bytes: usize,
    /// Cartan-engine CGC retained-charge cap.
    cgc_bytes: usize,
}

/// One coefficient-cache tier, per data kind.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CoefficientCacheTier {
    /// Exact materialized simple-Lie tensor products (all root systems).
    Product,
    /// Cartan-engine CGC construction data: irrep modules, completed channels
    /// and computed Frobenius–Schur phases, for every simple root system
    /// including A(1).
    Cgc,
    /// F symbols: SU(2) closed-form scalars and Cartan-engine blocks.
    FSymbol,
    /// Cartan-engine R blocks. SU(2) R is a closed-form sign and is not cached.
    RSymbol,
    /// Exact Wigner 6j symbols.
    Wigner6j,
}

impl CoefficientCacheTier {
    /// Every tier. Every build compiles all of them; a build without
    /// `lie-generated` never fills [`Self::Product`] or [`Self::RSymbol`].
    pub const ALL: &'static [Self] = &[
        Self::Product,
        Self::Cgc,
        Self::FSymbol,
        Self::RSymbol,
        Self::Wigner6j,
    ];
}

impl std::fmt::Display for CoefficientCacheTier {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Product => "product",
            Self::Cgc => "cgc",
            Self::FSymbol => "f_symbol",
            Self::RSymbol => "r_symbol",
            Self::Wigner6j => "wigner_6j",
        })
    }
}

/// Snapshot returned by [`trim_to`] for one coefficient-cache tier.
///
/// The report is taken while the selected tier's lock is held: its
/// `removed_*` and `remaining_*` fields describe that trim's linearization
/// point. Concurrent lookups or an in-flight miss that computed outside the
/// lock can change occupancy after [`trim_to`] returns. The charged bytes cover
/// cache-owned entries only; they do not imply release of external `Arc`s,
/// container capacity, allocator metadata, workspaces, or RSS. A removed
/// entry's memory is released once concurrent hits finish, possibly after
/// this call returns (see [`trim_to`]).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CacheTrimReport {
    /// Tier trimmed by this operation.
    pub tier: CoefficientCacheTier,
    /// Number of entries removed (unspecified order).
    pub removed_entries: usize,
    /// Conservative charged bytes removed with those entries.
    pub removed_charged_bytes: usize,
    /// Entries retained at the trim linearization point.
    pub remaining_entries: usize,
    /// Conservative charged bytes retained at the trim linearization point.
    pub remaining_charged_bytes: usize,
}

impl CoefficientCacheBudgets {
    /// Disable retention in every tier while preserving evaluation.
    pub fn disabled() -> Self {
        CoefficientCacheTier::ALL
            .iter()
            .fold(Self::default(), |budgets, &tier| {
                budgets.with_limit(tier, 0)
            })
    }

    /// Return this policy with one tier's retained-charge cap replaced.
    pub fn with_limit(mut self, tier: CoefficientCacheTier, bytes: usize) -> Self {
        *self.field(tier) = bytes;
        self
    }

    /// Return one tier's retained-charge cap.
    pub fn limit(&self, tier: CoefficientCacheTier) -> usize {
        let mut copy = *self;
        *copy.field(tier)
    }

    fn field(&mut self, tier: CoefficientCacheTier) -> &mut usize {
        match tier {
            CoefficientCacheTier::Product => &mut self.product_bytes,
            CoefficientCacheTier::Cgc => &mut self.cgc_bytes,
            CoefficientCacheTier::FSymbol => &mut self.f_symbol_bytes,
            CoefficientCacheTier::RSymbol => &mut self.r_symbol_bytes,
            CoefficientCacheTier::Wigner6j => &mut self.wigner_6j_bytes,
        }
    }
}

impl Default for CoefficientCacheBudgets {
    fn default() -> Self {
        Self {
            wigner_6j_bytes: DEFAULT_MAX_BYTES,
            f_symbol_bytes: DEFAULT_MAX_BYTES,
            r_symbol_bytes: DEFAULT_MAX_BYTES,
            product_bytes: DEFAULT_MAX_BYTES,
            cgc_bytes: CGC_MAX_BYTES,
        }
    }
}

/// Failed coefficient-cache policy initialization.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CacheBudgetError {
    /// A cache operation or policy observation already fixed this process's policy.
    AlreadyInitialized,
    /// A requested tier limit exceeds its compiled maximum.
    ExceedsMaximum {
        /// Stable tier name for diagnostics.
        tier: CoefficientCacheTier,
        /// Rejected requested cap.
        requested: usize,
        /// Compiled maximum cap.
        maximum: usize,
    },
    /// Summing validated tier limits overflowed `usize`.
    AggregateOverflow,
}

impl std::fmt::Display for CacheBudgetError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::AlreadyInitialized => {
                f.write_str("coefficient-cache policy is already initialized")
            }
            Self::ExceedsMaximum {
                tier,
                requested,
                maximum,
            } => write!(
                f,
                "{tier} budget {requested} exceeds compiled maximum {maximum}"
            ),
            Self::AggregateOverflow => {
                f.write_str("coefficient-cache budget aggregate overflowed usize")
            }
        }
    }
}
impl std::error::Error for CacheBudgetError {}

static CACHE_BUDGETS: OnceLock<CoefficientCacheBudgets> = OnceLock::new();

fn effective_budgets() -> &'static CoefficientCacheBudgets {
    effective_budgets_in(&CACHE_BUDGETS)
}

fn effective_budgets_in(cell: &OnceLock<CoefficientCacheBudgets>) -> &CoefficientCacheBudgets {
    cell.get_or_init(CoefficientCacheBudgets::default)
}

/// Configure one shrink-only coefficient-cache policy for this process.
///
/// Call this **once, before any coefficient call or policy observation**. The
/// compiled defaults are also the maximum accepted caps, so a policy can only
/// shrink retention, never grow it. A zero cap evaluates normally but retains
/// nothing; [`CoefficientCacheBudgets::disabled`] zeroes every compiled tier.
/// [`reset`] clears entries and counters without changing this policy. There
/// are no presets, environment variables, or runtime reconfiguration.
///
/// # Errors
///
/// - [`CacheBudgetError::AlreadyInitialized`] if the policy was already fixed —
///   by an earlier call, or by first use of any cache, which installs the
///   defaults.
/// - [`CacheBudgetError::ExceedsMaximum`] if any requested cap exceeds the
///   compiled maximum for that tier.
/// - [`CacheBudgetError::AggregateOverflow`] if the requested caps do not sum
///   within `usize`.
///
/// ```
/// use fusion_symbols::cache::{
///     cache_budgets, configure_cache_budgets, CoefficientCacheBudgets,
///     CoefficientCacheTier,
/// };
///
/// let budgets = CoefficientCacheBudgets::default()
///     .with_limit(CoefficientCacheTier::Wigner6j, 1 << 20); // 1 MiB of 6j
/// configure_cache_budgets(budgets).unwrap();
/// assert_eq!(cache_budgets().limit(CoefficientCacheTier::Wigner6j), 1 << 20);
///
/// // One-shot: a second call is rejected.
/// assert!(configure_cache_budgets(budgets).is_err());
/// ```
pub fn configure_cache_budgets(budgets: CoefficientCacheBudgets) -> Result<(), CacheBudgetError> {
    validate_budgets(budgets)?;
    configure_budgets_in(&CACHE_BUDGETS, budgets)
}

fn configure_budgets_in(
    cell: &OnceLock<CoefficientCacheBudgets>,
    budgets: CoefficientCacheBudgets,
) -> Result<(), CacheBudgetError> {
    cell.set(budgets)
        .map_err(|_| CacheBudgetError::AlreadyInitialized)
}

/// Return the effective policy, fixing the default if it was not configured.
pub fn cache_budgets() -> CoefficientCacheBudgets {
    *effective_budgets()
}

fn validate_budgets(b: CoefficientCacheBudgets) -> Result<(), CacheBudgetError> {
    let maximum = CoefficientCacheBudgets::default();
    let mut total = 0usize;
    for &tier in CoefficientCacheTier::ALL {
        let (requested, limit) = (b.limit(tier), maximum.limit(tier));
        if requested > limit {
            return Err(CacheBudgetError::ExceedsMaximum {
                tier,
                requested,
                maximum: limit,
            });
        }
        total = total
            .checked_add(requested)
            .ok_or(CacheBudgetError::AggregateOverflow)?;
    }
    Ok(())
}

/// Snapshot of one coefficient-cache tier, returned by [`tier_stats`].
///
/// Entries, bytes, misses and evictions are read under the tier's lock, which
/// hits never take; hits are counted concurrently. A sum over several tiers combines
/// independent snapshots, not one atomic whole-cache snapshot: this crate takes
/// no global lock spanning the tiers, since that would serialize independent
/// lookups while each tier's charged-entry cap already holds on its own.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TierStats {
    /// Entries currently retained in this tier.
    pub entries: usize,
    /// Conservatively charged bytes currently retained in this tier.
    pub bytes: usize,
    /// Lookups served from a retained value or a shared in-flight result.
    pub hits: u64,
    /// Successful computations/publications in this tier. Concurrent callers
    /// waiting for the same computation count as hits; errors are not cached.
    pub misses: u64,
    /// Entries rejected from retention or removed from this tier by eviction
    /// over its lifetime. An entry larger than the retained-charge cap and an
    /// entry in a zero-budget tier both count as rejected evictions.
    pub evictions: u64,
}

/// Conservative retained-byte charge for a stored value, implemented per value
/// type as one component of the cache-owned entry charge.
///
/// The exact tier stores a [`SignedSqrtRational`] whose size is data-dependent
/// (big-integer limbs), so it must measure itself; the derived-f64 tier stores
/// a fixed-size scalar. Keys use the sibling [`CacheKeyCharge`] contract so
/// heap-backed generated labels cannot escape the same charged-entry cap.
pub(crate) trait CacheCharge {
    /// Bytes charged for one stored value (over-counts, never under-counts).
    fn value_bytes(&self) -> usize;
}

/// Conservative retained-byte charge for one stored key.
///
/// An entry owns one key; heap-backed labels report its shell and backing.
pub(crate) trait CacheKeyCharge {
    /// Bytes retained by one key clone (over-counts, never under-counts).
    fn key_bytes(&self) -> usize;
}

macro_rules! fixed_key_charge {
    ($($ty:ty),+ $(,)?) => {
        $(
            impl CacheKeyCharge for $ty {
                fn key_bytes(&self) -> usize {
                    std::mem::size_of::<Self>()
                }
            }
        )+
    };
}

fixed_key_charge!(u32, Regge6j, FKey);

impl CacheCharge for SignedSqrtRational {
    fn value_bytes(&self) -> usize {
        let r = self.radicand();
        let value_limbs = (r.numerator_ref().significant_bits()
            + r.denominator_ref().significant_bits())
        .div_ceil(8) as usize;
        // Conservatively charge both big integers, the shared rational and
        // the SignedSqrtRational shell (including inline/small-limb cases).
        const BIGINT_OVERHEAD: usize = 32;
        std::mem::size_of::<SignedSqrtRational>()
            + 2 * std::mem::size_of::<usize>()
            + std::mem::size_of_val(r)
            + 2 * BIGINT_OVERHEAD
            + value_limbs
    }
}

impl CacheCharge for f64 {
    fn value_bytes(&self) -> usize {
        std::mem::size_of::<f64>()
    }
}

/// Conservative retained-byte charge for one stored entry keyed by `K`.
///
/// Counts the value, one owned key, and the entry's boxed table node and ring
/// position ([`clock::entry_shell`]; the node also holds the key and value
/// shells, which are therefore counted twice). This is the conservative
/// retained charge of entries currently owned by the cache; it excludes the
/// slot table's and ring's retained capacity, allocator metadata/RSS,
/// transient or external clones, and returned public values.
fn entry_charge<K: CacheKeyCharge, V: CacheCharge>(key: &K, value: &V) -> usize {
    value
        .value_bytes()
        .saturating_add(key.key_bytes())
        .saturating_add(clock::entry_shell::<K, V>())
}

/// Hit-counter stripes per tier, so round-robin thread indices keep 16
/// concurrent readers on distinct counter lines while a snapshot sums only 16
/// lines.
const HIT_STRIPES: usize = 16;

#[repr(align(128))]
#[derive(Default)]
struct PaddedCounter(AtomicU64);

/// This thread's hit stripe, assigned round-robin on first use.
fn hit_stripe() -> usize {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    thread_local! {
        static STRIPE: usize = NEXT.fetch_add(1, Ordering::Relaxed);
    }
    // Reduced here rather than at assignment so the index bound is visible at
    // the array access and needs no bounds check.
    STRIPE.try_with(|stripe| *stripe).unwrap_or(0) % HIT_STRIPES
}

/// One coefficient tier: a [`clock::Clock`] (lock-free hits, byte-weighted
/// CLOCK eviction, single flight) plus the shared reset epoch and the hit and
/// miss counters. Publication, eviction, explicit removal and snapshots share
/// the tier lock. `B` hashes keys: [`FoldBuild`] for every tier.
struct CoefficientCache<K, V, B = FoldBuild> {
    inner: clock::Clock<K, V, B>,
    /// The reset epoch, shared by every process-wide tier ([`RESETS`]).
    epoch: &'static AtomicU64,
    hits: [PaddedCounter; HIT_STRIPES],
    misses: AtomicU64,
    /// Test-only observations of the waiter paths.
    #[cfg(test)]
    probes: Probes,
}

#[cfg(test)]
#[derive(Default)]
struct Probes {
    /// Values a waiter received from another loader's placeholder.
    joined: AtomicU64,
    attempts: AtomicU64,
    /// Claims led, including ones handed off by a failed loader.
    guards: AtomicU64,
}

/// The reset epoch of every process-wide tier. [`reset`] makes it odd while
/// it clears the tiers and each tier reset advances it by two, so a generation
/// that overlaps any part of a reset (or starts during one) publishes nothing,
/// in every tier it touches.
static RESETS: AtomicU64 = AtomicU64::new(0);

#[cfg(test)]
impl<K, V> CoefficientCache<K, V>
where
    K: Clone + Eq + Hash + CacheKeyCharge + Send + Sync + 'static,
    V: Clone + CacheCharge + Send + Sync + 'static,
{
    /// A test-local cache with its own reset epoch.
    fn new(max_entries: usize, max_bytes: usize) -> Self {
        Self::with_epoch(
            max_entries,
            max_bytes,
            Box::leak(Box::new(AtomicU64::new(0))),
        )
    }
}

/// Ends the leader's flight on error or panic: the claim is abandoned and one
/// waiter leads again.
struct Lead<'a, K, V, B>
where
    K: Clone + Eq + Hash + Send + Sync + 'static,
    V: Clone + Send + Sync + 'static,
    B: BuildHasher + Clone,
{
    tier: &'a clock::Clock<K, V, B>,
    key: Option<K>,
    flight: Arc<clock::Placeholder<V>>,
}

impl<K, V, B> Drop for Lead<'_, K, V, B>
where
    K: Clone + Eq + Hash + Send + Sync + 'static,
    V: Clone + Send + Sync + 'static,
    B: BuildHasher + Clone,
{
    fn drop(&mut self) {
        if let Some(key) = &self.key {
            self.tier.abandon(key, &self.flight);
        }
    }
}

impl<K, V, B> CoefficientCache<K, V, B>
where
    K: Clone + Eq + Hash + CacheKeyCharge + Send + Sync + 'static,
    V: Clone + CacheCharge + Send + Sync + 'static,
    B: BuildHasher + Clone + Default,
{
    /// A process-wide tier, invalidated with the others.
    fn shared(max_entries: usize, max_bytes: usize) -> Self {
        Self::with_epoch(max_entries, max_bytes, &RESETS)
    }

    fn with_epoch(max_entries: usize, max_bytes: usize, epoch: &'static AtomicU64) -> Self {
        assert!(
            max_entries > 0,
            "coefficient tiers need a positive entry cap"
        );
        Self {
            inner: clock::Clock::new(max_entries, max_bytes, B::default()),
            epoch,
            hits: Default::default(),
            misses: AtomicU64::new(0),
            #[cfg(test)]
            probes: Probes::default(),
        }
    }

    fn hit(&self) {
        self.hits[hit_stripe()].0.fetch_add(1, Ordering::Relaxed);
    }

    /// Every coefficient load starts here: a warm hit, `project` of the
    /// resident value without moving it.
    #[inline]
    fn get_with<Q: Hash + clock::Equivalent<K> + ?Sized, R>(
        &self,
        key: &Q,
        project: impl FnOnce(&V) -> R,
    ) -> Option<R> {
        #[cfg(test)]
        assert_cache_access_allowed();
        let value = self.inner.get_with(key, project)?;
        self.hit();
        Some(value)
    }

    #[inline]
    fn get<Q: Hash + clock::Equivalent<K> + ?Sized>(&self, key: &Q) -> Option<V> {
        self.get_with(key, V::clone)
    }

    #[inline]
    fn get_or_compute(&self, key: K, compute: impl FnOnce() -> V) -> V {
        self.get_or_try_compute(
            &key,
            || key.clone(),
            || Ok::<_, std::convert::Infallible>(compute()),
        )
        .unwrap()
    }

    /// Borrow before owning the key. Only the leader computes; a failed or
    /// panicking leader hands the key to one waiter, and errors are never
    /// retained.
    #[inline]
    fn get_or_try_compute<Q: Hash + clock::Equivalent<K> + ?Sized, E>(
        &self,
        key: &Q,
        own: impl FnOnce() -> K,
        compute: impl FnOnce() -> Result<V, E>,
    ) -> Result<V, E> {
        self.get_or_try_sweep(key, V::clone, own, |_| compute())
    }

    /// As [`Self::get_or_try_compute`], handing out `project` of the value;
    /// `compute` may also publish other results of the same generation
    /// through the supplied [`Publisher`], whose reset epoch is captured
    /// before its claim.
    #[inline]
    fn get_or_try_sweep<Q: Hash + clock::Equivalent<K> + ?Sized, E, R>(
        &self,
        key: &Q,
        project: impl Fn(&V) -> R,
        own: impl FnOnce() -> K,
        compute: impl FnOnce(&Publisher<'_, K, V, B>) -> Result<V, E>,
    ) -> Result<R, E> {
        match self.get_with(key, &project) {
            Some(value) => Ok(value),
            None => self.miss(own, compute).map(|value| project(&value)),
        }
    }

    /// Kept out of line so a warm hit neither materializes the miss closures'
    /// captures nor pays for the miss path's frame.
    ///
    /// The generation's epoch is the one running on this thread, else the
    /// current one, read before the claim: a reset at any later point (even
    /// before the claim exists) keeps this value and everything it loads
    /// from being retained.
    #[cold]
    #[inline(never)]
    fn miss<E>(
        &self,
        own: impl FnOnce() -> K,
        compute: impl FnOnce(&Publisher<'_, K, V, B>) -> Result<V, E>,
    ) -> Result<V, E> {
        let epoch = GENERATION
            .with(std::cell::Cell::get)
            .unwrap_or_else(|| self.epoch.load(Ordering::SeqCst));
        Publisher { cache: self, epoch }.load(own, compute)
    }

    #[cfg(test)]
    fn publisher(&self) -> Publisher<'_, K, V, B> {
        Publisher {
            cache: self,
            epoch: self.epoch.load(Ordering::SeqCst),
        }
    }
}

/// Type-erased controls, so the public lifecycle functions treat every tier's
/// typed store alike.
trait TierControl: Sync {
    fn reset(&self);
    fn trim_to(&self, target_bytes: usize) -> (usize, usize, usize, usize);
    fn tier_stats(&self) -> TierStats;

    #[cfg(test)]
    fn snapshot(&self) -> (u64, u64, usize, usize) {
        let stats = self.tier_stats();
        (stats.hits, stats.misses, stats.entries, stats.bytes)
    }
}

impl<K, V, B> TierControl for CoefficientCache<K, V, B>
where
    K: Clone + Eq + Hash + CacheKeyCharge + Send + Sync + 'static,
    V: Clone + CacheCharge + Send + Sync + 'static,
    B: BuildHasher + Clone + Default + Send + Sync,
{
    fn reset(&self) {
        let mut st = self.inner.lock();
        self.epoch.fetch_add(2, Ordering::SeqCst);
        self.inner.clear(&mut st);
        for stripe in &self.hits {
            stripe.0.store(0, Ordering::Relaxed);
        }
        self.misses.store(0, Ordering::Relaxed);
    }

    /// Remove in unspecified traversal order until the charge fits. In-flight
    /// claims survive trim, and may publish after it returns.
    fn trim_to(&self, target_bytes: usize) -> (usize, usize, usize, usize) {
        let mut st = self.inner.lock();
        let (entries, bytes) = (st.len(), st.bytes);
        let removed = self.inner.trim(&mut st, target_bytes);
        let report = (removed, bytes - st.bytes, entries - removed, st.bytes);
        drop(st);
        if removed > 0 {
            clock::release();
        }
        report
    }

    fn tier_stats(&self) -> TierStats {
        let st = self.inner.lock();
        TierStats {
            entries: st.len(),
            bytes: st.bytes,
            hits: self
                .hits
                .iter()
                .map(|stripe| stripe.0.load(Ordering::Relaxed))
                .sum(),
            misses: self.misses.load(Ordering::Relaxed),
            evictions: st.evictions,
        }
    }
}

/// The reset epoch of one generation, inherited by its nested loads in every
/// tier: a value generated after a reset began is returned but not retained.
struct Publisher<'a, K, V, B> {
    cache: &'a CoefficientCache<K, V, B>,
    epoch: u64,
}

impl<K, V, B> Publisher<'_, K, V, B>
where
    K: Clone + Eq + Hash + CacheKeyCharge + Send + Sync + 'static,
    V: Clone + CacheCharge + Send + Sync + 'static,
    B: BuildHasher + Clone + Default,
{
    /// Nested work inherits this generation's epoch even if reset precedes
    /// its own claim.
    fn get_or_try_compute<Q: Hash + clock::Equivalent<K> + ?Sized, E>(
        &self,
        key: &Q,
        own: impl FnOnce() -> K,
        compute: impl FnOnce() -> Result<V, E>,
    ) -> Result<V, E> {
        match self.cache.get(key) {
            Some(value) => Ok(value),
            None => self.load(own, |_| compute()),
        }
    }

    fn load<E>(
        &self,
        own: impl FnOnce() -> K,
        compute: impl FnOnce(&Self) -> Result<V, E>,
    ) -> Result<V, E> {
        let cache = self.cache;
        let key = own();
        #[cfg(test)]
        cache.probes.attempts.fetch_add(1, Ordering::SeqCst);
        let flight = match cache.inner.claim(&key) {
            clock::Claim::Lead(flight) => flight,
            clock::Claim::Value(value) => {
                #[cfg(test)]
                cache.probes.joined.fetch_add(1, Ordering::Relaxed);
                cache.hit();
                return Ok(value);
            }
        };
        #[cfg(test)]
        cache.probes.guards.fetch_add(1, Ordering::Relaxed);
        let mut lead = Lead {
            tier: &cache.inner,
            key: Some(key),
            flight,
        };
        #[cfg(test)]
        if let Some(hook) = AFTER_GUARD.with(std::cell::Cell::take) {
            hook();
        }
        let value = generation(self.epoch, || compute(self))?;
        let key = lead.key.take().expect("the leader owns its key");
        let bytes = entry_charge(&key, &value);
        // Hold through publication, never during recursive generation.
        let mut st = cache.inner.lock();
        let retain =
            self.epoch.is_multiple_of(2) && cache.epoch.load(Ordering::SeqCst) == self.epoch;
        let (value, outcome) =
            cache
                .inner
                .publish(&mut st, key, &lead.flight, value, bytes, retain);
        if matches!(outcome, clock::Publication::Resident) {
            drop(st);
            cache.hit();
        } else {
            cache.misses.fetch_add(1, Ordering::Relaxed);
        }
        Ok(value)
    }
}

thread_local! {
    /// The epoch of the outermost miss running on this thread.
    static GENERATION: std::cell::Cell<Option<u64>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
thread_local! {
    /// A test hook run once by the next miss of this thread, between
    /// acquiring its guard and generating.
    pub(crate) static AFTER_GUARD: std::cell::Cell<Option<fn()>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
thread_local! {
    /// Set on this thread while it runs a forked share; any tier access then
    /// panics. Shares receive every cached input from their leader.
    static NO_CACHE_ACCESS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Called at every tier entry: loads, the lifecycle and statistics
/// functions, and the test residency peeks.
#[cfg(test)]
fn assert_cache_access_allowed() {
    assert!(
        !NO_CACHE_ACCESS.with(std::cell::Cell::get),
        "a forked share accessed the coefficient cache"
    );
}

/// Forbids tier access on this thread until the returned guard drops, which
/// restores the previous state. Every forked share holds one.
#[cfg(test)]
#[must_use]
pub(crate) fn forbid_cache_access() -> impl Drop {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            NO_CACHE_ACCESS.with(|f| f.set(self.0));
        }
    }
    Restore(NO_CACHE_ACCESS.with(|f| f.replace(true)))
}

/// Runs `compute` as one generation in the reset epoch current now, before
/// any of its cache accesses: a reset at any later point keeps everything
/// `compute` generates afterwards from being retained, in every tier.
pub(crate) fn in_call_epoch<T>(compute: impl FnOnce() -> T) -> T {
    generation(RESETS.load(Ordering::SeqCst), compute)
}

/// Runs `compute` as the outermost generation unless one is running on this
/// thread; nested loads in every tier inherit its epoch.
fn generation<T>(epoch: u64, compute: impl FnOnce() -> T) -> T {
    struct Restore;
    impl Drop for Restore {
        fn drop(&mut self) {
            GENERATION.with(|g| g.set(None));
        }
    }
    if GENERATION.with(std::cell::Cell::get).is_some() {
        return compute();
    }
    GENERATION.with(|g| g.set(Some(epoch)));
    #[cfg(feature = "disk-cache")]
    let _discard = disk::DiscardOnUnwind;
    let _restore = Restore;
    let value = compute();
    // Valid inner results of a failed outer generation are kept too.
    #[cfg(feature = "disk-cache")]
    disk::flush();
    value
}

/// Persisted kinds of the disk cache: part of its stored keys. A channel row
/// holds the exact channel.
pub(crate) const DISK_CHANNEL: u8 = 1;
pub(crate) const DISK_PHASE: u8 = 2;
pub(crate) const DISK_F: u8 = 3;
pub(crate) const DISK_R: u8 = 4;
pub(crate) const DISK_SEEDS: u8 = 5;
pub(crate) const DISK_NORMS: u8 = 6;

/// The shape a persisted value must have, derived from its labels, so a stored
/// row that decodes cleanly but does not belong to its key is rejected.
#[cfg_attr(not(feature = "disk-cache"), allow(dead_code))]
pub(crate) enum Shape {
    /// Weyl dimensions of the three labels and `N^c_{ab}`.
    Channel { dims: [usize; 3], mult: usize },
    /// Weyl dimensions of the two factors and `N^c_{ab}`.
    Seeds { dims: [usize; 2], mult: usize },
    /// The Weyl dimension of the irrep.
    Norms { dim: usize },
    /// A phase is `±1`.
    Phase,
    /// `[N(a,b,e), N(e,c,d), N(b,c,f), N(a,f,d)]`.
    F([usize; 4]),
    /// `N^c_{ab}`.
    R(usize),
}

/// Without `disk-cache`, every persisted kind is just generated.
#[cfg(not(feature = "disk-cache"))]
#[inline(always)]
pub(crate) fn through<V, E, const N: usize>(
    _kind: u8,
    _root: RootSystem,
    _parts: [Label<'_>; N],
    _shape: impl FnOnce() -> Result<Shape, E>,
    compute: impl FnOnce() -> Result<V, E>,
) -> Result<V, E> {
    compute()
}

/// An owned Cartan-engine key: a kind tag, the presented root system and the
/// ordered labels concatenated. Every label of one root system has its rank
/// as length, so the concatenation is unambiguous.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct LabelKey {
    kind: u8,
    root: RootSystem,
    labels: Box<[i64]>,
}

impl LabelKey {
    /// The hash of this key in key form `form`, from fingerprints recomputed
    /// per rank-sized label. Owned keys store no hash: they are hashed only
    /// off the warm path.
    fn key_hash(&self, form: u64) -> u64 {
        key_hash(
            form | u64::from(self.kind),
            self.root,
            self.labels.chunks_exact(self.root.rank()).map(label_hash),
        )
    }
}

impl Hash for LabelKey {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        state.write_u64(self.key_hash(0));
    }
}

impl CacheKeyCharge for LabelKey {
    fn key_bytes(&self) -> usize {
        std::mem::size_of::<Self>().saturating_add(std::mem::size_of_val(self.labels.as_ref()))
    }
}

/// The same key, borrowed, so a warm lookup owns no label buffer and hashes
/// the stored fingerprints only.
struct LabelRef<'a, const N: usize> {
    kind: u8,
    root: RootSystem,
    parts: [Label<'a>; N],
}

impl<const N: usize> LabelRef<'_, N> {
    /// [`LabelKey::key_hash`] of the owned form, from the stored fingerprints.
    fn key_hash(&self, form: u64) -> u64 {
        key_hash(
            form | u64::from(self.kind),
            self.root,
            self.parts.iter().map(|p| p.hash),
        )
    }

    fn to_key(&self) -> LabelKey {
        LabelKey {
            kind: self.kind,
            root: self.root,
            labels: self.parts.map(|p| p.words).concat().into_boxed_slice(),
        }
    }
}

impl<const N: usize> Hash for LabelRef<'_, N> {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        state.write_u64(self.key_hash(0));
    }
}

impl<const N: usize> clock::Equivalent<LabelKey> for LabelRef<'_, N> {
    fn equivalent(&self, key: &LabelKey) -> bool {
        self.kind == key.kind
            && self.root == key.root
            && self
                .parts
                .iter()
                .flat_map(|p| p.words)
                .eq(key.labels.iter())
    }
}

/// The key of a composite view: the symbol and the product's Radical
/// leaves in depth-first order, each an owned [`LabelKey`] whose `kind` is
/// the leaf family. Equality compares every leaf's family, root and words.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ComposedKey {
    symbol: SymbolKind,
    leaves: Box<[LabelKey]>,
}

/// Key form of a composite view in the Product tier.
const COMPOSED: u64 = 0x400;

/// The symbol tag, then each leaf's [`LabelKey::key_hash`], in order.
fn composed_hash(symbol: SymbolKind, leaves: impl IntoIterator<Item = u64>) -> u64 {
    leaves
        .into_iter()
        .fold(composed_seed(symbol), |h, f| fold(h ^ f, P1))
}

/// [`composed_hash`] before its first leaf.
pub(crate) fn composed_seed(symbol: SymbolKind) -> u64 {
    fold(COMPOSED ^ symbol as u64 ^ P2, P3)
}

/// [`composed_hash`] after one more borrowed leaf.
pub(crate) fn composed_step(h: u64, symbol: SymbolKind, leaf: &LeafRef<'_>) -> u64 {
    fold(h ^ leaf_hash(symbol, leaf), P1)
}

/// [`LabelKey::key_hash`] of a borrowed leaf, from its stored fingerprints.
fn leaf_hash(symbol: SymbolKind, leaf: &LeafRef<'_>) -> u64 {
    key_hash(
        u64::from(leaf.family),
        leaf.root,
        leaf.labels[..symbol.labels()].iter().map(LeafLabel::hash),
    )
}

/// Whether a borrowed leaf is the owned leaf `key`.
fn leaf_matches(symbol: SymbolKind, leaf: &LeafRef<'_>, key: &LabelKey) -> bool {
    key.kind == leaf.family
        && key.root == leaf.root
        && leaf.labels[..symbol.labels()]
            .iter()
            .flat_map(|l| l.words())
            .eq(key.labels.iter())
}

impl Hash for ComposedKey {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        state.write_u64(composed_hash(
            self.symbol,
            self.leaves.iter().map(|l| l.key_hash(0)),
        ));
    }
}

impl CacheKeyCharge for ComposedKey {
    fn key_bytes(&self) -> usize {
        self.leaves
            .iter()
            .map(CacheKeyCharge::key_bytes)
            .fold(std::mem::size_of::<Self>(), usize::saturating_add)
    }
}

/// [`ComposedKey`] borrowed from a query's leaf buffer: hashed from the
/// stored fingerprints, with no label buffer.
pub(crate) struct ComposedRef<'a, 'q> {
    pub(crate) symbol: SymbolKind,
    pub(crate) leaves: &'a LeafBuf<'q>,
}

impl ComposedRef<'_, '_> {
    fn labels<'s>(&self, leaf: &'s LeafRef<'_>) -> &'s [LeafLabel<'s>] {
        &leaf.labels[..self.symbol.labels()]
    }

    fn to_key(&self) -> ComposedKey {
        ComposedKey {
            symbol: self.symbol,
            leaves: self
                .leaves
                .0
                .iter()
                .map(|leaf| LabelKey {
                    kind: leaf.family,
                    root: leaf.root,
                    labels: self
                        .labels(leaf)
                        .iter()
                        .flat_map(|l| l.words())
                        .copied()
                        .collect(),
                })
                .collect(),
        }
    }
}

impl Hash for ComposedRef<'_, '_> {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        let leaf = |leaf| leaf_hash(self.symbol, leaf);
        state.write_u64(composed_hash(self.symbol, self.leaves.0.iter().map(leaf)));
    }
}

impl clock::Equivalent<ComposedKey> for ComposedRef<'_, '_> {
    fn equivalent(&self, key: &ComposedKey) -> bool {
        let mut owned = key.leaves.iter();
        self.symbol == key.symbol
            && self.leaves.0.iter().all(|leaf| {
                owned
                    .next()
                    .is_some_and(|k| leaf_matches(self.symbol, leaf, k))
            })
            && owned.next().is_none()
    }
}

/// A composite CGC key borrowed from a repeatable walk of a query's leaves:
/// the hash folded while describing them, and a comparison that walks them
/// again against the stored key, so a warm lookup collects no leaf.
struct WalkedCgcRef<'a> {
    hash: u64,
    matches: &'a dyn Fn(&ComposedKey) -> bool,
}

impl Hash for WalkedCgcRef<'_> {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        state.write_u64(self.hash);
    }
}

impl clock::Equivalent<ProductTierKey> for WalkedCgcRef<'_> {
    fn equivalent(&self, k: &ProductTierKey) -> bool {
        matches!(k, ProductTierKey::Composed(k) if (self.matches)(k))
    }
}

impl CacheCharge for FBlock<f64> {
    fn value_bytes(&self) -> usize {
        std::mem::size_of::<FBlock<f64>>()
            + if self.as_slice().len() > 1 {
                ARC_COUNTS_BYTES + std::mem::size_of_val(self.as_slice())
            } else {
                0
            }
    }
}

impl CacheCharge for RBlock<f64> {
    fn value_bytes(&self) -> usize {
        std::mem::size_of::<RBlock<f64>>()
            + if self.as_slice().len() > 1 {
                ARC_COUNTS_BYTES + std::mem::size_of_val(self.as_slice())
            } else {
                0
            }
    }
}

static CACHE_6J: LazyLock<CoefficientCache<Regge6j, SignedSqrtRational>> = LazyLock::new(|| {
    CoefficientCache::shared(DEFAULT_MAX_ENTRIES, effective_budgets().wigner_6j_bytes)
});

/// Exact 6j value of the canonical class `key`.
#[inline]
pub(crate) fn wigner_6j(
    key: Regge6j,
    compute: impl FnOnce() -> SignedSqrtRational,
) -> SignedSqrtRational {
    CACHE_6J.get_or_compute(key, compute)
}

/// An F-tier key: an SU(2) Regge class with its two extra determinants, or a
/// Cartan-engine sextet. A Cartan F block has no Regge-style canonical form
/// (the block is not invariant under label permutations), so its key is the
/// six labels as given.
#[derive(Clone, Debug, PartialEq, Eq)]
enum FSymbolKey {
    Su2(FKey),
    Cartan(LabelKey),
}

/// Key forms of the shared F tier, so SU(2) and Cartan keys hash apart.
const F_CARTAN: u64 = 0x100;
const F_SU2: u64 = 0x200;

impl Hash for FSymbolKey {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        state.write_u64(match self {
            Self::Su2(key) => key_hash(F_SU2, RootSystem::A(1), key.words()),
            Self::Cartan(key) => key.key_hash(F_CARTAN),
        });
    }
}

impl CacheKeyCharge for FSymbolKey {
    fn key_bytes(&self) -> usize {
        std::mem::size_of::<Self>().saturating_add(match self {
            Self::Su2(_) => 0,
            Self::Cartan(key) => std::mem::size_of_val(key.labels.as_ref()),
        })
    }
}

/// A borrowed Cartan sextet of [`FSymbolKey`].
struct FCartanRef<'a>(LabelRef<'a, 6>);

impl Hash for FCartanRef<'_> {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        state.write_u64(self.0.key_hash(F_CARTAN));
    }
}

impl clock::Equivalent<FSymbolKey> for FCartanRef<'_> {
    fn equivalent(&self, key: &FSymbolKey) -> bool {
        matches!(key, FSymbolKey::Cartan(key) if self.0.equivalent(key))
    }
}

#[derive(Clone, Debug)]
enum FValue {
    /// A rounded SU(2) F symbol: a *presentation* of the exact 6j tier's
    /// value, never an independent value source.
    Scalar(f64),
    /// A rounded Cartan block: a view of its exact block (kind 1).
    Block(FBlock<f64>),
    /// The exact Cartan block, the stored authority.
    Exact(Arc<RadicalBlock<4>>),
}

impl CacheCharge for FValue {
    fn value_bytes(&self) -> usize {
        std::mem::size_of::<Self>().saturating_add(match self {
            Self::Scalar(_) => 0,
            Self::Block(block) => block.value_bytes(),
            Self::Exact(x) => ARC_COUNTS_BYTES.saturating_add(x.bytes()),
        })
    }
}

/// Key kinds of the Cartan F and R tiers: a rounded view and the exact
/// block below it; A and B views share the R tier.
const VIEW: u8 = 0;
const EXACT: u8 = 1;
const A_VIEW: u8 = 2;
const B_VIEW: u8 = 3;

/// The F tier. A warm SU(2) hit returns a `Copy` scalar without re-running the
/// big-integer `sqrt` of [`SignedSqrtRational::to_f64`]; a warm Cartan hit
/// returns the shared block without recontracting four CGC.
static CACHE_F: LazyLock<CoefficientCache<FSymbolKey, FValue, FoldBuild>> = LazyLock::new(|| {
    CoefficientCache::shared(DEFAULT_MAX_ENTRIES, effective_budgets().f_symbol_bytes)
});

/// Rounded SU(2) F symbol for `key`.
#[inline]
pub(crate) fn su2_f<E>(key: FKey, compute: impl FnOnce() -> Result<f64, E>) -> Result<f64, E> {
    let key = FSymbolKey::Su2(key);
    CACHE_F.get_or_try_sweep(
        &key,
        |value| match value {
            FValue::Scalar(x) => *x,
            _ => unreachable!("an SU(2) key stores a scalar"),
        },
        || key.clone(),
        |_| compute().map(FValue::Scalar),
    )
}

/// The rounded Cartan-engine F block of the six labels as given, in
/// presented root `root`: a view, whose miss gets or generates the exact
/// block ([`f_exact`]) below it.
#[inline]
pub(crate) fn f_block<E>(
    root: RootSystem,
    parts: [Label<'_>; 6],
    compute: impl FnOnce() -> Result<FBlock<f64>, E>,
) -> Result<FBlock<f64>, E> {
    let key = FCartanRef(LabelRef {
        kind: VIEW,
        root,
        parts,
    });
    CACHE_F.get_or_try_sweep(
        &key,
        |value| match value {
            FValue::Block(block) => block.clone(),
            _ => unreachable!("a view key stores a block"),
        },
        || FSymbolKey::Cartan(key.0.to_key()),
        |_| compute().map(FValue::Block),
    )
}

/// The exact Cartan-engine F block of the six labels. Loaded inside a view
/// miss, it inherits that generation's reset epoch; its generation never
/// claims a view.
pub(crate) fn f_exact<E>(
    root: RootSystem,
    parts: [Label<'_>; 6],
    compute: impl FnOnce() -> Result<Arc<RadicalBlock<4>>, E>,
) -> Result<Arc<RadicalBlock<4>>, E> {
    let key = FCartanRef(LabelRef {
        kind: EXACT,
        root,
        parts,
    });
    CACHE_F.get_or_try_sweep(
        &key,
        |value| match value {
            FValue::Exact(x) => x.clone(),
            _ => unreachable!("an exact key stores an exact block"),
        },
        || FSymbolKey::Cartan(key.0.to_key()),
        |_| compute().map(FValue::Exact),
    )
}

/// A value of the R tier: a rounded R, A or B view, or an exact R block.
#[derive(Clone, Debug)]
enum RValue {
    View(RBlock<f64>),
    Exact(Arc<RadicalBlock<2>>),
}

impl CacheCharge for RValue {
    fn value_bytes(&self) -> usize {
        std::mem::size_of::<Self>().saturating_add(match self {
            Self::View(block) => block.value_bytes(),
            Self::Exact(x) => ARC_COUNTS_BYTES.saturating_add(x.bytes()),
        })
    }
}

/// The R tier: Cartan-engine blocks keyed by the ordered triple, since
/// `R^{ab}_c` and `R^{ba}_c` are different blocks. SUNRepresentations
/// (`sector.jl:Rsymbol`, `RCACHE`) caches R blocks for the same reason. The
/// A and B views of a triple share it.
static CACHE_R: LazyLock<CoefficientCache<LabelKey, RValue, FoldBuild>> =
    LazyLock::new(|| CoefficientCache::shared(R_MAX_ENTRIES, effective_budgets().r_symbol_bytes));

fn r_view<E>(
    kind: u8,
    root: RootSystem,
    parts: [Label<'_>; 3],
    compute: impl FnOnce() -> Result<RBlock<f64>, E>,
) -> Result<RBlock<f64>, E> {
    let key = LabelRef { kind, root, parts };
    CACHE_R.get_or_try_sweep(
        &key,
        |value| match value {
            RValue::View(block) => block.clone(),
            RValue::Exact(_) => unreachable!("a view key stores a view"),
        },
        || key.to_key(),
        |_| compute().map(RValue::View),
    )
}

/// The rounded Cartan-engine R block of the three labels as given: a view
/// over [`r_exact`].
#[inline]
pub(crate) fn r_block<E>(
    root: RootSystem,
    parts: [Label<'_>; 3],
    compute: impl FnOnce() -> Result<RBlock<f64>, E>,
) -> Result<RBlock<f64>, E> {
    r_view(VIEW, root, parts, compute)
}

/// The rounded `A^{ab}_c` (`b = false`) or `B^{ab}_c` (`b = true`) of the
/// three labels as given, every rank-one presentation included: a view over
/// the exact F of its unit-leg sextet.
pub(crate) fn ab_block<E>(
    b: bool,
    root: RootSystem,
    parts: [Label<'_>; 3],
    compute: impl FnOnce() -> Result<RBlock<f64>, E>,
) -> Result<RBlock<f64>, E> {
    r_view(if b { B_VIEW } else { A_VIEW }, root, parts, compute)
}

/// The exact Cartan-engine R block of the three labels.
pub(crate) fn r_exact<E>(
    root: RootSystem,
    parts: [Label<'_>; 3],
    compute: impl FnOnce() -> Result<Arc<RadicalBlock<2>>, E>,
) -> Result<Arc<RadicalBlock<2>>, E> {
    let key = LabelRef {
        kind: EXACT,
        root,
        parts,
    };
    CACHE_R.get_or_try_sweep(
        &key,
        |value| match value {
            RValue::Exact(x) => x.clone(),
            RValue::View(_) => unreachable!("an exact key stores an exact block"),
        },
        || key.to_key(),
        |_| compute().map(RValue::Exact),
    )
}

/// One retained Cartan-engine value. Modules, exact channels with their
/// rounded views, seeds, norm tables and phases share one tier and one
/// limit: they are the construction data of one operation, and a module is
/// useful exactly while channels of its label are being built. A view and its
/// exact channel are separate entries, evicted independently.
#[derive(Clone)]
enum CgcValue {
    Module(Arc<Ladders>),
    /// A rounded view, derived from its exact channel.
    Channel(Arc<CgcChannel>),
    Phase(i8),
    ExactChannel(Arc<ExactCgc>),
    Seeds(Arc<HighestColumn>),
    Norms(Arc<NormTable>),
}

impl CacheCharge for CgcValue {
    fn value_bytes(&self) -> usize {
        std::mem::size_of::<Self>().saturating_add(match self {
            Self::Module(m) => ARC_COUNTS_BYTES
                .saturating_add(std::mem::size_of::<Ladders>())
                .saturating_add(m.bytes()),
            Self::Channel(c) => channel_bytes(c),
            Self::Phase(_) => 0,
            Self::ExactChannel(c) => ARC_COUNTS_BYTES.saturating_add(c.bytes()),
            Self::Seeds(s) => ARC_COUNTS_BYTES.saturating_add(s.bytes()),
            Self::Norms(n) => ARC_COUNTS_BYTES.saturating_add(n.bytes()),
        })
    }
}

const MODULE: u8 = 0;
const CHANNEL: u8 = 1;
const PHASE: u8 = 2;
const EXACT_CHANNEL: u8 = 3;
const SEEDS: u8 = 4;
const NORMS: u8 = 5;

static CACHE_CGC: LazyLock<CoefficientCache<LabelKey, CgcValue, FoldBuild>> =
    LazyLock::new(|| CoefficientCache::shared(CGC_MAX_ENTRIES, effective_budgets().cgc_bytes));

fn cgc_load<const N: usize, E>(
    kind: u8,
    root: RootSystem,
    parts: [Label<'_>; N],
    compute: impl FnOnce() -> Result<CgcValue, E>,
) -> Result<CgcValue, E> {
    let key = LabelRef { kind, root, parts };
    CACHE_CGC.get_or_try_compute(&key, || key.to_key(), compute)
}

/// [`cgc_load`] for the lookups that only a view miss or an exact consumer
/// makes (exact channel, seeds): out of line, with a projection of its own,
/// so the view's warm hit in [`cgc_channel`] keeps a `get_with`
/// instantiation of its own and is inlined there. Why not share
/// [`cgc_load`]: with a second caller that instantiation was emitted out of
/// line, a call and a clone thunk on every warm view hit (about 38
/// instructions, 8 ns, measured).
#[inline(never)]
fn cgc_load_cold<E>(
    kind: u8,
    root: RootSystem,
    parts: [Label<'_>; 3],
    compute: impl FnOnce() -> Result<CgcValue, E>,
) -> Result<CgcValue, E> {
    let key = LabelRef { kind, root, parts };
    CACHE_CGC.get_or_try_sweep(
        &key,
        |v: &CgcValue| v.clone(),
        || key.to_key(),
        |_| compute(),
    )
}

/// The irrep module of `label`.
pub(crate) fn cgc_module<E>(
    root: RootSystem,
    label: Label<'_>,
    compute: impl FnOnce() -> Result<Arc<Ladders>, E>,
) -> Result<Arc<Ladders>, E> {
    match cgc_load(MODULE, root, [label], || compute().map(CgcValue::Module))? {
        CgcValue::Module(m) => Ok(m),
        _ => unreachable!("a module key stores a module"),
    }
}

/// The rounded, gated view of the ordered triple's channel.
pub(crate) fn cgc_channel<E>(
    root: RootSystem,
    parts: [Label<'_>; 3],
    compute: impl FnOnce() -> Result<Arc<CgcChannel>, E>,
) -> Result<Arc<CgcChannel>, E> {
    // The hit projects the view's `Arc` straight out of the entry: one tag
    // test and one count increment, where cloning the whole value went
    // through a match over every variant before the same tag test.
    let key = LabelRef {
        kind: CHANNEL,
        root,
        parts,
    };
    CACHE_CGC.get_or_try_sweep(
        &key,
        |v: &CgcValue| match v {
            CgcValue::Channel(c) => c.clone(),
            _ => unreachable!("a channel key stores a channel"),
        },
        || key.to_key(),
        |_| compute().map(CgcValue::Channel),
    )
}

/// The exact channel of the ordered triple. Loaded inside a view miss, it
/// inherits that generation's reset epoch, so a reset between the two
/// publications retains neither.
pub(crate) fn cgc_exact_channel<E>(
    root: RootSystem,
    parts: [Label<'_>; 3],
    compute: impl FnOnce() -> Result<Arc<ExactCgc>, E>,
) -> Result<Arc<ExactCgc>, E> {
    match cgc_load_cold(EXACT_CHANNEL, root, parts, || {
        compute().map(CgcValue::ExactChannel)
    })? {
        CgcValue::ExactChannel(c) => Ok(c),
        _ => unreachable!("an exact channel key stores an exact channel"),
    }
}

/// The highest-weight column of the ordered triple.
pub(crate) fn cgc_seeds<E>(
    root: RootSystem,
    parts: [Label<'_>; 3],
    compute: impl FnOnce() -> Result<Arc<HighestColumn>, E>,
) -> Result<Arc<HighestColumn>, E> {
    match cgc_load_cold(SEEDS, root, parts, || compute().map(CgcValue::Seeds))? {
        CgcValue::Seeds(s) => Ok(s),
        _ => unreachable!("a seeds key stores seeds"),
    }
}

/// The norm table of `label`.
pub(crate) fn cgc_norms<E>(
    root: RootSystem,
    label: Label<'_>,
    compute: impl FnOnce() -> Result<Arc<NormTable>, E>,
) -> Result<Arc<NormTable>, E> {
    match cgc_load(NORMS, root, [label], || compute().map(CgcValue::Norms))? {
        CgcValue::Norms(n) => Ok(n),
        _ => unreachable!("a norms key stores a norm table"),
    }
}

/// The computed phase `κ` of a complex pair, keyed by its smaller label.
pub(crate) fn cgc_phase<E>(
    root: RootSystem,
    label: Label<'_>,
    compute: impl FnOnce() -> Result<i8, E>,
) -> Result<i8, E> {
    match cgc_load(PHASE, root, [label], || compute().map(CgcValue::Phase))? {
        CgcValue::Phase(k) => Ok(k),
        _ => unreachable!("a phase key stores a phase"),
    }
}

/// Bounded exact simple-Lie products. Keys omit global form and distinguish
/// root presentations; the flag selects the label-free projection.
#[derive(Clone, Debug, PartialEq, Eq)]
struct ProductKey(RootSystem, Box<[i64]>, Box<[i64]>, bool);
/// The borrowed key; its labels are already in the canonical word order.
struct ProductRef<'a>(RootSystem, Label<'a>, Label<'a>, bool);
const PRODUCT: u64 = 0x300;
impl Hash for ProductKey {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        let parts = [label_hash(&self.1), label_hash(&self.2)];
        state.write_u64(key_hash(PRODUCT | u64::from(self.3), self.0, parts));
    }
}
impl Hash for ProductRef<'_> {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        let parts = [self.1.hash, self.2.hash];
        state.write_u64(key_hash(PRODUCT | u64::from(self.3), self.0, parts));
    }
}
/// A Product-tier key: an exact simple-Lie product or a composite view.
#[derive(Clone, Debug, PartialEq, Eq)]
enum ProductTierKey {
    Fusion(ProductKey),
    Composed(ComposedKey),
}
impl Hash for ProductTierKey {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        match self {
            Self::Fusion(k) => k.hash(state),
            Self::Composed(k) => k.hash(state),
        }
    }
}
impl CacheKeyCharge for ProductTierKey {
    fn key_bytes(&self) -> usize {
        match self {
            Self::Fusion(k) => k.key_bytes(),
            Self::Composed(k) => k.key_bytes(),
        }
    }
}
impl clock::Equivalent<ProductTierKey> for ProductRef<'_> {
    fn equivalent(&self, k: &ProductTierKey) -> bool {
        matches!(k, ProductTierKey::Fusion(k) if self.equivalent_fusion(k))
    }
}
impl clock::Equivalent<ProductTierKey> for ComposedRef<'_, '_> {
    fn equivalent(&self, k: &ProductTierKey) -> bool {
        matches!(k, ProductTierKey::Composed(k) if self.equivalent(k))
    }
}
impl ProductRef<'_> {
    fn equivalent_fusion(&self, k: &ProductKey) -> bool {
        self.0 == k.0
            && self.1.words == k.1.as_ref()
            && self.2.words == k.2.as_ref()
            && self.3 == k.3
    }
}
impl CacheKeyCharge for ProductKey {
    fn key_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
            .saturating_add(std::mem::size_of_val(self.1.as_ref()))
            .saturating_add(std::mem::size_of_val(self.2.as_ref()))
    }
}
static CACHE_PRODUCT: LazyLock<CoefficientCache<ProductTierKey, ProductValue, FoldBuild>> =
    LazyLock::new(|| {
        CoefficientCache::shared(PRODUCT_MAX_ENTRIES, effective_budgets().product_bytes)
    });

/// One form-free, symmetric exact product store; the loader takes no other lock.
pub(crate) fn product<E>(
    root: RootSystem,
    a: Label<'_>,
    b: Label<'_>,
    compute: impl FnOnce() -> Result<Multiplicities, E>,
    labels: impl FnOnce(Multiplicities) -> Result<Product, E>,
) -> Result<Product, E> {
    let (a, b) = if a.words <= b.words { (a, b) } else { (b, a) };
    CACHE_PRODUCT.get_or_try_sweep(
        &ProductRef(root, a, b, false),
        |value| match value {
            ProductValue::Labels(x) => x.clone(),
            _ => unreachable!("projection is part of the key"),
        },
        || ProductTierKey::Fusion(ProductKey(root, a.words.into(), b.words.into(), false)),
        |publisher| {
            // The child inherits the label loader's reset epoch, including before its own claim.
            let raw = publisher.get_or_try_compute(
                &ProductRef(root, a, b, true),
                || ProductTierKey::Fusion(ProductKey(root, a.words.into(), b.words.into(), true)),
                || compute().map(ProductValue::Multiplicities),
            )?;
            match raw {
                ProductValue::Multiplicities(x) => labels(x).map(ProductValue::Labels),
                _ => unreachable!("projection is part of the key"),
            }
        },
    )
}

/// `N^c_{ab}`, searched inside the hit: a resident warm query does not clone
/// the label-free channel list, whose reference count every concurrent hit on
/// the pair would otherwise write.
pub(crate) fn product_multiplicity<E>(
    root: RootSystem,
    a: Label<'_>,
    b: Label<'_>,
    c: &[i64],
    compute: impl FnOnce() -> Result<Multiplicities, E>,
) -> Result<u32, E> {
    let (a, b) = if a.words <= b.words { (a, b) } else { (b, a) };
    CACHE_PRODUCT.get_or_try_sweep(
        &ProductRef(root, a, b, true),
        |value| match value {
            ProductValue::Multiplicities(x) => x.multiplicity(c),
            _ => unreachable!("projection is part of the key"),
        },
        || ProductTierKey::Fusion(ProductKey(root, a.words.into(), b.words.into(), true)),
        |_| compute().map(ProductValue::Multiplicities),
    )
}

/// The rounded unit-(+1) composite view of a product query's Radical
/// leaves (two or more), in the Product tier. Its authority is the leaves'
/// exact blocks and the deterministic composition: no composite exact entry
/// is stored, and `compute` claims no view. On a miss, `absent` first gives
/// a zero channel's view, which is returned without an entry.
pub(crate) fn composed<E>(
    symbol: SymbolKind,
    leaves: &LeafBuf<'_>,
    absent: impl FnOnce() -> Result<Option<View>, E>,
    compute: impl FnOnce() -> Result<View, E>,
) -> Result<View, E> {
    let key = ComposedRef { symbol, leaves };
    let project = |value: &ProductValue| match value {
        ProductValue::Composite(view) => view.clone(),
        _ => unreachable!("a composite key stores a view"),
    };
    if let Some(view) = CACHE_PRODUCT.get_with(&key, project) {
        return Ok(view);
    }
    // A zero channel is rebuilt rather than retained: inadmissible keys far
    // outnumber admissible ones and would evict them. It is checked after the
    // lookup, not before, so a warm admissible query pays no multiplicity
    // lookups or product dual.
    if let Some(zero) = absent()? {
        return Ok(zero);
    }
    CACHE_PRODUCT.get_or_try_sweep(
        &key,
        project,
        || ProductTierKey::Composed(key.to_key()),
        |_| compute().map(ProductValue::Composite),
    )
}

/// The composite CGC channel of a product query's Radical leaves (two or
/// more), in the Product tier, charged by its entries. Its authority is the
/// leaves' exact channels and the deterministic composition: no composite
/// exact entry is stored. `hash` is [`composed_hash`] of the leaves that
/// `walk` visits in order; the leaves are collected only on a miss.
pub(crate) fn composed_cgc<'q, E>(
    hash: u64,
    walk: impl Fn(&mut dyn FnMut(LeafRef<'q>)),
    compute: impl FnOnce() -> Result<Arc<CgcChannel>, E>,
) -> Result<Arc<CgcChannel>, E> {
    let symbol = SymbolKind::Cgc;
    let matches = |key: &ComposedKey| {
        let mut owned = key.leaves.iter();
        let mut same = key.symbol == symbol;
        walk(&mut |leaf| {
            same = same && owned.next().is_some_and(|k| leaf_matches(symbol, &leaf, k));
        });
        same && owned.next().is_none()
    };
    CACHE_PRODUCT.get_or_try_sweep(
        &WalkedCgcRef {
            hash,
            matches: &matches,
        },
        |value| match value {
            ProductValue::CompositeCgc(channel) => channel.clone(),
            _ => unreachable!("a composite CGC key stores a channel"),
        },
        || {
            let mut leaves = LeafBuf(crate::category::sealed::InlineVec::with_capacity(0));
            walk(&mut |leaf| leaves.0.push(leaf));
            ProductTierKey::Composed(
                ComposedRef {
                    symbol,
                    leaves: &leaves,
                }
                .to_key(),
            )
        },
        |_| compute().map(ProductValue::CompositeCgc),
    )
}

/// The retained bytes of a shared rounded channel.
pub(crate) fn channel_bytes(c: &CgcChannel) -> usize {
    ARC_COUNTS_BYTES
        .saturating_add(std::mem::size_of::<CgcChannel>())
        .saturating_add(std::mem::size_of_val(c.entries.as_ref()))
}

impl CacheCharge for View {
    fn value_bytes(&self) -> usize {
        match self {
            Self::F(block) => block.value_bytes(),
            Self::R(block) => block.value_bytes(),
        }
    }
}

fn control(tier: CoefficientCacheTier) -> &'static dyn TierControl {
    match tier {
        CoefficientCacheTier::Product => &*CACHE_PRODUCT,
        CoefficientCacheTier::Cgc => &*CACHE_CGC,
        CoefficientCacheTier::FSymbol => &*CACHE_F,
        CoefficientCacheTier::RSymbol => &*CACHE_R,
        CoefficientCacheTier::Wigner6j => &*CACHE_6J,
    }
}

/// Clear every tier and *all* its counters — entries, bytes, hits, misses,
/// and evictions all return to zero. This includes every retained irrep
/// module, channel and phase of the CGC tier. Removed entries are released
/// as for [`trim_to`], once concurrent hits finish.
///
/// # Reset ownership (process-global, single-owner)
///
/// These tiers are `static`, so `reset()` acts on process-global state. It is a
/// **single-owner** operation: exactly one component in a consuming process
/// (for example an engine `Runtime` that owns the coefficient authority) may own
/// the reset policy. **A library must not call `reset()`** — doing so would
/// clear a cache another component is relying on, since there is one shared
/// coefficient-value authority per process (consumers must not keep a mirror).
///
/// # Examples
///
/// ```
/// use fusion_symbols::cache::{reset, tier_stats, CoefficientCacheTier, TierStats};
///
/// use fusion_symbols::category::FusionCategory;
/// use fusion_symbols::lie::{GroupId, LieGroup};
///
/// let su2 = LieGroup::new(GroupId::su(2)?)?;
/// let one = su2.irrep(&[2])?;
/// let _ = su2.f_symbol(&one, &one, &one, &one, &one, &one)?;
/// reset(); // application-owned: libraries must not call it
/// for &tier in CoefficientCacheTier::ALL {
///     assert_eq!(tier_stats(tier), TierStats::default());
/// }
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn reset() {
    #[cfg(test)]
    assert_cache_access_allowed();
    // Overlapping resets would restore an even epoch while both are active.
    static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let _serial = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    RESETS.fetch_add(1, Ordering::SeqCst);
    for &tier in CoefficientCacheTier::ALL {
        control(tier).reset();
        #[cfg(test)]
        reset_pause(tier);
    }
    // Submit every tier's graveyard together: one explicit attempt, plus at
    // most one automatic seize attempt per retiring tier section (at most two
    // barriers ordinarily, at most six if seize retries for all five).
    clock::release();
    RESETS.fetch_add(1, Ordering::SeqCst);
}

/// Resets on threads named `overlap-reset` pause after clearing the CGC tier
/// until [`RESET_RELEASE`] is set; [`RESET_PAUSED`] counts them.
#[cfg(test)]
pub(crate) static RESET_PAUSED: AtomicUsize = AtomicUsize::new(0);
#[cfg(test)]
pub(crate) static RESET_RELEASE: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

#[cfg(test)]
fn reset_pause(tier: CoefficientCacheTier) {
    if tier == CoefficientCacheTier::Cgc && std::thread::current().name() == Some("overlap-reset") {
        RESET_PAUSED.fetch_add(1, Ordering::SeqCst);
        while !RESET_RELEASE.load(Ordering::SeqCst) {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }
}

/// Release retained entries from one tier down to a per-tier charged-byte target.
///
/// The selected tier removes entries in unspecified traversal order until its
/// charged bytes are at most `target_charged_bytes`. Entries are
/// indivisible, so the retained charge can be below the target. A zero target
/// clears that tier's entries only. Hits and misses are preserved; each removed
/// entry increments the tier's eviction count. This does not alter the
/// process's one-shot [`CoefficientCacheBudgets`] policy, so a later lookup may
/// refill the tier under the same cap.
///
/// Like [`reset`], trimming is a process-global lifecycle operation with one
/// application owner. A library must not trim a shared coefficient cache behind
/// its caller's back. A trim is also a cache-policy observation: if no policy
/// was configured first, accessing the selected cache fixes the default policy.
///
/// A hit that found an entry before trimming can still return its clone;
/// trimming first makes a later lookup miss. A miss computes outside the lock
/// and can publish after this function returns. A removed entry is released
/// once the hits running concurrently with the trim finish; at most one
/// reclamation batch per retiring thread can stay pending until that thread
/// retires more entries. See [`CacheTrimReport`] for the report's
/// linearization-point and memory-accounting boundaries.
///
/// # Examples
///
/// ```
/// use fusion_symbols::cache::{tier_stats, trim_to, CoefficientCacheTier};
///
/// use fusion_symbols::category::FusionCategory;
/// use fusion_symbols::lie::{GroupId, LieGroup};
///
/// let su2 = LieGroup::new(GroupId::su(2)?)?;
/// let one = su2.irrep(&[2])?;
/// let _ = su2.f_symbol(&one, &one, &one, &one, &one, &one)?;
/// let report = trim_to(CoefficientCacheTier::Wigner6j, 0); // application-owned
/// assert_eq!(report.remaining_entries, 0);
/// assert_eq!(tier_stats(CoefficientCacheTier::Wigner6j).entries, 0);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn trim_to(tier: CoefficientCacheTier, target_charged_bytes: usize) -> CacheTrimReport {
    #[cfg(test)]
    assert_cache_access_allowed();
    let (removed_entries, removed_charged_bytes, remaining_entries, remaining_charged_bytes) =
        control(tier).trim_to(target_charged_bytes);
    CacheTrimReport {
        tier,
        removed_entries,
        removed_charged_bytes,
        remaining_entries,
        remaining_charged_bytes,
    }
}

/// Statistics for one coefficient-cache tier. See [`TierStats`] for its
/// snapshot-consistency contract.
///
/// # Examples
///
/// ```
/// use fusion_symbols::cache::{tier_stats, CoefficientCacheTier};
///
/// use fusion_symbols::category::FusionCategory;
/// use fusion_symbols::lie::{GroupId, LieGroup};
///
/// let su2 = LieGroup::new(GroupId::su(2)?)?;
/// let one = su2.irrep(&[2])?;
/// let before = tier_stats(CoefficientCacheTier::FSymbol);
/// let _ = su2.f_symbol(&one, &one, &one, &one, &one, &one)?;
/// let _ = su2.f_symbol(&one, &one, &one, &one, &one, &one)?;
/// let after = tier_stats(CoefficientCacheTier::FSymbol);
/// assert!(after.hits > before.hits); // the second call is served from the cache
/// assert!(after.bytes <= fusion_symbols::cache::cache_budgets().limit(CoefficientCacheTier::FSymbol));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn tier_stats(tier: CoefficientCacheTier) -> TierStats {
    #[cfg(test)]
    assert_cache_access_allowed();
    control(tier).tier_stats()
}

/// Waiters that have registered on an in-flight placeholder of any tier.
#[cfg(all(test, feature = "disk-cache"))]
pub(crate) fn placeholder_waits() -> u64 {
    clock::WAITS.load(Ordering::SeqCst)
}

// Serialize unit tests that reset process-global coefficient caches.
// It cannot isolate a test from unlocked ones: a flight started before a
// reset survives it, and a lookup that joins it receives a value the reset
// keeps from being retained. A lookup that joins a flight started after the
// reset generates nothing on its own thread. A test asserting that its first
// warm lookup is reused, or that its own cold lookup generates, therefore
// runs ignored, by exact name on one thread in CI.
#[cfg(test)]
pub(crate) static TEST_CACHE_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(test)]
pub(crate) fn product_multiplicities_are_resident(root: RootSystem, a: &[i64], b: &[i64]) -> bool {
    assert_cache_access_allowed();
    let (a, b) = if a <= b { (a, b) } else { (b, a) };
    CACHE_PRODUCT
        .inner
        .peek(&ProductRef(root, Label::new(a), Label::new(b), true))
        .is_some()
}

/// Whether the composite view of a product query's leaves is retained.
#[cfg(test)]
pub(crate) fn composed_is_resident(symbol: SymbolKind, leaves: &LeafBuf<'_>) -> bool {
    assert_cache_access_allowed();
    CACHE_PRODUCT
        .inner
        .peek(&ComposedRef { symbol, leaves })
        .is_some()
}

/// Whether the exact Cartan F block of the six labels is retained.
#[cfg(all(test, feature = "lie-generated"))]
pub(crate) fn f_exact_is_resident(root: RootSystem, parts: [&[i64]; 6]) -> bool {
    assert_cache_access_allowed();
    CACHE_F
        .inner
        .peek(&FCartanRef(LabelRef {
            kind: EXACT,
            root,
            parts: parts.map(Label::new),
        }))
        .is_some()
}

/// Whether the completed channel of the ordered triple is retained.
#[cfg(test)]
pub(crate) fn cgc_channel_is_resident(root: RootSystem, parts: [&[i64]; 3]) -> bool {
    assert_cache_access_allowed();
    CACHE_CGC
        .inner
        .peek(&LabelRef {
            kind: CHANNEL,
            root,
            parts: parts.map(Label::new),
        })
        .is_some()
}

/// Whether the exact channel of the ordered triple is retained.
#[cfg(test)]
pub(crate) fn cgc_exact_channel_is_resident(root: RootSystem, parts: [&[i64]; 3]) -> bool {
    assert_cache_access_allowed();
    CACHE_CGC
        .inner
        .peek(&LabelRef {
            kind: EXACT_CHANNEL,
            root,
            parts: parts.map(Label::new),
        })
        .is_some()
}

/// Whether the highest-weight seeds of the ordered triple are retained.
#[cfg(all(test, feature = "lie-generated"))]
pub(crate) fn cgc_seeds_are_resident(root: RootSystem, parts: [&[i64]; 3]) -> bool {
    assert_cache_access_allowed();
    CACHE_CGC
        .inner
        .peek(&LabelRef {
            kind: SEEDS,
            root,
            parts: parts.map(Label::new),
        })
        .is_some()
}

/// Whether the computed phase keyed by `label` is retained.
#[cfg(all(test, feature = "lie-generated"))]
pub(crate) fn cgc_phase_is_resident(root: RootSystem, label: &[i64]) -> bool {
    assert_cache_access_allowed();
    CACHE_CGC
        .inner
        .peek(&LabelRef {
            kind: PHASE,
            root,
            parts: [Label::new(label)],
        })
        .is_some()
}

/// Whether the module of `label` is retained.
#[cfg(all(test, feature = "lie-generated"))]
pub(crate) fn cgc_module_is_resident(root: RootSystem, label: &[i64]) -> bool {
    assert_cache_access_allowed();
    CACHE_CGC
        .inner
        .peek(&LabelRef {
            kind: MODULE,
            root,
            parts: [Label::new(label)],
        })
        .is_some()
}

#[cfg(all(test, feature = "lie-generated"))]
pub(crate) fn with_publication_locks<T>(f: impl FnOnce() -> T) -> T {
    assert_cache_access_allowed();
    let _guards = (
        CACHE_6J.inner.lock(),
        CACHE_F.inner.lock(),
        CACHE_R.inner.lock(),
        CACHE_PRODUCT.inner.lock(),
        CACHE_CGC.inner.lock(),
    );
    f()
}

#[cfg(test)]
mod tests {
    use super::*;
    use malachite_nz::integer::Integer;
    use malachite_q::Rational;
    use std::sync::Arc;

    fn val(n: i64) -> SignedSqrtRational {
        SignedSqrtRational::from_prefactor_radical(
            Rational::from(1),
            Rational::from_integers(Integer::from(n.unsigned_abs()), Integer::from(1)),
        )
    }

    #[test]
    fn hit_returns_stored_and_counts() {
        let c: CoefficientCache<u32, SignedSqrtRational> = CoefficientCache::new(16, 1 << 20);
        let mut computed = 0;
        let a = c.get_or_compute(7, || {
            computed += 1;
            val(7)
        });
        let b = c.get_or_compute(7, || {
            computed += 1;
            val(999) // must not run
        });
        assert_eq!(a, b);
        assert_eq!(computed, 1, "second lookup must be a hit");
        let (hits, misses, entries, _) = c.snapshot();
        assert_eq!((hits, misses, entries), (1, 1, 1));
    }

    /// A forked share cannot reach any tier: a lookup, a statistics read or a
    /// residency peek under its guard panics, a lookup still does after a
    /// nested guard drops, and dropping the outer guard allows access again.
    #[test]
    fn forbidden_cache_access_panics_until_the_guard_drops() {
        let c: CoefficientCache<u32, SignedSqrtRational> = CoefficientCache::new(16, 1 << 20);
        let lookup = || {
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                c.get_or_compute(7, || val(7))
            }))
            .is_ok()
        };
        let panics =
            |f: &dyn Fn()| std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).is_err();
        let outer = forbid_cache_access();
        assert!(!lookup(), "a share's lookup must panic");
        assert!(
            panics(&|| {
                let _ = tier_stats(CoefficientCacheTier::Wigner6j);
            }),
            "a share's statistics read must panic"
        );
        assert!(
            panics(&|| {
                let _ = cgc_channel_is_resident(RootSystem::A(1), [&[1], &[1], &[0]]);
            }),
            "a share's residency peek must panic"
        );
        drop(forbid_cache_access());
        assert!(!lookup(), "a nested guard must restore the forbidden state");
        drop(outer);
        assert!(lookup(), "the leader may access the cache again");
        assert_eq!(c.snapshot().1, 1, "only the allowed lookup missed");
    }

    #[test]
    fn entry_bound_evicts() {
        let c: CoefficientCache<u32, SignedSqrtRational> = CoefficientCache::new(3, 3 << 28);
        for k in 0..5u32 {
            c.get_or_compute(k, || val(k as i64 + 1));
        }
        let (_, _, entries, _) = c.snapshot();
        assert!(entries <= 3, "entry bound violated: {entries}");
        assert_eq!(c.tier_stats().evictions, 2);
    }

    #[test]
    fn entry_cap_uses_weight_and_stats_report_real_charge() {
        let cache = CoefficientCache::new(3, 1000);
        let charge = entry_charge(&0u32, &0.0f64);
        for key in 0..100u32 {
            cache.get_or_compute(key, || f64::from(key));
            let stats = cache.tier_stats();
            assert!(stats.entries <= 3);
            assert_eq!(stats.bytes, stats.entries * charge);
            assert_eq!(stats.evictions as usize + stats.entries, key as usize + 1);
        }
        let before = cache.tier_stats();
        let report = cache.trim_to(charge);
        assert_eq!(report.1 + report.3, before.bytes);
        assert!(report.3 <= charge);
    }

    fn channel_fixture() -> (LabelKey, CgcValue) {
        let fam = crate::lie::general::GeneralFamily::new(RootSystem::A(2));
        let eight = Label::new(&[1, 1]);
        let value = CgcValue::Channel(fam.cgc_entries(eight, eight, eight, None).unwrap());
        let key = LabelRef {
            kind: CHANNEL,
            root: RootSystem::A(2),
            parts: [eight, eight, eight],
        }
        .to_key();
        (key, value)
    }

    #[test]
    fn channel_at_full_tier_cap_is_retained() {
        let (key, value) = channel_fixture();
        let charge = entry_charge(&key, &value);
        for budget in [charge, charge + 1] {
            let cache = CoefficientCache::new(16, budget);
            let mut loads = 0;
            let cold = cache.get_or_compute(key.clone(), || {
                loads += 1;
                value.clone()
            });
            let before = cache.tier_stats();
            assert_eq!(
                (before.entries, before.bytes, before.misses),
                (1, charge, 1)
            );
            let warm = cache.get_or_compute(key.clone(), || {
                loads += 1;
                value.clone()
            });
            let (CgcValue::Channel(cold), CgcValue::Channel(warm)) = (cold, warm) else {
                unreachable!()
            };
            assert!(Arc::ptr_eq(&cold, &warm));
            assert_eq!(loads, 1);
            assert_eq!(cache.tier_stats().misses, before.misses);
            assert_eq!(cache.tier_stats().hits, 1);
            // Trim removes without shrinking capacity, so admission stays full-cap.
            cache.trim_to(0);
            cache.get_or_compute(key.clone(), || value.clone());
            assert_eq!(cache.tier_stats().entries, 1);
        }
    }

    #[test]
    fn byte_bound_evicts() {
        // Tiny byte budget: only a couple of entries fit at once.
        let per = entry_charge(&0u32, &val(1));
        let c: CoefficientCache<u32, SignedSqrtRational> =
            CoefficientCache::new(1_000_000, per * 2 + per / 2);
        for k in 0..20u32 {
            c.get_or_compute(k, || val(k as i64 + 1));
        }
        let (_, _, _, bytes) = c.snapshot();
        assert!(
            bytes <= per * 2 + per / 2,
            "retained charge cap violated: {bytes}"
        );
    }

    #[test]
    fn trim_has_exact_accounting_without_an_eviction_order_contract() {
        let c = CoefficientCache::new(16, 1 << 20);
        let values = [
            val(1),
            SignedSqrtRational::from_prefactor_radical(
                Rational::from(1),
                Rational::from_integers(Integer::from(1) << 256, Integer::from(1)),
            ),
            val(3),
        ];
        for (key, value) in (1u32..=3).zip(&values) {
            c.get_or_compute(key, || value.clone());
        }
        let before = c.tier_stats();
        let target = before.bytes / 2;
        let (removed, removed_bytes, retained, retained_bytes) = c.trim_to(target);
        assert!(removed > 0 && retained_bytes <= target);
        assert_eq!(removed + retained, before.entries);
        assert_eq!(removed_bytes + retained_bytes, before.bytes);
        let actual_bytes: usize = c
            .inner
            .entries()
            .into_iter()
            .map(|(k, v, _)| {
                assert_eq!(v, values[k as usize - 1]);
                entry_charge(&k, &v)
            })
            .sum();
        assert_eq!(retained_bytes, actual_bytes);
        assert_eq!(c.tier_stats().evictions, removed as u64);
        assert_eq!(c.trim_to(retained_bytes), (0, 0, retained, retained_bytes));
        assert_eq!(c.trim_to(0), (retained, retained_bytes, 0, 0));
        assert_eq!(c.tier_stats().evictions, before.entries as u64);
        c.reset();
        assert_eq!(c.tier_stats(), TierStats::default());
    }

    #[test]
    fn in_flight_miss_can_publish_after_trim() {
        use std::sync::mpsc;

        let cache = Arc::new(CoefficientCache::<u32, SignedSqrtRational>::new(
            16,
            1 << 20,
        ));
        let (started_tx, started_rx) = mpsc::channel();
        let (resume_tx, resume_rx) = mpsc::channel();
        let worker_cache = Arc::clone(&cache);
        let worker = std::thread::spawn(move || {
            worker_cache.get_or_compute(9, || {
                started_tx.send(()).unwrap();
                resume_rx.recv().unwrap();
                val(9)
            })
        });
        started_rx.recv().unwrap();
        assert_eq!(cache.trim_to(0), (0, 0, 0, 0));
        resume_tx.send(()).unwrap();
        assert_eq!(worker.join().unwrap(), val(9));
        assert_eq!(cache.tier_stats().entries, 1);
    }

    #[test]
    fn reset_during_generation_does_not_leave_a_phantom_charge() {
        use std::sync::mpsc;
        let cache = Arc::new(CoefficientCache::new(16, 1024));
        let (started_tx, started_rx) = mpsc::channel();
        let (resume_tx, resume_rx) = mpsc::channel();
        let worker_cache = Arc::clone(&cache);
        let worker = std::thread::spawn(move || {
            worker_cache.get_or_compute(1u32, || {
                started_tx.send(()).unwrap();
                resume_rx.recv().unwrap();
                1.0f64
            })
        });
        started_rx.recv().unwrap();
        cache.reset();
        resume_tx.send(()).unwrap();
        assert_eq!(worker.join().unwrap(), 1.0);
        let stats = cache.tier_stats();
        assert_eq!((stats.entries, stats.bytes, stats.evictions), (0, 0, 0));
        cache.get_or_compute(1, || 1.0);
        assert_eq!(cache.tier_stats().bytes, entry_charge(&1u32, &1.0f64));
    }

    #[test]
    fn eviction_thrash_never_changes_values() {
        // Budget of one entry, hammered with 200 distinct keys in a cycle:
        // every returned value must still equal its from-scratch computation.
        let c: CoefficientCache<u32, SignedSqrtRational> = CoefficientCache::new(1, 1 << 30);
        for round in 0..3 {
            for k in 0..200u32 {
                let got = c.get_or_compute(k, || val(k as i64 * 3 + 1));
                assert_eq!(got, val(k as i64 * 3 + 1), "round {round} key {k}");
            }
        }
    }

    #[test]
    fn f64_tier_hit_skips_recompute() {
        // The derived-f64 F-symbol tier's contract: a warm hit returns the
        // stored scalar WITHOUT re-running the miss closure -- which is the sole
        // site of the bigint `sqrt` in SignedSqrtRational::to_f64 on the F path.
        // So the public LieGroup::f_symbol hot path avoids bigint isqrt on a hit.
        let c: CoefficientCache<u32, f64> = CoefficientCache::new(16, 1 << 20);
        let mut rounded = 0;
        let a = c.get_or_compute(9, || {
            rounded += 1;
            val(9).to_f64() // stands in for f_symbol_exact(..).to_f64()
        });
        let b = c.get_or_compute(9, || {
            rounded += 1;
            val(999).to_f64() // must not run on the hit
        });
        assert_eq!(a, b);
        assert_eq!(rounded, 1, "a hit must not re-run the rounding closure");
        let (hits, misses, entries, _) = c.snapshot();
        assert_eq!((hits, misses, entries), (1, 1, 1));
    }

    #[test]
    fn f64_tier_charge_is_fixed() {
        // Purpose: an f64 charge does not depend on the value (no data-dependent
        // limbs), and an entry charges at least its key and value.
        assert_eq!((1.0f64).value_bytes(), (-3.5f64).value_bytes());
        assert!((1.0f64).value_bytes() >= std::mem::size_of::<f64>());
        assert_eq!(entry_charge(&7u32, &1.0f64), entry_charge(&7u32, &-3.5f64));
        assert!(
            entry_charge(&7u32, &1.0f64) >= 7u32.key_bytes() + (1.0f64).value_bytes(),
            "an entry charges its key and value"
        );
    }

    #[test]
    fn label_keys_charge_owned_labels() {
        // Purpose: a key's charge grows with the owned label storage, one i64
        // per label entry.
        let labels: [&[i64]; 2] = [&[1; 12], &[1; 6]];
        let [long, short] = labels.map(|label| {
            let label = Label::new(label);
            let channel = LabelRef {
                kind: CHANNEL,
                root: RootSystem::C(12),
                parts: [label, label, label],
            }
            .to_key();
            let sextet = FSymbolKey::Cartan(
                LabelRef {
                    kind: 0,
                    root: RootSystem::C(12),
                    parts: [label; 6],
                }
                .to_key(),
            );
            (channel.key_bytes(), sextet.key_bytes())
        });
        let per_entry = std::mem::size_of::<i64>();
        assert_eq!(long.0 - short.0, 3 * 6 * per_entry);
        assert_eq!(long.1 - short.1, 6 * 6 * per_entry);
    }

    fn product_fixture(
        root: crate::lie::RootSystem,
        label: &[i64],
    ) -> (ProductKey, crate::lie::general::roots::Product) {
        let data = crate::lie::general::roots::CartanData::new(root);
        let c = data.irrep(label).unwrap();
        (
            ProductKey(root, label.into(), label.into(), false),
            crate::lie::general::roots::Product(Arc::from([(c, 1)])),
        )
    }
    #[test]
    fn product_tier_caps_charge_and_lifecycle() {
        use crate::lie::RootSystem as R;
        // Purpose: a product entry charges its owned storage (labels and deep
        // coordinate data), the byte cap admits it exactly when it fits, and
        // trim eventually releases it.
        // Complex coordinate pairs and an exact dimension above u128 own deep storage.
        let (filler_key, filler) = product_fixture(R::A(1), &[0]);
        for (root, label) in [
            (R::A(5), vec![1000, 0, 0, 0, 1]),
            (R::D(5), vec![0, 0, 0, 2, 0]),
            (R::C(6), vec![1000; 6]),
            (R::E6, vec![1, 0, 0, 0, 0, 0]),
        ] {
            let (key, value) = product_fixture(root, &label);
            assert!(key.key_bytes() >= 2 * label.len() * std::mem::size_of::<i64>());
            assert!(value.value_bytes() >= value[0].0.heap_bytes());
            let charge = entry_charge(&key, &value);
            assert!(charge >= key.key_bytes() + value.value_bytes());
            for budget in [0, charge - 1, charge, charge + 1] {
                let cache = CoefficientCache::new(256, budget);
                let got = cache.get_or_compute(key.clone(), || value.clone());
                assert!(got.ptr_eq(&value));
                let stats = cache.tier_stats();
                assert_eq!(stats.entries, usize::from(budget >= charge));
                assert_eq!(stats.bytes, if budget >= charge { charge } else { 0 });
                let owners = Arc::strong_count(&value.0);
                assert_eq!(cache.trim_to(0).0, usize::from(budget >= charge));
                // Release waits for concurrent hits (on any tier) to finish;
                // more retirements on this thread complete a deferred batch.
                assert!(entry_charge(&filler_key, &filler) <= charge);
                while Arc::strong_count(&value.0) != owners - usize::from(budget >= charge) {
                    cache.get_or_compute(filler_key.clone(), || filler.clone());
                    cache.trim_to(0);
                }
                assert_eq!(got, value);
                cache.reset();
                assert_eq!(cache.tier_stats(), TierStats::default());
            }
        }
    }
    #[test]
    fn product_reset_during_parked_load_preserves_external_value() {
        use std::sync::mpsc;
        let (key, value) = product_fixture(crate::lie::RootSystem::E6, &[1, 0, 0, 0, 0, 0]);
        let cache = Arc::new(CoefficientCache::new(256, DEFAULT_MAX_BYTES));
        let (started, loading) = mpsc::channel();
        let (release, released) = mpsc::channel();
        let worker = {
            let cache = cache.clone();
            let value = value.clone();
            std::thread::spawn(move || {
                cache.get_or_compute(key, || {
                    started.send(()).unwrap();
                    released.recv().unwrap();
                    value
                })
            })
        };
        loading.recv().unwrap();
        cache.reset();
        release.send(()).unwrap();
        let result = worker.join().unwrap();
        assert!(result.ptr_eq(&value));
        assert_eq!(cache.tier_stats().entries, 0);
        assert_eq!(result[0].0.dual().dual(), value[0].0);
    }

    #[test]
    fn concurrent_product_misses_compute_once() {
        use crate::lie::RootSystem as R;
        use std::sync::{mpsc, Barrier};
        for root in [R::A(5), R::D(5), R::E6] {
            let (key, value) = product_fixture(root, &vec![0; root.rank()]);
            let cache = Arc::new(CoefficientCache::new(256, DEFAULT_MAX_BYTES));
            let count = Arc::new(AtomicU64::new(0));
            let start = Arc::new(Barrier::new(9));
            let (loaded, loading) = mpsc::channel();
            let (release, released) = mpsc::channel();
            let first = {
                let cache = cache.clone();
                let key = key.clone();
                let value = value.clone();
                let count = count.clone();
                std::thread::spawn(move || {
                    cache.get_or_compute(key, || {
                        count.fetch_add(1, Ordering::SeqCst);
                        loaded.send(()).unwrap();
                        released.recv().unwrap();
                        value
                    })
                })
            };
            loading.recv().unwrap();
            let workers = (0..8)
                .map(|_| {
                    let cache = cache.clone();
                    let key = key.clone();
                    let value = value.clone();
                    let start = start.clone();
                    let count = count.clone();
                    std::thread::spawn(move || {
                        start.wait();
                        cache.get_or_compute(key, || {
                            count.fetch_add(1, Ordering::SeqCst);
                            value
                        })
                    })
                })
                .collect::<Vec<_>>();
            start.wait();
            // All readers must join the parked load before publication.
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
            while cache.probes.attempts.load(Ordering::SeqCst) != 9 {
                assert!(std::time::Instant::now() < deadline);
                std::thread::yield_now();
            }
            release.send(()).unwrap();
            assert!(first.join().unwrap().ptr_eq(&value));
            for worker in workers {
                assert!(worker.join().unwrap().ptr_eq(&value));
            }
            assert_eq!(count.load(Ordering::SeqCst), 1);
            assert_eq!(cache.tier_stats().entries, 1);
            assert_eq!(cache.tier_stats().hits, 8);
        }
    }
    #[test]
    fn deep_key_bytes_drive_eviction_oversize_and_reset() {
        let key = |x: i64| {
            let label = [x; 12];
            LabelRef {
                kind: CHANNEL,
                root: RootSystem::A(12),
                parts: [Label::new(&label); 3],
            }
            .to_key()
        };
        let one_entry_budget = entry_charge(&key(1), &1.0f64);
        let cache: CoefficientCache<LabelKey, f64> =
            CoefficientCache::new(usize::MAX, one_entry_budget);
        cache.get_or_compute(key(1), || 1.0);
        cache.get_or_compute(key(2), || 2.0);
        assert_eq!(cache.tier_stats().entries, 1);
        assert_eq!(cache.tier_stats().evictions, 1);
        cache.reset();
        assert_eq!(cache.tier_stats(), TierStats::default());

        let shallow_only = std::mem::size_of::<f64>() + 2 * std::mem::size_of::<LabelKey>();
        assert!(entry_charge(&key(1), &1.0f64) > shallow_only);
        let oversize: CoefficientCache<LabelKey, f64> =
            CoefficientCache::new(usize::MAX, shallow_only);
        oversize.get_or_compute(key(1), || 1.0);
        assert_eq!(oversize.tier_stats().entries, 0);
        assert_eq!(oversize.tier_stats().bytes, 0);
        assert_eq!(oversize.tier_stats().evictions, 1);
    }

    #[test]
    fn cgc_tier_charges_storage_bytes_and_evicts_by_bytes() {
        let fam = crate::lie::general::GeneralFamily::new(RootSystem::A(2));
        let module = fam.module(Label::new(&[1, 1])).unwrap();
        let (ka, a) = channel_fixture();
        // Purpose: a charge covers the owned payload, so the byte cap bounds
        // real storage.
        let CgcValue::Channel(entries) = &a else {
            unreachable!()
        };
        assert!(a.value_bytes() >= entries.len() * std::mem::size_of::<crate::frcore::MEntry>());
        let b = CgcValue::Module(module.clone());
        assert!(b.value_bytes() >= module.bytes());
        let kb = LabelRef {
            kind: MODULE,
            root: RootSystem::A(2),
            parts: [Label::new(&[1, 1])],
        }
        .to_key();
        // A budget that fits only one entry must evict or reject one.
        let budget = a.value_bytes().max(b.value_bytes()) + ka.key_bytes() + 8;
        let c: CoefficientCache<LabelKey, CgcValue> = CoefficientCache::new(1_000_000, budget);
        c.get_or_compute(ka, || a.clone());
        c.get_or_compute(kb, || b.clone());
        let (_, _, entries, bytes) = c.snapshot();
        assert!(entries <= 1, "retained-charge cap kept {entries} entries");
        assert!(
            bytes <= budget,
            "retained charge exceeded cap: {bytes} > {budget}"
        );
        assert!(c.tier_stats().evictions > 0);
    }

    #[test]
    fn f_tier_charges_block_bytes_and_evicts_by_bytes() {
        let fam = crate::lie::general::GeneralFamily::new(RootSystem::A(2));
        let [e8, three, six, one] = [&[1, 1], &[1, 0], &[2, 0], &[0, 0]].map(|x| Label::new(x));
        // The 2×2×2×2 block of 8⊗8→8 and a multiplicity-free one.
        let a = FValue::Block(fam.f_symbol([e8; 6], None).unwrap());
        let b = FValue::Block(
            fam.f_symbol([one, three, three, six, three, six], None)
                .unwrap(),
        );
        let FValue::Block(block) = &a else {
            unreachable!()
        };
        // Purpose: a block charge covers its coefficient payload and grows with it.
        assert!(a.value_bytes() >= std::mem::size_of_val(block.as_slice()));
        assert!(a.value_bytes() > b.value_bytes(), "2⁴ block > 1⁴ block");
        assert!(FValue::Scalar(0.5).value_bytes() < b.value_bytes());
        let key = |parts| {
            FSymbolKey::Cartan(
                LabelRef {
                    kind: 0,
                    root: RootSystem::A(2),
                    parts,
                }
                .to_key(),
            )
        };
        let (ka, kb) = (key([e8; 6]), key([one, three, three, six, three, six]));
        let budget = a.value_bytes() + ka.key_bytes() + 8;
        let c: CoefficientCache<FSymbolKey, FValue> = CoefficientCache::new(1_000_000, budget);
        c.get_or_compute(ka, || a.clone());
        c.get_or_compute(kb, || b.clone());
        let (_, _, entries, bytes) = c.snapshot();
        assert!(entries <= 1, "retained-charge cap kept {entries} entries");
        assert!(
            bytes <= budget,
            "retained charge exceeded cap: {bytes} > {budget}"
        );
        assert!(c.tier_stats().evictions > 0);
    }

    #[test]
    fn r_tier_charges_block_bytes_and_evicts_by_bytes() {
        let fam = crate::lie::general::GeneralFamily::new(RootSystem::A(2));
        let [e8, three, bar] = [&[1, 1], &[1, 0], &[0, 1]].map(|x| Label::new(x));
        // The 2×2 octet block shares an Arc; a 1×1 block is inline.
        let a = fam.r_symbol([e8, e8, e8]).unwrap();
        let b = fam.r_symbol([three, bar, e8]).unwrap();
        // Purpose: a block charge covers its coefficient payload and grows with it.
        assert!(a.value_bytes() >= std::mem::size_of_val(a.as_slice()));
        assert!(a.value_bytes() > b.value_bytes());
        let key = |parts| {
            LabelRef {
                kind: 0,
                root: RootSystem::A(2),
                parts,
            }
            .to_key()
        };
        let (ka, kb) = (key([e8, e8, e8]), key([three, bar, e8]));
        let budget = a.value_bytes() + ka.key_bytes() + 8;
        let c: CoefficientCache<LabelKey, RBlock<f64>> = CoefficientCache::new(1_000_000, budget);
        c.get_or_compute(ka, || a.clone());
        c.get_or_compute(kb, || b.clone());
        let (_, _, entries, bytes) = c.snapshot();
        assert!(entries <= 1, "retained-charge cap kept {entries} entries");
        assert!(
            bytes <= budget,
            "retained charge exceeded cap: {bytes} > {budget}"
        );
        assert!(c.tier_stats().evictions > 0);
    }

    #[test]
    fn reset_clears_entries_and_counters() {
        let c: CoefficientCache<u32, SignedSqrtRational> = CoefficientCache::new(16, 1 << 20);
        c.get_or_compute(1, || val(1));
        c.get_or_compute(1, || val(1));
        c.reset();
        let (hits, misses, entries, bytes) = c.snapshot();
        assert_eq!((hits, misses, entries, bytes), (0, 0, 0, 0));
    }

    #[test]
    fn evictions_counted_on_entry_bound() {
        // Cap 3 entries, insert 5 distinct keys: exactly 2 entries evicted.
        let c: CoefficientCache<u32, SignedSqrtRational> = CoefficientCache::new(3, 3 << 28);
        for k in 0..5u32 {
            c.get_or_compute(k, || val(k as i64 + 1));
        }
        let ts = c.tier_stats();
        assert_eq!(ts.entries, 3);
        assert_eq!(ts.evictions, 2, "5 inserts over a cap of 3 evict exactly 2");
    }

    #[test]
    fn evictions_counted_on_byte_bound() {
        // Byte budget for ~2 entries: filling 20 forces many byte-driven evictions.
        let per = entry_charge(&0u32, &val(1));
        let c: CoefficientCache<u32, SignedSqrtRational> =
            CoefficientCache::new(1_000_000, per * 2 + per / 2);
        for k in 0..20u32 {
            c.get_or_compute(k, || val(k as i64 + 1));
        }
        assert!(
            c.tier_stats().evictions > 0,
            "retained-charge pressure must count evictions"
        );
    }

    #[test]
    fn oversize_entry_counts_as_eviction() {
        // Retained-charge cap smaller than any single entry: reject the entry
        // without displacing an older retained value; count the rejection.
        let c: CoefficientCache<u32, SignedSqrtRational> = CoefficientCache::new(1_000_000, 1);
        c.get_or_compute(7, || val(7));
        let ts = c.tier_stats();
        assert_eq!(ts.entries, 0, "oversize entry is not retained");
        assert_eq!(ts.bytes, 0);
        assert_eq!(ts.evictions, 1, "a rejected oversize entry counts");
    }

    #[test]
    fn reset_zeroes_evictions() {
        let c: CoefficientCache<u32, SignedSqrtRational> = CoefficientCache::new(1, 1 << 30);
        for k in 0..5u32 {
            c.get_or_compute(k, || val(k as i64 + 1));
        }
        assert!(c.tier_stats().evictions > 0, "precondition: some evictions");
        c.reset();
        assert_eq!(
            c.tier_stats(),
            TierStats::default(),
            "reset zeroes every field"
        );
    }

    #[test]
    fn concurrent_mixed_hit_miss_equals_sequential() {
        let c: Arc<CoefficientCache<u32, SignedSqrtRational>> =
            Arc::new(CoefficientCache::new(1 << 20, 1 << 30));
        let keys: Vec<u32> = (0..64).collect();
        // Reference: sequential fill.
        let seq: Vec<SignedSqrtRational> = keys.iter().map(|&k| val(k as i64 + 1)).collect();

        let mut handles = Vec::new();
        for t in 0..8u32 {
            let c = Arc::clone(&c);
            handles.push(std::thread::spawn(move || {
                let mut out = Vec::new();
                // Each thread walks all keys (mix of first-miss and later-hit),
                // offset so threads interleave differently.
                for i in 0..64u32 {
                    let k = (i + t) % 64;
                    out.push((k, c.get_or_compute(k, || val(k as i64 + 1))));
                }
                out
            }));
        }
        for h in handles {
            for (k, got) in h.join().unwrap() {
                assert_eq!(got, seq[k as usize], "thread value diverged at key {k}");
            }
        }
    }

    #[test]
    fn nested_lookup_inherits_epoch_before_and_after_child_guard() {
        for reset_before_guard in [true, false] {
            let local = CoefficientCache::<u32, f64>::new(16, 1 << 20);
            local
                .get_or_try_sweep(
                    &1,
                    f64::clone,
                    || 1,
                    |parent| {
                        if reset_before_guard {
                            local.reset();
                        }
                        parent.get_or_try_compute(
                            &2,
                            || 2,
                            || {
                                if !reset_before_guard {
                                    local.reset();
                                }
                                Ok::<_, ()>(2.0)
                            },
                        )?;
                        Ok::<_, ()>(1.0)
                    },
                )
                .unwrap();
            let stats = local.tier_stats();
            assert_eq!((stats.entries, stats.bytes, stats.misses), (0, 0, 2));
            local
                .publisher()
                .get_or_try_compute(&2, || 2, || Ok::<_, ()>(2.0))
                .unwrap();
            assert_eq!(
                local.tier_stats().entries,
                1,
                "stale child guard must be released"
            );
        }
        // Trimming does not invalidate the inherited epoch.
        let local = CoefficientCache::<u32, f64>::new(16, 1 << 20);
        let parent = local.publisher();
        parent
            .get_or_try_compute(
                &2,
                || 2,
                || {
                    local.trim_to(0);
                    Ok::<_, ()>(2.0)
                },
            )
            .unwrap();
        assert_eq!(local.tier_stats().entries, 1);
    }

    #[test]
    fn nested_single_flight_errors_and_panics_are_retryable() {
        use std::{
            sync::{mpsc, Barrier},
            time::Duration,
        };
        let (key, raw) = (7u32, 7.0f64);
        let local = Arc::new(CoefficientCache::new(16, 1 << 20));
        assert!(local
            .publisher()
            .get_or_try_compute(&key, || key, || Err::<f64, _>(()))
            .is_err());
        assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            local.publisher().get_or_try_compute(
                &key,
                || key,
                || -> Result<_, ()> { panic!("raw loader panic") },
            )
        }))
        .is_err());
        let start = Arc::new(Barrier::new(2));
        let computations = Arc::new(AtomicUsize::new(0));
        let (entered_tx, entered_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        let release_rx = Arc::new(std::sync::Mutex::new(release_rx));
        let (done_tx, done_rx) = mpsc::channel();
        let workers: Vec<_> = (0..2)
            .map(|_| {
                let (local, key, raw, start, computations, entered_tx, release_rx, done_tx) = (
                    local.clone(),
                    key,
                    raw,
                    start.clone(),
                    computations.clone(),
                    entered_tx.clone(),
                    release_rx.clone(),
                    done_tx.clone(),
                );
                std::thread::spawn(move || {
                    let value = local
                        .publisher()
                        .get_or_try_compute(
                            &key,
                            || {
                                start.wait();
                                key
                            },
                            || {
                                computations.fetch_add(1, Ordering::Relaxed);
                                entered_tx.send(()).unwrap();
                                release_rx
                                    .lock()
                                    .unwrap()
                                    .recv_timeout(Duration::from_secs(5))
                                    .unwrap();
                                Ok::<_, ()>(raw)
                            },
                        )
                        .unwrap();
                    done_tx.send(value).unwrap();
                })
            })
            .collect();
        entered_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        release_tx.send(()).unwrap();
        for _ in 0..2 {
            done_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        }
        for worker in workers {
            worker.join().unwrap();
        }
        assert_eq!(computations.load(Ordering::Relaxed), 1);
        assert_eq!(local.tier_stats().misses, 1);
        assert_eq!(local.probes.joined.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn borrowed_generated_views_hit_before_owning_keys() {
        fn hit<
            K: Clone + Eq + Hash + CacheKeyCharge + Send + Sync + 'static,
            Q: Hash + Equivalent<K>,
        >(
            owned: K,
            borrowed: &Q,
        ) {
            let cache = CoefficientCache::new(16, 1 << 20);
            cache.get_or_compute(owned, || 1.0f64);
            assert_eq!(
                cache.get_or_try_compute::<_, ()>(
                    borrowed,
                    || panic!("a warm borrowed hit must not build an owned key"),
                    || panic!("a warm borrowed hit must not compute")
                ),
                Ok(1.0)
            );
        }
        let [a, b] = [&[0, 0], &[1, 0]].map(|x| Label::new(x));
        let root = RootSystem::A(2);
        for kind in [MODULE, CHANNEL, PHASE] {
            let three = LabelRef {
                kind,
                root,
                parts: [a, b, b],
            };
            hit(three.to_key(), &three);
        }
        let six = LabelRef {
            kind: 0,
            root,
            parts: [a, b, a, b, a, b],
        };
        hit(FSymbolKey::Cartan(six.to_key()), &FCartanRef(six));
        hit(
            ProductTierKey::Fusion(ProductKey(root, a.words.into(), b.words.into(), false)),
            &ProductRef(root, a, b, false),
        );
        // Different kinds and root presentations never collide.
        let cache = CoefficientCache::new(16, 1 << 20);
        cache.get_or_compute(
            LabelRef {
                kind: MODULE,
                root,
                parts: [b],
            }
            .to_key(),
            || 1.0f64,
        );
        for (kind, root) in [(PHASE, root), (MODULE, RootSystem::C(2))] {
            assert!(cache
                .get(&LabelRef {
                    kind,
                    root,
                    parts: [b],
                })
                .is_none());
        }
    }

    #[test]
    fn oversize_rejection_preserves_retained_values() {
        let cache = CoefficientCache::new(16, 512);
        let small = val(1);
        cache.get_or_compute(1u32, || small.clone());
        let before = cache.tier_stats();
        let large = SignedSqrtRational::from_prefactor_radical(
            Rational::from(1),
            Rational::from_integers(Integer::from(1) << 8192, Integer::from(1)),
        );
        assert!(entry_charge(&2u32, &large) > 512);
        assert_eq!(cache.get_or_compute(2u32, || large.clone()), large);
        let after = cache.tier_stats();
        assert_eq!((after.entries, after.bytes), (before.entries, before.bytes));
        assert_eq!(after.evictions, before.evictions + 1);
        assert_eq!(cache.get(&1), Some(small));
    }

    #[test]
    fn single_shard_nondivisible_budget_and_trim_remain_hard_ceilings() {
        let cache = CoefficientCache::new(20_000, 100_003);
        for key in 0..10_000u32 {
            cache.get_or_compute(key, || f64::from(key));
        }
        let before = cache.tier_stats();
        assert!(before.bytes <= 100_003 && before.entries <= 20_000);
        assert!(before.evictions > 0);
        let report = cache.trim_to(12_347);
        assert!(report.3 <= 12_347);
        assert_eq!(report.0 + report.2, before.entries);
        assert_eq!(report.1 + report.3, before.bytes);
        assert_eq!(
            cache.inner.entries().iter().map(|e| e.2).sum::<usize>(),
            report.3
        );
    }

    #[test]
    fn borrowed_f_lookup_distinguishes_phase_even_when_hashes_collide() {
        use crate::lie::su2::canonical_regge_6j;
        use std::hash::BuildHasherDefault;
        #[derive(Default)]
        struct CollisionHasher;
        impl std::hash::Hasher for CollisionHasher {
            fn finish(&self) -> u64 {
                0
            }
            fn write(&mut self, _: &[u8]) {}
        }
        let cache = clock::Clock::new(
            16,
            1 << 10,
            BuildHasherDefault::<CollisionHasher>::default(),
        );
        let regge = canonical_regge_6j(1, 1, 0, 1, 1, 0).unwrap();
        let positive = FSymbolKey::Su2(FKey::new(regge, 1, false));
        let negative = FSymbolKey::Su2(FKey::new(regge, 1, true));
        for (key, value) in [(&positive, 0.5f64), (&negative, -0.5)] {
            let clock::Claim::Lead(flight) = cache.claim(key) else {
                panic!("a cold key is led");
            };
            let mut st = cache.lock();
            cache.publish(&mut st, key.clone(), &flight, value, 8, true);
        }
        // The same key and Equivalent path as the base F tier.
        assert_eq!(cache.get_with(&positive, |v| *v), Some(0.5));
        assert_eq!(cache.get_with(&negative, |v| *v), Some(-0.5));
    }

    #[test]
    fn failed_computation_is_retryable_and_does_not_displace_values() {
        let cache = CoefficientCache::new(16, 1024);
        cache.get_or_compute(1u32, || 1.0f64);
        assert_eq!(
            cache.get_or_try_compute(&2, || 2, || Err::<f64, _>("failed")),
            Err("failed")
        );
        assert_eq!(cache.tier_stats().entries, 1);
        assert_eq!(cache.get_or_compute(2, || 2.0), 2.0);
        let stats = cache.tier_stats();
        assert_eq!((stats.entries, stats.misses, stats.evictions), (2, 2, 0));
        let oversize = CoefficientCache::new(16, 1);
        assert_eq!(oversize.get_or_compute(1u32, || 1.0f64), 1.0);
        assert_eq!(
            (
                oversize.tier_stats().entries,
                oversize.tier_stats().evictions
            ),
            (0, 1)
        );
    }

    #[test]
    fn policy_observation_races_configuration_once() {
        let cell = Arc::new(OnceLock::new());
        let configured = CoefficientCacheBudgets::disabled();
        let barrier = Arc::new(std::sync::Barrier::new(2));
        let observer_cell = Arc::clone(&cell);
        let observer_barrier = Arc::clone(&barrier);
        let observer = std::thread::spawn(move || {
            observer_barrier.wait();
            *effective_budgets_in(&observer_cell)
        });
        barrier.wait();
        let configured_result = configure_budgets_in(&cell, configured);
        let observed = observer.join().unwrap();
        match configured_result {
            Ok(()) => assert_eq!(observed, configured),
            Err(CacheBudgetError::AlreadyInitialized) => {
                assert_eq!(observed, CoefficientCacheBudgets::default())
            }
            Err(error) => panic!("unexpected configuration result: {error}"),
        }
    }

    /// Leader blocked in generation while one waiter joins its placeholder;
    /// `during` runs before the leader resumes. The placeholder keeps its
    /// waiters private, so parking is observed afterwards through `probe` rather
    /// than awaited: an attempt whose waiter came too late is repeated with a
    /// longer head start.
    fn with_parked_waiter(
        max_bytes: usize,
        leader: impl Fn() -> f64 + Send + Sync + 'static,
        during: impl Fn(&CoefficientCache<u32, f64>),
        probe: impl Fn(&Probes) -> bool,
    ) -> (
        Arc<CoefficientCache<u32, f64>>,
        std::thread::Result<f64>,
        f64,
    ) {
        use std::sync::mpsc;
        let leader = Arc::new(leader);
        for attempt in 0..16 {
            let cache = Arc::new(CoefficientCache::new(16, max_bytes));
            let (started_tx, started_rx) = mpsc::channel();
            let (resume_tx, resume_rx) = mpsc::channel::<()>();
            let leader_thread = {
                let (cache, leader) = (Arc::clone(&cache), Arc::clone(&leader));
                std::thread::spawn(move || {
                    cache.get_or_compute(1, || {
                        started_tx.send(()).unwrap();
                        resume_rx.recv().unwrap();
                        leader()
                    })
                })
            };
            started_rx.recv().unwrap();
            let waiter_computed = Arc::new(std::sync::atomic::AtomicBool::new(false));
            let waiter = {
                let (cache, computed) = (Arc::clone(&cache), Arc::clone(&waiter_computed));
                std::thread::spawn(move || {
                    cache.get_or_compute(1, || {
                        computed.store(true, Ordering::Relaxed);
                        f64::NAN
                    })
                })
            };
            std::thread::sleep(std::time::Duration::from_micros(100 << attempt));
            during(&cache);
            resume_tx.send(()).unwrap();
            let leader_result = leader_thread.join();
            let waited = waiter.join().unwrap();
            if probe(&cache.probes) {
                // A waiter that joined or was handed a resident key never computes.
                assert!(!waiter_computed.load(Ordering::Relaxed));
                return (cache, leader_result, waited);
            }
        }
        panic!("the waiter never parked on the leader's placeholder");
    }

    fn joined(probes: &Probes) -> bool {
        probes.joined.load(Ordering::Relaxed) == 1
    }

    #[test]
    fn oversize_value_is_still_delivered_to_waiters() {
        let charge = entry_charge(&1u32, &1.0f64);
        let (cache, leader, waiter) = with_parked_waiter(charge - 1, || 3.0, |_| {}, joined);
        assert_eq!((leader.unwrap(), waiter), (3.0, 3.0));
        let stats = cache.tier_stats();
        assert_eq!(
            (stats.entries, stats.bytes, stats.misses, stats.evictions),
            (0, 0, 1, 1)
        );
    }

    #[test]
    fn contended_failed_leader_hands_off_to_exactly_one_new_leader() {
        use std::sync::Barrier;
        let cache = Arc::new(CoefficientCache::new(16, 1024));
        let start = Arc::new(Barrier::new(8));
        let computations = Arc::new(AtomicU64::new(0));
        let results = (0..8)
            .map(|_| {
                let cache = Arc::clone(&cache);
                let start = Arc::clone(&start);
                let computations = Arc::clone(&computations);
                std::thread::spawn(move || {
                    start.wait();
                    cache.get_or_try_compute(
                        &3u32,
                        || 3,
                        || {
                            let attempt = computations.fetch_add(1, Ordering::Relaxed);
                            std::thread::sleep(std::time::Duration::from_millis(20));
                            if attempt == 0 {
                                Err("first attempt fails")
                            } else {
                                Ok(3.0f64)
                            }
                        },
                    )
                })
            })
            .collect::<Vec<_>>()
            .into_iter()
            .map(|handle| handle.join().unwrap())
            .collect::<Vec<_>>();
        assert_eq!(computations.load(Ordering::Relaxed), 2);
        assert_eq!(results.iter().filter(|r| r.is_err()).count(), 1);
        assert!(results.iter().flatten().all(|&v| v == 3.0));
        let stats = cache.tier_stats();
        assert_eq!((stats.entries, stats.misses, stats.hits), (1, 1, 6));
    }

    #[test]
    fn panicking_computation_releases_its_guard() {
        let cache = CoefficientCache::<u32, f64>::new(16, 1024);
        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            cache.get_or_compute(5, || panic!("generation panicked"))
        }));
        assert!(panicked.is_err());
        assert_eq!(cache.get_or_compute(5, || 5.0), 5.0);
        let stats = cache.tier_stats();
        assert_eq!((stats.entries, stats.misses, stats.hits), (1, 1, 0));
    }

    #[test]
    fn concurrent_readers_and_writers_share_one_tier_consistently() {
        use std::sync::Barrier;
        let charge = entry_charge(&0u32, &0.0f64);
        let cache = Arc::new(CoefficientCache::new(64, 64 * charge));
        let start = Arc::new(Barrier::new(9));
        let readers = (0..8)
            .map(|_| {
                let cache = Arc::clone(&cache);
                let start = Arc::clone(&start);
                std::thread::spawn(move || {
                    start.wait();
                    for i in 0..20_000u32 {
                        let key = i % 128;
                        assert_eq!(cache.get_or_compute(key, || f64::from(key)), f64::from(key));
                    }
                })
            })
            .collect::<Vec<_>>();
        start.wait();
        for round in 0..200 {
            match round % 3 {
                0 => {
                    cache.trim_to(8 * charge);
                }
                1 => cache.reset(),
                _ => {
                    let stats = cache.tier_stats();
                    assert!(stats.bytes <= 64 * charge);
                    assert_eq!(stats.bytes, stats.entries * charge);
                }
            }
        }
        for reader in readers {
            reader.join().unwrap();
        }
        let stats = cache.tier_stats();
        assert_eq!(stats.entries, cache.inner.entries().len());
        assert_eq!(
            stats.bytes,
            cache.inner.entries().iter().map(|e| e.2).sum::<usize>()
        );

        // Quiescent striped hit counts are exact across threads.
        cache.reset();
        cache.get_or_compute(1, || 1.0);
        let hitters = (0..16)
            .map(|_| {
                let cache = Arc::clone(&cache);
                std::thread::spawn(move || {
                    for _ in 0..1000 {
                        assert_eq!(cache.get(&1), Some(1.0));
                    }
                })
            })
            .collect::<Vec<_>>();
        for hitter in hitters {
            hitter.join().unwrap();
        }
        let stats = cache.tier_stats();
        assert_eq!((stats.hits, stats.misses), (16_000, 1));
    }

    /// Purpose: for every root type and key form, a borrowed query (stored
    /// fingerprints) hashes like its owned key (fingerprints recomputed from
    /// the words) on the tier hasher and is equivalent to it; a forced-equal
    /// hash never makes unequal keys equivalent.
    #[test]
    fn label_keys_hash_alike_and_compare_exactly() {
        fn agree<K: Hash, Q: Hash + Equivalent<K>>(owned: &K, borrowed: &Q, at: RootSystem) {
            assert_eq!(
                FoldBuild.hash_one(owned),
                FoldBuild.hash_one(borrowed),
                "{at:?}"
            );
            assert!(borrowed.equivalent(owned), "{at:?}");
        }
        let roots = [
            RootSystem::A(1),
            RootSystem::A(3),
            RootSystem::B(3),
            RootSystem::C(4),
            RootSystem::D(4),
            RootSystem::D(5),
            RootSystem::G2,
            RootSystem::F4,
            RootSystem::E6,
            RootSystem::E7,
            RootSystem::E8,
        ];
        for root in roots {
            let r = root.rank();
            let words: Vec<Vec<i64>> = (0..3)
                .map(|i| (0..r as i64).map(|j| (i * 7 + j * 3) % 5 - i).collect())
                .collect();
            let [a, b, c] = [0, 1, 2].map(|i| Label::new(&words[i]));
            for kind in [MODULE, CHANNEL, PHASE] {
                let one = LabelRef {
                    kind,
                    root,
                    parts: [a],
                };
                agree(&one.to_key(), &one, root);
                let three = LabelRef {
                    kind,
                    root,
                    parts: [a, b, c],
                };
                agree(&three.to_key(), &three, root);
            }
            let six = FCartanRef(LabelRef {
                kind: 0,
                root,
                parts: [a, b, c, c, b, a],
            });
            agree(&FSymbolKey::Cartan(six.0.to_key()), &six, root);
            for flag in [false, true] {
                agree(
                    &ProductTierKey::Fusion(ProductKey(root, a.words.into(), b.words.into(), flag)),
                    &ProductRef(root, a, b, flag),
                    root,
                );
            }
            // Unequal keys forced to one hash: the exact compare separates them.
            let forged = LabelRef {
                kind: CHANNEL,
                root,
                parts: [Label { hash: a.hash, ..b }, b, c],
            };
            let owned = LabelRef {
                kind: CHANNEL,
                root,
                parts: [a, b, c],
            }
            .to_key();
            assert_eq!(FoldBuild.hash_one(&forged), FoldBuild.hash_one(&owned));
            assert!(!forged.equivalent(&owned), "{root:?}");
            let forged = ProductRef(root, Label { hash: a.hash, ..c }, b, true);
            let owned =
                ProductTierKey::Fusion(ProductKey(root, a.words.into(), b.words.into(), true));
            assert_eq!(FoldBuild.hash_one(&forged), FoldBuild.hash_one(&owned));
            assert!(!forged.equivalent(&owned), "{root:?}");
        }
        // The SU(2) form shares the F tier: its hash covers every determinant.
        use crate::lie::su2::canonical_regge_6j;
        let regge = canonical_regge_6j(1, 1, 0, 1, 1, 0).unwrap();
        let keys = [(1, false), (1, true), (2, false)]
            .map(|(dim, phase)| FSymbolKey::Su2(FKey::new(regge, dim, phase)));
        let hashes = keys.each_ref().map(|k| FoldBuild.hash_one(k));
        assert!(hashes[0] != hashes[1] && hashes[0] != hashes[2] && hashes[1] != hashes[2]);
    }

    /// Purpose: a composite query borrowed from its leaf buffer hashes like
    /// its owned key and is equivalent to it, for simple, A(1)/B(1)/C(1) and
    /// CU(1) leaves; keys that differ in the symbol, a root, a CU(1) word
    /// (`0+` against `0−`, charge `1` against `1 + 2^30`) or the leaf count
    /// differ; a forced-equal fingerprint never makes unequal keys equal.
    #[test]
    fn composed_keys_hash_alike_and_compare_exactly() {
        use crate::category::sealed::{InlineVec, LEAF_A1, LEAF_CU1, LEAF_SIMPLE};
        fn buf<'q>(leaves: &[LeafRef<'q>]) -> LeafBuf<'q> {
            let mut b = InlineVec::with_capacity(leaves.len());
            for &l in leaves {
                b.push(l);
            }
            LeafBuf(b)
        }
        fn inline(w: [i64; 3], root: RootSystem, family: u8) -> LeafRef<'static> {
            LeafRef {
                family,
                root,
                labels: [w[0], w[1], w[2], 0, 0, 0].map(LeafLabel::inline),
            }
        }
        let cu1 = |twice_charge: u32, s: u8| {
            inline(
                [(i64::from(twice_charge) << 2) | i64::from(s); 3],
                RootSystem::A(1),
                LEAF_CU1,
            )
        };
        let a1 = |root| inline([1, 1, 0], root, LEAF_A1);
        let su3 = [[1i64, 0], [0, 1], [1, 1]];
        let simple = LeafRef {
            family: LEAF_SIMPLE,
            root: RootSystem::A(2),
            labels: [0, 1, 2, 0, 1, 2].map(|i| LeafLabel::Words(&su3[i], label_hash(&su3[i]))),
        };
        let (a, b, c) = (RootSystem::A(1), RootSystem::B(1), RootSystem::C(1));
        let queries = [
            (SymbolKind::F, buf(&[simple, a1(a)])),
            (SymbolKind::R, buf(&[a1(b), simple])),
            (SymbolKind::A, buf(&[a1(c), cu1(1, 2)])),
            // Five leaves: one past the inline four.
            (SymbolKind::B, buf(&[simple, simple, simple, simple, a1(a)])),
            (SymbolKind::A, buf(&[cu1(0, 0)])),
            (SymbolKind::B, buf(&[cu1(0, 0)])),
            (SymbolKind::A, buf(&[cu1(0, 1)])),
            (SymbolKind::B, buf(&[cu1(1, 2)])),
            (SymbolKind::B, buf(&[cu1(1 + (1 << 30), 2)])),
            (SymbolKind::R, buf(&[a1(a)])),
            (SymbolKind::R, buf(&[a1(b)])),
            (SymbolKind::R, buf(&[a1(c)])),
            (SymbolKind::R, buf(&[a1(a), a1(a)])),
        ];
        let refs: Vec<_> = queries
            .iter()
            .map(|(symbol, leaves)| ComposedRef {
                symbol: *symbol,
                leaves,
            })
            .collect();
        let keys: Vec<_> = refs.iter().map(ComposedRef::to_key).collect();
        for (i, r) in refs.iter().enumerate() {
            assert_eq!(FoldBuild.hash_one(r), FoldBuild.hash_one(&keys[i]), "{i}");
            for (j, k) in keys.iter().enumerate() {
                assert_eq!(r.equivalent(k), i == j, "{i} against {j}");
            }
        }
        // Unequal words forced to one fingerprint miss a tier holding the
        // other key.
        let mut forged = simple;
        forged.labels[5] = LeafLabel::Words(&su3[0], label_hash(&su3[2]));
        let (forged, real) = (buf(&[forged]), buf(&[simple]));
        let forged = ComposedRef {
            symbol: SymbolKind::F,
            leaves: &forged,
        };
        let real = ComposedRef {
            symbol: SymbolKind::F,
            leaves: &real,
        };
        assert_eq!(FoldBuild.hash_one(&forged), FoldBuild.hash_one(&real));
        let tier: CoefficientCache<ComposedKey, f64> = CoefficientCache::new(16, 1 << 20);
        tier.get_or_compute(real.to_key(), || 1.0);
        assert_eq!(tier.get(&real), Some(1.0));
        assert_eq!(tier.get(&forged), None);
    }
}
