# Changelog

All notable changes to this crate are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project
follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html) with the
value/gauge rule noted below.

## [Unreleased]

## [0.15.1] - 2026-12-28

No coefficient value or existing API signature changes. Disk-cache files written
by 0.15.0 stay valid.

### Added

- `Display` for the object labels `U1Irrep`, `ZNIrrep`, `CU1Irrep`,
  `FermionParityIrrep`, `SU2kIrrep` and `LieIrrep`: the compact text of
  TensorKitSectors, without the type, group, modulus or level (`-1`, `2`,
  `(1/2, 2)`, `1`, `1/2`). `LieIrrep` prints a spin, a charge, Dynkin labels
  `(1, 0)`, or the tuple of its factors `((1, 0), 1)`. Labels of one category
  print differently; labels of different categories may print alike.

### Changed

- `Display` for `TableObject` prints the one-based source index alone (`3`,
  before `object 3`), like the other labels.
- The exact F and R contractions join their Clebsch-Gordan entries through
  index offsets (F) and a sorted search (R) instead of hash maps. No returned
  bit changes.

## [0.15.0] - 2026-12-24

No coefficient value changes. Disk-cache files written by 0.14 are recreated on
enable, because a file holds one major.minor.

### Breaking

- The required dependency `threadteam` moves from 0.6 to 0.7, so
  `lie::prefill` takes the `Exec` of `threadteam` 0.7. A caller that mints the
  token must depend on `threadteam = "0.7"`; a 0.6 token no longer type-checks.

## [0.14.0] - 2026-12-22

Additions only: no coefficient value, label order or existing public API
changes. Disk-cache files written by 0.13 are recreated on enable, because a
file holds one major.minor.

### Added

- `anyon::SU2k`, the quantum-group category SU(2)_k for `1 ≤ k ≤ 30` in
  closed form (`SU2k::new`, `irrep_spin`, objects `SU2kIrrep`, errors
  `SU2kError`): truncated fusion, `d_j = [2j+1]`, real orthogonal F from the
  Kirillov–Reshetikhin q-6j symbol in TensorKitSectors' SU(2) gauge, and
  `q = e^{+2πi/(k+2)}` braiding. Values are `Complex64`, evaluated in `f64`
  (each F entry within `1e-14` of the exact value); the conventions are in
  `docs/references_categories.md`.
- `lie::spin(j)` and exact `impl Div<u32> for HalfInt`, so a spin label in
  source code reads `spin(1) / 2` for spin 1/2 and `spin(1)` for spin 1.
  Both are arithmetic on literals and panic like integer arithmetic:
  `spin(j)` when `2j` exceeds `u32::MAX`, the division on a zero divisor or
  a quotient that is not a half-integer. Run-time values keep the fallible
  `HalfInt::new`. The examples in the documentation use the new spelling.

## [0.13.0] - 2026-12-01

Coefficient values change: F, R, A and B of every Lie category and of
products of Lie categories, product CGCs, and the derived dimensions
(`sqrt_dim`, `inv_sqrt_dim`, `inv_dim`) are now the exact values rounded
once, so they move by up to a few ulp from 0.12.2; the gauge
specification (`docs/gauge_cartan.md` §6.2) and the goldens record the new
values. The entries below report no change of sign or phase convention,
basis order or label order. The release also breaks public API:
`FusionCategory::twist` returns a `Result`, the `Cgc` type of a product is
`LieCgc`, `ProductFusion` has new type parameters, a vertex of a higher-rank
simple Lie group whose centre classes differ is an exact zero instead of
`LabelOverflow`, and the duplicate or unused calls listed as removed are
gone. Disk-cache files written by 0.12 are recreated on enable.

### Breaking

- **Values.** Products of Lie categories are exact when every
  factor supplies exact values: F, R, A and B of a product (tuple, `Vec`,
  nested, or a composite `LieGroup`) whose factors are Lie groups, tori,
  U(1), CU(1), Z_N or fermion parity are the exact products of the factors'
  exact values, rounded once, and identical for every nesting of the same
  factors. With two or more non-unit factors they are cached as one
  composite view in the Product tier; with one, the factor's own value is
  returned. Products containing a table category or a category defined
  outside the crate still multiply the public values of their leaves,
  flattened through any nesting, left to right in `f64`. A nested product
  therefore gives the flat product's value, and each leaf N and block is
  evaluated once per query.
- **Values and type.** Product CGCs are exact compositions
  rounded once: each entry of a product (tuple, `Vec`, nested, or a
  composite `LieGroup`) of Lie groups, tori, U(1) and Z_N is the exact
  product of the factors' exact entries, rounded once (values move by up to
  an ulp; an exactly zero entry reads `+0.0`). Two or more Lie factors share
  one composite channel in the Product tier, keyed by the ordered factors
  and charged by its entries; one Lie factor returns its own block. The
  `Cgc` type of `Product<(..)>` and `Product<Vec<_>>` is now `LieCgc` (one
  sparse block) instead of the tuple or `Vec` of factor blocks, and the
  tuple and `Vec` `CgcBlock` impls are removed: read a product's block
  through `CgcBlock` as before, and a factor's own block from that factor's
  `cgc`. A product with a factor defined outside the crate returns a
  `LieCgc` of the left-to-right `f64` products of its factors' entries.
- **Values.** `sqrt_dim`, `inv_sqrt_dim` and `inv_dim` of every
  category with integer dimensions (Lie groups and their products, CU(1),
  U(1), Z_N, fermion parity) are correctly rounded once from the exact
  dimension: `inv_sqrt_dim` is no longer the reciprocal of the rounded root
  (SU(2) spin ½ now gives `FRAC_1_SQRT_2`), and a value is no longer derived
  from a dimension already rounded above `2^53`. A product of such factors
  multiplies the exact dimensions and rounds `dim` and each derived value
  once; a product with a table factor still multiplies the factor values
  left to right.
- **Values.** CU(1) A and B are formed exactly from its exact F
  and rounded once, so unit values are exactly `±1`; F and R are unchanged.
- **Values.** F, R, A and B of every simple Lie type, and A and B
  of SU(2) and its presentations, are the exact values rounded once
  (`docs/gauge_cartan.md` §6.2), no longer binary64 contractions whose
  every product and sum was rounded. Values move by a few ulp; persisted F
  and R rows are exact blocks (storage schema 3), and a row whose rounded
  view fails its gate is regenerated rather than retained.
- `FusionCategory::twist` returns
  `Result<Self::Scalar, Self::Error>`. On a category without braiding it is
  the error `r_symbol` returns (`TableError::NoBraiding`,
  `ProductError::NoBraiding { factor }`) instead of a panic; every braided
  category returns `Ok` with the same value. Migrate `cat.twist(&a)` to
  `cat.twist(&a)?`; an implementor returns `Ok(value)`.
- **Errors.** N, F, R, A and B of a simple Lie group of rank two
  or more (every global form, also as a factor of a composite `LieGroup` or a
  product) are an exact `0` or an empty block at a vertex whose centre
  classes differ (`a + b − c` outside the root lattice), even when `a ⊗ b`
  overflows: such a vertex returned `Err(LieError::LabelOverflow)` before.
  `fusion`, and every symbol at a class-matching vertex, still report the
  overflow. The class is decided from the labels before any multiplicity
  table is read, so a product F, R, A or B rejected by a simple factor's
  class makes no Product-tier lookup either. No value changes.
- `ProductFusion` is named by the product's factors,
  `ProductFusion<'a, C>`, without the iterator-state parameters.

Removed, each with its replacement: every item had a second public spelling
of an existing call or no consumer.

- `TableCategory::object(i)` → `object_at(u64::from(i) - 1)`;
  `TableObject::index()` → `object_index(&a)? + 1` (both one-based before).
  `TableError::UnknownObject` goes with them.
- `TableCategory::by_code(code)` / `code()` → `by_uuid(uuid)` / `uuid()`;
  codes are not stable across database versions.
- `TableProvenance::write_canonical_bytes` and `table::PROJECTION_EPOCH`
  (crate-private; no consumer outside the crate's tests).
- `lie::su2::{wigner_3j, wigner_6j, clebsch_gordan}` and
  `lie::su2::SignedSqrtRational`; `lie::su2` is no longer public. Use the
  category traits on `LieGroup::new(GroupId::su(2)?)?`: `f_symbol(j₁, …, j₆)`
  is `(−1)^{j₁+j₂+j₃+j₄} √((2j₅+1)(2j₆+1)) {j₁ j₂ j₅; j₃ j₄ j₆}`, and
  `cgc(a, b, c)` gives the Clebsch–Gordan coefficients (axes
  `[m₁, m₂, m₃, μ]`, `m` ascending), from which
  `3j(m₁, m₂, m₃) = (−1)^{j₁−j₂−m₃} / √(2j₃+1) · ⟨j₁ m₁; j₂ m₂ | j₃ −m₃⟩`.
- `CoefficientCacheTier::Wigner3j` (the 3j tier had no consumer left) and
  `cache::BASE_CACHE_MAX_BYTES` and `cache::GENERATED_CACHE_MAX_BYTES` (sums
  of the default limits; read `cache_budgets().limit(tier)` per tier).
- `U1Irrep::UNIT` → `U1.unit()`; `CU1Irrep::VACUUM` → `CU1.unit()`;
  `CU1Irrep::PSEUDOSCALAR` → `CU1Irrep::new(HalfInt::from_doubled(0), 1)?`;
  `FermionParityIrrep::new(odd)` → `FermionParityIrrep::{EVEN, ODD}`.
- `CU1Irrep::twice_charge()` → `charge().doubled()`.
- `GroupId::psu(n)` → `GroupId::su_quotient(n, n)`.
- `U1::group_id()` → `GroupId::u(1)`.
- `Product::into_factors()` → `factors()` (clone what is kept).
- `Promote::{left, right}` (now a sealed supertrait; `Promote` stays as a
  bound with its `Output`).
- `impl From<ProductError<LieError>> for LieError` (a composite group
  already returns `LieError`).

### Added

- `PrefillRequest::{a_symbol, b_symbol}`: A and B are retained as their own
  rounded blocks, so warming the F block and phase they read no longer
  warms them.
- `ProductError::Gate`: a composed product F or R whose rounding fails its
  gate (finite entries, unitarity).

### Changed

- The default tier caps sum to 512 MiB (Wigner 6j, F, R, Product and CGC)
  in every build.
- Every Cartan-engine CGC channel keeps its exact value as the stored
  authority: per multiplicity index, integer coordinates on one common
  denominator with the content divided out, and one vertex radicand. The
  rounded channel that `cgc` serves is a view derived from it, entry by
  entry, by the one conversion that already rounded every CGC. No
  coefficient value changes. The CGC tier also retains highest-weight seeds
  and irrep norm tables, and a view evicted while its exact channel is
  resident is rounded again without a descent.
- The disk cache stores exact CGC rows only (storage schema 3): exact
  channels, seeds and norm tables (the norms only; their integer form is
  rebuilt on load), checked by structural decoders before any arithmetic. A loaded channel is rounded into its view as after a
  generation, building no irrep module when its norm tables are stored:
  the first view of a loaded channel costs one conversion per entry
  (in team sections under `prefill` with a team, on the calling thread
  otherwise). Files written by 0.12 are recreated on enable.
- Cost of keeping the exact channels, measured on a Xeon Platinum 9242
  against 0.12.2 over 16 channels: warm lookups are unchanged; a cold
  generation takes 0.75-1.08 times as long at one thread and 0.77-1.11 times
  at four to eight (faster on channels of a few thousand entries or more,
  up to a tenth slower on sub-millisecond ones); a channel is charged
  1.06-1.87 times the cache bytes; a disk row of a large channel is
  0.67-0.88 times the size; the first view of a channel loaded from disk
  takes 1.2-3.1 times as long, because the disk now holds exact values.
- The Rust blocks of `README.md` and `docs/user-guide/` are compiled and
  run as doctests from the documents themselves (with `lie-generated`);
  `tests/doc_examples.rs` keeps only the further contract examples.
- The published crate leaves out repository maintenance files (`.github/`,
  `AGENTS.md`, `api/`, `scripts/`, `tools/`); sources, data, tests, benches,
  examples and docs are unchanged.

### Performance

- A CGC view entry is converted from a 128-bit fixed-point estimate built
  from exact integer square roots and multiplies, accepted only when its
  error bound keeps it clear of every rounding boundary; any other entry
  takes the exact conversion as before. The estimate's roots are formed only
  where they cost less than they save (about 2.5 entries per root); a root
  of operands up to 128 bits is computed on the stack without allocating.
  The smallest channels convert exactly, as before. Values are unchanged.
- Hashing a `GroupId`, and therefore a `LieIrrep` or `LieGroup`, writes
  one stored `u64` instead of walking the root blocks, the torus rank and
  the lattice basis. The value is computed once by the fixed crate hasher
  when the presentation is first interned, so it is the same in every
  process; equality and ordering are unchanged. A warm `RandomState` hash
  of a `GroupId` takes 0.07-0.21x as long as before and a first
  construction 0.86-0.98x (Linux x86-64).
- A product F, R, A or B at a vertex that a closed-form factor rejects
  (U(1), Z_N, fermion parity, CU(1), a torus or rank-one Lie factor, also
  inside a composite `LieGroup`) is answered from the labels: it makes no
  Product-tier lookup, and its A and B form no product dual, so a warm one
  with its leaves inline allocates nothing. Values, block shapes, errors and
  cache statistics are unchanged.

## [0.12.2] - 2026-11-19

Coefficient values, gauges, label order and the public API are unchanged.

### Performance

- Cold SU(2) 3j, Clebsch–Gordan, 6j and F evaluations reconstruct each
  term of the Racah sum by multiplying prime powers into one machine word
  and folding it into the big integer only when the next factor would
  overflow, instead of one big-integer power and multiply per prime. Every
  term's exponents sit in two fixed-width buffers per sum and every term is
  rebuilt in one reused limb buffer, so a term allocates nothing. Values
  are bit-identical. With the factorial tables already grown, a cold 6j or
  F at spin 50-200 takes 0.43-0.63x as long as before (Linux x86-64), and a
  first evaluation in a fresh process, which also grows the tables,
  0.88-0.96x. Evaluations at small spins are within 6%.

## [0.12.1] - 2026-11-17

Coefficient values, gauges, label order and the public API are unchanged
from 0.12.0.

### Fixed

- The first coefficient lookup of a Linux process that already runs other
  threads no longer waits for an RCU grace period (8–21 ms measured on
  Linux 4.18). `seize` is now built without its `fast-barrier` feature, so
  fusion-symbols no longer registers `membarrier`; the kernel completes that
  registration only after a grace period once a process has a second thread.
  A warm hit now marks its reclamation guard with a sequentially consistent
  store, as on macOS: on x86 Linux a warm coefficient hit costs about 1–5 ns
  more (2–12% on 30–60 ns hits), and a trim or reset attempt is a fence with
  no system call. `libc` leaves the dependency
  graph.
- Building and dropping labels of one group on several threads no longer
  contends on a shared reference count. Each distinct `GroupId` presentation
  is now stored once per process and kept until exit (40 bytes plus 16 per
  root block and 24 per non-identity lattice entry, so 56 bytes for a simple
  cover), so cloning or dropping a `GroupId`, and a rank-one or U(1) label,
  writes no shared memory. Equality, hashing and ordering are unchanged; an
  equal presentation constructed again reuses the stored one.

## [0.12.0] - 2026-11-17

Coefficient values, gauges and label order are unchanged from 0.11.0. The
release breaks the `FusionCategory::fusion` item type and the `HalfInt` and
`CU1Irrep` constructors.

### Breaking

- `FusionCategory::fusion` yields `(c, N(a, b, c))` instead of `c`: every
  outcome comes with its multiplicity `N ≥ 1`, equal to `nsymbol(a, b, c)`.
  For a Lie group the count is read from the decomposition the call already
  looks up, so enumerating every channel with its multiplicity costs one
  cache lookup per generated simple factor (one lookup for a simple Lie
  pair), with no per-channel N lookup; a product multiplies its factors'
  counts without querying them again. `FusionCategory::Fusion` must now be an
  `Iterator<Item = (Self::Object, u32)>`; `LieFusion`, `TableFusion`,
  `CU1Fusion`, `ProductFusion` and the `std::iter::Once` iterators of U(1),
  Z_N and fermion parity yield those pairs. `nsymbol` is unchanged.
  Migration: `for c in cat.fusion(a, b)? { let n = cat.nsymbol(a, b, &c)?; … }`
  becomes `for (c, n) in cat.fusion(a, b)? { … }`; label-only callers write
  `cat.fusion(a, b)?.map(|(c, _)| c)`. A downstream `FusionCategory` yields
  `(object, multiplicity)` from its `Fusion` iterator.
- `Product::fusion` (tuple and vector products, and composite `LieGroup`)
  returns `ProductError::Overflow` (`LieError::LabelOverflow` for a
  composite group) when some outcome's multiplicity, the product of its
  factor multiplicities, exceeds `u32`, which is when `nsymbol` fails for that
  outcome. This adds to the existing failures: factor errors, then the
  vector product's channel count beyond `usize`. An empty product cannot
  overflow. The bound is the product of the factors' largest multiplicities,
  which every category of this crate states when its iterator is built; a
  `FusionStyle::Generic` factor defined outside the crate is read once more
  at construction to find its largest multiplicity.
- `lie::HalfInt::new(num, den)` is a `const fn` returning
  `Result<HalfInt, HalfIntError>`. Only denominators `1` and `2` are
  accepted (no fraction reduction); an invalid denominator or an
  unrepresentable doubled value returns `HalfIntError::Denominator` or
  `HalfIntError::Overflow`. `half(n)` is renamed to `from_doubled(n)`;
  `integer(n)` is removed: use `new(n, 1)` and handle the typed error.
- `lie::CU1Irrep::new(j, s)` takes `HalfInt` rather than a doubled `u32`
  charge. `from_twice_charge(n)`, which chose `s = 0` for charge 0 and
  `s = 2` otherwise, is private; use `new(HalfInt::from_doubled(n), s)`
  with `s` given explicitly. `charge()` reads the `HalfInt`;
  `twice_charge()` remains available. The admitted labels, enumeration
  indices and coefficients are unchanged. There are no deprecation aliases.

### Added

- `lie::prefill(&PrefillRequest, threadteam::Exec<'_>)` makes a batch of
  Lie-group coefficients resident in one call: CGC channels, F and R blocks,
  tensor products and Frobenius–Schur phases, built with `PrefillRequest`.
  Each item is evaluated as its serial entry evaluates it (same dispatch,
  values, lookups and error). Every item is attempted; the lowest-index error
  is returned and successful items are not rolled back. The whole call runs
  in one reset epoch, so a reset at any point retains nothing the call
  generates afterwards. On a token that carries a team, the exact descent of
  each Cartan channel runs one depth layer at a time in team sections, at a
  width chosen from the measured cost of the layer's first items: each
  layer's coupling pairs are built in a team section (one scan scratch of
  `8r + 16·min(|W_a|, |W_b|)` bytes per participant), the support check
  (every entry in range, finite and on its weight) runs over fixed chunks of
  2^16 entries with the serial error and column runs, and the isometry gate
  checks the weight blocks in team sections whose scratch beyond the serial
  gate's stays within the CGC tier's byte budget. Any other token evaluates
  serially on the calling thread. Values are bit-identical at every width.
  `A^{ab}_c` and `B^{ab}_c` are warmed through the F block and phase named in
  the `PrefillRequest` docs.
- `disk-cache` feature (off by default): `cache::enable_disk_cache(path,
  max_bytes)` keeps generated coefficients (Cartan-engine CGC channels,
  Frobenius–Schur phases, F and R blocks) in one SQLite file. Later processes
  load them instead of generating them; the memory tiers and their warm hits
  are unchanged. `cache::clear_disk_cache`, `cache::disk_cache_stats`,
  `cache::DiskCacheStats` and `cache::DiskCacheError` complete the surface.
  Rows are keyed by storage schema and major.minor version, checked against
  their labels' shape and a checksum, and bounded by `max_bytes`. Exact SU(2)
  symbols are never stored. Accepted tradeoff: the first process that fills
  the file pays one row lookup per miss and one transaction per call, which
  measured 1.02–1.13× on large single rows, 1.4–2.4× on rows under 300 µs
  and 2.5–4.6× on SU(3)/SU(4) end-to-end working sets, with 1.2–3.8 MiB more
  RSS; a later process loading the same values ran those large rows at
  0.017–0.24× of generating them (#106).
- `lie::U1Irrep::new` is now a `const fn`, with the same charge domain.

### Changed

- The minimum supported Rust version is now 1.100 (`rust-version` in
  `Cargo.toml`), checked in CI.
- Coefficient-cache tiers are byte-weighted CLOCK caches with lock-free hits
  (a port of MemoizationKit's `ClockCache`) instead of quick_cache's
  Clock-PRO. Budgets, single flight, reset epochs and the trim/reset
  accounting are unchanged.
- An entry's charge now also counts its table node and ring position: 48–120
  more bytes per entry on 64-bit targets (an SU(2) F scalar charges 224
  instead of 104 bytes), so a tier holds fewer small entries under the same
  byte cap.
- The Product tier's default caps grow from 128 KiB and 256 entries to
  64 MiB and 65 536 entries, the same as the R tier. The old default was
  smaller than a modest SU(3) working set, so a cycle over more products than
  it held regenerated every decomposition on every call. The new default
  keeps every SU(3) pair with Dynkin sum at most 6 resident, under both
  fusion and N. `GENERATED_CACHE_MAX_BYTES` grows from 64 MiB + 128 KiB to
  128 MiB, so the whole-process charged ceiling with `lie-generated`
  (`BASE_CACHE_MAX_BYTES + GENERATED_CACHE_MAX_BYTES`) grows from
  512 MiB + 128 KiB to 576 MiB. Accepted tradeoff: this is a disclosed
  increase of the maximum retained charge, reached only as distinct products
  are computed; `configure_cache_budgets` can shrink it (#290).
- `trim_to` and `reset` release a removed entry's memory once concurrent hits
  finish, possibly after the call returns; at most one reclamation batch per
  removing thread stays pending until that thread removes more entries. Each
  call makes one explicit reclamation attempt plus at most one automatic
  attempt per retiring tier section, whatever the number of removed entries:
  at most two process-wide barriers in the ordinary case, at most seven when
  `reset` retries for its six retirements (see the resources guide). The
  removed entries are dropped by the last thread to leave a cache call that
  overlapped the removal, which can be a warm hit dropping a whole tier's
  removed entries. The charged bytes reported by `tier_stats` and
  `CacheTrimReport` drop at once.

### Dependencies

- Replace `quick_cache` (and with it `hashbrown` 0.17, `crossbeam-utils` and
  `equivalent`) with `seize` 0.5, which reclaims removed cache entries.
- New required dependency `threadteam` 0.6 with `default-features = false`,
  for the execution token of `lie::prefill`; it starts no scheduler.
- New optional dependency `rusqlite` 0.43 with bundled SQLite, behind
  `disk-cache` only.

### Performance

- Warm coefficient-cache hits take no lock: they read the published table
  under a `seize` guard and write only the entry's reference bit when it is
  clear, so aggregate warm-hit throughput keeps growing with the thread count
  instead of falling from 8 to 16 threads. A key touched once per cycle of a
  working set that fits the budget now stays resident. Hits on one shared
  multi-entry block still write its `Arc` reference count.
- A warm `nsymbol` on a simple Lie group of rank at least two reads the
  multiplicity inside the cache hit instead of cloning the cached channel
  list, and the Product tier stores each label-free channel list as one
  allocation (the channel count, then each channel's Dynkin label and
  multiplicity) instead of a separately allocated label per channel.
  Concurrent queries of one pair no longer contend on the list's shared
  reference count, a warm search reads one contiguous block with the same
  comparisons, and each list is charged 16 bytes less per channel, less
  8 bytes for the count. Warm N is now faster than before the shared
  root-system layer on every measured row (SU(3), SU(6), SO(12), Sp(8), E6,
  E7), so the warm `nsymbol` regression disclosed in 0.11.0 no longer holds.
  Values are unchanged. (#252)
- Warm F, R, CGC and Product-tier lookups from Cartan labels hash one stored
  64-bit fingerprint per label instead of every Dynkin word, so their query
  hash no longer grows with rank. Each Cartan label payload computes the
  fingerprints of its coordinate views once at construction (16 more bytes per
  Cartan label payload, charged where a cached value holds labels). Rank-one
  (A1) CGC queries build three temporary one-word fingerprints per query, and
  SU(2) F keys hash their packed Regge key. Keys still compare every word. The
  Wigner tiers are unchanged.
- A cold SU(2) 3j, Clebsch–Gordan, 6j or F evaluation takes the shared
  prime and factorial tables once instead of once per prime and per
  factorial row: 51 lock round trips at spin 2 and about 2 900 at spin 100
  become one. Cold evaluations are 14–32% faster from spin 1 to spin 1000,
  and a first evaluation that grows the tables is 1–35% faster. Growing
  the tables to a new largest label takes the write lock once, and waits for
  evaluations already holding them. Values are unchanged. (#286)
- Product F, R, A and B symbols whose product axes are all 1 skip the
  product's repeated validation lookups of each leaf factor's N: a product
  axis is the product of its leaves' positive multiplicities, so each leaf
  axis is then 1 and the per-factor block check uses it directly. A leaf's
  own A/B evaluation may still query N once. A composite Lie group used as a
  factor of such a query composes its leaves directly instead of re-running
  its own query, which also saves its dual for A and B. Queries with a
  multiplicity of 2 or more at some vertex keep the same local N and
  coefficient algorithm, with an extra `Option` dispatch per leaf. (#287)
- A cold Cartan CGC channel builds each weight's coupling pairs with one
  allocation, and none for an empty weight, instead of one lookup key per
  weight of the smaller factor plus the pair vector's growth: the key and the
  matched weight spaces are reused for the whole channel. The pairs are
  emitted in left-factor order and sorted only when the basis does not
  already give the public order (Gelfand–Tsetlin), not for Gram–Schmidt.
  Cold E7 channels of `1539 ⊗ 1539` make 81–91% fewer allocations; values
  are bit-identical.
- The once-only `f64` rounding of an exact CGC entry and of an exact SU(2)
  value no longer allocates when its unreduced radicand `U/V` has
  `U, V < 2^384`: the radicand products, the scaled square root and the
  midpoint comparison run in fixed stack limbs, with big integers kept only
  for wider operands. Cold Cartan CGC generation therefore makes far fewer
  heap allocations (SU(3) `(6,6) ⊗ (6,6)`: about 99% fewer), which also
  removes most of the allocator contention that slowed independent cold
  channels on 8 threads on macOS. Values are bit-identical. The allocation-free
  guarantee holds with Malachite's default 64-bit limbs; under its
  `32_bit_limbs` feature the values are the same but the rounding still
  allocates.

### Notes

- Moved to 0.13.0: a same-machine comparison of large-label SU(2) 6j and F
  evaluation against TensorKit (#286), and the measurement of the disk cache
  on a symtn SU(N ≥ 3) workload (#106).

## [0.11.0] - 2026-11-12

### Breaking

- Every simple Lie factor computes its CGC with one exact pipeline, the
  Cartan engine of [`docs/gauge_cartan.md`](docs/gauge_cartan.md): a
  highest-weight nullspace over the coupling pairs in a-slow order
  `(m_a, m_b)` ascending, and an intertwiner descent through the irrep basis
  (Gelfand–Tsetlin for the A series, contravariant Gram–Schmidt otherwise),
  rounded once. It replaces the floating-point SU(N) pipeline, the B/C/D
  generator catalogs and decomposition sweep, and the exceptional engine's
  a-fast pair order. `docs/gauge_soN.md` and `docs/gauge_exceptional.md` are
  superseded (last versions:
  [`gauge_soN.md`](https://github.com/Ryo-wtnb11/fusion-symbols/blob/fdc93839418c4765b1f1eda30cd737519c93c9e4/docs/gauge_soN.md),
  [`gauge_exceptional.md`](https://github.com/Ryo-wtnb11/fusion-symbols/blob/fdc93839418c4765b1f1eda30cd737519c93c9e4/docs/gauge_exceptional.md)).
  Value changes:
  - B, C and D: the magnetic basis, its index order (now the depth order of
    §3.2.1, highest weight first) and the outer-multiplicity basis change, so
    CGC, F, R, A and B values change.
  - G2, F4, E6, E7 and E8: the multiplicity basis follows the a-slow pair
    order, so CGC values and the F, R, A and B blocks with `N ≥ 2` vertices
    change. Self-dual Frobenius–Schur phases and every module basis are
    unchanged.
  - SU(N), N ≥ 3: the signed GT convention is unchanged; values are now exact
    until one rounding and differ from the former results by at most 3.1e-13
    (SU(3) `64 ⊗ 64`), about 90% of entries in their last bits.
  - SU(2) and every A(1) presentation: block CGC now come from the same
    engine with the vertex sign `(−1)^{j_1+j_2−j_3}` and are bit-identical to
    the former Condon–Shortley values, except values below `2^-1022` (see the
    subnormal rounding correction below); F, R and the Frobenius–Schur phase
    stay closed forms.
  - D(r), r odd: the Frobenius–Schur phase of a complex irrep is computed as
    `(−1)^{⟨λ, 2ρ∨⟩} σ_a σ_ā` (§5.3). Complex D(r) labels above `u32::MAX`
    dimensions now return `LieError::LabelOverflow`, as complex E6 labels do.
  Every CGC, F, R, A and B value is now bit-identical across processes and
  platforms with correctly rounded binary64 arithmetic; the golden tests
  compare bits. Generation verifies exact module ranks and nullities, rounded
  CGC isometry and ladder consistency, R orthogonality and F finiteness, and
  a value that fails a gate is a `LieError::Generation`, never returned or
  retained.
- Specification correction: the single `f64` rounding
  (`SignedSqrtRational::to_f64`, behind every CGC, 3j, 6j, F and R value) is
  to nearest with ties to even over the whole `f64` range, including
  subnormal results (`docs/gauge_cartan.md` §4.7, `docs/gauge.md` §1). The
  former rule rounded a value below `2^-1022` twice, to 53 bits and then to
  the subnormal spacing, and could miss the nearest `f64` by one subnormal
  step: `su2::clebsch_gordan(1035, -1035, 1015, 1015, 2050, -20)` returned
  bits `0x000fd1dc15672826` instead of `0x000fd1dc15672825`, and
  `sqrt((2^120 + 1) / 2^2270)` returned `+0.0` instead of the smallest
  subnormal. Values whose exact magnitude is below `2^-1022` may change by
  one subnormal step, including values formerly returned as the smallest
  normal `2^-1022`; persisted subnormal coefficients must be regenerated.
  Every value whose exact magnitude is at least `2^-1022` keeps its bits, and
  every golden CGC, F and R value was checked unchanged (#262).
- Remove `FusionCategory::authority_fingerprint` and every family's
  fingerprint bytes. Value changes are announced here and by semver.
- Remove `LieGroup::{with_catalog_budget, catalog_stats, reset_catalog}` and
  `lie::CatalogStats`: groups retain no coefficient state. Construction of a
  group of rank at least two builds nothing.
- Coefficient-cache tiers are per data kind, keyed by the presented root
  system, with one process-wide limit each: `Product` ("product"), `Cgc`
  ("cgc"), `FSymbol` ("f_symbol"), `RSymbol` ("r_symbol"), `Wigner3j`
  ("wigner_3j", formerly `ThreeJ`) and `Wigner6j` ("wigner_6j", formerly
  `SixJ`). `FSymbol` absorbs `DerivedF` and the SU(N)/B/C/D F tiers, `RSymbol`
  the SU(N)/B/C/D R tiers, and `Cgc` the SU(N)/B/C/D CGC tiers and the former
  per-group exceptional memo (modules, channels and complex phases), now
  bounded by one 256 MiB process-wide cap instead of 512 entries and 256 MiB
  per group. Every tier is compiled in every build. `BASE_CACHE_MAX_BYTES` is
  448 MiB (Wigner 3j, 6j, F and CGC) and `GENERATED_CACHE_MAX_BYTES` 64 MiB +
  128 KiB (R and Product).
- `lie-generated` is a capability switch: every build compiles the same
  engine and A(1) block CGC are cached in the CGC tier in every build.

- Rename `CoefficientCacheTier::SunProduct` to `Product` (Display `"sun_product"`
  to `"product"`), without an alias. It owns the materialized products of every
  simple Lie type; duals are label-owned.

- Public exact types now use Malachite: dimensions return `Natural` and
  `SignedSqrtRational` exposes `Rational`. Users name the types through
  `malachite_nz` / `malachite_q` directly; there are no re-exports.

- One public entry per operation (no value changes):
  - `FusionCategory::nsymbol` returns `Result<u32, Self::Error>`; an absent
    channel is `Ok(0)`, and errors are genuine failures (product overflow,
    generated arithmetic). `try_nsymbol` is removed; replace it with
    `nsymbol`, and add `?` to former infallible calls. Product keeps its
    precedence: a zero factor wins, then the first factor error, then
    `ProductError::Overflow`.
  - `FusionCategory::frobenius_schur_phase` returns
    `Result<Self::Scalar, Self::Error>`. A complex D(r) (r odd) or E₆ irrep
    propagates a phase-generation failure as `LieError::Generation` instead of
    panicking; products report the first failing factor. The default A symbol
    now propagates N and phase errors as well as F errors; B propagates N
    and F. `frobenius_schur_indicator` and `twist` keep their signatures.
  - Remove `lie::su2::{wigner_3j_checked, wigner_6j_checked,
    clebsch_gordan_checked}`, `Su2Error` and `AdmissibilityViolation`. The
    retained `wigner_3j`, `wigner_6j` and `clebsch_gordan` return exact zero
    for every forbidden coupling.
  - Remove the inherent block readers `FBlock::{dims, data, at}` and
    `RBlock::{dim, data, at}`; read F, R, A and B through
    `category::SymbolBlock::{dims, as_slice, get}` (import the trait).
    `RBlock::dim()` becomes `dims()[0]`, `at(μ, ν)` becomes `get([μ, ν])`.
  - Rename `CgcBlock::at` to `CgcBlock::get`, and add `CgcBlock::to_dense`, an
    explicit uncached materialization into a fresh row-major vector over
    `[m₁, m₂, m₃, μ]` (multiplicity fastest); it panics if the element count
    or byte size is unrepresentable. `f64` implements both block traits, so a
    scalar CGC read in a scope importing both uses `CgcBlock::get(&x, index)`.
  - `LieIrrep::dynkin` returns the allocation-free `ExactSizeIterator`
    formerly named `dynkin_labels`, which is removed; collect where an owned
    label is needed.
  - Remove `TableCategory::objects`; enumerate with `object_count` and
    `object_at`. Remove `ZNIrrep::from_canonical` and the then-unproduced
    `ZNError::NonCanonicalCharge`; use `ZNIrrep::new` and check `charge < N`
    first where a noncanonical input must be rejected.

### Changed

- The minimum supported Rust version is declared as 1.99
  (`rust-version` in `Cargo.toml`) and checked in CI.

### Fixed

- `lie::su2::{wigner_3j, clebsch_gordan}` returned by overflow panic, instead
  of exact zero, for forbidden projections at the `i32` boundary (for
  example `wigner_3j(0, 0, 0, i32::MAX, 1, 0)` and
  `clebsch_gordan(0, 0, 0, 0, 0, i32::MIN)`); projection sums and the CG
  sign change are now evaluated in `i64`.
- `category::hexagon_residual`: the second hexagon applies the adjoint of
  each R block for the inverse braiding. The former elementwise conjugate
  (as in TensorKitSectors `hexagon_equation`) reported residuals of order one
  for valid data whose `N ≥ 2` R blocks between different irreps are not
  symmetric, for example SU(3) `27` (0.035), SU(4) `15` (1.0) and G2 `27`
  (0.68).

### Documentation

- A task-oriented getting-started guide and runnable examples for the
  user-facing API, and an explanation of Dynkin labels; the docs state the
  exceptional-group support.

### Dependencies

- Remove the `t4a-faer` dependency; there is no dense linear-algebra backend.
- Malachite 0.14 (`malachite-base`, `malachite-nz`, `malachite-q`) is required
  for all exact arithmetic, including base builds (LGPL-3.0-only).
  Remove `num-bigint` and `num-rational`; the crate remains MIT OR Apache-2.0.

### Performance

- The Cartan engine's exact rationals are held as a reduced `i64`/`u64`
  pair whenever the value fits, and as a boxed Malachite rational
  otherwise; every result is re-selected by value, so a cancelling result
  returns to words and every coefficient bit is unchanged. Word operations
  run on 64-bit magnitudes with checked 128-bit products and sums, and fall
  back to Malachite from the intact operands; `acc ± x·y` adds a Big product
  in place without a boxed temporary. Retained module values are
  re-allocated at their length when a module is published, so the CGC tier
  charge bounds their limbs. The Weyl-dimension quotient and the Cartan
  rational share one word gcd. Sequential release cold `cgc`, medians:
  F4 `273³` 41.5 → 34.1 ms, D5 `210 ⊗ 945 → 5940` 1.21 → 1.02 s
  (peak RSS 476 → 255 MiB), E7 `1539² → 40755` 10.4 → 9.1 s,
  F4 `1274² → 29172` 32.5 → 26.8 s (peak RSS 6.1 → 4.7 GiB),
  A3 `[2,2,2]³` 8.16 → 7.17 s, A2 `(6,6)³` 0.718 → 0.678 s.
  Accepted cost: G2 `[2,2]³`, whose coefficients mostly exceed 64 bits,
  97.6 → 104.3 s (+6.8%) and peak RSS 2.30 → 2.43 GiB (+5.7%), because
  each Big value carries a box and each mixed word/Big operation converts
  its word operand through Malachite's reducing constructor.

- The CGC rounding works in two `u128` limbs instead of big integers when
  both integers of the unreduced ratio fit 64 bits: the scaled quotient and
  its integer square root, and the exact midpoint comparison. Such a
  conversion allocates nothing; wider inputs take the big-integer path, and
  the scale, significand and rounding decision stay shared, so every
  coefficient bit is unchanged. Sequential release cold `cgc`, medians:
  F4 `273³` 46.1 → 38.8 ms, D5 `210 ⊗ 945 → 5940` 1.36 → 1.14 s,
  E7 `1539² → 40755` 12.4 → 10.5 s, F4 `1274² → 29172` 35.7 → 31.8 s;
  A2 `(6,6)³`, A3 `[2,2,2]³` and G2 `[2,2]³`, whose ratios mostly exceed
  64 bits, unchanged within 1–3%.

- The channel misses of one F or R query share their irrep modules: a
  module the CGC tier does not retain (oversize, or under a small budget) is
  built once per query instead of once per missed channel, and it is
  released after the last channel of the query that may need it, so an R
  query holds no more modules than one channel and an F query with six
  distinct labels at most five. A resident channel loads no module. Every
  coefficient bit is unchanged. Sequential release cold, one thread:
  E8 `R(147250, 1; 147250)` 4.09 → 2.18 s and
  `F^{1,147250,1}_{147250}[147250,147250]` 4.11 → 2.18 s (one module build
  instead of two), E8 `F^{248,248,248}_{248}[30380,27000]` with a zero CGC
  budget 1.14 → 0.84 s; peak allocated bytes unchanged.

- The rounded CGC gates read the entries in place through one run per
  column `(m_c, μ)` and group one output weight block at a time, instead of
  first copying the whole channel into per-weight blocks; the extra entry
  storage falls from `nnz` to the largest weight block. Every coefficient
  bit is unchanged, and so are gate decisions and residuals, except that a
  column split into two runs of the entry list (never produced by the
  published §4.7 order) is now a support failure. Sequential release cold
  `cgc`, peak memory footprint: F4 `1274² → 29172` 5.0–5.2 → 3.2–3.5 GB,
  E7 `1539² → 40755` 2.3–2.7 → 2.0 GB; time unchanged within noise.

- The Cartan CGC descent streams its exact vectors: each coupled state is
  rounded once when it completes and its exact coordinates are kept only
  until its last lowered child has read them, so at most two depth layers
  plus one weight's candidates are live instead of the whole exact channel.
  Rounded entries are written per column and concatenated in the published
  order without a sort; every coefficient bit and the entry order are
  unchanged. Sequential release cold `cgc`, peak memory footprint:
  F4 `1274² → 29172` 12.8 → 4.9 GB, E7 `1539² → 40755` 7.0 → 2.5 GB,
  A3 `[2,2,2]³` 1.8 → 0.9 GB, G2 `[2,2]³` 3.6 → 2.1 GB; time unchanged
  within noise.

- Cartan CGC entries are rounded from the unreduced integer ratio of their
  operands' numerators and denominators instead of a gcd-normalized
  radicand; the conversion depends only on the ratio, so every coefficient
  bit is unchanged. Sequential release cold `cgc`:
  A2 `(6,6)³` 1.44 → 0.73 s, F4 `1274² → 29172` 48.3 → 36.1 s,
  E7 `1539² → 40755` 15.6 → 12.5 s, E7 `912 ⊗ 1539 → 6480` 2.49 → 1.96 s,
  G2 `[2,2]³` 111.5 → 95.8 s.

- Gram–Schmidt module construction (B–G) evaluates the contravariant form
  lazily: every candidate's diagonal, and the row to later candidates only of
  kept candidates, so a rejected candidate costs one evaluation and no
  candidate-by-candidate Gram matrix is allocated. Norms, recipes, lowering
  matrices and every coefficient bit are unchanged. Sequential release cold
  single-module build (`λ ⊗ 0 → λ`): F4 106496 49.8 → 18.9 s (peak RSS 8.3 →
  7.2 GB), E6 112320 11.6 → 5.1 s, E8 147250 4.1 → 2.0 s, F4 29172 1.42 →
  0.73 s, G2 `[4,4]` 16.6 → 5.9 s.

- Cartan CGC product states are located by row arithmetic instead of a
  per-weight pair-to-index hash map: a left state's pairs are one contiguous
  run of the a-slow order, so a pair sits at its row start plus the right
  state's public rank within its weight space. One reusable row-start scratch
  per channel replaces every retained map; every coefficient bit is
  unchanged. Sequential release cold `cgc`: F4 `1274² → 29172` 51.1 → 48.6 s,
  E7 `1539² → 40755` 17.2 → 15.8 s, A3 `[2,2,2]³` 13.4 → 12.8 s.

- Cartan CGC entries and ladder-gate coefficients are rounded from their
  reduced radicand by the conversion of `SignedSqrtRational::to_f64`, without
  building the exact value first: one allocation (72 B) fewer per nonzero
  entry, with every coefficient bit unchanged. Sequential release cold
  `cgc`: F4 `1274² → 29172` 52.8 → 51.7 s, 618 → 525 M allocation calls;
  E7 `1539² → 40755` 17.2 → 16.5 s.

- A resident CGC channel carries its multiplicity, so a warm CGC query makes
  no Product lookup. A(1) irrep modules are written directly from the lowering
  chain instead of the general GT enumeration, with identical exact data.
  CGC entries are rounded as they are formed and the exact channel is
  released before the rounded gates, which removes a whole-channel exact copy
  from the working set (Spin(8) `350 ⊗ 350 → 4096`: live peak 1617 → 891 MiB).

- Unify exact root mathematics and label-owned dimensions/duals. Exceptional
  N, fusion and coefficient multiplicity checks share the bounded Product tier;
  warm dimensions read stored values. Values, label order and gauges are unchanged.

- Malachite exact arithmetic: a single-thread release smoke run of 100
  large-j Wigner 6j evaluations improved from 0.113 s to 0.080 s.
- Exceptional modules, nullspaces, descent and radical formation use Malachite
  rationals throughout; module construction reuses exact residual inner
  products for Gram–Schmidt and lowering, and highest-weight assembly and
  exact elimination retain only nonzero rational coordinates. Every
  coefficient bit and the canonical pivot basis are unchanged.

- Regression: a warm `nsymbol` on a simple Lie group of rank at least two
  binary-searches the Product-tier channel list through one extra pointer
  per comparison and costs about 10–20 ns more than before the shared
  root-system layer (1.24–1.67× on SU(6), SO(12) and Sp(8)). It does not
  allocate (#252).

## [0.10.0] - 2026-10-28

### Breaking

- `LieGroup::irrep` takes only Dynkin labels and serves groups without a
  torus; a group with torus rank above zero returns `LieError::InvalidLabel`.
  The former two-argument form is `LieGroup::irrep_with_charges`, valid for
  every group. Migration: `irrep(d, &[])` → `irrep(d)`, and `irrep(d, c)` →
  `irrep_with_charges(d, c)`. No value or fingerprint changes.

### Added

- `lie::HalfInt`, a non-negative half-integer stored as `2j`
  (`half`, `integer`, `doubled`, `Display`). `HalfInt::integer` returns
  `None` when `2n` exceeds `u32::MAX`.
- `LieGroup::irrep_spin(j)` for SU(2) and SO(3), in any rank-one
  presentation (root systems `[A(1)]`, `[B(1)]` or `[C(1)]`, no torus), equal to `irrep(&[2j])`; other groups return
  `LieError::InvalidLabel`. `LieIrrep::spin` reads `j` back on those groups
  and is `None` elsewhere.

### Performance

- Exact exceptional modules skip rational products with a zero factor, and the
  family-neutral F contraction drops magnetic groups that cannot reach the
  output slice. Values and fingerprints are bit-identical; E₈ `27000`/`30380`
  modules build in about 1.2/1.8 s instead of 24/38 s, and the first E₆ `7371`
  Frobenius–Schur phase takes about 1 s instead of 17 s (release, one core).

## [0.9.2] - 2026-10-28

### Added

- F₄, E₇ and E₈ coefficients through `LieGroup` (`lie-generated`), from the
  same exact engine and authority fingerprint as G₂
  ([`docs/gauge_exceptional.md`](https://github.com/Ryo-wtnb11/fusion-symbols/blob/fdc93839418c4765b1f1eda30cd737519c93c9e4/docs/gauge_exceptional.md)). Every irrep is
  self-dual; the E₇ irreps with odd `a₂ + a₅ + a₇` (such as `56` and `912`)
  are pseudo-real, all others real. Each group owns a bounded memo like G₂.
  Without `lie-generated`, F₄, E₇ and E₈ now return
  `LieError::Unsupported { requires: "lie-generated" }` instead of
  `"<X> coefficient engine"`. No existing value or fingerprint changes.
- E₆ coefficients through `LieGroup` (`lie-generated`), from the same engine
  and fingerprint, so all five exceptional types are served. Duality swaps
  `a₁ ↔ a₆` and `a₃ ↔ a₅`; self-dual E₆ irreps are real. A complex irrep's
  Frobenius–Schur phase is derived from the gauge (§6.3 of the spec): its first
  query builds the exact modules of the irrep and its dual and memoizes the
  sign for both, at the cost class of an F or R query on that irrep; admission
  builds nothing. `LieGroup::irrep` returns `LieError::LabelOverflow` for a
  complex E₆ label (and its dual) whose dimension exceeds `u32::MAX`, since
  that phase is generated in a basis with `u32` indices. E₆ no longer returns
  `LieError::Unsupported { requires: "E6 coefficient engine" }`; without
  `lie-generated` it returns `requires: "lie-generated"`.

## [0.9.1] - 2026-10-28

### Added

- G₂ coefficients through `LieGroup` (`lie-generated`): irreps, fusion, F, R,
  A, B and CGC from the exact engine of
  [`docs/gauge_exceptional.md`](https://github.com/Ryo-wtnb11/fusion-symbols/blob/fdc93839418c4765b1f1eda30cd737519c93c9e4/docs/gauge_exceptional.md), with a new
  authority fingerprint (`lie-exceptional`, epoch 1). Values are exact until
  one rounding, so equal fingerprints mean bit-identical values. Every G₂
  irrep is self-dual and real. Composites with G₂ factors use the ordered
  product rules. Each G₂ group owns a memo bounded by entries and estimated
  bytes instead of a global cache tier; `reset_catalog` also drops it. No
  existing value or fingerprint changes.
- `GroupId::{g2, f4, e6, e7, e8}`, the simply connected exceptional forms.
  F₄, E₆, E₇ and E₈ are constructible but `LieGroup::new` still returns
  `LieError::Unsupported { requires: "<X> coefficient engine" }` for them.

### Documentation

- The README, user guide, design reference and crate-level docs are rewritten
  for the 0.9.0 API. The user guide is now task-oriented: choosing a category,
  building groups by name and by root data (`GroupId`), labels, symbols, CGC,
  abelian categories, tables, products, errors and caches. Capability limits
  are stated explicitly: F₄, E₆, E₇ and E₈ return `Unsupported`, CU(1) is
  the only disconnected group (#191), and finite non-abelian Rep(G) is not
  provided (#192). Every README and user-guide example is compiled and run by
  `tests/doc_examples.rs`.
- Added the frozen gauge specification for the exceptional groups G2, F4,
  E6, E7 and E8
  ([`docs/gauge_exceptional.md`](https://github.com/Ryo-wtnb11/fusion-symbols/blob/fdc93839418c4765b1f1eda30cd737519c93c9e4/docs/gauge_exceptional.md)), ahead of their
  exact coefficient engine.

## [0.9.0] - 2026-10-27

### Breaking

- Cache statistics now go through one per-tier function:
  `cache::tier_stats(tier) -> TierStats`, plus `CoefficientCacheTier::ALL`,
  which lists every tier compiled into the build. Removed
  `cache::stats()`/`CacheStats`, `cache::base_cache_stats()`/`BaseCacheStats`
  and `cache::generated_cache_stats()`/`GeneratedCacheStats`. To get a total,
  sum `tier_stats` over the tiers you care about (for example
  `CoefficientCacheTier::ALL`); such a sum combines independent per-tier
  snapshots. `TierStats` is now `#[non_exhaustive]`.
- `Product::new` is the only product constructor. The free function
  `product::product`, its crate-root re-export `fusion_symbols::product` and
  the `product!` macro are removed; use `Product::new((a, b, ...))` for 2..=12
  factors or `Product::new(vec![...])` for any number of homogeneous factors.
- Removed `ZNIrrep::unit`; use `FusionCategory::unit` on `ZN`.
- Removed `TableCategory::rank`; use `FusionCategory::object_count`.
- Removed `TableCategory::is_braided`; compare `FusionCategory::braiding_style`
  with `BraidingStyle::None`.
- Renamed `U1Error::U1ChargeOutOfRange { charge }` to
  `U1Error::LabelOverflow { charge }` and
  `CU1Error::TwiceChargeOutOfRange { twice_charge }` to
  `CU1Error::LabelOverflow { twice_charge }`, matching `LieError::LabelOverflow`.
  Fields and messages are unchanged.
- The SU(2) Regge cache keys are internal: `lie::su2::{canonical_regge_3j,
  canonical_regge_6j, Regge3j, Regge6j, ReggePhase, ReggeError}` are no longer
  public. They only key the coefficient caches; `wigner_3j`/`wigner_6j` are
  the public evaluators.
- `SignedSqrtRational` is a read-only result type: `zero`, `sign`, `radicand`,
  `signed_square` and `to_f64` remain. `from_prefactor_radical`,
  `times_sqrt_int` and `neg_value` are crate-private, and `scale_int` and
  `impl Mul` are removed. Compare values exactly through `signed_square()`.
- The `lie::FBlock` and `lie::RBlock` aliases are removed; use
  `category::FBlock<f64>` and `category::RBlock<f64>`.
- `lie::d_odd_central_class` is removed; it was a test-only formula, not the
  admission path. `GroupId::admits` remains the public congruence check.
- `lie` re-exports exactly `GroupError`, `GroupId` and `RootSystem` from its
  group module instead of a glob.
- `LieGroup::catalog_stats` returns `CatalogStats { entries, bytes, budget }`
  (`#[non_exhaustive]`, public fields) instead of a `(bytes, budget)` tuple,
  and now also reports retained generator sets. All fields are zero without a
  catalog.
- `FusionStyle` and `BraidingStyle` are `#[non_exhaustive]`; downstream
  matches need a wildcard arm.
- `GroupId` now stores a validated ordered root datum and canonical row-HNF
  character lattice. Public `root_system`/`form` fields, `GlobalForm`, and
  `CenterSubgroup` are removed; use `root_systems()` and lattice constructors.
  It is `Clone` (shared `Arc`), no longer `Copy`. Identical lattices now compare
  equal, including SU(n)/Z1 versus SU(n), and the former D-odd Z2/DVector
  spellings. Different root presentations remain distinct.
- `GroupId::admits` and `LieGroup::irrep` take separate Dynkin-label and charge
  slices. Pass `&[]` when there are no torus coordinates. Classification rejects
  invalid ranks and unaddressable dense lattice sizes before engine setup.
- Named quotient moduli must fit `i64`: `psu(n)` and `u(n)` return
  `GroupError::SizeOverflow` for n > `i64::MAX`. Named lattices are stored
  sparsely in O(rank) space.
- `LieGroup::irrep` checks admission before integer limits:
  `psu(2).irrep(&[i64::MAX], &[])` reports `NotAdmissible` (was `LabelOverflow`).
- `GroupRepresentations::Cgc` now requires `CgcBlock`. `LieCgc` accessors
  move to that trait: import `CgcBlock` and use `at([m1, m2, m3, mu])`.

### Added

- Generated R blocks have their own coefficient-cache tiers (#207):
  `CoefficientCacheTier::SunR` (`sun_r`) and `CoefficientCacheTier::BcdR`
  (`bcd_r`), with matching `CoefficientCacheBudgets` limits; read them with
  `cache::tier_stats`. Keys are the ordered `(a, b, c)`
  labels; caps follow the F tiers (2^16 entries, 64 MiB), so
  `GENERATED_CACHE_MAX_BYTES` grows to 768 MiB + 128 KiB. Errors are not
  cached.
- `U1::group_id()` returns the connected classification `GroupId::u(1)`.
- `LieGroup` executes U(1), Tᵗ, U(N), semisimple×torus quotients, and the
  trivial group. U(2) works without default features; U(N) for N ≥ 3 requires
  `lie-generated`. Standard U(1) labels and scalar queries allocate nothing and
  retain the old arithmetic, enumeration, and authority fingerprint. Composite
  covers enumerate via Product iff all factors do; composite quotients return
  `NotEnumerable`. Added a compile-checked torus Criterion benchmark.
- `LieGroup` executes D₂ forms (Spin(4), SO(4), PSO(4), half-spin lattices),
  ordered semisimple products, and arbitrary central quotients of executable
  classical factors (#183). D₂ uses α₁ then α₂ in the exact A₁ gauge.
  Composites reuse Product cover symbols and lazy CGCs, Product fingerprints,
  and cover-only Manhattan enumeration. B/C/D catalog budgets are aggregate:
  preflight seed totals, then split spare bytes equally in factor order.
  Existing single-factor values, gauges, fingerprints, and enumeration remain unchanged.
- `Product<Vec<C>>` composes any runtime number of homogeneous categories,
  including the empty product, with checked symbol arithmetic, enumeration,
  indexed factor errors, and lazy vector CGCs. Runtime fusion supports exact
  lengths and reverse iteration when the factor iterators do.
- `GroupId::{new,cover,torus,u,root_systems,semisimple_rank,torus_rank,character_lattice}`
  classify connected compact groups, including torus-coupled lattices and
  exceptional quotients, with exact admission. New errors are `InvalidLattice`
  and `SizeOverflow`; normalization uses exact big-integer arithmetic.
- `LieGroup::group_id` borrows its datum; `LieIrrep::charges` returns an allocation-free
  exact-size iterator over torus coordinates. Existing coefficient values, gauges, fingerprints, and
  single-factor enumeration orders are unchanged.
- The common `category::CgcBlock` contract, scalar CGCs for `finite::ZN`, and
  lazy tuple CGCs for products of group representations (2..=12 factors),
  with the last factor fastest on every axis.

### Changed

- Coefficient caches are rebuilt on `quick_cache` 0.7 (#117, #201, #202),
  built without default features and with `sharded-lock` and `custom-hasher`
  (foldhash). Each tier is one full-cap store (`hot_allocation = 1.0`): an
  entry is eligible for admission iff its real charge fits the tier cap. Eviction is
  Clock-PRO; victims and `trim_to` survivors are unspecified, and `trim_to`
  preserves capacity. Weight is `max(real_charge, ceil(byte_cap / entry_cap))`,
  so entry caps hold without a resident scan; statistics and trims report real
  charge (one key, value and charge word). Oversize/zero-budget rejections count
  as evictions. Byte/entry ceilings and one-shot budgets are unchanged.
- Warm hits take a borrowed key, one of eight reader stripes of the tier lock
  and one of 16 per-thread hit-counter stripes, reducing contention between
  threads. Scaling is workload-dependent: hits on one shared Arc-backed block
  (such as the SU(3) octet F block) still contend on its reference count.
  Hit counts in a snapshot are exact once readers are quiescent.
- Concurrent misses on a key share one computation (including `LieGroup` dual
  lookups); waiters count as hits, and a failed or panicking computation hands
  the key to one waiter. Reset invalidates in-flight computations and B/C/D
  sweeps that started before it; returned values remain valid. Generated F
  blocks omit their redundant outer Arc, and exact SU(2) radicands share
  storage. The cache rebuild itself changes no coefficient, gauge or public signature. See
  `docs/user-guide/resources.md` for the resource contract.
- The B/C/D catalog byte budget now charges the trivial and defining seeds:
  `with_catalog_budget(group, 0)` returns `LieError::Generation`, and with the
  default 256 MiB budget `LieGroup::new` rejects B/C/D ranks whose defining
  generators exceed it (roughly rank 200); raise the budget for larger ranks.

### Fixed

- Generated Lie fusion arithmetic now checks label and weight sums, dimensions,
  multiplicities and integer conversions. `LieGroup::try_nsymbol`, fusion and
  F/R/A/B/CGC propagate `LieError::LabelOverflow`; infallible `nsymbol` reports
  failure with a clear panic. Coefficient values and gauge epochs are unchanged (#185).
- Degenerate roots such as `B(0)` are rejected during `GroupId` validation
  (#184). Named constructors store canonical lattices sparsely, preserving
  large-rank classification without dense allocation. Actual size or entry
  overflow returns `GroupError::SizeOverflow`; B/C/D engine seeds are still
  checked against their catalog budget (#187).
- `GroupError::UnsupportedRank` docs list a rejected `half_spin_plus` example (#186).

### Performance

- A warm SU(N) or B/C/D R query is a cache hit returning the shared block
  instead of re-joining two CGC (#207); product R inherits this through its
  leaf queries. Values are bit-identical to the uncached computation.
- Products validate factor objects with the O(1) `contains` instead of
  evaluating factor dimensions, which for SU(N) and B/C/D groups is an exact
  Weyl-formula evaluation (SU(3)×SU(3) octet F: about 9.4 → 1.8 µs). Values are
  bit-identical. A foreign factor object in a product now panics with
  "foreign product object" rather than the factor's own message (#201).
- Product F/R/A/B compose factor blocks directly into one buffer per product
  level: no copy of the first factor's block, no buffer per factor, and a
  countdown over Kronecker digits instead of a div/mod decode per element.
  Single-coefficient levels fold scalars and allocate nothing. Warm SU(3)×SU(3)
  octet F: 2 → 1 allocation, about 1.8 → 0.7 µs; (SU(3)×SU(3))×SU(3) F: 4 → 2
  allocations, about 23 → 4.3 µs; `Vec` of three SU(3) F: 3 → 1 allocation,
  about 23 → 4.2 µs; SU(3)×SU(3) A/B: 4 → 3 allocations. A `Vec` product
  nested as a factor holds its factor blocks in one `Vec`, and a real prefix of
  more than one coefficient meeting a complex factor costs one transient real
  buffer. Values are bit-identical (#179).
- SU(N) and B/C/D Weyl dimensions are evaluated exactly in checked `u128`
  arithmetic, keeping the running quotient in lowest terms as SUNRepresentations
  does with machine `Rational{Int}`; `Ratio<BigInt>` remains the exact fallback
  when a dimension or a reduced intermediate exceeds `u128`. `LieGroup::dim`
  and `sqrt_dim` no longer allocate and are bit-identical (#206).
- `LieIrrep` stores only the active engine's payload (64 → 40 bytes) and
  single-element F/R blocks stay an inline scalar (`FBlock` 56 → 48 bytes);
  warm `LieGroup` U(1)/U(2) `N`, `F` and `dim` get faster (#200). Values and
  `Eq`/`Ord`/`Hash` are unchanged.

## [0.8.1] - 2026-10-24

### Performance

- Warm `a_symbol`/`b_symbol` on Lie groups allocate only the returned block
  (SU(3) 8⊗8→8: 5 → 1 allocation; Sp(4) 4⊗10→4: 22 → 0). Duals are looked up
  in the existing budgeted SU(N) product and B/C/D tiers, the group unit is
  memoized, and B/C/D root data is computed once per (series, rank). Cache
  entry sizes and charges are unchanged; values are bit-identical (#177).
  Products still compose factor blocks per query (#179).

### Documentation

- Docs state this crate's own contracts instead of comparing with a
  downstream consumer (#178).

## [0.8.0] - 2026-10-23

### Breaking

- `category::EnumerationError`, `lie::LieError`, `lie::su2::ReggeError` and
  `lie::su2::Su2Error` are now `#[non_exhaustive]`, completing the public
  error-enum policy alongside `product::ProductError` below. Downstream
  exhaustive matches must add a `_` arm; future error variants may be added
  in 0.8.x patch releases.
- `product::ProductError` is now `#[non_exhaustive]` and adds
  `MalformedSymbolData { factor, expected, actual, storage_len }`. Downstream
  matches must include a fallback arm.

### Fixed

- Product F/R/A/B composition checks each factor's axes against checked N
  symbols and checks its row-major storage length before indexing. Malformed
  blocks return the typed error instead of panicking, including equal-length
  wrong shapes and truncated storage. Nested errors retain the factor path;
  zero-channel shortcuts, coefficient values and gauges are unchanged. No
  coefficient cache or extra coefficient copy is introduced.

## [0.7.0] - 2026-10-22

### Added

- Object enumeration on `FusionCategory`: `object_count` (exact count,
  `None` when infinite), `object_at` and `object_index`, zero-based `u64`
  indices that are mutual inverses, with the new
  `category::EnumerationError { NotEnumerable, OutOfRange, Overflow }`. The
  defaults return `NotEnumerable`; `object_index` still panics on a foreign
  object first. Each order is a frozen contract documented on the category:
  `ZN` charges, `FermionParity` even then odd, `U1` `0, 1, −1, 2, −2, …`,
  `CU1` `0+, 0−` then increasing twice charge, rank-one `LieGroup` admitted
  doubled spins (SO(3): `0, 2, 4, …`), SU(N) Dynkin labels by total then
  lexicographically, `TableCategory` source order, and `Product` the bounded
  Manhattan order of its immediate factors (TensorKitSectors
  `to_manhattan_index − 1`, preserving nesting). Other Lie global forms and
  the B, C and D series are `NotEnumerable`. Counts above `u64::MAX` are
  `Overflow` while every index up to `u64::MAX` stays addressable, also for a
  product factor (built-in or external) whose count overflows; an infinite
  factor makes a product count `None` even then. Ranking is exact, with
  binary-search unranking.
- `FusionCategory::sqrt_dim`, `inv_sqrt_dim` and `inv_dim`, defaulting to
  `dim(a).sqrt()`, `sqrt_dim(a).recip()` and `dim(a).recip()`. Products
  multiply their factors' values left to right. The A and B symbol defaults
  take their normalization from `sqrt_dim`, with unchanged values.

### Fixed

- `GroupId::admits` and `d_odd_central_class` reduce each label modulo the
  center order before summing, so labels near `i64::MAX` no longer overflow
  (a panic in debug builds, a wrong answer in release builds).

## [0.6.0] - 2026-10-22

### Added

- `lie::U1` implements `GroupRepresentations` with `Cgc = f64`: the single
  coefficient of the one-dimensional irreps, exactly `1.0` when `c = a + b` and
  `0.0` otherwise (equal to `N^{ab}_c`, so also `0.0` when `a + b` leaves
  `i32`). It never returns an error.
- `FusionCategory::contains` reports, without panicking, whether an object
  belongs to a category value; every other object-taking query panics on such
  a foreign object. Built-in categories check only label identity and range;
  products check each leaf once. The default returns `true` and is correct
  only for categories whose objects carry no category parameter.
- `FusionCategory::try_nsymbol` returns an unrepresentable multiplicity as an
  error. For products it is `ProductError::Overflow`, a nested product's
  overflow keeps its immediate factor position, and a zero factor multiplicity
  still gives `Ok(0)`. Product F and R symbols use it to build their shapes, so
  a nested product whose multiplicity overflows now returns an error from
  `f_symbol` and `r_symbol` instead of panicking.
- `FusionCategory::has_trivial_associator_gauge` and
  `FusionCategory::has_canonical_unit` certify, without evaluating any symbol,
  that in the category's documented gauge every admissible F is exactly `1`,
  respectively that the unit is self-dual, fuses as `𝟙 ⊗ a = a ⊗ 𝟙 = a` once,
  and every admissible F with `a`, `b` or `c` the unit is the identity on the
  multiplicity spaces. Both default to `false`, which claims nothing; products
  take the conjunction of their factors. `ZN`, `U1` and `FermionParity`
  certify both; `CU1` and every `LieGroup` certify only the canonical unit;
  each `TableCategory` reads both off its stored F at construction (every
  shipped entry has a canonical unit; the untwisted pointed entries also have a
  trivial associator).
- `FusionCategory::a_symbol` and `FusionCategory::b_symbol` return the
  TensorKitSectors A- and B-symbols, `A^{ab}_c = √d_a √d_b / √d_c ·
  conj(κ_a F^{ā a b}_b[𝟙, c])` and `B^{ab}_c = √d_a √d_b / √d_c ·
  F^{a b b̄}_a[c, 𝟙]`, as `RBlock` matrices with axes `[N(a,b,c), N(ā,c,b)]`
  and `[N(a,b,c), N(c,b̄,a)]`, whatever the category's `RSymbol` type. They
  need no braiding, so fusion-only tables provide them. The provided defaults
  evaluate that F for every category; `U1` and `ZN` return `N` as
  TensorKitSectors' abelian irreps do, and products take the
  last-factor-fastest Kronecker product of their factors' blocks. An absent
  channel gives the empty `0 × 0` block; a `1 × 1` block does not allocate.

### Performance

- Product object validation and shape queries now cost time linear in the
  number of leaf factors, including for nested products, which previously
  re-validated and recomputed shapes at every nesting level. Building F/R
  blocks still scales with the block size, and fusion with the number of
  outcomes. Values and errors are unchanged; a factor whose F or R block
  disagrees with its own N symbols now panics in every build.
- Cloning a generated A/B/C/D `LieIrrep` no longer allocates, so a warm
  `fusion` over these groups yields its channel labels without allocation.

## [0.5.1] - 2026-10-21

### Added

- `LieIrrep::dynkin_labels()` reads every Dynkin coordinate without allocation,
  with constant time per coordinate and an exact remaining length, for rank-one
  and generated A/B/C/D representations, including quotient groups and spinors.

## [0.5.0] - 2026-10-21

### Added

- Ordered Deligne products through `product::Product`, `product(a, b)` and
  `product![a, b, c, ...]`, with 2..=12 immediate factors, explicit nesting,
  typed factor/overflow errors, scalar promotion and factorwise F/R symbols.
- Generic `category::FBlock<S = f64>` and `category::RBlock<S = f64>`;
  `lie::FBlock` / `lie::RBlock` remain concrete `f64` compatibility aliases.

### Breaking — category API migration (#146)

All symmetry families now implement `category::FusionCategory`; Lie CGC use
`category::GroupRepresentations`. Category values supply the mathematics and
validated objects carry labels. This removes duplicate free functions and
validation paths, and lets generic identity checks work across families.
Modules follow the mathematical classification: `category`, `lie`
(positive-dimensional compact Lie groups, including U(1) and CU(1)), `finite`
(finite groups, currently Z_N), `fermion`, `table`, `product`, and `cache`.
Import the traits to call their methods.

| Old API | New API |
|---|---|
| Per-object `dim`, `dual`, `frobenius_schur`, `twist`, `fusion` on abelian, parity and CU(1) labels | Category methods taking object references; `frobenius_schur_phase` and `frobenius_schur_indicator` are distinct (indicator is zero unless self-dual) |
| `z2_*`, `zn_*`, `u1_*` N/F/R and fingerprint functions | `FusionCategory::{nsymbol,f_symbol,r_symbol,authority_fingerprint}` on `finite::ZN` / `lie::U1` |
| `Z2Irrep` in the former abelian module, including `EVEN`, `ODD`, `new`, `is_odd` | `finite::ZN::new(2)?` with `ZNIrrep::from_canonical(0 or 1, 2)?`; inspect `charge()` |
| U(1) types in the former abelian module; CU(1) types in the former group module | `lie::{U1,U1Irrep,U1Error,CU1,CU1Irrep,CU1Fusion,CU1Error}` |
| Z_N types in the former abelian module | `finite::{ZN,ZNIrrep,ZNError}` (including `from_canonical`); Z2 is `ZN::new(2)` |
| Former opt-in runtime-generation feature | `lie-generated`, enabled by default; opt out with `default-features = false`; no old-name alias |
| `ZNIrrep::unit(n)` | `ZN::new(n)?.unit()`; `ZNIrrep::new` still reduces charges, `from_canonical` rejects noncanonical charges |
| `FermionParity` in the former abelian module label | `fermion::FermionParityIrrep` (same constructors/accessors); `fermion::FermionParity` is the category |
| `fermion_parity_*` symbol/fingerprint functions | `FusionCategory` methods on `fermion::FermionParity` |
| `cu1::{CU1Irrep,CU1Fusion,CU1Error}`; `cu1::CU1` | `lie::{CU1,CU1Irrep,CU1Fusion,CU1Error}`; `cu1` is removed |
| `cu1_*` symbol/fingerprint functions | `FusionCategory` methods on `lie::CU1` |
| `tables::*` | `table::*`; metadata, provenance and named category constructors remain inherent methods |
| `TableObject(index)`, `TableObject::label()` | `TableCategory::object(index)?`, `TableObject::index()`; fields and catalog tags are private |
| Inherent table `unit`, `dim`, `dual`, `frobenius_schur`, `twist`, `fusion`, `nsymbol`, F/R and fingerprint methods | `FusionCategory` methods with object references; `fusion`, F/R return `Result`; `TableFusion` borrows the category |
| Global-form types `GroupId`, `RootSystem`, `GlobalForm`, `CenterSubgroup`, `GroupError` in the former group module | Same names under `lie`; the former group module is removed |
| `su2::*` and crate-root exact evaluators, checked exact evaluators, Regge utilities, `SignedSqrtRational`, `Su2Error`, `AdmissibilityViolation` | Same names under `lie::su2` (including exact 3j/6j/CG `_checked` forms) |
| `Su2Irrep`, `Su2Fusion`, `Su2Irrep::{new,dj,dim,dual,fusion}` | `LieGroup::new(GroupId::su(2)?)?`, `irrep(&[dj])?`, `LieIrrep::{dynkin,dim_exact}`, category `dual` / `fusion` yielding `LieFusion` |
| `su2_f_symbol`, `su2_r_symbol`, `su2_frobenius_schur`, `su2_twist`, `su2_authority_fingerprint` | `FusionCategory` methods on a rank-one `lie::LieGroup`; F/R are `lie::{FBlock,RBlock}` with inline scalar storage |
| `sun::Irrep` constructors (`from_dynkin`, `from_dynkin_in`, `from_weight`, `trivial`) | `LieGroup::new(GroupId::su(n)?)?` (or another global form), `irrep(&dynkin)?`, `unit()` and `dual()`; convert partition differences to Dynkin labels |
| `sun::Irrep::{dim,dual,frobenius_schur_phase,frobenius_schur,twist,rank}` | `LieIrrep::dim_exact`, category dual/FS/twist methods, and `group_id.root_system.rank()` |
| `sun::{directproduct,shared_directproduct,SunProduct}` and `bcd::directproduct` | `FusionCategory::fusion` shares cached product channels; `nsymbol` gives multiplicity |
| `sun::{cgc,Cgc,CgcEntry}`, `bcd::CatalogCgc` | `GroupRepresentations::cgc` returns `lie::LieCgc`; use `dims()` and `at(m1,m2,m3,mu)` |
| `sun::Irrep::{patterns,weight,dynkin}`, `sun::GtPattern` | `LieIrrep::gt_patterns() -> Option<Vec<lie::GtPattern>>`, `dynkin()`; GT basis data exist only for higher A-series groups |
| `sun::Irrep::{creation,annihilation}`, `sun::LadderEntry`, internal basis/storage helpers | No public replacement; generator matrices and storage are private |
| `sun::{f_symbol,r_symbol,sun_authority_fingerprint}`, `bcd::{f_symbol,r_symbol,bcd_authority_fingerprint}` | `FusionCategory` methods on `LieGroup`; common `lie::{FBlock,RBlock}` |
| `bcd::{Irrep,Series}`, `Irrep::{from_dynkin,from_dynkin_in,trivial,dynkin,series,rank}`, `Series::root_system` | `LieGroup` / `GroupId`, `irrep(&dynkin)?`, `LieIrrep`; rank-one B/C redirect to the exact path, D(2) reports the required SU(2) × SU(2) product |
| `bcd::Irrep::{dim,dual,frobenius_schur,twist,two_weight_multiplicities,weight_multiplicities}` | `LieIrrep::{dim_exact,weight_multiplicities}` and category methods, including spinors; weights are Dynkin coordinates |
| `bcd::Irrep::{partition,two_partition,is_spinor}`, `bcd::{Seed,CommReport,Generators,Block,Decomposition,defining_seed,spinor_seeds,decompose,decompose_defining_product,cgc_sweeps}` and their accessors | No public replacement; engines are private behind `LieGroup` |
| `bcd::CanonicalCatalog`, its constructors, `with_budget`, `bytes`, `budget`, `reset`, generation/statistics methods | Catalog is owned by `LieGroup`; use `with_catalog_budget`, `catalog_stats() -> Result<(bytes,budget),LieError>`, `reset_catalog()`; clones share it |
| Combined abelian label/overflow error | `lie::U1Error` (`U1ChargeOutOfRange`) and `finite::ZNError` (`ZeroModulus`, `NonCanonicalCharge`); non-generic, with variant names unchanged |
| `SunError`, `BcdError`, `bcd::{CatalogError,SweepError,FrError}` | `LieError`; genuine generation failures are opaque `GenerationError` diagnostics with `Display` and `Error::source` |
| `check_f_unitarity`, `check_pentagon`, `check_hexagon` | `category::{f_unitarity_residual,pentagon_residual,hexagon_residual}`; return maximum absolute residual, caller chooses tolerance |
| `bcd::check_commutators` | Private generation gates; use generic residuals for public consistency checks |
| Symbol `_checked` duals (abelian, parity, CU(1), table and SU(2) F/R); table `twist_checked` | Construction-time object validation followed by category methods; exact 3j/6j/CG checked evaluators remain |
| Former abelian `NotAdmissible` / `ModulusMismatch` errors, `CU1Error::NotAdmissible`, `TableError::NotAdmissible` | Absent channels are zero; foreign objects panic. Invalid labels/overflow retain typed errors; `TableError::UnknownObject { object }` is reported by construction |

Behaviour and persisted-data changes:

- **Absent channels:** N = 0 returns zero CGC/F/R blocks for generated families,
  replacing `ZeroFusionChannel`. Block axes follow vertex multiplicities;
  scalar families store zero with all-one storage axes. Foreign Lie, cyclic
  and table objects panic before capability checks. Fusion-only table R
  returns `NoBraiding`; twist panics. Table clones share data and identity is
  the uuid. `LieGroup` / `LieIrrep` are `Clone`, not `Copy`; group identity is
  the full `GroupId`. Warm generated F/CGC/R calls avoid the catalog lock.
- **Z2 fingerprint:** `z2_authority_fingerprint` is retired. Z2 uses the
  unchanged ZN fingerprint. Coefficient values do not change; replace the
  persisted fingerprint when migrating. Other #146 values, gauge conventions,
  fingerprint bytes (including permanent `racah:`, `fusion-symbols:abelian-u1`
  and `fusion-symbols:abelian-zn` prefixes), and cache
  APIs are unchanged. A1 dense CGC skip magnetic-selection-rule zeros without
  calling the exact evaluator; all returned values are unchanged.
- **B/C/D gauge correction (#151), epoch 3:** §4a of `docs/gauge_soN.md`
  selects in-order independent columns by CGS2 before positive-diagonal thin
  QR. The old R-row rule left signs backend-chosen when a dependent middle
  column shifted the independent direction off the diagonal. In the compared
  B2–B4/C2–C4/D3–D4 defining-self-products and D3 adjoint-self-product, only
  D3 `(0,1,1) ⊗ (0,1,1) → (0,2,2)`, copy 0, moves: 33 CGC entries reverse
  sign (including entry 7055, `-1 → +1`; maximum absolute change `2`).
  Compared B/C entries and F/R blocks are unchanged. Other products coupling
  through corrected frames may move; invalidate persisted B/C/D coefficients.
  SU(2)/SU(N) epochs are unchanged. This is a separate specification correction,
  not a coefficient change caused by #146.
- **Python bindings removed (#153):** `racah-py/`, its workspace membership,
  wheels workflow and Python guide are removed. Published `racah-py` 0.1.2
  wheels (import `racah`) remain on PyPI; a revived binding is tracked in #130.

### Changed

- **lie-generated dense backend (#151):** t4a-faer replaces Tenferro for dense
  factorizations and contractions, preserving plain column-major buffers and
  verification gates. The minimum is now 0.24.7 to exclude 0.24.6's threaded-SVD
  defect (tensor4all/faer#25). Only `std` is enabled; this crate uses explicit
  `Par::Seq` without rayon, so raising the floor changes no execution behaviour.

## [0.4.1] - 2026-10-17

### Added

- **`anyonwiki-unitary` feature (fusion-symbols #135):** ships the 303
  supported AnyonWiki (`badbfe2`) entries of rank 5–7 in `tables` (same
  selection rule as rank ≤ 4: unitary, unitary gauge, dimensions `|1/F|`),
  377 entries in all (270 braided). Without the feature they stay
  `Unsupported { reason: NotShipped }`. Default builds are unchanged: same
  74 entries, table bytes and fingerprints, and none of the new data is
  compiled. Data only, no new dependency; about 4.2 MB of embedded tables
  with the feature, and every package download carries them (+450,822 B
  compressed, about 451 KB: a 4,352,954 B `.crate`).

## [0.4.0] - 2026-10-17

### Breaking

- **`tables` generalised (fusion-symbols #134):** `tables::FibonacciTable`
  (`try_new`, `PROVENANCE`) is replaced by `tables::TableCategory`, and the
  closed-form `fibonacci` module is removed (`FibonacciObject`,
  `FibonacciError`, `fibonacci_nsymbol`, `fibonacci_f_symbol[_checked]`,
  `fibonacci_r_symbol[_checked]`, `fibonacci_authority_fingerprint`).
  `TableCategory::fibonacci()` is the single Fibonacci path: its N/F/R
  values and table bytes are those of `FibonacciTable`; against the removed
  closed form, R is bit-identical and `±F^{τττ}_τ[𝟙,𝟙]`, `dim τ` and `θ_τ`
  are correctly rounded instead of TensorKitSectors' f64 arithmetic (1–2
  ulp). Its authority fingerprint changes (uniform per-entry provenance
  strings; the projection epoch is unchanged). Migrate with
  `TableCategory::fibonacci()` and one-based `TableObject(1..=2)`.

### Added

- **`tables::TableCategory` (fusion-symbols #134):** every multiplicity-free
  AnyonWiki (`badbfe2`) entry that is unitary with dimensions
  `|1/F^{aāa}_a[1,1]|`, up to rank 4 — 74 categories, 58 braided — selected
  by `by_uuid`, `by_code` (pinned commit only) or the named `fibonacci()`
  and `ising()`, in AnyonWiki's gauge (Ising differs from TensorKitSectors'
  `IsingAnyon` by the vertex gauge `u^{σσ}_ψ = −1`). New `TableError`
  variants `UnknownCategory`, `Unsupported { reason: UnsupportedReason }`
  (`NonUnitary`, `PivotalNotUnitary`, `NotShipped`) and `NoBraiding`;
  `is_braided`, `twist_checked`, `uuid`, `code`, `rank`, `provenance`,
  `shipped_uuids`. Pentagon, hexagon, unitarity and ribbon checks run over
  every shipped entry.
- **`cu1` (symtn #2016, fusion-symbols #128):** CU(1) = U(1) ⋊ C in
  closed form following TensorKitSectors 0.3.9 `CU1Irrep` (labels as
  twice charge and `s`, its F gauge and R signs), with the per-family
  convention (`cu1_nsymbol` / `cu1_f_symbol` / `cu1_r_symbol` plus
  `_checked` variants returning `CU1Error`, `cu1_authority_fingerprint`).
  Values are bit-identical to symtn `2a6c1523` and to measured
  TensorKitSectors values. Twice charges span the full `u32`; `N` is
  exact everywhere, and only `fusion` reports a channel above `u32::MAX`.
- **`abelian` (symtn #2016, fusion-symbols #127):** Z2, Z_N (runtime
  modulus carried by the label), U(1) (`i32` integer charges) and fermion
  parity, in closed form following TensorKitSectors 0.3.9 (`ZNIrrep`,
  `U1Irrep`, `FermionParity`), with the per-family convention (label
  methods, `nsymbol` / `f_symbol` / `r_symbol` plus `_checked` variants
  returning `AbelianError`, an authority fingerprint per family). Values are
  bit-identical to symtn `49d09dc4` on every admissible tuple; unlike symtn,
  an inadmissible F or R is `0.0`, and U(1) `N` is exact (`0`) where the
  charge sum leaves `i32`.

## [0.3.0] - 2026-10-16

### Added

- **Non-Lie fusion categories, first slice (symtn #2016):**
  `fibonacci` (closed form, TensorKitSectors `FibonacciAnyon`) and
  `tables` (`FibonacciTable`, tables generated offline from the
  exact symbols of the AnyonWiki database at `badbfe2`, correctly rounded to
  binary64, with provenance and a byte-bound fingerprint; cross-checked
  against smallRankUnitaryFusionData and CategoryData.jl). Both follow the
  `su2` per-family convention and TensorKitSectors index order and gauge.
  The closed-form R-symbols and twist are correctly rounded constants, equal
  bit for bit to the table's R; every value equals the implementations ported
  from symtn at `957ccc05` except those three closed-form phases, which were
  libm-evaluated there and differ by 1–2 ulp. New dependency: `num-complex`
  0.4.

### Changed

- **Renamed `racah` → `fusion-symbols`** (lib `fusion_symbols`), and the
  repository `Ryo-wtnb11/racah` → `Ryo-wtnb11/fusion-symbols` (GitHub
  redirects the old URL). The modules, API and every coefficient value are
  unchanged: replace `racah::` with `fusion_symbols::`. The published
  `racah` 0.2.4 stays on crates.io; `fusion-symbols` is its successor
  (first release of this name). The authority fingerprint bytes keep their `racah:`
  prefix, because a fingerprint changes only with a specification
  correction, never with a rename. The Python bindings keep the import name
  `racah` for now.

## [0.2.4] - 2026-10-05

### Added

- **Twists for every family
  ([#118](https://github.com/Ryo-wtnb11/fusion-symbols/issues/118)):**
  `su2_twist(dj)`, `sun::Irrep::twist()` and `bcd::Irrep::twist()`, each
  exactly `1.0`. This is TensorKitSectors' generic
  `twist_from_Rsymbol`, θ_a = Σ_c (d_c/d_a) tr R^{aa}_c, for the `Bosonic`
  braiding of group irreps; the sum equals the trace of the tensor flip
  divided by d_a. A new test evaluates that sum from racah's own R-symbols
  over SU(2) up to j = 5, SU(3)/SU(4) irreps and Spin(5)/Sp(4)/Spin(6)
  irreps, spinors included. Downstream code no longer needs to hard-code it.
- **SU(N) Frobenius–Schur data
  ([#118](https://github.com/Ryo-wtnb11/fusion-symbols/issues/118)):**
  `sun::Irrep::frobenius_schur_phase()` (`±1.0` for every irrep;
  TensorKitSectors `frobenius_schur_phase` = sign F[a,ā,a,a,1,1]) and
  `sun::Irrep::frobenius_schur()` (`1`/`0`/`-1`, as
  `bcd::Irrep::frobenius_schur`; TensorKitSectors
  `frobenius_schur_indicator`). The phase is the closed form
  (-1)^⟨λ,2ρ⟩ = (-1)^{Σ aᵢ·i(N−i)}, exact in the SUNRepresentations gauge
  and checked against the F-symbol sweep and SUNRepresentations 0.4.0. It
  is not `+1` on every complex irrep: the SU(4) fundamental has `-1`.
  Downstream code no longer needs to derive it from an F-symbol.

### Changed

- **Warm F/CGC cache hits no longer copy coefficients
  ([#118](https://github.com/Ryo-wtnb11/fusion-symbols/issues/118)):** `FBlock` and
  `sun::Cgc` now share their buffers behind an `Arc`, so cloning one (and
  every hit of `sun::f_symbol`, `bcd::f_symbol`, `sun::cgc`) is a
  reference-count bump. `sun::f_symbol` and `bcd::f_symbol` also run their
  vertex guard on a miss only. A warm hit of an SU(3) 8⁶ block went from
  15 allocations (464 B) to 6 (144 B, the owned cache key), an SU(3) 8⊗8→8
  CGC from 7 (2352 B) to 3 (72 B), and a Spin(6) adjoint F block from 731
  (27 280 B) to 6 (144 B). No signature or accessor changed, so callers
  (TeNeT `tenet-sectors`) need no migration; `Debug` output of `Cgc` now
  shows the shared wrapper.

## [0.2.3] - 2026-10-04

### Fixed

- **SU(N) F/R contractions from cached CGC now use a stable summation order
  ([#114](https://github.com/Ryo-wtnb11/fusion-symbols/issues/114)).** Recomputing R or
  an uncached F block in one process could previously change its last bits as
  randomly seeded hash maps were traversed. The CGC descent also now accumulates
  its right-hand side in sorted weight order, and the CGC orthogonality gate
  sums in sorted coupling-index order. This can shift floating-point
  results by round-off within the existing oracle tolerance; it does not change
  the frozen gauge, its tolerance tier, or the SU(N) fingerprint epoch. Separate
  processes are still not promised bit-identical results; as measured for this
  release, 1082 SU(3) F blocks and 44 R blocks over `{3, 3̄, 6, 8}` (including the
  multiplicity-2 channel `8 ⊗ 8 → 8`) hashed bit-identically across ten fresh
  processes and independently of call order, whereas 0.2.2 gave ten distinct
  hashes.

## [0.2.2] - 2026-09-25

### Changed

- **`cgc-gen` builds against Tenferro 0.7.1 (`tenferro-* = "0.7.1"`).** Downstream
  (TeNeT) moved to 0.7.1, and a workspace that pulls both TeNeT and racah with
  `cgc-gen` on would otherwise link two different tenferro versions from one
  feature build. 0.7.1 moves the strided-rs requirement to 0.4.4 (racah has no
  direct `strided-*` dependency; this is transitive through tenferro).

  0.7.0 made `tenferro_tensor_core::DefaultScalars`/`Tensor` opaque
  ([tensor4all/tenferro-rs#1861](https://github.com/tensor4all/tenferro-rs/pull/1861)),
  but racah's dense seams (`src/sun/linalg.rs`, `src/bcd/linalg.rs`) only ever
  touch the unaffected `tenferro_runtime::Tensor` through `as_slice::<f64>()`, so
  no source change was needed.

  **No coefficient value moved.** `tests/gauge_golden.rs` passes unchanged, the
  generation-time orthogonality/unitarity/pentagon/hexagon gates pass, and the
  SU(2), SU(N) and B/C/D authority fingerprints are unchanged.

## [0.2.1] - 2026-09-21

### Changed

- **`cgc-gen` builds against Tenferro 0.6.0 (`tenferro-* = "0.6.0"`).** The
  published 0.3.0 line no longer resolves to a building closure: `strided-kernel`
  0.4.1 removed the fused API that `tenferro-internal-cpu-kernels` 0.3.0 imports
  ([tensor4all/strided-rs#261](https://github.com/tensor4all/strided-rs/issues/261)),
  so a fresh `cargo add racah --features cgc-gen` failed to compile. Tenferro 0.6.0
  builds against `strided-kernel` 0.4.1. The dense seam (`src/sun/linalg.rs`,
  `src/bcd/linalg.rs`) needed no source change and still routes every SVD, QR,
  least-squares and matmul through the CPU faer provider. No tenferro type is part
  of racah's public API (the seams are private modules and backend failures surface
  as `String` payloads), so this is not a breaking change.

  **No coefficient value moved.** `tests/gauge_golden.rs` passes unchanged, the
  generation-time orthogonality/unitarity/pentagon/hexagon gates pass, and the
  SU(2), SU(N) and B/C/D authority fingerprints are unchanged.

### Added

- **`racah-py` 0.1.2 — the exact SU(2) surface is bound
  ([#107](https://github.com/Ryo-wtnb11/fusion-symbols/issues/107)).** Python could reach SU(2)
  only through the generated SU(N) pipeline at rank 1, paying a Gelfand–Tsetlin CGC
  construction, an SVD nullspace, a least-squares descent and a QR gauge fix for values
  the crate already has in closed form. Now bound: `wigner_3j`, `wigner_6j`,
  `su2_clebsch_gordan`, `su2_f_symbol`, `su2_r_symbol`, `su2_authority_fingerprint`,
  joining the `su2_frobenius_schur` that was already there. Labels are doubled
  (`dj = 2j`, `dm = 2m`), values are scalars, and an inadmissible coupling is exactly
  `0.0` rather than an error — the crate's infallible contract. The measured gap that
  motivated it: ~3.8 ms per cold SU(2) R-symbol through the generated path, against a
  sign (consumer evidence:
  [TeNeT-py#307](https://github.com/Ryo-wtnb11/TeNeT-py/issues/307)).

  **No existing surface changed and no value moved.** The SU(N) functions, their gauge
  and `sun_authority_fingerprint()` are untouched; this adds a tier rather than
  rerouting one, and which tier a consumer calls stays the consumer's choice.

  Two relations between the tiers are now pinned by tests
  (`racah-py/tests/test_su2_exact.py`) rather than left to be rediscovered: F-symbols
  and R-symbols **agree** to round-off (worst |diff| 1.3e-15 over 55 R triangles and 76
  F classes), while the **CGC differ by exactly one sign per channel**, uniform in the
  magnetic indices and equal to `su2_r_symbol(dj1, dj2, dj3)`. The two are consistent:
  F and R are gauge-invariant combinations in which that phase cancels, and CGC are
  gauge data. Mixing the tiers' CGC without the factor gives wrong signs and no error.

  The crate's `*_checked` twins are deliberately **not** bound: nothing has yet needed
  to distinguish "zero because forbidden" from "zero because zero". New User Guide
  section in [`docs/user-guide/python.md`](https://github.com/Ryo-wtnb11/fusion-symbols/blob/62c1ae46833c555ef488135635f8763052d32145/docs/user-guide/python.md), executed by
  `racah-py/tests/test_doc_examples.py`.

  The cost figure above is the **cold** path and is recorded here rather than asserted:
  a test process cannot measure it, because the coefficient caches are process-global
  and whichever test ran first has already warmed them.

  `racah-py/README.md` -- the PyPI long description -- now describes both surfaces and
  the CGC phase relation, and its code blocks are executed by
  `racah-py/tests/test_doc_examples.py` alongside the User Guide's, so the published
  quickstart cannot rot silently.

- **`racah-py` 0.1.1 — real Python documentation.** The wheel now ships full
  type stubs ([`racah-py/racah.pyi`](https://github.com/Ryo-wtnb11/fusion-symbols/blob/62c1ae46833c555ef488135635f8763052d32145/racah-py/racah.pyi)) with per-function
  docstrings (precise NumPy types, array shapes, the CGC/F/R multiplicity-axis
  semantics, raised exceptions) plus the `py.typed` marker, so
  `mypy`/`ty`/IDEs resolve the typed surface. Every PyO3 function and method
  carries a matching `__doc__`. New User Guide chapter
  [`docs/user-guide/python.md`](https://github.com/Ryo-wtnb11/fusion-symbols/blob/62c1ae46833c555ef488135635f8763052d32145/docs/user-guide/python.md): install from PyPI,
  quickstart, worked CGC and F-symbol examples with the multiplicity axes in
  NumPy code, and the fingerprint/epoch contract for Python consumers.
  Documentation and packaging only — no behavior, value or fingerprint change.

## [0.2.0] - 2026-08-18

**Value/gauge status of this release:** the one value-affecting change is the
[#90](https://github.com/Ryo-wtnb11/fusion-symbols/issues/90) base-case frame
correction below — `SO(2r+1)`/`SO(2r)`/`Spin(N)` coefficient values move and
`bcd_authority_fingerprint()` is now `epoch=2`; persisted B/D coefficients
generated under `epoch=1` must be regenerated. `Sp(2r)` values are
byte-identical, and the SU(2) and SU(N) fingerprints do not move. No
coefficient, gauge, normalization or fingerprint change has landed since that
`epoch=2` correction; everything else in this release is API surface
(`fusion_symbols::group`, `Spin(N)`, `from_dynkin_in`, the `BcdError` rename), docs,
tests and CI.

### Added

- **Documentation reorganized into five layers** with a top-level index
  ([`docs/README.md`](docs/README.md)). New task-oriented **User Guide**
  (`docs/user-guide/`): getting started, representations, choosing a group,
  fusion, Clebsch–Gordan, recoupling (F/R), and numerical behaviour/resources.
  New `docs/developer/` index; the coefficient-cache audit and trade-off
  documents and their raw JSONL moved there, marked non-user-facing. The README
  is roughly 60% shorter: the provider contract, cache contract, layering
  diagram, kernel routing and verification-strategy prose moved to the User
  Guide, the crate rustdoc and the developer docs rather than being duplicated.
  Rustdoc gained per-item examples and explicit **Returns** sections stating
  array shapes, axis order and multiplicity-index meaning for the CGC / F / R
  surfaces; `tests/doc_examples.rs` compiles and runs every code block in the
  README and the guide. Documentation only — no API, convention, gauge or
  coefficient value changes.

- **`sun::Irrep::from_dynkin_in(&GroupId, &[i64])`** — the `A`-series
  form-aware constructor, matching `bcd::Irrep::from_dynkin_in`
  ([#87](https://github.com/Ryo-wtnb11/fusion-symbols/issues/87)). `SU(N)/Z_k` (`k | N`)
  and `PSU(N)` now restrict the admissible highest weights by `N`-ality; the
  rule itself stays in `GroupId::admits` and `sun` does not restate it.
  `from_dynkin` is unchanged and remains the simply connected `SU(N)`. **No
  coefficient value, basis ordering, phase, normalization or fingerprint
  moves**: a global form gates which weights may be requested, and every
  admissible weight goes through the one Gelfand–Tsetlin engine and the same
  (form-free) cache entry.
- **`Spin(N)` — the spinor irreps of the `B`/`D` covers**
  ([#54](https://github.com/Ryo-wtnb11/fusion-symbols/issues/54), stage (b) of
  [#87](https://github.com/Ryo-wtnb11/fusion-symbols/issues/87)). `Irrep::from_dynkin_in`
  takes a `GroupId`, so `GroupId::spin(N)` admits the spinor labels that
  `SO(N)` rejects; their dimensions, duals, Frobenius–Schur indicators, fusion,
  CGC and F/R are produced by the same bootstrap. Three parts:
  - `bcd::Irrep` now stores the **doubled** ε-basis weight `2λ`, so a spinor's
    half-integer highest weight is exact (`Irrep::two_partition`,
    `Irrep::is_spinor`; `Irrep::partition` returns `Option`, `None` on a
    spinor, and `Irrep::weight_multiplicities` likewise, with
    `two_weight_multiplicities` always available).
  - `bcd::spinor_seeds` — the second base case: the Clifford/Fock generator
    seeds for `ω_r` (`B_r`) and `ω_{r-1}`, `ω_r` (`D_r`), gated by the same
    exact `check_commutators`, specified in
    [`docs/gauge_soN.md`](https://github.com/Ryo-wtnb11/fusion-symbols/blob/fdc93839418c4765b1f1eda30cd737519c93c9e4/docs/gauge_soN.md) §16 and pinned by new
    `tests/gauge_golden.rs` rows (`Spin(5)`, `Spin(6)`, `Spin(7)`, `Spin(10)`).
  - The canonical-parent candidate set is **class-indexed** (§14.2): a tensor
    irrep's parents are searched in the tensor sublattice only. **Every shipped
    `SO(N)`/`Sp(2N)` coefficient is byte-identical** and the `bcd` `epoch` stays
    at `1` at this stage; `bcd_authority_fingerprint()` gains no tag (§16.4
    states why). (The separate #90 correction under **Changed** below is what
    later moves the `bcd` epoch to `2`.)

  Oracles in `tests/isomorphism.rs` and `tests/spin.rs`: `Spin(6) ≅ SU(4)` and
  `Spin(5) ≅ Sp(4)` now agree on the **whole** weight lattice (dimensions,
  duals, every ordered product, Frobenius–Schur), and `Spin(3) ≅ SU(2)` is the
  form-aware low-rank redirect.

- **`fusion_symbols::group` — root datum plus global form** (stage (a) of
  [#87](https://github.com/Ryo-wtnb11/fusion-symbols/issues/87)). `RootSystem`,
  `GlobalForm`, `CenterSubgroup`, `GroupId` with fallible named constructors
  (`GroupId::su/su_quotient/psu/sp/psp/spin/so/pso/half_spin_plus/
  half_spin_minus`), and `GroupId::admits(&[i64])` — the central-character
  predicate that says which dominant weights are representations of which
  connected compact group. Ungated (pure integer arithmetic). `bcd`'s spinor
  rejection is now the one call site of that predicate, and
  `Series::root_system(r)` is the single bridge to the label-lattice type.
  Conventions pinned in [`docs/references.md`](docs/references.md): the
  `D_r`-odd `Z4` generator `[ω_r]`, and the `D_r`-even half-spin forms named
  by the class they retain. **No coefficient value changes**; no `epoch` moves.

- **Frozen gauge specification.** [`docs/gauge.md`](docs/gauge.md) and
  [`docs/gauge_soN.md`](https://github.com/Ryo-wtnb11/fusion-symbols/blob/fdc93839418c4765b1f1eda30cd737519c93c9e4/docs/gauge_soN.md) are declared **normative**: the
  documents are the authority and the code implements them. `docs/gauge.md` also
  now specifies the base SU(2) conventions (§12) and marks the rules the
  implementation fixes only implicitly. **No coefficient value changes** from
  this declaration itself; all three `epoch` tags stayed at `1` at this stage
  (the #90 correction below is the release's one epoch move). What changes is the meaning of the authority
  fingerprints: they are now **specification versions**, moving only on a
  specification correction (spec edit + `epoch` bump + CHANGELOG breaking-change
  entry + regenerated goldens, in one PR), never because a refactor moved a
  value. A refactor that moves a value is now a bug by definition.
  ([#84](https://github.com/Ryo-wtnb11/fusion-symbols/issues/84))
- **`tests/gauge_golden.rs`**: the in-repo gauge tripwire — a small committed
  table of SU(3) CGC (including the OM = 2 adjoint vertex), SU(3) F, and signed
  SO(5)/Sp(4) CGC and F values, asserted at `1e-12` in the default `cgc-gen` test
  run. It covers the drift the external oracles miss by default: SU(3) F symbols
  are otherwise pinned only by an `#[ignore]`d heavy table oracle, and the QSpace
  B/C/D anchor compares an isotypic projector that is blind to the coupled-side
  gauge. It is a drift detector, not an oracle.
- **`racah-py`**: PyO3/maturin Python bindings for the SU(N) surface, built as
  a workspace member with `cgc-gen` always on. Import name `racah`,
  distribution `racah-py`; abi3-py312 wheels are built by the `wheels`
  workflow. See [`racah-py/README.md`](https://github.com/Ryo-wtnb11/fusion-symbols/blob/62c1ae46833c555ef488135635f8763052d32145/racah-py/README.md).
- **Coverage badges** — self-hosted llvm-cov badge branch plus Codecov
  integration ([#93](https://github.com/Ryo-wtnb11/fusion-symbols/pull/93)).
- **`CITATION.cff`**, README badges and a Citation section
  ([#92](https://github.com/Ryo-wtnb11/fusion-symbols/pull/92)).

### Changed

- **BREAKING (error variant renamed): `BcdError::SpinorLabel` is now
  `BcdError::NotAdmissible { group: GroupId, dynkin: Vec<i64> }`**
  ([#87](https://github.com/Ryo-wtnb11/fusion-symbols/issues/87)). The old name was
  mathematically misleading: the variant is returned whenever
  `group.admits(dynkin)` is false, and `PSp(2r)`, `PSO(2r)` and the two
  half-spin forms all reject *non-spinor* weights through it — `C_r` has no
  spinor sector at all. It now carries the rejecting `GroupId` rather than just
  the `Series`. Pre-1.0, no deprecation shim: the variant is renamed outright,
  and the meaning is exactly "a dominant integral highest weight of the cover
  that is not a genuine representation of the selected global form", kept
  distinct from the invalid-label, rank, excluded-rank, generation and
  verification errors.
- `SunError` gains `NotAdmissible`, `UnsupportedRootSystem` and
  `LabelRankMismatch` for the new `sun::Irrep::from_dynkin_in` guards.

- **BREAKING (gauge specification correction, B/D coefficient values move):
  the B/D defining-rep base case is re-framed into the sweep's descending-weight
  order; `bcd_authority_fingerprint()` moves to `epoch=2`**
  ([#90](https://github.com/Ryo-wtnb11/fusion-symbols/issues/90)). The QSpace-ported
  defining seed was stored in QSpace's `Setup_*` state order while every
  rediscovery of the same irrep inside a product was produced in the sweep's
  descending-weight order, and `assemble_cgc` exempted base cases from both the
  coherence guard and the intertwiner alignment — so the two frames were mixed
  silently inside a contraction. Measured on `epoch=1`: the `B_2` vector
  pentagon residual `0.285_239_560_970_874_55`, the `D_3` vector pentagon
  residual `0.129_099_444_873_580_74`, and `B_2 F(1,v,v;adj|v,adj) = 0.0` where
  unitarity forces `1.0`. The seed is now put through one §1–§8 sweep pass over
  its own carrier before it enters the catalog (`docs/gauge_soN.md` §14.2,
  "Base-case frame"), so there is one frame convention in the crate, and the
  base-case exemption is **removed**: the coherence guard and the alignment now
  bind every block, base cases included, which makes this defect class
  impossible to reintroduce silently. Consequences for consumers: persisted
  `SO(2r+1)`/`SO(2r)`/`Spin(N)` coefficients derived under `epoch=1` are stale
  and must be regenerated; `Sp(2r)` (the `C` family) values are **unchanged** —
  `Setup_SpN`'s order was already descending-weight, which is why the C gates
  always closed. `tests/gauge_golden.rs` is regenerated for the moved entries.

- **`BcdError::ExcludedRank::redirect` is form-aware** (stage (b) of #87, Q3):
  the low-rank isomorphism is an isomorphism of *groups*, so `Spin(3)` now
  redirects to `"use SU(2) instead"` while `SO(3)` redirects to `"use SU(2)
  with integer j only instead"` (likewise `Spin(4)`/`SO(4)`). Diagnostic strings
  only; no coefficient value changes.
- **`bcd::Irrep::partition` returns `Option<Vec<i64>>`** and
  `bcd::Irrep::weight_multiplicities` returns `Option<…>`, both `None` on a
  spinor irrep, whose ε-basis weights are half-integers. The always-exact
  doubled forms are `two_partition` / `two_weight_multiplicities`.
- Docs: replaced the "no label ceiling" absolute with the machine-word label
  bounds that report a typed overflow, and corrected "selectable dense
  backend" to the single Tenferro seam with no public backend-selection API.
- **`wheels` workflow: full abi3 wheel matrix + PyPI trusted publishing for
  `racah-py`** ([#103](https://github.com/Ryo-wtnb11/fusion-symbols/pull/103)): linux
  x86_64/aarch64, macOS arm64/x86_64, windows x86_64, plus an sdist. Publishing
  is gated on `py-v*` tags/releases, so the crate's own `v*` releases never
  touch PyPI. `racah-py` itself is unversioned by this release (stays 0.1.0,
  `publish = false` for crates.io) and releases separately.

## [0.1.1] - 2026-08-12

This release publishes the generated-provider dependency closure against the
published Tenferro 0.3.0 registry line.

### Changed

- Use registry `tenferro-* = "0.3.0"` dependencies for `cgc-gen`.
- Document crates.io installation and the published feature configuration.

Generated-provider (`cgc-gen`) observability and convention-identity surface
(issue [#47](https://github.com/Ryo-wtnb11/fusion-symbols/issues/47)). This whole surface
is **unstable: shape may change while the generated-provider contract is
negotiated** — Cargo features cannot express instability tiers, so the rustdoc
labels plus issue #47 are the ledger.

### Added

- **Per-tier coefficient-cache trim**: `trim_to(CoefficientCacheTier, bytes)`
  releases the oldest FIFO prefix of exactly one tier and reports its
  linearization-point charged-entry accounting in `CacheTrimReport`. It is a
  process-global single-owner lifecycle operation; it preserves the one-shot
  cache budget and makes no allocator/RSS release claim.

- **One-shot coefficient-cache budgets**: `CoefficientCacheBudgets`,
  `CoefficientCacheTier`, `configure_cache_budgets`, and `cache_budgets` let
  applications shrink independent process-local tier caps before first use.
  Zero retains no entry; reset preserves the selected policy.

- **Shared SU(N) product tier** (`cgc-gen`, issue #59): exact
  `directproduct` decompositions are retained once as sorted shared channels
  under an order-normalized irrep pair. The unchanged public API reconstructs
  its `BTreeMap`; Racah-private multiplicity and channel consumers use the
  shared value directly. The tier is bounded at 256 entries and a 128 KiB
  retained-charge backstop, sized from the checked-in collector and a
  downstream SU(3)+SU(4) Generic HomSpace/topology probe.
- **Generated-tier cache stats** (`cgc-gen`): `generated_cache_stats() ->
  GeneratedCacheStats` (`#[non_exhaustive]`, reusing `TierStats`) reports the
  five generated tiers (SU(N) product / CGC / F, B/C/D CGC / F) per-tier plus a
  field-wise `total()`. `GeneratedCacheStats` `bytes` fields are conservative
  retained charges of cache-owned entries, with container scaffolding,
  allocator/RSS costs, external clones, and returned values excluded.
  `GENERATED_CACHE_MAX_BYTES` (640 MiB + 128 KiB) is the documented aggregate
  retained-charge cap, tied to the per-tier caps by a `const` assertion.
  Two-layer cache story: base = `BASE_CACHE_MAX_BYTES`, generated =
  `GENERATED_CACHE_MAX_BYTES`, whole = the documented sum; no cross-feature
  constant. `reset()` clears the generated tiers alongside the base ones.
- **Generated authority fingerprints** (`cgc-gen`):
  `sun::sun_authority_fingerprint()` and `bcd::bcd_authority_fingerprint()`
  (`&'static [u8]`). Their contract is weaker than the exact SU(2) fingerprint —
  equal fingerprints identify the same convention, generation pipeline, and
  tolerance policy, but do not imply byte-identical values or independently prove
  numerical agreement (verification gates and oracles own that). Epochs are
  per-family and independent. Backend identity is excluded by design.
- **Backend structural-identity gate** (`cgc-gen`, D2): a test asserting the
  discrete/structural generation outputs are a function of the convention alone
  (stable across independent in-process runs), the single-backend reduction of
  the cross-backend gate.

## [0.1.0] - 2026-07-24

First tagged release of the v0 scope: the full representation-theory
coefficient set for SU(2), SU(N), SO(N), and Sp(2N), computed on demand with no
label ceiling.

### Added

- **Exact SU(2)** (default build, no features): 3j, 6j, Clebsch–Gordan, and
  F / R / Frobenius–Schur symbols in closed-form big-rational arithmetic with a
  single final rounding. Dependency-light (`num-bigint` / `num-rational` /
  `num-traits` only).
- **Generated SU(N)** (`cgc-gen` feature): the Gelfand–Tsetlin pipeline — CGC,
  F, and R with outer-multiplicity indices.
- **Generated SO(N) / Sp(2N)** (`cgc-gen` feature): the generator-bootstrap
  pipeline over the B/C/D Cartan series — CGC, F, and R.
- **Base SU(2) provider contract:**
  - `su2_authority_fingerprint()` — opaque bytes identifying the value-fixing
    convention set; compared by equality, changed only on a value-affecting
    breaking release.
  - Checked representation surface — `Su2Irrep` (with `dj` / `dim` / `dual` /
    `fusion`), `Su2Fusion`, `Su2Error` / `AdmissibilityViolation`, and the
    `wigner_3j_checked` / `wigner_6j_checked` / `clebsch_gordan_checked` /
    `su2_f_symbol_checked` / `su2_r_symbol_checked` functions. Additive over the
    infallible zero-convention functions; distinguishes `Ok(0)` (an admissible
    accidental zero) from `Err(NotAdmissible)` (a forbidden coupling).
  - Cache resource contract — `BASE_CACHE_MAX_BYTES` static partition over the
    three base tiers, `base_cache_stats()` / `BaseCacheStats` / `TierStats`
    per-tier statistics (entries, bytes, hits, misses, evictions), and
    single-owner `reset()`.
- **Self-check / oracle batteries**, shipped as public API and used as
  generation gates: CGC orthogonality, F-unitarity, R-orthogonality, and the
  pentagon / hexagon identities.

### Notes

- Not published to crates.io: the `cgc-gen` feature depends on the unpublished
  `tenferro-rs`, so a crates.io release is blocked upstream. The git dependency
  is the supported path.

### Versioning policy

Coefficient *values* are floating point, but the *computation* is exact:
combinatorial structure, discrete data (duals, signs, Frobenius–Schur phases),
and gauge fixing are deterministic. Any change that can alter a coefficient
value, its normalization, or its canonical gauge is a **breaking** change, so
consumers may key caches and persisted data on the crate version. Such a
change ships as a specification edit, a breaking entry in this file,
regenerated golden values and a semver-breaking release, in one pull request.

[Unreleased]: https://github.com/Ryo-wtnb11/fusion-symbols/compare/v0.15.1...HEAD
[0.15.1]: https://github.com/Ryo-wtnb11/fusion-symbols/compare/v0.15.0...v0.15.1
[0.15.0]: https://github.com/Ryo-wtnb11/fusion-symbols/compare/v0.14.0...v0.15.0
[0.14.0]: https://github.com/Ryo-wtnb11/fusion-symbols/compare/v0.13.0...v0.14.0
[0.13.0]: https://github.com/Ryo-wtnb11/fusion-symbols/compare/v0.12.2...v0.13.0
[0.12.2]: https://github.com/Ryo-wtnb11/fusion-symbols/compare/v0.12.1...v0.12.2
[0.12.1]: https://github.com/Ryo-wtnb11/fusion-symbols/compare/v0.12.0...v0.12.1
[0.12.0]: https://github.com/Ryo-wtnb11/fusion-symbols/compare/v0.11.0...v0.12.0
[0.11.0]: https://github.com/Ryo-wtnb11/fusion-symbols/compare/v0.10.0...v0.11.0
[0.10.0]: https://github.com/Ryo-wtnb11/fusion-symbols/compare/v0.9.2...v0.10.0
[0.9.2]: https://github.com/Ryo-wtnb11/fusion-symbols/compare/v0.9.1...v0.9.2
[0.9.1]: https://github.com/Ryo-wtnb11/fusion-symbols/compare/v0.9.0...v0.9.1
[0.9.0]: https://github.com/Ryo-wtnb11/fusion-symbols/compare/v0.8.1...v0.9.0
[0.8.1]: https://github.com/Ryo-wtnb11/fusion-symbols/compare/v0.8.0...v0.8.1
[0.8.0]: https://github.com/Ryo-wtnb11/fusion-symbols/compare/v0.7.0...v0.8.0
[0.7.0]: https://github.com/Ryo-wtnb11/fusion-symbols/compare/v0.6.0...v0.7.0
[0.6.0]: https://github.com/Ryo-wtnb11/fusion-symbols/compare/v0.5.1...v0.6.0
[0.5.1]: https://github.com/Ryo-wtnb11/fusion-symbols/compare/v0.5.0...v0.5.1
[0.5.0]: https://github.com/Ryo-wtnb11/fusion-symbols/compare/v0.4.1...v0.5.0
[0.4.1]: https://github.com/Ryo-wtnb11/fusion-symbols/compare/v0.4.0...v0.4.1
[0.4.0]: https://github.com/Ryo-wtnb11/fusion-symbols/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/Ryo-wtnb11/fusion-symbols/compare/v0.2.4...v0.3.0
[0.2.4]: https://github.com/Ryo-wtnb11/fusion-symbols/compare/v0.2.3...v0.2.4
[0.2.3]: https://github.com/Ryo-wtnb11/fusion-symbols/compare/v0.2.2...v0.2.3
[0.2.2]: https://github.com/Ryo-wtnb11/fusion-symbols/compare/v0.2.1...v0.2.2
[0.2.1]: https://github.com/Ryo-wtnb11/fusion-symbols/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/Ryo-wtnb11/fusion-symbols/compare/v0.1.1...v0.2.0
[0.1.1]: https://github.com/Ryo-wtnb11/fusion-symbols/releases/tag/v0.1.1
[0.1.0]: https://github.com/Ryo-wtnb11/fusion-symbols/releases/tag/v0.1.0
