# fusion-symbols

[![CI](https://github.com/Ryo-wtnb11/fusion-symbols/actions/workflows/ci.yml/badge.svg)](https://github.com/Ryo-wtnb11/fusion-symbols/actions/workflows/ci.yml)
[![crates.io](https://img.shields.io/crates/v/fusion-symbols.svg)](https://crates.io/crates/fusion-symbols)
[![docs.rs](https://img.shields.io/docsrs/fusion-symbols)](https://docs.rs/fusion-symbols)
[![coverage](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/Ryo-wtnb11/fusion-symbols/badges/badge.json)](https://github.com/Ryo-wtnb11/fusion-symbols/actions/workflows/coverage.yml)
[![codecov](https://codecov.io/gh/Ryo-wtnb11/fusion-symbols/graph/badge.svg)](https://codecov.io/gh/Ryo-wtnb11/fusion-symbols)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)

Fusion-category and representation data for symmetric tensors in Rust,
inspired by [TensorKitSectors.jl](https://github.com/QuantumKitHub/TensorKitSectors.jl):
labels, fusion multiplicities N, dimensions, duals, Frobenius–Schur data,
F/R/A/B symbols and Clebsch–Gordan coefficients (CGC). It is a standalone
mathematical provider; consumers own tensors and tensor operations.

Spin labels are written `lie::spin(1) / 2` for spin 1/2 and `spin(1)` for
spin 1; both are a `lie::HalfInt`. Run-time values go through the fallible
`HalfInt::new(num, den)`. CU(1) labels take that `HalfInt` through
`CU1Irrep::new(j, s)`; see the [label guide](docs/user-guide/labels.md).

Intentional differences from TensorKitSectors: categories are runtime values
with validated labels rather than types; higher-rank Lie coefficients are
generated on demand in a frozen, documented gauge; coefficient caches are
byte-bounded and application-owned; tables keep AnyonWiki's gauge. See
[differences from TensorKitSectors](docs/tensorkitsectors-differences.md).

## Supported families

| Family | Provider | Feature |
|---|---|---|
| Rank one: SU(2), SO(3), Spin(3), Sp(2), PSU(2); exact 6j-based F and exact CGC | `lie::LieGroup` | base |
| D₂ forms: Spin(4), SO(4), PSO(4) | `lie::LieGroup` | base |
| SU(N), SO(N), Spin(N), Sp(2r) of higher rank, and their central quotients | `lie::LieGroup` | `lie-generated` |
| G₂, F₄, E₆, E₇ and E₈, with exact coefficients | `lie::LieGroup` | `lie-generated` |
| U(1), tori Tᵗ, U(N), semisimple × torus products and quotients | `lie::LieGroup` | base when every simple factor is rank one or D₂ (such as U(2)); otherwise `lie-generated` |
| U(1) with `Copy` labels; CU(1) = O(2) | `lie::U1`, `lie::CU1` | base |
| Z_N, fermion parity | `finite::ZN`, `fermion::FermionParity` | base |
| SU(2)_k anyons in closed form, 1 ≤ k ≤ 30 (`f64` evaluation) | `anyon::SU2k` | base |
| Unitary multiplicity-free AnyonWiki categories (Fibonacci, Ising, …) | `table::TableCategory` | rank ≤ 4 (74) base; rank 5–7 (303 more) with `anyonwiki-unitary` |
| Deligne products of any of the above | `product::Product` | base |

CU(1) is the only disconnected group. Finite
non-abelian groups Rep(G) are not provided.

## Install

```toml
[dependencies]
fusion-symbols = "0.14"
```

| Feature | Default | Adds |
|---|---|---|
| `lie-generated` | yes | Higher-rank SU(N), SO(N), Spin(N), Sp(2r) and G₂, F₄, E₆, E₇, E₈ groups. A capability switch: every build compiles the same exact Cartan engine (serial entries; `lie::prefill` runs on the caller's execution token) |
| `anyonwiki-unitary` | no | 303 rank 5–7 table categories, data only |
| `disk-cache` | no | An opt-in SQLite file that serves generated CGC, F and R values (and Frobenius–Schur phases) to later processes: `cache::enable_disk_cache(path, max_bytes)`. Adds `rusqlite` with bundled SQLite, which needs a C compiler |

The required dependencies include Malachite 0.14 (`malachite-base`,
`malachite-nz`, `malachite-q`) for exact arithmetic beyond machine words, `num-traits`,
`num-complex`, `seize` and `threadteam` 0.7 (without its `parallel`
feature, so this crate starts no thread pool). Only `disk-cache` adds a
dependency.
Use `default-features = false` for the base build without higher-rank groups.

## Example

Build a group by name, make irreps from Dynkin labels and torus charges, and
query N and CGC (SU(3) needs the default `lie-generated` feature):

```rust
use fusion_symbols::category::{CgcBlock, FusionCategory, GroupRepresentations};
use fusion_symbols::lie::{GroupId, LieGroup};

let su3 = LieGroup::new(GroupId::su(3)?)?;
let eight = su3.irrep(&[1, 1])?; // adjoint, Dynkin labels (1,1)
assert_eq!(su3.nsymbol(&eight, &eight, &eight)?, 2);
let cgc = su3.cgc(&eight, &eight, &eight)?;
assert_eq!(cgc.dims(), [8, 8, 8, 2]); // [dim a, dim b, dim c, N]

let u2 = LieGroup::new(GroupId::u(2)?)?;
let fundamental = u2.irrep_with_charges(&[1], &[1])?; // SU(2) label 1, U(1) charge 1
assert_eq!(u2.dim(&fundamental), 2.0);
assert!(u2.irrep_with_charges(&[1], &[0]).is_err()); // charge must match the SU(2) label mod 2
Ok::<(), Box<dyn std::error::Error>>(())
```

Irreps are named by the Dynkin labels of their highest weight, in Bourbaki
numbering; [Dynkin labels](docs/user-guide/labels.md) explains them and lists
common irreps.

Exact SU(2) recoupling, available without default features. The SU(2)
Dynkin label is `2j`, so `[2]` means spin 1:

```rust
use fusion_symbols::category::{FusionCategory, SymbolBlock};
use fusion_symbols::lie::{GroupId, LieGroup};

let su2 = LieGroup::new(GroupId::su(2)?)?;
let one = su2.irrep(&[2])?;
// F^{111}_1[1, 1] = 3 · {1 1 1; 1 1 1} = 3/6
let f = su2.f_symbol(&one, &one, &one, &one, &one, &one)?;
assert!((f.get([0, 0, 0, 0]) - 0.5).abs() < 1e-15);
Ok::<(), Box<dyn std::error::Error>>(())
```

## Documentation

- [Getting started](docs/user-guide/getting-started.md): from install to
  your first fusion rule, F symbol and CGC, with checks against textbook values.
- [User guide](docs/user-guide/README.md): choosing a category, building
  groups, labels, symbols, CGC, products, tables, errors and caches.
- [Dynkin labels](docs/user-guide/labels.md): numbering, common irreps,
  dimensions, duals, global forms and U(N) charges.
- [API reference](https://docs.rs/fusion-symbols).
- [Design and contracts](docs/overview.md),
  [caches and reproducibility](docs/user-guide/resources.md).
- Frozen gauge specifications: [overview, SU(2) closed forms and products](docs/gauge.md),
  [simple Lie factors](docs/gauge_cartan.md).
- [Algorithm references](docs/references.md),
  [closed-form and table conventions](docs/references_categories.md).
- [Changelog](CHANGELOG.md), [contributor notes](docs/developer/README.md).

## Acknowledgments

fusion-symbols follows the conventions of
[TensorKitSectors.jl](https://github.com/QuantumKitHub/TensorKitSectors.jl)
and [TensorKit.jl](https://github.com/QuantumKitHub/TensorKit.jl). The `table`
data come from the [AnyonWiki](https://anyonwiki.org/) database
([`anyonwiki/AnyonWikiDatabase`](https://github.com/anyonwiki/AnyonWikiDatabase),
MIT). The Lie-group algorithms are ported from WignerSymbols.jl,
SUNRepresentations.jl and QSpace; see [`docs/references.md`](docs/references.md).

## Citation

**If you use fusion-symbols in research, please cite [TensorKit](https://github.com/QuantumKitHub/TensorKit.jl) and [TensorKitSectors.jl](https://github.com/QuantumKitHub/TensorKitSectors.jl).**

If you use fusion-symbols in academic work, please cite it
(machine-readable metadata in [`CITATION.cff`](CITATION.cff)):

```bibtex
@software{watanabe_fusion_symbols_2026,
  author  = {Watanabe, Ryo},
  title   = {{fusion-symbols}: fusion and recoupling symbols for symmetric tensors},
  year    = {2026},
  url     = {https://github.com/Ryo-wtnb11/fusion-symbols},
  license = {MIT OR Apache-2.0}
}
```

If you use the `table` categories, please also cite the sources the
AnyonWiki database asks for: G. Vercleyen, *On Low-Rank Multiplicity-Free
Fusion Categories*, [arXiv:2405.20075](https://arxiv.org/abs/2405.20075)
(published as [doi:10.1007/s00220-026-05705-2](https://doi.org/10.1007/s00220-026-05705-2)),
for fusion-category data, and G. Vercleyen and J. K. Slingerland, *On low rank
fusion rings*, J. Math. Phys. 64, 091703 (2023),
[doi:10.1063/5.0148848](https://doi.org/10.1063/5.0148848), for fusion-ring
data.

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or
[MIT license](LICENSE-MIT) at your option.

Malachite 0.14 is a required dependency licensed LGPL-3.0-only. This crate's own source remains MIT OR Apache-2.0.
