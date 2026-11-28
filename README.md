<h1 align="center">Vectorium</h1>
<p align="center">
    <img height="150" align="center" alt="" src="https://silviom97.github.io/assets/img/logos/vectorium.webp" />
</p>

<p align="center">
    <a href="https://arxiv.org/abs/2611.03927"><img src="https://badgen.net/static/arXiv/2611.03927/red" /></a>
</p>

<p align="center">
    <a href="https://pypi.org/project/vectorium/"><img src="https://badgen.net/pypi/v/vectorium" /></a>
    <a href="https://pepy.tech/projects/vectorium"><img src="https://static.pepy.tech/badge/vectorium" /></a>
    <a href="https://pepy.tech/projects/vectorium"><img src="https://static.pepy.tech/badge/vectorium/month" /></a>
    <a href="https://github.com/TusKANNy/vectorium/stargazers"><img src="https://badgen.net/github/stars/TusKANNy/vectorium" /></a>
    <a href="LICENSE"><img src="https://badgen.net/static/license/MIT/blue" /></a>
</p>
    <a href="LICENSE.md"><img src="https://badgen.net/static/license/MIT/blue" /></a>
</p>

Vectorium is the data layer for vector search in Rust: it stores, compresses and scores dense, sparse and
multivector (ColBERT-style, optional feature) embeddings behind one dataset/encoder interface. An index
written against it works with every encoding, from `f32` down to sub-bit codes, with no
dynamic dispatch on the hot path. It is the data layer of [kANNolo](https://github.com/TusKANNy/kannolo),
[Seismic](https://github.com/TusKANNy/seismic) and [TACHIOM](https://github.com/TusKANNy/tachiom).

- **11 encoders, one contract:** `f16`/`bf16`, fixed point, Product Quantization, RaBitQ, and compressed
  formats for learned sparse vectors. Switching encoders does not require any change in your index code.
- **Validated against the references:** our PQ matches Faiss's accuracy, and our RaBitQ scan is 1.4–2.4×
  faster than the authors' implementation.
- **Portable fast kernels:** plain Rust that the compiler vectorizes for AVX2, AVX-512 or NEON.

It also ships an exact `FlatIndex`, two clustering algorithms behind one interface (Lloyd's k-means and
mini-batch [e-means](#10-clustering-k-means-and-e-means)), and a CPU ground-truth tool.

Vectorium and kANNolo are described in our paper [*Modular and Efficient Approximate Nearest Neighbors Search with Vectorium and kANNolo*](https://arxiv.org/abs/2611.03927) ([citation](#citation)). To reproduce the results of our papers, see [papers_reproducibility](https://github.com/tusKANNy/papers_reproducibility).

## Cargo features

| Feature | What it enables | Default |
|---------|-----------------|:-------:|
| `multivec` | `DenseMultiVectorView/Owned`, `MultiVectorDataset`, and all multivec encoders (`PlainMultiVecQuantizer`, `MultiVecProductQuantizer`, `MultiVecTwoLevelProductQuantizer`) | No |
| `cli` | The `compute_groundtruth` binary | No |

### Building

This repository targets nightly Rust (`rust-toolchain.toml` pins it).

If you want to compile the **library only** (dense and sparse datasets, no multivec, no binary):
```bash
RUSTFLAGS="-C target-cpu=native" cargo build --release
```

If you want the **`compute_groundtruth` CLI binary** (dense and sparse):
```bash
RUSTFLAGS="-C target-cpu=native" cargo build --release --features cli
```

If you want **multivector support** in the library (adds `MultiVectorDataset`, all multivec encoders):
```bash
RUSTFLAGS="-C target-cpu=native" cargo build --release --features multivec
```

If you want **both** the CLI binary and multivector support:
```bash
RUSTFLAGS="-C target-cpu=native" cargo build --release --features "cli,multivec"
```

### Using as a dependency

If you only need dense and sparse datasets:
```toml
[dependencies]
vectorium = { git = "https://github.com/TusKANNy/vectorium.git" }
```

If you also need multivector support:
```toml
[dependencies]
vectorium = { git = "https://github.com/TusKANNy/vectorium.git", features = ["multivec"] }
```

## Command-line tool
Vectorium ships a binary `compute_groundtruth` (feature `cli`) under `src/bin/` to exhaustive top‑k for a set of queries, writes a TSV file.

After building with `--features cli`, you will find `compute_groundtruth` in `target/release/`. You can also run it directly via Cargo:

```bash
RUSTFLAGS="-C target-cpu=native" cargo run --release --features cli --bin compute_groundtruth -- --help
```


This tool computes exhaustive top‑k neighbors for each query and writes the results as a TSV file. It is designed for
research/benchmarking workflows where you need exact results (ground truth) to compare against an ANN
index. It parallelizes across queries using Rayon, which is typically the right granularity for CPU ground‑truth runs.

#### Inputs and formats

- `--dataset-type dense` (default): expects `.npy` inputs (dataset + queries). The reader loads `.npy` as `f32` and can
  optionally convert the *dataset* storage via `--value-type`.
- `--dataset-type sparse`: expects Seismic binary format inputs (dataset + queries) via `read_seismic_format`.

#### Output format

Each output line is:

```text
query_id<TAB>doc_id<TAB>rank<TAB>score
```

- `query_id`: 0‑based query index.
- `doc_id`: a `VectorId` (0‑based vector index in the dataset).
- `rank`: `1..=k`.
- `score`:
  - for `--distance euclidean`: squared Euclidean distance (smaller is better);
  - for `--distance dotproduct`: dot product score (larger is better).

#### Examples

Dense vectors stored in `.npy`, Euclidean, PQ:

```bash
RUSTFLAGS="-C target-cpu=native" cargo build --release --features cli
./target/release/compute_groundtruth \
  -i <path>/dataset.npy \
  -q <path>/queries.npy \
  -o sift_gt_l2.tsv \
  --dataset-type dense \
  --value-type f32 \
  --distance euclidean \
  --encoder pq \
  --pq-subspaces 8
```

Dense vectors stored in `.npy`, dot product, plain (no PQ):

```bash
RUSTFLAGS="-C target-cpu=native" cargo build --release --features cli
./target/release/compute_groundtruth \
  -i <path>/dataset.npy \
  -q <path>/queries.npy \
  -o sift_true_gt_ip.tsv \
  --dataset-type dense \
  --value-type f32 \
  --distance dotproduct \
  --encoder plain
```

Sparse dataset (Seismic binary), dot product, DotPacking8 compression with 8-bit values:

```bash
RUSTFLAGS="-C target-cpu=native" cargo build --release --features cli
./target/release/compute_groundtruth \
  -i <path>/dataset.seismic \
  -q <path>/queries.seismic \
  -o sparse_gt_ip.tsv \
  --dataset-type sparse \
  --component-type u16 \
  --value-type f32 \
  --distance dotproduct \
  --encoder dotpacking8 \
  --dotpacking8-values scalaru8
```

#### Parameters and common combinations

- `-i, --input-file <PATH>`: dataset path (`.npy` when `--dataset-type dense`, Seismic binary when `sparse`).
- `-q, --query-file <PATH>`: query path (same format as the dataset type).
- `-o, --output-path <PATH>`: output TSV path.
- `-k, --k <N>`: number of neighbors to output per query (default: 10).
- `-d, --distance <euclidean|dotproduct>`: scoring metric (default: `euclidean`).
- `-v, --value-type <f32|f16|bf16|fixedu8|fixedu16>`: dataset storage value type (default: `f32`).
  - Dense queries are always `f32`.
  - Sparse queries are always `f32` (dataset values may be quantized).
- `--dataset-type <dense|sparse>`: dataset format (default: `dense`).
- `--component-type <u16|u32>`: sparse component type (default: `u32`).
- `--encoder <plain|pq|rabitq|rabitq-ext|dotpacking8|blocked>`: encoder (default: `plain`).
  - `pq`: dense‑only, requires `--value-type f32`, and uses `--pq-subspaces`.
  - `rabitq` / `rabitq-ext`: dense‑only, require `--value-type f32` and a dataset dimension that is a multiple of 64. Both metrics are supported.
  - `dotpacking8`: sparse‑only, requires `--value-type f32` and `--distance dotproduct`; values are chosen with `--dotpacking8-values`.
  - `blocked`: sparse‑only, sparse vectors in blocks of 16 entries (jump_dot for short queries); values are chosen with `--blocked-values <f16|scalaru8|scalaru16>`; requires `--component-type u16`, `--value-type f32` and `--distance dotproduct`.
- `--dotpacking8-values <fixedu8|scalaru8|scalaru16|f16|scalar4bit>`: values stored by `dotpacking8` (with `--component-type u32`, only `scalaru8` and `scalaru16`, the bridged encoders).
- `--no-train`: `dotpacking8` with `fixedu8` or `f16` only; skips component reordering.
- `--groundtruth <PATH>`: reference TSV; recall@k of the computed results is reported.
- `--pq-subspaces <M>`: number of PQ subspaces (`0` auto‑selects a supported value that divides the dataset dimension).
  - Product Quantization splits vectors into `M` equal‑sized chunks, so `dim % M == 0` is required.
  - Supported values are currently `{128, 96, 64, 32, 16, 8, 4}`.
- `--rabitq-query-bits <N>`: query bits for `--encoder rabitq` (`1..=8`, default `1`). Documents are always 1 bit; `rabitq-ext` scores an unquantized query and ignores this.
- `--rabitq-total-bits <N>`: document bits for `--encoder rabitq-ext` (`2`, `4` or `8`, default `4`).
- `--rabitq-seed <N>`: seed for the random orthogonal rotation (default: `42`).
- `--rabitq-rotate <true|false>`: apply the rotation (default: `true`).
- `--rabitq-faster-quant <true|false>`: for `rabitq-ext`, estimate the rescale factor once at train time rather than searching per vector (default: `true`).

Since these encoders are lossy, the output is what that encoder retrieves rather than exact
neighbours — use `--encoder plain --value-type f32` for true ground truth, and the lossy encoders to
measure how far a compression scheme falls short of it.


## Rust library

The library is organized around two core concepts:

1. A `Dataset` owns encoded vectors and an encoder.
2. A `VectorEncoder` defines the encoded representation and how to evaluate distances via a `QueryEvaluator`.

Indexes typically store a dataset plus extra search structures. During search they repeatedly need distances between a
query and *candidate vectors* inside the dataset. Vectorium is designed to make that path explicit and efficient: you can
build a query evaluator once, then score many candidate vectors without decoding them first.

### 1) Dense datasets (growable and immutable)

```rust
use vectorium::{Dataset, DenseDataset, DenseVectorView, DotProduct, DatasetGrowable, PlainDenseDatasetGrowable, PlainDenseQuantizer};

let encoder = PlainDenseQuantizer::<f32, DotProduct>::new(3);
let mut dataset = PlainDenseDatasetGrowable::new(encoder);

dataset.push(DenseVectorView::new(&[1.0, 0.0, 2.0]));
dataset.push(DenseVectorView::new(&[0.5, 1.5, 0.0]));

let frozen: DenseDataset<_> = dataset.into();
assert_eq!(frozen.len(), 2);
assert_eq!(frozen.get(0).values(), &[1.0, 0.0, 2.0]);
```

### 2) Sparse datasets (component/value pairs)

```rust
use vectorium::{Dataset, DotProduct, DatasetGrowable, PlainSparseDataset, PlainSparseDatasetGrowable, PlainSparseQuantizer, SparseVectorView};

let encoder = PlainSparseQuantizer::<u16, f32, DotProduct>::new(5, 5);
let mut dataset = PlainSparseDatasetGrowable::new(encoder);

dataset.push(SparseVectorView::new(&[1_u16, 3], &[1.0, 2.0]));
dataset.push(SparseVectorView::new(&[0_u16, 4], &[0.5, 3.5]));

let frozen: PlainSparseDataset<u16, f32, DotProduct> = dataset.into();
assert_eq!(frozen.len(), 2);
assert_eq!(frozen.get(0).components(), &[1_u16, 3]);
```

### 3) Choosing a sparse representation

Every sparse representation is built from a plain sparse dataset with `ConvertFrom` (or `.into()` for the packed ones).
Representations with trained parameters (ScalarU8/ScalarU16 steps, DotPacking8 component order) train on the input inside the
conversion; the input is read in place, never copied.

```rust
use vectorium::dataset::ConvertFrom;
use vectorium::{
    BlockedSparseScalarU8Dataset, Dataset, DatasetGrowable, DotPacking8U16ScalarU8Dataset, DotProduct, PlainSparseDataset,
    PlainSparseDatasetGrowable, PlainSparseQuantizer, ScalarU16SparseDataset, SparseVectorView,
};

let mut growable = PlainSparseDatasetGrowable::new(PlainSparseQuantizer::<u16, f32, DotProduct>::new(100, 100));
growable.push(SparseVectorView::new(&[1_u16, 7, 42], &[0.5, 1.25, 3.0]));
growable.push(SparseVectorView::new(&[7_u16, 9], &[2.0, 0.75]));
let plain: PlainSparseDataset<u16, f32, DotProduct> = growable.into();

// Plain sparse layout, 16-bit codes with one trained step per component.
let scalar16 = ScalarU16SparseDataset::<u16, DotProduct>::convert_from(plain.clone(), ());
// DotPacking8: gap-compressed components, 8-bit codes, trained component order.
let packed: DotPacking8U16ScalarU8Dataset = plain.clone().into();
// Blocked: uncompressed 16-entry blocks, 8-bit codes (48-byte blocks), jump_dot for short queries.
let blocked: BlockedSparseScalarU8Dataset = plain.into();
assert_eq!((scalar16.len(), packed.len(), blocked.len()), (2, 2, 2));
```

**Sparse datasets and compressors.** All of them score a sparse `f32` query without decoding the stored vectors.

- **Plain sparse** (`SparseDataset<E>`, e.g. `PlainSparseDataset`, `ScalarSparseDataset`, `ScalarU8SparseDataset`,
  `ScalarU16SparseDataset`): offsets, components and values stored as plain arrays. Components can be `u16` or `u32`;
  supports dot product and squared Euclidean distance. Values: `f32`, `f16`, `bf16`, `FixedU8Q`, `FixedU16Q`
  (`ScalarSparseDataset<C, f32, V, D>`), ScalarU8, ScalarU16. The most flexible format and the baseline for all the others.
- **DotPacking8** (`DotPacking8U16*Dataset`, `BridgedDotPacking8U32*Dataset`): components are reordered by decreasing
  frequency and stored as gaps packed in SIMD blocks of 8, followed by the values. The most compact format; dot product only.
  Values: `u16` components with `FixedU8Q`, ScalarU8, ScalarU16, `f16` or Scalar4Bit; `u32` components with ScalarU8 or
  ScalarU16.
  The `DotPacking8U16*` encoders need component ids that fit in `u16`; the Bridged `u32` encoders
  (`BridgedDotPacking8U32ScalarU8Dataset`, `BridgedDotPacking8U32ScalarU16Dataset`) **must be used when the number of
  components exceeds 65,536**: they insert zero-valued "bridge" entries so that every gap fits in 16 bits.
- **Blocked** (`BlockedSparseDataset`, `BlockedSparseScalarU8Dataset`, `BlockedSparseScalarU16Dataset`): uncompressed blocks of
  16 `(component, value)` pairs (64-byte blocks for `f16` and ScalarU16, 48-byte for ScalarU8); dot product only. Queries with fewer than `SPARSE_QUERY_THRESHOLD` (33) components are scored
  with **jump_dot**, which skips every block whose last component is smaller than the current query component and matches the
  rest with AVX2; longer queries are densified. Use it **when queries have few non-zero components** (short queries) and the
  number of components fits in `u16` (at most 65,536). On x86_64 it requires AVX2/F16C/FMA (not checked at run time); other targets use a portable-SIMD path (NEON on aarch64).

**Value types.**

- **`f32`**: exact; twice the memory of the 16-bit types.
- **`f16`**: no training; recall is usually on par with `f32`. The safe default when 16 bits per value are affordable.
- **`bf16`**: no training; fewer mantissa bits than `f16`, so lower recall.
- **Fixed-point, `FixedU8Q` / `FixedU16Q`**: one global step (1/64 and 1/8192), no training and no per-component state.
  **Prefer them when their recall loss is acceptable.** They saturate near 3.98 (`FixedU8Q`) and 8 (`FixedU16Q`): larger
  values are clipped.
- **Per-component scalar, ScalarU8 / ScalarU16** (and Scalar4Bit in DotPacking8): each component gets its own step
  (its maximum over the training data divided by 255, 65,535 or 15), trained on the data inside the conversion. They **may
  improve recall** over the fixed-point types of the same size, since every component uses its whole code range, but they need
  a table of `dim` `f32` steps that is kept in memory and read while scoring: **with many components this table can become a
  problem** (memory and cache misses).

### 4) Distance computation with a query evaluator (index-style)

The typical pattern for an index is: build the evaluator once, then score many candidates.

```rust
use vectorium::{Dataset, DatasetGrowable, DenseDataset, DenseVectorView, DotProduct, PlainDenseDatasetGrowable, PlainDenseQuantizer, QueryEvaluator, VectorEncoder, VectorId};

let encoder = PlainDenseQuantizer::<f32, DotProduct>::new(3);
let mut growable = PlainDenseDatasetGrowable::new(encoder);
growable.push(DenseVectorView::new(&[1.0, 0.0, 2.0]));
growable.push(DenseVectorView::new(&[0.5, 1.5, 0.0]));
let dataset: DenseDataset<_> = growable.into();

let query = DenseVectorView::new(&[0.2, 0.1, 0.7]);
// The second argument is the encoder's query parameters; this encoder has none, so `()`.
let evaluator = dataset.encoder().query_evaluator(query, &());

let candidate: VectorId = 0;
let score = evaluator.compute_distance(dataset.get(candidate));
let _ = score;
```

### 5) Exhaustive search (top‑k baseline)

`FlatIndex` wraps any dataset and searches it exhaustively. It is the brute-force implementation
of the `Index` trait, provides an exhaustive top‑k baseline:

```rust
use vectorium::{DatasetGrowable, DenseDataset, DenseVectorView, DotProduct, FlatIndex, Index, PlainDenseDatasetGrowable, PlainDenseQuantizer};

let encoder = PlainDenseQuantizer::<f32, DotProduct>::new(3);
let mut growable = PlainDenseDatasetGrowable::new(encoder);
growable.push(DenseVectorView::new(&[1.0, 0.0, 2.0]));
growable.push(DenseVectorView::new(&[0.5, 1.5, 0.0]));
let dataset: DenseDataset<_> = growable.into();

let query = DenseVectorView::new(&[0.2, 0.1, 0.7]);
let top2 = FlatIndex::from(&dataset).search(query, 2, &());
assert_eq!(top2.len(), 2);
```

### 6) Parallel ground-truth computation in Rust (query-level parallelism)

The easiest way to use multiple CPU cores is to parallelize across queries. This is the strategy used by
`compute_groundtruth`.

```rust
use rayon::prelude::*;
use vectorium::{DatasetGrowable, DenseVectorView, DotProduct, FlatIndex, Index, PlainDenseDatasetGrowable, PlainDenseQuantizer};

let encoder = PlainDenseQuantizer::<f32, DotProduct>::new(3);
let mut growable = PlainDenseDatasetGrowable::new(encoder);
growable.push(DenseVectorView::new(&[1.0, 0.0, 2.0]));
growable.push(DenseVectorView::new(&[0.5, 1.5, 0.0]));

let queries = vec![vec![0.2_f32, 0.1, 0.7], vec![1.0_f32, 0.0, 0.0]];
let results: Vec<_> = queries
    .par_iter()
    .map(|q| FlatIndex::from(&growable).search(DenseVectorView::new(q.as_slice()), 1, &()))
    .collect();

assert_eq!(results.len(), 2);
```

### 7) Multivector datasets (requires `multivec` feature)

Multivector datasets store variable-length sequences of token vectors — the representation used by late-interaction models such as ColBERT.
Enable the feature in your `Cargo.toml` first (see [Cargo features](#cargo-features)).

```rust
# #[cfg(feature = "multivec")]
# {
use vectorium::{
    Dataset, DatasetGrowable, DenseMultiVectorView, MultiVectorDataset,
    MultiVectorDatasetGrowable, PlainMultiVecQuantizer,
};

// Each document is a sequence of token vectors.  Here dim=2 and each doc has 2 tokens.
let encoder = PlainMultiVecQuantizer::<f32>::new(2);
let mut dataset = MultiVectorDatasetGrowable::new(encoder);

// Doc 0: two tokens [1.0, 0.0] and [0.0, 1.0]
dataset.push(DenseMultiVectorView::new(&[1.0_f32, 0.0, 0.0, 1.0], 2));
// Doc 1: two tokens [0.5, 0.5] and [1.0, 1.0]
dataset.push(DenseMultiVectorView::new(&[0.5_f32, 0.5, 1.0, 1.0], 2));

let frozen: MultiVectorDataset<_> = dataset.into();
assert_eq!(frozen.len(), 2);
# }
```

### 8) Range-based access and prefetch

Datasets expose `range_from_id`/`id_from_range` so callers can keep lightweight handles to the underlying storage ranges.
This is mainly useful for sparse/packed layouts, where range lookups can be a cache miss and prefetching can help.

```rust
use vectorium::{Dataset, DatasetGrowable, DenseDataset, DenseVectorView, DotProduct, PlainDenseDatasetGrowable, PlainDenseQuantizer};

let encoder = PlainDenseQuantizer::<f32, DotProduct>::new(3);
let mut growable = PlainDenseDatasetGrowable::new(encoder);
growable.push(DenseVectorView::new(&[1.0, 0.0, 2.0]));
let dataset: DenseDataset<_> = growable.into();

let id = 0;
let range = dataset.range_from_id(id);
dataset.prefetch_with_range(range.clone(), 256); // prefetch at most 256 bytes
let view = dataset.get_with_range(range);
assert_eq!(view.values(), &[1.0, 0.0, 2.0]);
```

### 9) Encoders: choosing a compression scheme

Every encoder implements the same `VectorEncoder`/`QueryEvaluator` contract, so datasets, `FlatIndex`
and any index built on top behave identically whichever one you pick — only the evaluator changes.
What differs is footprint and accuracy.

| Encoder | Layout | Stored as | Metric | Bytes / vector | Built with |
|---|---|---|---|---|---|
| `PlainDenseQuantizer` | dense | `f32` | ℓ₂ / IP | `4d` | `push` |
| `ScalarDenseQuantizer` | dense | `f16` / `bf16` / `FixedU8Q` / `FixedU16Q` | ℓ₂ / IP | `2d` / `2d` / `d` / `2d` | `convert_into(())` |
| `ProductQuantizer<M, D>` | dense | `M` × `u8` codes | ℓ₂ / IP | `M` | `convert_into(())` |
| `RabitqQuantizer<D>` | dense | 1 bit/comp + metadata | ℓ₂ / IP | `d/8 + 8` | `convert_into(config)` |
| `RabitqExtQuantizer<D>` | dense | `total_bits`/comp + metadata | ℓ₂ / IP | `total_bits·d/8 + 8` | `convert_into(config)` |
| `PlainSparseQuantizer` | sparse | `f32` / `f16` | IP | varies with nnz | `push` |
| `ScalarU8SparseQuantizer` / `ScalarU16SparseQuantizer` | sparse | `u8` / `u16` codes, one step per component | ℓ₂ / IP | varies with nnz | `convert_into(())` |
| `DotPacking8Encoder<C, V>` (`DotPacking8U16*`, `BridgedDotPacking8U32*`) | packed sparse | gap-coded components + values | IP | varies with nnz | `convert_into(())` |
| `BlockedSparseEncoder<V>` | packed sparse | blocks of 16 `(u16, value)` pairs | IP | varies with nnz | `convert_into(())` |

(The multi-vector encoders behind the `multivec` feature are covered in section 7. Section 3 explains how to choose among the sparse ones.)

**One construction pattern, for every encoder.** Every encoded dataset is built by converting an
existing one — `plain.convert_into(config)` — which learns whatever else it needs (PQ's codebooks,
a scalar range, RaBitQ's means and rotation) from the source data. You never have to look up how a
particular encoder is constructed: it is always this call, and what changes is only the associated
`Config` it asks for. Some encoders take a real config (`RabitqConfig`, `RabitqExtConfig`); the
rest take `()`, written out as `convert_into(())`. This is how `Index::search(query, k, &params)`
already treats search parameters — one entry point, and `()` is a configuration rather than the
absence of one.

Passing the config explicitly is the point for the configured encoders: `query_bits` and
`total_bits` *are* the footprint/accuracy dial, so a build site that silently defaulted them would
hide the decision that matters most. `RabitqConfig::default()` is still one expression away.

#### Empty config: convert an existing dataset

```rust
use vectorium::dataset::ConvertInto;
use vectorium::{
    Dataset, DatasetGrowable, DenseDataset, DenseVectorView, DotProduct, FlatIndex, Index,
    PlainDenseDataset, PlainDenseDatasetGrowable, PlainDenseQuantizer, ProductQuantizer,
    VectorEncoder,
};

let d = 64;
let mut growable = PlainDenseDatasetGrowable::new(PlainDenseQuantizer::<f32, DotProduct>::new(d));
for i in 0..512usize {
    let mut v = vec![-1.0f32; d];
    v[..(i % d)].fill(1.0);
    growable.push(DenseVectorView::new(&v));
}
let plain: PlainDenseDataset<f32, DotProduct> = growable.into();

// 8 subspaces, one u8 code each: 8 bytes/vector instead of 256. Requires d % M == 0.
// `plain` is borrowed, not consumed, so it is still usable afterwards.
let pq: DenseDataset<ProductQuantizer<8, DotProduct>> = (&plain).convert_into(());
assert_eq!(pq.encoder().output_dim(), 8);

let mut query = vec![-1.0f32; d];
query[..56].fill(1.0);
let top1 = FlatIndex::from(&pq).search(DenseVectorView::new(&query), 1, &());
assert_eq!(top1.len(), 1);
```

The same `convert_into(())` call builds an `f16` dataset (`ScalarDenseDataset<f32, f16, D>`) or, for
sparse data, a DotPacking8 or Blocked one.

#### Configured: RaBitQ and Extended RaBitQ

`RabitqQuantizer` stores 1 bit per component: it subtracts the per-component means, applies a seeded
random orthogonal rotation, and keeps the sign of each rotated residual, packed 64 bits per `u64`.
Two per-document floats (the residual norm and the code/residual cosine) turn the raw sign agreement
into an *unbiased distance estimate*, which is what separates it from a plain sign code.
`RabitqExtQuantizer` generalizes this to `total_bits ∈ {2, 4, 8}` bits per component (1 sign bit plus
`total_bits - 1` magnitude bits), making `total_bits` the footprint/accuracy dial; `total_bits = 1`
is rejected rather than duplicating the 1-bit encoder. **Both require `dim % 64 == 0`** (asserted in
`train`; there is no bit-padding).

The metric is a type parameter — `RabitqDenseDataset` for inner product,
`RabitqDenseDatasetSquaredEuclidean` for Euclidean (and likewise for `RabitqExt…`). Document codes
are **identical** either way, so the metric is a free choice at build time.

```rust
use vectorium::dataset::ConvertInto;
use vectorium::{
    Dataset, DatasetGrowable, DenseVectorView, DotProduct, FlatIndex, Index, PlainDenseDataset,
    PlainDenseDatasetGrowable, PlainDenseQuantizer, RabitqConfig, RabitqDenseDataset,
    RabitqExtConfig, RabitqExtDenseDataset, RabitqQueryParams, VectorEncoder,
};

let d = 64;
let mut growable = PlainDenseDatasetGrowable::new(PlainDenseQuantizer::<f32, DotProduct>::new(d));
for ones in [8usize, 24, 56] {
    let mut v = vec![-1.0f32; d];
    v[..ones].fill(1.0);
    growable.push(DenseVectorView::new(&v));
}
let plain: PlainDenseDataset<f32, DotProduct> = growable.into();

let mut query = vec![-1.0f32; d];
query[..56].fill(1.0);

// 1 bit per component. Documents are always 1 bit; `query_bits` scalar-quantizes the *query*
// only, so it is a search parameter rather than part of the stored index.
let rabitq: RabitqDenseDataset = (&plain).convert_into(RabitqConfig::default());
assert_eq!(rabitq.encoder().output_dim(), d / 64 + 1); // code words + 1 metadata word
let params = RabitqQueryParams::new(4);
let top1 = FlatIndex::from(&rabitq).search(DenseVectorView::new(&query), 1, &params);
assert_eq!(top1[0].vector, 2);

// 4 bits per component. `faster_quant` (the default) estimates the rescale factor once at train
// time instead of searching per vector — far faster to encode, for a marginal accuracy cost.
let config = RabitqExtConfig { total_bits: 4, ..RabitqExtConfig::default() };
let ext: RabitqExtDenseDataset = (&plain).convert_into(config);
assert_eq!(ext.encoder().output_dim(), 4 * (d / 64) + 1);
let top1 = FlatIndex::from(&ext).search(DenseVectorView::new(&query), 1, &());
assert_eq!(top1[0].vector, 2);
```

Two things worth knowing. `query_bits` is query-side state: pass a
different `RabitqQueryParams` to `search` to change it, on a loaded dataset, with no re-encoding and
no mutation of the encoder, one index serves every setting. And the extended encoder stores
codes **component-major** at those three byte-aligned widths, scoring against an **unquantized**
query: one widen plus one fused multiply-add per 16 components, with no query-side error term and
no `query_bits` dial. The intermediate widths
(3, 5, 6, 7, 9) are not supported — a space-exact code would have to be split into aligned parts,
which costs throughput without buying a useful accuracy/footprint point.


### 10) Clustering: k-means with Lloyd or e-means

`KMeans` clusters any dense or sparse dataset, writes centroids into a growable dataset whose encoder
fixes their precision and the clustering metric, and accepts per-vector weights and a `refine` hook
(e.g. `sparse_centroid_pruning`). How the centroids are fitted is its `Solver`:
- `Solver::Lloyd` (the default): Lloyd's algorithm.
- `Solver::EMeans` (`EMeansParams`): e-means, mini-batch k-means with an exponential moving
  average, ported from [faiss `contrib/e_means`](https://github.com/facebookresearch/faiss/tree/main/contrib/e_means).

Training runs for a budget of epochs, set with `KMeansBuilder::epochs` for either solver; an epoch
assigns every training vector once, and costs about the same for both solvers. Lloyd's updates the
centroids once per epoch, e-means once per mini-batch. Unset, the budget is the solver's default:
10 epochs for Lloyd and 2 for e-means (faiss's e-means defaults to 5; 2 already matches or beats
Lloyd at 10 in our benchmarks). E-means accepts fractional budgets and picks the mini-batch size and
step size from fitted scaling laws, so it needs no tuning; see Bessa et al., [*e-means:
outperforming k-means (in one-tenth the epochs)*](https://arxiv.org/abs/2611.09501)
([citation](#citation)). `KMeansBuilder::n_redo` restarts either solver from new initial centroids
and keeps the best.

```rust
use vectorium::{
    Dataset, EMeansParams, FlatIndex, IndexRefresh, KMeansBuilder, PlainDenseDataset,
    PlainDenseDatasetGrowable, PlainDenseQuantizer, Solver, SquaredEuclideanDistance,
};

type Data = PlainDenseDataset<f32, SquaredEuclideanDistance>;
type Centroids = PlainDenseDatasetGrowable<f32, SquaredEuclideanDistance>;

let (n, d, k) = (2_000, 8, 16);
let values: Vec<f32> = (0..n * d).map(|i| ((i * 7919) % 1000) as f32 / 100.0).collect();
let data = Data::from_raw(values.into_boxed_slice(), n, PlainDenseQuantizer::new(d));

// Flat (exhaustive) assignment; the centroid encoder fixes precision and metric.
let lloyd = KMeansBuilder::new().epochs(10.0).seed(Some(42)).build();
let centroids: Centroids = lloyd.train(&data, k, None, PlainDenseQuantizer::new(d));
assert_eq!(centroids.len(), k);

let emeans = KMeansBuilder::new()
    .solver(Solver::EMeans(EMeansParams::default()))
    .epochs(2.0)
    .seed(Some(42))
    .build();
let _: Centroids = emeans.train(&data, k, None, PlainDenseQuantizer::new(d));

// Assignment through an index over the centroids (an HNSW or IVF when k is large). By default the
// index is rebuilt for every update; `IndexRefresh` sets a longer cadence, trading accuracy for fewer refreshes.
let emeans = KMeansBuilder::new()
    .solver(Solver::EMeans(EMeansParams::default()))
    .seed(Some(42))
    .index_refresh(IndexRefresh::every_updates(4))
    .build();
let _: Centroids = emeans.train_with_index(&data, k, None, PlainDenseQuantizer::new(d), FlatIndex::from, &());
```

Product quantizers take a `KMeans` too, with either solver: `ProductQuantizer::train_with_kmeans(&data, &emeans)`.


## Design notes

- **Type safety by construction:** datasets are sealed and are tied to a specific encoder type, so mixing dense/sparse/packed
  representations is prevented at compile time.
- **Evaluator-driven search:** encoders build a `QueryEvaluator` from the query once; the evaluator can then score many dataset
  vectors. This matches how most ANN indexes are structured internally.
- **Distance ordering:** distances implement `Ord`. `DotProduct` uses reversed ordering (larger is better), while
  `SquaredEuclideanDistance` uses the natural ordering (smaller is better). Distance values must not be NaN.
- **Range-based access:** `range_from_id`/`get_with_range` and `prefetch_with_range` are meant for index implementations that keep
  storage ranges around (especially for sparse/packed datasets) and want predictable, low-overhead access.

## Bibliography

1. Silvio Martinico, Franco Maria Nardini, Cosimo Rulli, Rossano Venturini. "*Modular and Efficient Approximate Nearest Neighbors Search with Vectorium and kANNolo*". Elsevier Information Systems (submitted).

Vectorium (submitted to *Information Systems*).
```bibtex
@misc{martinico2026modularefficientapproximatenearest,
      title={Modular and Efficient Approximate Nearest Neighbors Search with Vectorium and kANNolo},
      author={Silvio Martinico and Franco Maria Nardini and Cosimo Rulli and Rossano Venturini},
      year={2026},
      eprint={2611.03927},
      archivePrefix={arXiv},
      primaryClass={cs.IR},
      url={https://arxiv.org/abs/2611.03927},
}
```

e-means solver by META.
```bibtex
@misc{bessa2026emeans,
  title  = {{e-means}: outperforming {k-means} (in one-tenth the epochs)},
  author = {Bessa, Swann and Mazar{\'e}, Pierre-Emmanuel and Szilvasy, Gergely and
            Touvron, Hugo and Picard, David and Douze, Matthijs and J{\'e}gou, Herv{\'e}},
  year   = {2026},
  note   = {Preprint},
  url    = {https://arxiv.org/abs/2611.09501}
}
```

## Citation License
The source code in this repository is subject to the following citation license: **By downloading and using this software, you agree to cite the papers listed in the Bibliography section above in any kind of material you produce where it was used to conduct a search or experimentation, whether it be a research paper, dissertation, article, poster, presentation, or documentation. By using this software, you have agreed to the citation license**.

## License

This software is released under the **MIT License** (see [LICENSE](LICENSE)).

`src/clustering/emeans.rs` is a port of the e-means implementation in
[faiss `contrib/e_means`](https://github.com/facebookresearch/faiss/tree/main/contrib/e_means),
Copyright (c) Meta Platforms, Inc. and affiliates, also MIT-licensed.
