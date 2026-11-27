//! Scalar dense quantizers that simply rescale floats between numeric types.
//! These modules back the dense datasets and keep distances in `f32` for accurate queries.
use serde::{Deserialize, Serialize};
use std::marker::PhantomData;

use crate::core::distances::{
    Distance, DotProduct, SquaredEuclideanDistance, dot_product_dense_batch6_unchecked,
    dot_product_dense_unchecked, squared_euclidean_distance_dense_batch6_unchecked,
    squared_euclidean_distance_dense_unchecked,
};
use crate::core::vector::DenseVectorView;
use crate::core::vector_encoder::{
    DenseVectorEncoder, DenseVectorOwned, QueryEvaluator, VectorEncoder,
    compute_distances_many_naive, nearest_many_naive,
};
use faer::Parallelism;
use faer::linalg::matmul::matmul;
use faer::mat;
use crate::utils::numeric_markers::ToF32Fast;
use crate::{Float, FromF32, SpaceUsage, ValueType};

/// Marker trait for distance types supported by scalar dense quantizers.
/// Provides computation methods specific to dense vectors.
pub trait ScalarDenseSupportedDistance: Distance {
    /// Compute the distance between a query and one stored dense vector.
    fn compute_dense<Q: ValueType, V: ValueType>(
        query: DenseVectorView<'_, Q>,
        vector: DenseVectorView<'_, V>,
    ) -> Self;

    /// Compute the distance between a query and six stored dense vectors in a single pass.
    ///
    /// Default falls back to six independent `compute_dense` calls. Override for a single-pass
    /// kernel with 6 independent accumulators (better ILP and cache reuse).
    fn compute_dense_batch6<Q: ValueType, V: ValueType>(
        query: DenseVectorView<'_, Q>,
        vectors: [DenseVectorView<'_, V>; 6],
    ) -> [Self; 6] {
        vectors.map(|v| Self::compute_dense(query, v))
    }

    /// The distance between `q` and `v` from their inner product and squared norms, as used by
    /// the matrix-product kernels of [`VectorEncoder::compute_distances_many`] and
    /// [`VectorEncoder::nearest_many`].
    fn from_dot_and_norms(dot: f32, q_norm2: f32, v_norm2: f32) -> Self;
}

impl ScalarDenseSupportedDistance for SquaredEuclideanDistance {
    #[inline]
    fn compute_dense<Q: ValueType, V: ValueType>(
        query: DenseVectorView<'_, Q>,
        vector: DenseVectorView<'_, V>,
    ) -> Self {
        unsafe { squared_euclidean_distance_dense_unchecked(query, vector) }
    }

    #[inline]
    fn compute_dense_batch6<Q: ValueType, V: ValueType>(
        query: DenseVectorView<'_, Q>,
        vectors: [DenseVectorView<'_, V>; 6],
    ) -> [Self; 6] {
        unsafe { squared_euclidean_distance_dense_batch6_unchecked(query, vectors) }
    }

    /// `||q||^2 - 2<q,v> + ||v||^2`. The expansion cancels when the distance is small relative
    /// to the norms; the negative values it can produce are clamped to 0.
    #[inline(always)]
    fn from_dot_and_norms(dot: f32, q_norm2: f32, v_norm2: f32) -> Self {
        Self::from((q_norm2 + v_norm2 - 2.0 * dot).max(0.0))
    }
}

impl ScalarDenseSupportedDistance for DotProduct {
    #[inline]
    fn compute_dense<Q: ValueType, V: ValueType>(
        query: DenseVectorView<'_, Q>,
        vector: DenseVectorView<'_, V>,
    ) -> Self {
        unsafe { dot_product_dense_unchecked(query, vector) }
    }

    #[inline]
    fn compute_dense_batch6<Q: ValueType, V: ValueType>(
        query: DenseVectorView<'_, Q>,
        vectors: [DenseVectorView<'_, V>; 6],
    ) -> [Self; 6] {
        unsafe { dot_product_dense_batch6_unchecked(query, vectors) }
    }

    #[inline(always)]
    fn from_dot_and_norms(dot: f32, _q_norm2: f32, _v_norm2: f32) -> Self {
        Self::from(dot)
    }
}

/// A scalar quantizer that casts each component from `In` to `Out`.
/// The quantizer stores `d` to keep the input/output dimensionality in sync.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScalarDenseQuantizer<In, Out, D> {
    d: usize,
    _phantom: PhantomData<(In, Out, D)>,
}

pub type ScalarDenseQuantizerSame<V, D> = ScalarDenseQuantizer<V, V, D>;
pub type PlainDenseQuantizer<V, D> = ScalarDenseQuantizer<V, V, D>;
pub type PlainDenseQuantizerSquaredEuclidean<V> = PlainDenseQuantizer<V, SquaredEuclideanDistance>;
pub type PlainDenseQuantizerDotProduct<V> = PlainDenseQuantizer<V, DotProduct>;
pub type ScalarDenseQuantizerSquaredEuclidean<V> =
    ScalarDenseQuantizer<V, V, SquaredEuclideanDistance>;
pub type ScalarDenseQuantizerDotProduct<V> = ScalarDenseQuantizer<V, V, DotProduct>;

impl<In, Out, D> ScalarDenseQuantizer<In, Out, D> {
    /// Build a quantizer that keeps the input and output dimensionality equal.
    #[inline]
    pub fn new(d: usize) -> Self {
        Self {
            d,
            _phantom: PhantomData,
        }
    }
}

impl<In, Out, D> DenseVectorEncoder for ScalarDenseQuantizer<In, Out, D>
where
    In: ValueType + Float,
    Out: ValueType + Float + FromF32,
    D: ScalarDenseSupportedDistance,
{
    type InputValueType = In;
    type OutputValueType = Out;

    /// Decode any encoded vector into `DenseVectorOwned<f32>` by converting each element to `f32`.
    #[inline]
    fn decode_vector<'a>(
        &self,
        encoded: DenseVectorView<'a, Self::OutputValueType>,
    ) -> DenseVectorOwned<f32> {
        let values = encoded.values().iter().map(|&v| v.to_f32_fast()).collect();
        DenseVectorOwned::new(values)
    }

    #[inline]
    fn decode_into<'a>(
        &self,
        encoded: DenseVectorView<'a, Self::OutputValueType>,
        out: &mut [f32],
    ) {
        for (o, &v) in out.iter_mut().zip(encoded.values()) {
            *o = v.to_f32_fast();
        }
    }

    /// Encode the input view into an existing buffer to avoid temporary allocations.
    #[inline]
    fn push_encoded<'a, OutputContainer>(
        &self,
        input: DenseVectorView<'a, Self::InputValueType>,
        output: &mut OutputContainer,
    ) where
        OutputContainer: Extend<Self::OutputValueType>,
    {
        output.extend(input.values().iter().map(|&in_val| {
            let f32_val = in_val.to_f32().unwrap();
            Out::from_f32_saturating(f32_val)
        }));
    }
}

/// Evaluator that computes distances between a frozen query (owned `f32` vector) and encoded vectors.
#[derive(Debug, Clone)]
pub struct ScalarDenseQueryEvaluator<'e, In, Out, D>
where
    In: ValueType,
    Out: ValueType + FromF32,
    D: ScalarDenseSupportedDistance,
{
    _encoder: std::marker::PhantomData<&'e ScalarDenseQuantizer<In, Out, D>>,
    query: DenseVectorOwned<f32>,
}

impl<'e, In, Out, D> ScalarDenseQueryEvaluator<'e, In, Out, D>
where
    In: ValueType,
    Out: ValueType + FromF32,
    D: ScalarDenseSupportedDistance,
{
    #[inline]
    pub fn new(
        _encoder: &'e ScalarDenseQuantizer<In, Out, D>,
        query: DenseVectorOwned<f32>,
    ) -> Self {
        Self {
            _encoder: std::marker::PhantomData,
            query,
        }
    }
}

impl<'e, 'v, In, Out, D> QueryEvaluator<DenseVectorView<'v, Out>>
    for ScalarDenseQueryEvaluator<'e, In, Out, D>
where
    In: ValueType,
    Out: ValueType + FromF32,
    D: ScalarDenseSupportedDistance,
{
    type Distance = D;

    #[inline]
    fn compute_distance(&self, vector: DenseVectorView<'v, Out>) -> D {
        D::compute_dense(self.query.as_view(), vector)
    }

    #[inline]
    fn compute_distances_batch6(&self, vectors: [DenseVectorView<'v, Out>; 6]) -> [D; 6] {
        D::compute_dense_batch6(self.query.as_view(), vectors)
    }
}

/// The stored values do not depend on the metric.
impl<In, Out, D, D2> crate::core::vector_encoder::WithDistance<D2>
    for ScalarDenseQuantizer<In, Out, D>
where
    In: ValueType + Float,
    Out: ValueType + Float + FromF32,
    D: ScalarDenseSupportedDistance,
    D2: ScalarDenseSupportedDistance,
{
    type Output = ScalarDenseQuantizer<In, Out, D2>;

    fn with_distance(&self) -> Self::Output {
        ScalarDenseQuantizer::new(self.d)
    }
}

impl<In, Out, D> VectorEncoder for ScalarDenseQuantizer<In, Out, D>
where
    In: ValueType + Float,
    Out: ValueType + Float + FromF32,
    D: ScalarDenseSupportedDistance,
{
    type Distance = D;
    type InputVector<'a> = DenseVectorView<'a, In>;
    type QueryVector<'q> = DenseVectorView<'q, f32>;
    type EncodedVector<'a> = DenseVectorView<'a, Out>;

    type Evaluator<'e>
        = ScalarDenseQueryEvaluator<'e, In, Out, D>
    where
        Self: 'e;

    /// Build an evaluator from a dense `f32` query.
    type QueryParams = ();

    #[inline]
    fn query_evaluator<'e>(
        &'e self,
        query: Self::QueryVector<'_>,
        _params: &(),
    ) -> Self::Evaluator<'e> {
        assert_eq!(
            query.len(),
            self.input_dim(),
            "Query vector length exceeds quantizer input dimension."
        );
        ScalarDenseQueryEvaluator::new(self, query.to_owned())
    }

    /// Build an evaluator from an encoded vector stored in the dataset.
    #[inline]
    fn vector_evaluator<'e, 'v>(&'e self, vector: Self::EncodedVector<'v>) -> Self::Evaluator<'e> {
        let decoded = <Self as DenseVectorEncoder>::decode_vector(self, vector);
        ScalarDenseQueryEvaluator::new(self, decoded)
    }

    fn input_dim(&self) -> usize {
        self.d
    }

    fn output_dim(&self) -> usize {
        self.d
    }

    /// Compute distance between two stored encoded vectors without any allocation or decoding.
    ///
    /// For ScalarDenseQuantizer both vectors are already in the stored type `Out` (e.g. f32
    /// or f16). The distance kernel accepts mixed-type views, so we pass both raw slices
    /// directly. This eliminates the Vec allocation that the default via `vector_evaluator`
    /// would incur that may be expensive in hot code paths.
    #[inline]
    fn compute_distance_between(
        &self,
        v1: Self::EncodedVector<'_>,
        v2: Self::EncodedVector<'_>,
    ) -> Self::Distance {
        D::compute_dense(v1, v2)
    }

    /// Matrix-product kernel (faer, single-threaded) once both sides are large enough
    /// (see [`GEMM_MIN_QUERIES`], [`GEMM_MIN_TARGETS`]); the per-pair loop otherwise.
    fn compute_distances_many(
        &self,
        queries: &[Self::QueryVector<'_>],
        targets: &[Self::EncodedVector<'_>],
        params: &(),
    ) -> Vec<Self::Distance> {
        if !use_gemm(queries.len(), targets.len()) {
            return compute_distances_many_naive(self, queries, targets, params);
        }
        let t = GemmTargets::new(targets, self.d);
        let mut out = Vec::with_capacity(queries.len() * targets.len());
        gemm_blocks(queries, &t, |scores, q_norm2| {
            for (row, &qn) in scores.chunks_exact(t.len).zip(q_norm2) {
                out.extend(
                    row.iter()
                        .zip(&t.norm2)
                        .map(|(&dot, &vn)| D::from_dot_and_norms(dot, qn, vn)),
                );
            }
        });
        out
    }

    /// Matrix-product kernel with a fused argmin; see
    /// [`compute_distances_many`](Self::compute_distances_many). The expansion of the
    /// squared-Euclidean distance rounds differently from the per-pair kernel, so near-ties can
    /// resolve to a different target.
    fn nearest_many(
        &self,
        queries: &[Self::QueryVector<'_>],
        targets: &[Self::EncodedVector<'_>],
        params: &(),
    ) -> Vec<(Self::Distance, usize)> {
        if !use_gemm(queries.len(), targets.len()) {
            return nearest_many_naive(self, queries, targets, params);
        }
        let t = GemmTargets::new(targets, self.d);
        let mut out = Vec::with_capacity(queries.len());
        gemm_blocks(queries, &t, |scores, q_norm2| {
            for (row, &qn) in scores.chunks_exact(t.len).zip(q_norm2) {
                let mut best = (D::from_dot_and_norms(row[0], qn, t.norm2[0]), 0);
                for (j, (&dot, &vn)) in row.iter().zip(&t.norm2).enumerate().skip(1) {
                    let d = D::from_dot_and_norms(dot, qn, vn);
                    if d.is_better_than(&best.0) {
                        best = (d, j);
                    }
                }
                out.push(best);
            }
        });
        out
    }
}

// ── Matrix-product kernels ────────────────────────────────────────────────────────────────────

/// Below this many targets the per-pair loop is used: the product has too little reuse to pay for
/// the score tile and the f32 conversion. Measured on 20K f16 vectors, d = 128, one thread:
/// 0.88x at 16 targets, 1.20x at 32 (TOIS LOG.md, 2026-11-20, B1).
pub const GEMM_MIN_TARGETS: usize = 32;

/// Below this many queries the per-pair loop is used: the targets are converted to f32 on every
/// call, which only amortizes over several queries. Provisional value, to be measured.
pub const GEMM_MIN_QUERIES: usize = 8;

/// Queries per matrix product. The score tile is `GEMM_QUERY_BLOCK * targets * 4` bytes per
/// thread; 128 was within ~5% of the best block at 1 and 64 threads in the prototype
/// (`TAC_GEMM.md`).
pub const GEMM_QUERY_BLOCK: usize = 128;

#[inline]
fn use_gemm(n_queries: usize, n_targets: usize) -> bool {
    n_queries >= GEMM_MIN_QUERIES && n_targets >= GEMM_MIN_TARGETS
}

/// Targets converted once to a row-major `f32` matrix, with their squared norms.
struct GemmTargets {
    values: Vec<f32>,
    norm2: Vec<f32>,
    len: usize,
    dim: usize,
}

impl GemmTargets {
    fn new<V: ValueType>(targets: &[DenseVectorView<'_, V>], dim: usize) -> Self {
        let mut values = Vec::with_capacity(targets.len() * dim);
        for t in targets {
            debug_assert_eq!(t.len(), dim);
            values.extend(t.values().iter().map(|&x| x.to_f32_fast()));
        }
        let norm2 = values
            .chunks_exact(dim)
            .map(|r| r.iter().map(|x| x * x).sum())
            .collect();
        Self { values, norm2, len: targets.len(), dim }
    }
}

/// Runs `scores[b x len] = Q_block * T^T` for consecutive blocks of [`GEMM_QUERY_BLOCK`] queries
/// and hands each tile, with the block's squared query norms, to `consume` in query order.
fn gemm_blocks(
    queries: &[DenseVectorView<'_, f32>],
    t: &GemmTargets,
    mut consume: impl FnMut(&[f32], &[f32]),
) {
    let (d, k) = (t.dim, t.len);
    let mut qb = vec![0.0f32; GEMM_QUERY_BLOCK * d];
    let mut scores = vec![0.0f32; GEMM_QUERY_BLOCK * k];
    let mut q_norm2 = vec![0.0f32; GEMM_QUERY_BLOCK];
    for block in queries.chunks(GEMM_QUERY_BLOCK) {
        let b = block.len();
        for (i, q) in block.iter().enumerate() {
            assert_eq!(q.len(), d, "query dimension mismatch");
            let row = &mut qb[i * d..(i + 1) * d];
            row.copy_from_slice(q.values());
            q_norm2[i] = row.iter().map(|x| x * x).sum();
        }
        // `t.values` is row-major [k][d], so T^T is the same buffer read with row stride 1 and
        // column stride d: no copy.
        // SAFETY: the three buffers cover the stated extents; `scores` is fully written by
        // `matmul` (alpha = None) before `consume` reads it.
        unsafe {
            let a = mat::from_raw_parts::<f32>(qb.as_ptr(), b, d, d as isize, 1);
            let bt = mat::from_raw_parts::<f32>(t.values.as_ptr(), d, k, 1, d as isize);
            let c = mat::from_raw_parts_mut::<f32>(scores.as_mut_ptr(), b, k, k as isize, 1);
            matmul(c, a, bt, None, 1.0, Parallelism::None);
        }
        consume(&scores[..b * k], &q_norm2[..b]);
    }
}

impl<In, Out, D> SpaceUsage for ScalarDenseQuantizer<In, Out, D>
where
    In: ValueType + Float,
    Out: ValueType + Float + FromF32,
    D: ScalarDenseSupportedDistance,
{
    fn space_usage_bytes(&self) -> usize {
        self.d.space_usage_bytes()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::vector::DenseVectorView;
    use crate::distances::DotProduct;

    #[test]
    fn scalar_dense_quantizer_encodes_and_decodes_values() {
        type Quant = ScalarDenseQuantizer<f32, f32, DotProduct>;
        let quant = Quant::new(2);

        let input = DenseVectorView::new(&[0.5f32, 1.5]);
        let mut buffer = Vec::new();
        quant.push_encoded(input, &mut buffer);
        assert_eq!(buffer, vec![0.5f32, 1.5]);

        let encoded = quant.encode_vector(input);
        assert_eq!(encoded.values(), &[0.5f32, 1.5]);

        let decoded = quant.decode_vector(encoded.as_view());
        assert_eq!(decoded.values(), &[0.5f32, 1.5]);
    }

    #[test]
    fn compute_distance_between_matches_vector_evaluator_squared_euclidean() {
        type Quant = ScalarDenseQuantizer<f32, f32, SquaredEuclideanDistance>;
        let quant = Quant::new(3);
        let v1 = DenseVectorView::new(&[1.0f32, 2.0, 3.0]);
        let v2 = DenseVectorView::new(&[4.0f32, 5.0, 6.0]);
        let via_evaluator = quant.vector_evaluator(v1).compute_distance(v2);
        let direct = quant.compute_distance_between(v1, v2);
        assert_eq!(via_evaluator, direct);
    }

    #[test]
    fn compute_distance_between_matches_vector_evaluator_dot_product() {
        type Quant = ScalarDenseQuantizer<f32, f32, DotProduct>;
        let quant = Quant::new(3);
        let v1 = DenseVectorView::new(&[1.0f32, 0.0, 0.5]);
        let v2 = DenseVectorView::new(&[2.0f32, 1.0, 3.0]);
        let via_evaluator = quant.vector_evaluator(v1).compute_distance(v2);
        let direct = quant.compute_distance_between(v1, v2);
        assert_eq!(via_evaluator, direct);
    }

    #[test]
    fn compute_distances_batch6_matches_six_compute_distance_calls() {
        type Quant = ScalarDenseQuantizer<f32, f32, SquaredEuclideanDistance>;
        let quant = Quant::new(4);
        let query = DenseVectorView::new(&[1.0f32, 2.0, 3.0, 4.0]);
        let evaluator = quant.query_evaluator(query, &());

        let v0 = DenseVectorView::new(&[0.0f32, 0.0, 0.0, 0.0]);
        let v1 = DenseVectorView::new(&[1.0f32, 1.0, 1.0, 1.0]);
        let v2 = DenseVectorView::new(&[2.0f32, 2.0, 2.0, 2.0]);
        let v3 = DenseVectorView::new(&[3.0f32, 3.0, 3.0, 3.0]);
        let v4 = DenseVectorView::new(&[0.5f32, 1.5, 2.5, 3.5]);
        let v5 = DenseVectorView::new(&[1.5f32, 1.5, 1.5, 1.5]);

        let batch = evaluator.compute_distances_batch6([v0, v1, v2, v3, v4, v5]);
        let singles = [
            evaluator.compute_distance(v0),
            evaluator.compute_distance(v1),
            evaluator.compute_distance(v2),
            evaluator.compute_distance(v3),
            evaluator.compute_distance(v4),
            evaluator.compute_distance(v5),
        ];
        assert_eq!(batch, singles);
    }

    #[test]
    fn compute_distances_batch6_dot_product_matches_singles() {
        type Quant = ScalarDenseQuantizer<f32, f32, DotProduct>;
        let quant = Quant::new(2);
        let query = DenseVectorView::new(&[1.0f32, 2.0]);
        let evaluator = quant.query_evaluator(query, &());

        let v0 = DenseVectorView::new(&[3.0f32, 4.0]);
        let v1 = DenseVectorView::new(&[0.5f32, 0.5]);
        let v2 = DenseVectorView::new(&[-1.0f32, 1.0]);
        let v3 = DenseVectorView::new(&[2.0f32, 0.0]);
        let v4 = DenseVectorView::new(&[1.0f32, 1.0]);
        let v5 = DenseVectorView::new(&[0.0f32, 3.0]);

        let batch = evaluator.compute_distances_batch6([v0, v1, v2, v3, v4, v5]);
        let singles = [
            evaluator.compute_distance(v0),
            evaluator.compute_distance(v1),
            evaluator.compute_distance(v2),
            evaluator.compute_distance(v3),
            evaluator.compute_distance(v4),
            evaluator.compute_distance(v5),
        ];
        assert_eq!(batch, singles);
    }

    #[test]
    fn scalar_dense_query_and_vector_evaluator_use_dot_product() {
        type Quant = ScalarDenseQuantizer<f32, f32, DotProduct>;
        let quant = Quant::new(2);
        let query = DenseVectorView::new(&[1.0f32, 2.0]);

        let evaluator = quant.query_evaluator(query, &());
        let vector = DenseVectorView::new(&[3.0f32, 4.0]);
        assert_eq!(evaluator.compute_distance(vector), DotProduct::from(11.0));

        let encoded = quant.encode_vector(DenseVectorView::new(&[1.0f32, 1.0]));
        let vector_eval = quant.vector_evaluator(encoded.as_view());
        assert_eq!(
            vector_eval.compute_distance(DenseVectorView::new(&[2.0f32, 0.0])),
            DotProduct::from(2.0)
        );
    }

    // ── compute_distances_many / nearest_many: matrix-product kernel vs per-pair loop ──────

    use crate::core::vector_encoder::{compute_distances_many_naive, nearest_many_naive};
    use half::f16;
    use rand::rngs::StdRng;
    use rand::{Rng, SeedableRng};

    fn random_rows(rng: &mut StdRng, n: usize, d: usize) -> Vec<f32> {
        (0..n * d).map(|_| rng.gen_range(-1.0f32..1.0)).collect()
    }

    /// Checks one (query count, target count, dim) shape: every matrix entry within tolerance,
    /// and every nearest target at the naive optimum up to the same tolerance (near-ties may
    /// pick a different index).
    fn check_shape<Out, D>(nq: usize, nt: usize, d: usize, seed: u64)
    where
        Out: ValueType + Float + FromF32,
        D: ScalarDenseSupportedDistance,
    {
        let mut rng = StdRng::seed_from_u64(seed);
        let q = random_rows(&mut rng, nq, d);
        let t: Vec<Out> = random_rows(&mut rng, nt, d).into_iter().map(Out::from_f32_saturating).collect();
        let quant = ScalarDenseQuantizer::<f32, Out, D>::new(d);
        let queries: Vec<_> = q.chunks_exact(d).map(DenseVectorView::new).collect();
        let targets: Vec<_> = t.chunks_exact(d).map(DenseVectorView::new).collect();

        let tol = |x: f32| 1e-4 * (1.0 + x.abs());
        let fast = quant.compute_distances_many(&queries, &targets, &());
        let slow = compute_distances_many_naive(&quant, &queries, &targets, &());
        assert_eq!(fast.len(), nq * nt);
        for (a, b) in fast.iter().zip(&slow) {
            assert!((a.distance() - b.distance()).abs() <= tol(b.distance()), "{nq}x{nt}x{d}: {} vs {}", a.distance(), b.distance());
        }

        let fast = quant.nearest_many(&queries, &targets, &());
        let slow = nearest_many_naive(&quant, &queries, &targets, &());
        assert_eq!(fast.len(), nq);
        for (i, ((fd, fj), (sd, _))) in fast.iter().zip(&slow).enumerate() {
            let exact_at_fj = slow_distance::<Out, D>(&quant, queries[i], targets[*fj]);
            assert!((exact_at_fj - sd.distance()).abs() <= tol(sd.distance()), "{nq}x{nt}x{d} query {i}: picked a non-optimal target");
            assert!((fd.distance() - exact_at_fj).abs() <= tol(exact_at_fj));
        }
    }

    fn slow_distance<Out: ValueType + Float + FromF32, D: ScalarDenseSupportedDistance>(
        quant: &ScalarDenseQuantizer<f32, Out, D>,
        q: DenseVectorView<'_, f32>,
        t: DenseVectorView<'_, Out>,
    ) -> f32 {
        quant.query_evaluator(q, &()).compute_distance(t).distance()
    }

    /// Shapes on both sides of the GEMM thresholds and of the query block, and dimensions that
    /// are not a multiple of the SIMD width.
    fn check_all<Out: ValueType + Float + FromF32, D: ScalarDenseSupportedDistance>() {
        let mut seed = 0;
        for &nq in &[1, GEMM_MIN_QUERIES - 1, GEMM_MIN_QUERIES, GEMM_QUERY_BLOCK + 3, 300] {
            for &nt in &[1, GEMM_MIN_TARGETS - 1, GEMM_MIN_TARGETS, 33, 200] {
                for &d in &[3, 17, 128] {
                    seed += 1;
                    check_shape::<Out, D>(nq, nt, d, seed);
                }
            }
        }
    }

    #[test]
    fn many_matches_naive_f32_squared_euclidean() {
        check_all::<f32, SquaredEuclideanDistance>();
    }

    #[test]
    fn many_matches_naive_f32_dot_product() {
        check_all::<f32, DotProduct>();
    }

    #[test]
    fn many_matches_naive_f16_squared_euclidean() {
        check_all::<f16, SquaredEuclideanDistance>();
    }

    #[test]
    fn many_matches_naive_f16_dot_product() {
        check_all::<f16, DotProduct>();
    }

    #[test]
    fn squared_euclidean_expansion_never_negative() {
        // Identical query and target: the expansion cancels to ~0 and must clamp at 0.
        let d = 64;
        let mut rng = StdRng::seed_from_u64(7);
        let v = random_rows(&mut rng, GEMM_MIN_TARGETS.max(GEMM_MIN_QUERIES), d);
        let quant = ScalarDenseQuantizer::<f32, f32, SquaredEuclideanDistance>::new(d);
        let views: Vec<_> = v.chunks_exact(d).map(DenseVectorView::new).collect();
        for dist in quant.compute_distances_many(&views, &views, &()) {
            assert!(dist.distance() >= 0.0);
        }
        for (i, (dist, j)) in quant.nearest_many(&views, &views, &()).into_iter().enumerate() {
            assert_eq!(i, j);
            assert!(dist.distance() >= 0.0);
        }
    }
}
