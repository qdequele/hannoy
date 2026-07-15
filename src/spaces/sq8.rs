use crate::unaligned_vector::sq8::{quantized_bytes, scale};
use crate::unaligned_vector::{UnalignedVector, SQ8};

#[cfg(target_arch = "aarch64")]
const MIN_DIM_SIZE_SIMD: usize = 16;

/// Dot product of two SQ8-quantized vectors:
/// `scale_u * scale_v * Σ (qu_i * qv_i)`.
///
/// The integer sum is exact in i32 for any realistic dimension
/// (`|q| <= 127`, so it cannot overflow below ~133k dimensions),
/// which makes every implementation path bit-identical.
pub fn dot_product_sq8(u: &UnalignedVector<SQ8>, v: &UnalignedVector<SQ8>) -> f32 {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") && u.len() >= MIN_DIM_SIZE_SIMD {
            return unsafe { dot_product_sq8_neon_dotprod(u, v) };
        }
    }

    dot_product_sq8_non_optimized(u, v)
}

/// Scalar reference implementation of [`dot_product_sq8`].
pub fn dot_product_sq8_non_optimized(
    u: &UnalignedVector<SQ8>,
    v: &UnalignedVector<SQ8>,
) -> f32 {
    let sum: i32 = quantized_bytes(u)
        .iter()
        .zip(quantized_bytes(v))
        .map(|(a, b)| *a as i8 as i32 * *b as i8 as i32)
        .sum();
    sum as f32 * scale(u) * scale(v)
}

/// `SDOT Vd.4S, Vn.16B, Vm.16B`: 16 i8×i8 multiply-accumulates per
/// instruction, versus 4 f32 FMA lanes for plain NEON.
///
/// Inline asm because the `vdotq_s32` intrinsic is still unstable
/// (`stdarch_neon_dotprod`).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
#[inline]
unsafe fn sdot_s32(
    acc: core::arch::aarch64::int32x4_t,
    a: core::arch::aarch64::int8x16_t,
    b: core::arch::aarch64::int8x16_t,
) -> core::arch::aarch64::int32x4_t {
    let mut acc = acc;
    core::arch::asm!(
        "sdot {acc:v}.4s, {a:v}.16b, {b:v}.16b",
        acc = inout(vreg) acc,
        a = in(vreg) a,
        b = in(vreg) b,
        options(pure, nomem, nostack, preserves_flags)
    );
    acc
}

/// SDOT (`FEAT_DotProd`) kernel, 64 elements per unrolled iteration.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
unsafe fn dot_product_sq8_neon_dotprod(
    u: &UnalignedVector<SQ8>,
    v: &UnalignedVector<SQ8>,
) -> f32 {
    use core::arch::aarch64::*;

    let qu = quantized_bytes(u);
    let qv = quantized_bytes(v);
    let n = qu.len();
    let m = n - (n % 64);
    // i8 loads have no alignment requirement, `vld1q_s8` is fine on any pointer.
    let mut ptr1 = qu.as_ptr() as *const i8;
    let mut ptr2 = qv.as_ptr() as *const i8;
    let mut sum1 = vdupq_n_s32(0);
    let mut sum2 = vdupq_n_s32(0);
    let mut sum3 = vdupq_n_s32(0);
    let mut sum4 = vdupq_n_s32(0);

    let mut i = 0;
    while i < m {
        sum1 = sdot_s32(sum1, vld1q_s8(ptr1), vld1q_s8(ptr2));
        sum2 = sdot_s32(sum2, vld1q_s8(ptr1.add(16)), vld1q_s8(ptr2.add(16)));
        sum3 = sdot_s32(sum3, vld1q_s8(ptr1.add(32)), vld1q_s8(ptr2.add(32)));
        sum4 = sdot_s32(sum4, vld1q_s8(ptr1.add(48)), vld1q_s8(ptr2.add(48)));
        ptr1 = ptr1.add(64);
        ptr2 = ptr2.add(64);
        i += 64;
    }
    while i + 16 <= n {
        sum1 = sdot_s32(sum1, vld1q_s8(ptr1), vld1q_s8(ptr2));
        ptr1 = ptr1.add(16);
        ptr2 = ptr2.add(16);
        i += 16;
    }
    let mut sum = vaddvq_s32(vaddq_s32(vaddq_s32(sum1, sum2), vaddq_s32(sum3, sum4)));
    while i < n {
        sum += *ptr1 as i32 * *ptr2 as i32;
        ptr1 = ptr1.add(1);
        ptr2 = ptr2.add(1);
        i += 1;
    }
    sum as f32 * scale(u) * scale(v)
}

#[cfg(test)]
mod tests {
    use crate::spaces::sq8::{dot_product_sq8, dot_product_sq8_non_optimized};
    use crate::unaligned_vector::{UnalignedVector, SQ8};

    fn deterministic_values(len: usize, phase: f32) -> Vec<f32> {
        (0..len).map(|i| (i as f32 * 0.37 + phase).sin() * 3.5).collect()
    }

    #[test]
    fn dispatched_dot_matches_scalar_exactly() {
        // Both paths accumulate the same integers, so results must be bit-identical.
        for dim in [1, 7, 15, 16, 17, 63, 64, 65, 127, 128, 768, 1536] {
            let u = deterministic_values(dim, 0.0);
            let v = deterministic_values(dim, 1.3);
            let u = UnalignedVector::<SQ8>::from_slice(&u);
            let v = UnalignedVector::<SQ8>::from_slice(&v);

            let dispatched = dot_product_sq8(&u, &v);
            let scalar = dot_product_sq8_non_optimized(&u, &v);
            assert_eq!(dispatched.to_bits(), scalar.to_bits(), "dim {dim}");
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn neon_dotprod_matches_scalar_exactly() {
        if !std::arch::is_aarch64_feature_detected!("dotprod") {
            println!("dotprod test skipped");
            return;
        }
        for dim in [16, 63, 64, 65, 768, 1536] {
            let u = deterministic_values(dim, 0.0);
            let v = deterministic_values(dim, 2.7);
            let u = UnalignedVector::<SQ8>::from_slice(&u);
            let v = UnalignedVector::<SQ8>::from_slice(&v);

            let simd = unsafe { super::dot_product_sq8_neon_dotprod(&u, &v) };
            let scalar = dot_product_sq8_non_optimized(&u, &v);
            assert_eq!(simd.to_bits(), scalar.to_bits(), "dim {dim}");
        }
    }

    #[test]
    fn sq8_dot_approximates_f32_dot() {
        use crate::spaces::simple::dot_product_non_optimized;

        for dim in [768usize, 1536] {
            let u = deterministic_values(dim, 0.0);
            let v = deterministic_values(dim, 4.2);

            let qu = UnalignedVector::<SQ8>::from_slice(&u);
            let qv = UnalignedVector::<SQ8>::from_slice(&v);
            let approximate = dot_product_sq8(&qu, &qv);

            let fu = UnalignedVector::<f32>::from_slice(&u);
            let fv = UnalignedVector::<f32>::from_slice(&v);
            let exact = dot_product_non_optimized(&fu, &fv);

            let norm_u = dot_product_non_optimized(&fu, &fu).sqrt();
            let norm_v = dot_product_non_optimized(&fv, &fv).sqrt();
            let tolerance = norm_u * norm_v * 0.01;
            assert!(
                (approximate - exact).abs() <= tolerance,
                "dim {dim}: {approximate} vs {exact}, tolerance {tolerance}"
            );
        }
    }

    #[test]
    fn sq8_self_dot_is_positive() {
        let u = deterministic_values(768, 0.0);
        let qu = UnalignedVector::<SQ8>::from_slice(&u);
        assert!(dot_product_sq8(&qu, &qu) > 0.0);
    }
}
