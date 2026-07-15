use super::{UnalignedVector, SQ8};

fn deterministic_values(len: usize) -> Vec<f32> {
    (0..len).map(|i| (i as f32 * 0.37).sin() * 3.5).collect()
}

#[test]
fn sq8_roundtrip_error_within_bound() {
    for dim in [1, 7, 100, 768, 1536] {
        let original = deterministic_values(dim);
        let vec = UnalignedVector::<SQ8>::from_slice(&original);
        let decoded = vec.to_vec();
        assert_eq!(decoded.len(), dim);

        let max_abs = original.iter().fold(0.0f32, |max, x| max.max(x.abs()));
        let scale = max_abs / 127.0;
        let bound = scale / 2.0 + max_abs * 1e-6;
        for (o, d) in original.iter().zip(&decoded) {
            assert!((o - d).abs() <= bound, "dim {dim}: {o} decoded as {d}, bound {bound}");
        }
    }
}

#[test]
fn sq8_len_matches_input_dimensions() {
    for dim in [1, 7, 16, 100, 768, 1536] {
        let original = deterministic_values(dim);
        let vec = UnalignedVector::<SQ8>::from_slice(&original);
        assert_eq!(vec.len(), dim);
    }
}

#[test]
fn sq8_from_bytes_roundtrip() {
    let original = deterministic_values(100);
    let vec = UnalignedVector::<SQ8>::from_slice(&original);
    let bytes = vec.as_bytes().to_vec();
    let vec2 = UnalignedVector::<SQ8>::from_bytes(&bytes).unwrap();
    assert_eq!(vec2.len(), 100);
    assert_eq!(vec.to_vec(), vec2.to_vec());
}

#[test]
fn sq8_from_bytes_too_short_is_error() {
    assert!(UnalignedVector::<SQ8>::from_bytes(&[0, 0, 0]).is_err());
}

#[test]
fn sq8_from_vec_matches_from_slice() {
    let original = deterministic_values(64);
    let from_slice = UnalignedVector::<SQ8>::from_slice(&original).into_owned();
    let from_vec = UnalignedVector::<SQ8>::from_vec(original);
    assert_eq!(from_slice, from_vec.as_bytes());
}

#[test]
fn sq8_iter_matches_to_vec() {
    let original = deterministic_values(100);
    let vec = UnalignedVector::<SQ8>::from_slice(&original);
    let from_iter: Vec<f32> = vec.iter().collect();
    assert_eq!(vec.iter().len(), 100);
    assert_eq!(from_iter, vec.to_vec());
}

#[test]
fn sq8_zero_vector() {
    let vec = UnalignedVector::<SQ8>::from_slice(&[0.0; 32]);
    assert!(vec.is_zero());
    assert_eq!(vec.to_vec(), vec![0.0; 32]);
}

#[test]
fn sq8_extremes_use_full_quantized_range() {
    let vec = UnalignedVector::<SQ8>::from_slice(&[3.0, -3.0, 0.0]);
    let quantized = &vec.as_bytes()[..3];
    assert_eq!(quantized[0] as i8, 127);
    assert_eq!(quantized[1] as i8, -127);
    assert_eq!(quantized[2] as i8, 0);
}
