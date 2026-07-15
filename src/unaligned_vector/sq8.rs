use std::borrow::Cow;
use std::mem::{size_of, transmute};

use super::{SizeMismatch, UnalignedVector, UnalignedVectorCodec};

/// The number of trailing bytes storing the little-endian f32 scale.
const SCALE_BYTES: usize = size_of::<f32>();

/// Symmetric per-vector scalar quantization to i8.
///
/// Each f32 element is quantized to `round(x / scale)` clamped to `[-127, 127]`
/// with `scale = max(|x|) / 127.0`, stored as one i8 byte per dimension,
/// followed by the little-endian f32 scale.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SQ8 {}

impl UnalignedVectorCodec for SQ8 {
    fn from_bytes(bytes: &[u8]) -> Result<Cow<'_, UnalignedVector<Self>>, SizeMismatch> {
        if bytes.len() >= SCALE_BYTES {
            // safety: `UnalignedVector` is transparent
            Ok(Cow::Borrowed(unsafe { transmute::<&[u8], &UnalignedVector<Self>>(bytes) }))
        } else {
            Err(SizeMismatch { vector_codec: "sq8", rem: bytes.len() })
        }
    }

    fn from_slice(slice: &[f32]) -> Cow<'static, UnalignedVector<Self>> {
        let max_abs = slice.iter().fold(0.0f32, |max, x| max.max(x.abs()));
        let scale = max_abs / i8::MAX as f32;
        let inv_scale = if scale == 0.0 { 0.0 } else { scale.recip() };

        let mut output = Vec::with_capacity(slice.len() + SCALE_BYTES);
        output.extend(slice.iter().map(|x| (x * inv_scale).round() as i8 as u8));
        output.extend_from_slice(&scale.to_le_bytes());
        Cow::Owned(output)
    }

    fn from_vec(vec: Vec<f32>) -> Cow<'static, UnalignedVector<Self>> {
        Cow::Owned(Self::from_slice(&vec).into_owned())
    }

    fn to_vec(vec: &UnalignedVector<Self>) -> Vec<f32> {
        Self::iter(vec).collect()
    }

    fn iter(vec: &UnalignedVector<Self>) -> impl ExactSizeIterator<Item = f32> + '_ {
        let scale = scale(vec);
        quantized_bytes(vec).iter().map(move |q| *q as i8 as f32 * scale)
    }

    fn len(vec: &UnalignedVector<Self>) -> usize {
        vec.vector.len() - SCALE_BYTES
    }

    fn is_zero(vec: &UnalignedVector<Self>) -> bool {
        quantized_bytes(vec).iter().all(|q| *q == 0)
    }
}

/// Returns the quantized i8 elements of the vector, as raw bytes.
pub(crate) fn quantized_bytes(vec: &UnalignedVector<SQ8>) -> &[u8] {
    let bytes = vec.as_bytes();
    &bytes[..bytes.len() - SCALE_BYTES]
}

/// Returns the dequantization scale of the vector.
pub(crate) fn scale(vec: &UnalignedVector<SQ8>) -> f32 {
    let bytes = vec.as_bytes();
    f32::from_le_bytes(bytes[bytes.len() - SCALE_BYTES..].try_into().unwrap())
}
