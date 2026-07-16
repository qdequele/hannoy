# SQ8 quantization with ARM SDOT kernel — design

Date: 2026-07-16
Branch: `perf/sq8-dotprod` (fork `qdequele/hannoy`)
Status: approved direction (prototype), implementation in progress

## Motivation

Every AWS Graviton generation since Graviton2 has `FEAT_DotProd`: the `SDOT`
instruction computes 16 signed-i8 multiply-accumulates per instruction, versus
4 f32 FMA lanes for plain NEON. Combined with int8 storage — 4× fewer bytes
read per candidate from the LMDB mmap, which is the real bottleneck at index
scale — scalar-quantized vectors are the highest-leverage Graviton
optimization available to hannoy. This also aligns with the existing roadmap
item "SQ8 vector codec".

## Scope (prototype)

An **opt-in** distance backed by a new int8 codec. No change to existing
distances or the on-disk format of existing indexes; no version gating needed.

### 1. `SQ8` vector codec (`src/unaligned_vector/sq8.rs`)

Symmetric per-vector scalar quantization to i8:

- Encode from `&[f32]`: `scale = max(|x_i|) / 127.0` (`scale = 0` for an
  all-zero vector); `q_i = round(x_i / scale)` clamped to `[-127, 127]`,
  stored as one i8 byte per dimension.
- Byte layout: `dim` i8 bytes followed by a trailing little-endian f32
  `scale` (4 bytes). `len(bytes) = bytes.len() - 4`.
- Decode (`iter` / `to_vec`): `x_i ≈ q_i as f32 * scale`.
- Reconstruction error per element is bounded by `scale / 2 = max|x| / 254`.

Symmetric (no zero-point) is chosen over asymmetric u8+zero-point because the
dot-product kernel needs no correction terms and embedding vectors are roughly
centered; this is the standard scheme for cosine similarity.

### 2. Dot-product kernel (`src/spaces/sq8.rs`)

`dot_product_sq8(u, v) -> f32 = scale_u * scale_v * Σ (qu_i as i32 * qv_i as i32)`

- **Scalar fallback**: i32 accumulation loop (auto-vectorizes on all
  targets; exact integer arithmetic).
- **aarch64 SDOT path**: `#[target_feature(enable = "neon,dotprod")]`, 4
  independent accumulators, 64 i8 elements per iteration; selected at runtime
  via `is_aarch64_feature_detected!("dotprod")` (same dispatch pattern as the
  existing NEON f32 kernels). The `vdotq_s32` intrinsic is still **unstable**
  (`stdarch_neon_dotprod`), so `SDOT` is emitted via stable inline asm
  (`sdot {acc}.4s, {a}.16b, {b}.16b` with `vreg` operands).
- Overflow: `|q| ≤ 127`, so i32 accumulation is exact up to ~133k dimensions.
  Both paths produce **bit-identical** results (integer arithmetic).

### 3. `QuantizedCosine` distance (`src/distance/quantized_cosine.rs`)

Mirrors `Cosine`, with `VectorCodec = SQ8`; header stores the norm of the
*quantized* vector (self-consistent, same convention as
`BinaryQuantizedCosine`). `name() = "sq8 cosine"`. Exported from
`distances::`.

### 4. Tests

- Codec: encode/decode roundtrip within error bound; `len`; `iter` ==
  `to_vec`; zero vector; dims not multiple of 64/16.
- Kernel: scalar vs SDOT bit-identical on random vectors (various dims);
  `dot_product_sq8` vs f32 `dot_product` relative accuracy on random data.
- End-to-end: build + search a `QuantizedCosine` index in `src/tests/`,
  recall@10 ≥ 0.90 against exact f32 cosine ground truth (seeded RNG).

### 5. Benchmarks (`benches/`)

Divan benches: f32 `dot_product` vs `dot_product_sq8` (scalar forced and
dispatched) at 768 and 1536 dims; plus a `QuantizedCosine` search bench
mirroring the existing `Cosine` one.

## Non-goals (follow-ups)

- i8mm/`SMMLA` batched one-query-vs-many kernel (needs inline neighbor codes).
- x86-64 VNNI path (scalar fallback is used there; CodSpeed runs x86 — expect
  no regression, but the SDOT win must be measured on a real Graviton
  c7g/c8g box, not Apple Silicon, not CodSpeed).
- Storing the f32 vector alongside for exact rerank (DiskANN-style) — that is
  the larger "inline codes + rerank" roadmap item.
- Meilisearch-side wiring.

## Measured results (Apple Silicon, divan, 2026-07-16)

- Kernel (cache-hot): f32 dot 83ns/104ns median at 768/1536 dims; SQ8 dot
  17ns/29ns — **~3.5–4.8×**. Note: on Apple Silicon the auto-vectorized
  scalar i8 path matches hand-SDOT (both load-throughput-bound); the asm
  guarantees SDOT on Neoverse cores where auto-vectorization and load
  bandwidth differ.
- End-to-end search (50k items, top-10, median): 512d 2.23→1.48ms
  (**1.51×**), 768d 2.23→1.68ms (**1.33×**), 1536d 2.95→1.88ms (**1.57×**) —
  fully cache-resident, so the 4× memory-traffic reduction is mostly unused;
  expect a larger gap on disk-bound Graviton workloads.
- recall@10 vs exact f32 scan: **0.94** (1k items, 256d, ef_search 50; test
  gate ≥ 0.90).
- All 72 tests pass; scalar and SDOT paths bit-identical by test.

## Risks

- Recall loss vs f32: expected small (SQ8 is near-lossless for cosine at
  typical embedding dims), enforced by the recall gate test.
- `src/rust-toolchain.toml` pins 1.85.1 (< 1.87 needed for `vdotq_s32`), but
  it is not at the repo root so neither local builds from the root nor CI
  (dtolnay/rust-toolchain@1.89) use it. Left untouched.
