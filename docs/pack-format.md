# BitInf pack format specification

Status: derived from the read-only reference tools `iq_pack.py`, `pack_index.py`,
`pack_layer.py`, the legacy pack builder, `qwen4_*_pack_fix.py`, `mtp_rt.py`,
`canonical_xcheck.py`, and `gguf_reader.py`. The reference tree has no
checked-in sample pack, so all layouts below are transcribed from the producer
code and cross-checked by the synthetic fixture generator in
`scripts/make-pack-fixture.py`.

Terminology in this document:

- **Canonical pack**: the dense/expert pack written by the legacy pack builder
  (`manifest.json` + `dense.bin` + `embd.bin` + `experts.bin` + optional
  `index.txt`). It re-encodes quantized tensors as canonical code/scale planes.
- **Native pack**: the expert-aware pack written by `iq_pack.py` (`index.txt`,
  `dense.bin`, optional `experts.bin`, `native_experts.txt`, optional
  `extra.bin`, `conversions.json`). Quantized dense tensors stay in their
  source GGML encoding and are read natively from the source shard.
- **MTP runtime pack**: the small drafter directory written by `mtp_rt.py`
  (`experts.bin`, optional `experts.txt`, `dense.bin`, `dense.txt`).

The legacy headers contain a legacy project token. In this document it is
written as `<legacy-project>`; its exact ASCII bytes are hex
`73 74 72 61 74 61`. BitInf fixtures use `bitinf` in that slot. A reader that
wants to accept real legacy packs should accept the literal token in that one
header position (or ignore the first token and key on the version/rest of the
header), while all BitInf-authored fixtures use `bitinf`.

## 1. Pack directory families

| Directory marker | Producer | Meaning |
| --- | --- | --- |
| `manifest.json`, `dense.bin`, `embd.bin`, `experts.bin` | legacy pack builder | Canonical pack; `index.txt` is optional and generated from `manifest.json`. |
| `index.txt`, `dense.bin`, `native_experts.txt` | `iq_pack.py` | Native pack. `experts.bin` is optional unless NVFP4 or `--experts-bin`; `native_experts.txt` is the completion marker. |
| `dense.bin`, `dense.txt`, `experts.bin`, optional `experts.txt` | `mtp_rt.py` | MTP runtime drafter pack. |

The canonical builder writes `manifest.json` last. `iq_pack.py` writes
`native_experts.txt` last and may leave a resumable `experts.bin.tmp` plus
`experts.bin.tmp.json`. BitInf should treat a directory as incomplete when the
completion marker is absent and the corresponding data file is present.

Common auxiliary files:

- `tokenizer/`: exported tokenizer directory (`vocab.json`, `merges.txt`,
  `token_type.json`, `tokenizer.json`, optional `chat_template.jinja`).
- `conversions.json` (native packs): schema 1, `compat_bf16`, source shards
  and per-tensor conversion records.
- `compat-bf16.json` (native packs): source, rounding mode, converted tensors.
- `engram_token_map.bin` (native packs, optional): little-endian `i4` array
  from `hy_v4_flash.engram.token_map`.
- `hadamard.txt` (native packs, optional): Hadamard rotation sidecar for
  folded experts; see §4.3.
- `experts.bin.src.json` (native packs): source identity for `experts.bin`.

## 2. Canonical pack

### 2.1 `manifest.json`

Top-level object (indent 1 in the producer):

```json
{
  "format": "<legacy-project>-pack",
  "format_version": 1,
  "source": {
    "shard1": "path/to/model-00001-of-0000N.gguf",
    "shard2": "path/to/model-00002-of-0000N.gguf",
    "shard1_sha256": "...",
    "shard2_sha256": "... or null"
  },
  "n_layers": 48,
  "align": 64,
  "codebooks": {"IQ4NL": [16 floats]},
  "tensors": {"<tensor name>": { ... }},
  "experts": {
    "blob_bytes": 1382400,
    "offsets": {"gate_up_codes": 0, "down_codes": 819200,
                "gate_up_scales": 1228800, "down_scales": 1331200},
    "layers": [{"layer": 0, "offset": 0,
                "role_offsets": {"gate": 123, "up": 456, "down": 789}}],
    "total_bytes": 33973862400,
    "scales_fp16": true,
    "source_type": "Q2_0",
    "form": "S2"
  },
  "n_experts_per_layer": 512,
  "files": {"experts.bin": 0, "dense.bin": 0, "embd.bin": 0},
  "shard2_tensor": {
    "name": "per_layer_token_embd.weight",
    "type": "Q2_0",
    "shape": [0, 0],
    "offset": 0,
    "elements": 0,
    "path": "path/to/shard2"
  }
}
```

Field semantics:

- `align`: plane/segment alignment in bytes (64 in the canonical builder).
- `tensors`: only non-expert tensors. `token_embd.weight` goes to `embd.bin`;
  all other non-expert tensors go to `dense.bin`. Expert tensors matching
  `blk.N.ffn_{gate,up,down}_exps.weight` are excluded and represented by
  `experts`.
- Each tensor entry has:
  - `name`, `source_type` (GGML type name), `form` (`P16`, `P32`, `S2`, `S4`,
    `S8`), `codebook` (`null` or `"IQ4NL"`), `code_bias`, `has_offset`,
    `block_elems`, `block_bytes`, `group_elems`, `shape`, `source_offset`.
  - `elements`: number of codes or float values (for quantized tensors this is
    one code per element, not the packed byte count).
  - `values_fp16`: present for `P16`/`P32`; tells whether `values` holds `f16`
    or `f32` bytes. `P32` stores `f32`; `BF16` is widened to `f32` in the
    canonical pack (lossless), `F16` is stored as `f16` only when the
    round-trip is exact.
  - `values`: `{offset, bytes}` for `P16`/`P32`, relative to the tensor's file
    (`dense.bin` or `embd.bin`).
  - For `S2`/`S4`/`S8`: `code_bits` (2, 4, or 8), `codes`, `scales`, and
    optionally `offsets` plane objects `{offset, bytes}`; `scales_fp16` and
    (when present) `offsets_fp16` say whether each plane is `f16` or `f32`
    little-endian.
  - `file`: `dense.bin` or `embd.bin`.
- Planes are written in the order `codes`, `scales`, `offsets` (when present),
  each starting at a 64-byte-aligned offset relative to the tensor's segment
  base. Real model dimensions make each plane size a multiple of 64, so the
  index generator's contiguous-plane check holds.
- `experts.offsets` are offsets inside one expert blob. `experts.layers[].offset`
  is the byte offset of the layer's first expert blob in `experts.bin`.
  `role_offsets` are source tensor offsets (relative to the GGUF data section)
  for the gate/up/down source tensors, for diagnostics only.
- `shard2_tensor` records the PLE tensor left in shard 2. Its `offset` is the
  GGUF tensor offset relative to that shard's data section; the reader adds
  the shard's computed data-section start. `shard2` is not copied into the
  pack.

Canonical `manifest.json` writing uses `json.dumps(man, indent=1)` and writes
the manifest last, after all data files.

### 2.2 Canonical float tensors

`P32` and `P16` are pass-through value planes:

- `F32` -> `P32`: 4-byte little-endian f32 values, `values_fp16 = false`.
- `BF16` -> `P32`: widen each bf16 (top 16 bits of f32) to f32 exactly; stored
  bytes are 4 per element, `values_fp16 = false`. The engine index kind
  `BF16_IN_F32` can re-encode to the high 16 bits, but the pack itself is f32.
- `F16` -> `P16`: 2-byte little-endian f16 values, `values_fp16 = true`, only
  when f16 round-trip is exact (the builder refuses a lossy P16).

### 2.3 Canonical quantized tensors

Source GGML blocks are canonicalized to:

1. **Codes plane**: one unsigned byte per element *before packing*; the packer
   then packs codes LSB-first. For `bits` in `{2,4,8}`, `per = 8 / bits`,
   byte `j` holds codes `k = 0..per-1` at bit position `k * bits`; for 8-bit
   codes the plane is the raw byte sequence. The plane size is
   `elements * code_bits / 8` bytes. The un-packed code is always in the range
   induced by the mapping below.
2. **Scales plane**: row-major flattened f32 group scales; the builder stores
   f16 if and only if `f16 -> f32` is bit-exact for every scale, otherwise
   stores f32. `scales_fp16` records the choice.
3. **Offsets plane** (when `has_offset`): the same f16-if-exact/f32-else rule
   as scales, with `offsets_fp16` recorded. The planes are separate; the
   `offsets` key is not named `mins`.

Decode equation for a canonical quant tensor:

```text
v[g] = codebook(code[g]) * scale[g] + offset[g]   (offset=0 when absent)
```

where `codebook` is `code + code_bias` for affine types, or the 16-entry IQ4NL
table for `codebook = "IQ4NL"`:

```text
[-127, -104, -83, -65, -49, -35, -22, -10,
    1,   13,  25,  38,  53,  69,  89, 113]
```

Canonical source-type mappings (`Mapping(block_bytes, block_elems,
group_elems, form, codebook, code_bias, has_offset)`):

| GGML type | block bytes | block elems | group elems | form | codebook | bias | offset |
| --- | ---: | ---: | ---: | --- | --- | ---: | --- |
| Q2_0 | 18 | 64 | 64 | S2 | affine | -1 | no |
| Q3_K | 110 | 256 | 16 | S4 | affine | -4 | no |
| Q4_0 | 18 | 32 | 32 | S4 | affine | -8 | no |
| Q4_K | 144 | 256 | 32 | S4 | affine | 0 | yes |
| Q5_0 | 22 | 32 | 32 | S8 | affine | -16 | no |
| Q5_K | 176 | 256 | 32 | S8 | affine | 0 | yes |
| Q6_K | 210 | 256 | 16 | S8 | affine | -32 | no |
| Q8_0 | 34 | 32 | 32 | S8 | affine | -128 | no |
| IQ4_NL | 18 | 32 | 32 | S4 | IQ4NL | 0 | no |
| IQ4_XS | 136 | 256 | 32 | S4 | IQ4NL | 0 | no |
| F32 | 4 | 1 | 1 | P32 | - | 0 | no |
| BF16 | 2 | 1 | 1 | P32 | - | 0 | no |
| F16 | 2 | 1 | 1 | P16 | - | 0 | no |

Implementation details that affect byte-exactness:

- `Q2_0`: source block is 2-byte f16 scale followed by 16 packed 2-bit code
  bytes; source element `j` is at bit `2*(j % 4)` of byte `j/4`. Canonical
  scale is the f16 widened to f32; code bias is applied to the integer before
  multiplication (`(code - 1) * scale`).
- `Q4_0` / `IQ4_NL`: low nibbles are elements 0..15, high nibbles 16..31 (not
  interleaved); code bias `-8` for Q4_0, table lookup for IQ4_NL.
- `Q4_K` / `Q5_K`: same packed 6-bit scale/min helper; low nibbles then high
  nibbles per 64-element step; group size 32; offset is `-(dmin * min)`.
- `Q3_K`: 16 groups of 16; `hmask` is re-read for both halves and its mask bits
  step by half; code is `2 bits + (hmask bit ? 4 : 0)`, bias `-4`.
- `Q5_0`: 5th code bit comes from the 32-bit `qh` field, low half bits 0..15
  and high half bits 16..31; code is 5-bit value, bias `-16`, stored in S8.
- `Q6_K`: 16 groups of 16; four quads per 32 `qh` bytes land at strides of 32;
  scale bytes are signed int8; bias `-32`.
- `Q8_0`: source int8 codes are stored as unsigned `code + 128`; bias `-128`.
- `IQ4_XS`: 8 groups of 32; 6-bit scale is `d * (ls - 32)`, with `ls` split
  across `scales_l` nibbles and `scales_h` top bits; codebook IQ4NL.
- All multi-byte source fields and all output scales/offsets are little-endian.
- Bit-exactness rule: `decode(canonical) == dequant(source)` bit for bit;
  the legacy verifier re-reads the written pack and compares against the source
  shard for every tensor (and samples the expert arena).

### 2.4 Canonical expert arena (`experts.bin`)

The canonical expert blob is fixed by `pack_layer.py` for the reference model
geometry:

```text
H = 2560, FF = 640, NE = 512, QK = 64, BLOCK_BYTES = 18 (Q2_0)
```

Per expert blob: `1,382,400` bytes.

```text
offset          size          contents
0               819,200       gate_up codes: 2*FF rows interleaved
                             g0,u0,g1,u1,... each row = H/8 = 640 bytes
819,200         409,600       down codes: H rows, FF/8 = 160 bytes each
1,228,800       102,400       gate_up scales: 2*FF rows * (H/64) blocks * 2 bytes
1,331,200        51,200       down scales: H rows * (FF/64) blocks * 2 bytes
1,382,400       end
```

- Role tensors are read as `[NE, rows, blocks_per_row, 18]` after locating the
  contiguous per-expert run `elements / NE` in the source shard. Gate and up
  rows are interleaved by row (`g0,u0,g1,u1,...`); within each Q2_0 block the
  first 2 bytes are f16 scale and the remaining 16 bytes are codes. The blob
  separates all codes planes from all scales planes.
- Layout from `pack_layer.py`: expert `e` is at
  `layer_index * NE * 1,382,400 + e * 1,382,400` in `experts.bin`; for `n`
  layers the file is `n * NE * 1,382,400` bytes, written layer by layer, each
  layer's `NE` expert blobs consecutively.
- `manifest["experts"]["layers"][l]["offset"]` gives the layer start in
  `experts.bin`; `total_bytes` is `n_layers * NE * blob_bytes`.
- The default Q4S variant uses different dimensions (Qwen4: 2560/640/512 or
  Q4S fixed 2048/512/256; Q4_K blob `3 * 512 * (2048/256) * 144 =
  1,769,472` bytes); the Q4S fix tool rewrites `native_experts.txt` for that
  layout rather than using the Q2_0 canonical blob.

### 2.5 Canonical `index.txt` (v3)

`pack_index.py` flattens `manifest.json` into text for the engine loader. It
iterates `manifest["tensors"]` in JSON object order (the manifest preserves
insertion order) and emits three header lines and 19-field rows:

```text
# <legacy-project> pack index v3  --  generated by tools/pack_index.py; do not hand-edit
# align 64 pool <pool_bytes> tensors <count>
# name file kind src_off src_bytes dst_off dst_bytes ne0 ne1 code_bits code_bias group_elems codebook has_offset codes_bytes scales_bytes offset_bytes scales_fp16 act_kind
```

`pool_bytes` is the final aligned destination cursor. Columns:

| # | column | meaning |
| ---: | --- | --- |
| 0 | `name` | tensor name |
| 1 | `file` | `0=dense.bin`, `1=embd.bin`, `2=experts.bin` |
| 2 | `kind` | engine action: `0=VERBATIM`, `1=BF16_IN_F32`, `2=F32`, `3=F16_IN_F32` |
| 3 | `src_off` | source byte offset in the source file |
| 4 | `src_bytes` | source byte span |
| 5 | `dst_off` | engine destination offset, aligned to 64 across all rows |
| 6 | `dst_bytes` | engine destination byte count |
| 7 | `ne0` | contiguous axis size |
| 8 | `ne1` | second axis size |
| 9 | `code_bits` | 0 for floats; 2/4/8 for quantized |
| 10 | `code_bias` | integer bias before multiply |
| 11 | `group_elems` | elements per scale/offset group |
| 12 | `codebook` | `1` for IQ4NL, else `0` |
| 13 | `has_offset` | `1` when an offset plane is present |
| 14 | `codes_bytes` | destination codes plane bytes |
| 15 | `scales_bytes` | destination scale plane bytes (always f32 in engine form) |
| 16 | `offset_bytes` | destination offset plane bytes (always f32 in engine form) |
| 17 | `scales_fp16` | `1` if source scale plane is f16, else `0` |
| 18 | `act_kind` | `0=Q8_0` activation, `1=Q8_K` activation |

Kind rules:

- `BF16_IN_F32` (1): source is f32 widening of bf16; destination takes the high
  16 bits; `dst_bytes = elements * 2`.
- `F16_IN_F32` (3): source is f16 promoted to f32; destination requires a real
  f32->f16 round-to-nearest-even conversion; `dst_bytes = elements * 2`.
- `F32` (2): copy 4 bytes per element.
- `VERBATIM` (0): copy straight through; used for `P16` stored as f16 and for
  canonical quantized tensors. For quantized tensors, destination plane widths
  are derived:
  - `codes_bytes = elements * code_bits / 8`;
  - `scales_bytes = ne1 * (ne0 / group_elems) * 4`;
  - `offset_bytes = ne1 * (ne0 / group_elems) * 4` when `has_offset`, else 0;
  - `dst_bytes = codes_bytes + scales_bytes + offset_bytes`.
- Source quant plane validation: `codes`, `scales`, `offsets` (when present)
  must be contiguous in manifest order; source span width is
  `ne1 * (ne0 / group_elems) * (2 or 4)` per plane according to
  `scales_fp16`/`offsets_fp16`; `src_bytes` must equal the sum of source plane
  bytes (padding between planes makes the canonical index reject the pack).
- `act_kind` mapping: `Q2_0`, `Q4_0`, `Q5_0`, `Q8_0`, `IQ4_NL` -> 0; `Q3_K`,
  `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_XS` -> 1. The index lists this explicitly
  because S-form fields alone cannot distinguish Q5_0/Q5_K or IQ4_NL/IQ4_XS.
- `scales_fp16` is the only width column in canonical `index.txt`; current real
  packs keep `offsets_fp16` false, and `pack_index.py` does not emit an
  `offsets_fp16` column. A reader that supports f16 offsets must take that bit
  from `manifest.json` rather than this index.
- Canonical index has no `ne2` column; only `ne0`/`ne1` are emitted.
- Producer docstring discrepancy: `pack_index.py`'s module comment says non-quantized
  rows carry `codes_bytes == dst_bytes`, but its actual row builder initializes
  the three plane sizes to zero and never assigns `codes_bytes` in the float
  branches. Reference output (and the synthetic fixture, whose rows match the
  reference generator) therefore emits `0 0 0` for `codes_bytes`, `scales_bytes`,
  and `offset_bytes` on `P16`/`P32` rows. `dst_bytes` is authoritative for
  non-quantized rows; BitInf should not require `codes_bytes == dst_bytes`.

## 3. Native pack (`iq_pack.py`)

### 3.1 `index.txt` v3/v4

Native `index.txt` is produced by `iq_pack.py` (not `pack_index.py`) and has no
column-name header line. First two lines are:

```text
# <legacy-project> pack index v3 -- generated by tools/iq_pack.py (native experts) from <shard1-name>
# align 64 pool <pool_bytes> tensors <count>
```

If any row has a nonzero third dimension `ne2`, the version is `v4` and every
normal row has 20 fields; otherwise rows are v3 and `ne2` is dropped (19
fields). Native v3 fields:

```text
name file kind src_off src_bytes dst_off dst_bytes ne0 ne1
code_bits code_bias group_elems codebook has_offset
codes_bytes scales_bytes offset_bytes scales_fp16 act_kind
```

Native v4 inserts `ne2` immediately after `ne1` (index 9); all later columns
shift by one. Producer rows use these kind values, distinct from canonical
`pack_index.py` kinds:

| kind | meaning | stored bytes |
| ---: | --- | --- |
| 0 | native GGUF tensor served from the source shard | none; offsets/bytes are zero; `code_bits=8`, `group_elems=32` placeholders, `codebook/has_offset=0`, all plane bytes/scales_fp16/act_kind 0 |
| 2 | f32 tensor in `dense.bin` (or base file) | raw little-endian f32 |
| 3 | f32 source bytes in `dense.bin`, engine narrows to f16 at load | source `src_bytes = elements*4`, destination `dst_bytes = elements*2` |
| 4 | bf16 tensor | raw little-endian bf16 |
| 5 | f16 tensor | raw little-endian f16 |

`file` values emitted by native packs:

- `0`: `dense.bin` (standalone native packs put all non-expert tensors,
  including token embedding/output, here);
- `1`: `embd.bin` (possible when reusing a base canonical index);
- `3`: `extra.bin` (raw bf16 tensors added on top of a base pack);
- other file IDs are source-pack metadata and should be resolved from the
  corresponding pack directory.

For converted float rows, `code_bits=0`, `code_bias=0`, `group_elems=1`, and
all plane bytes are zero. For `kind=0` native rows, `src_off/src_bytes` and
`dst_off/dst_bytes` are zero and the shape is carried only to let the reader
look up the tensor in the source GGUF.

`--base` packs:

- `dense.bin` is hard-linked (or copied) from the base canonical pack.
- Float tensors identical to the base keep their base index rows.
- Tensors that are quantized in the base but float in the new model go to
  `extra.bin` as raw bf16 (`kind=4`, `file=3`) and reference `extra.bin`
  offsets; no other conversions are allowed in the `--base` path.
- `--compat-bf16` is rejected together with `--base`.

An anomaly in the producer: `index_from_base()` creates 19-field rows for
extra/native entries while copying base rows that may be 20-field v4 rows; if
a v4 base is mixed with an extra entry, the written file can have mixed row
lengths. The reader should treat a missing `ne2` as zero when the header is v4
and reject only inconsistent/truncated rows.

### 3.2 `native_experts.txt` (v3/v4/v5/v6)

This text file is the completion marker and expert lookup table for native
packs. All headers have the form `# <legacy-project> native experts ...`.

**v3** (all roles in one shard):

```text
# <legacy-project> native experts v3: layer gu_type d_type offset blob_bytes gate_off up_off down_off [shard] (n_expert <n>, total <bytes>; absolute offsets in <shard1>, or in the named shard beside it)
<layer> <gu_type> <d_type> <offset> <blob_bytes> <gate_off> <up_off> <down_off> [shard]
```

- `layer`: contiguous expert-block ordinal starting at 0 (for a model with a
  dense prefix, this is `block - first_expert_block`; the tensor names still
  use the block number).
- `gu_type`, `d_type`: numeric GGML quantization type IDs of gate/up and down
  (gate and up must share a type).
- `offset`: byte offset of this layer's expert 0 in `experts.bin`.
- `blob_bytes`: bytes per expert in this layer; a native blob is
  `gate | up | down` raw GGUF role slices (see §3.3). Blob size may vary by
  layer.
- `gate_off`, `up_off`, `down_off`: absolute byte offsets in the named source
  shard file (data-section start + tensor offset), not pack offsets. Each role
  may reside in a different shard; `data_start` must be computed per role's
  shard.
- Optional `shard`: omitted or empty means the first shard; a single filename
  means all three roles are in that shard; `gate,up,down` (three comma-separated
  names, empty field allowed for the first shard) means per-role shards.

**v4** is emitted when any layer's roles are split across shards. Its header
adds ` - per role where the column is gate,up,down` after the base description;
the row schema is the same.

**v5** is v3/v4 with the header marker changed to `v5` and a suffix
` - v5: Hadamard-folded experts, see hadamard.txt`. It requires `hadamard.txt`
and tells a reader that expert inputs need the normalized Sylvester-Walsh
Hadamard rotation described in that sidecar. A reader that does not implement
rotation must refuse v5 rather than run folded weights unrotated.

**v6** is the Q4S per-expert format written by the Q4S fix tool:

```text
# <legacy-project> native experts v6 (n_expert <n>)
sk <layer> <expert> <gu_code> <dn_code> <dn_off> <body_bytes> <sxd_off>
```

Here `gu_code` and `dn_code` are S_K codes (1..8), `dn_off < body_bytes`,
`body_bytes > 0`, and `sxd_off` is currently 0. The tool reads 32-byte entries
from Section 3 of the legacy container: `<HBBHHQIIII>` =
`(expert_id, gu_code, dn_code, cluster, flags, body_offset, body_bytes,
dn_off, aux0, aux1)`. Active entries are grouped by `layer = index / n_expert`
and `expert = index % n_expert`; trailing all-zero entries are padding, and any
non-zero entry after padding is rejected. The default `n_expert` for this
format is 256. The default non-Q4S mode rewrites only the v3/v4 table's
`offset` and `blob_bytes` columns to the fixed Q4S blob
`3 * 512 * (2048/256) * 144 = 1,769,472` bytes.

### 3.3 Native `experts.bin`, `experts.bin.src.json`, `hadamard.txt`

When present, native `experts.bin` is a layer-major array of `n_expert` blobs.
For each layer:

```text
blob = gate_raw_slice || up_raw_slice || down_raw_slice [ || nvfp4_tail ]
```

- The three role slices are the raw GGML block bytes of each expert as they
  appear in the source shard; they are not re-encoded into S2/S4/S8 planes.
- `blob_bytes` may differ per layer because the mixed quantizations are stored
  as-is.
- If any role is `NVFP4`, a 16-byte tail `{s_gate, s_up, s_down, 0}` of four
  little-endian f32 values is appended after down. A non-NVFP4 projection in a
  mixed layer uses `1.0` in its tail slot. NVFP4 always forces an
  `experts.bin` file because the GGUF does not contain the scales.
- Layer `l` starts at `native_experts.txt` `offset`; expert `e` within the
  layer starts at `offset + e * blob_bytes`.

`experts.bin.src.json` (schema 1):

```json
{
  "schema": 1,
  "shards": [{"name": "model-00001-of-00003.gguf", "size": 123}],
  "native_experts_sha256": "sha256 of the exact native_experts.txt bytes",
  "bytes": 123456
}
```

A cached `experts.bin` is reused only when its size and sidecar match the
current model and sampled expert blobs still match; otherwise it must be
rewritten or refused. Without `experts.bin`, the engine resolves the native
expert slices directly from `gate_off/up_off/down_off` in the named shards.
`--experts-bin` forces writing it; `--skip-experts` leaves the source-GGUF
path.

`hadamard.txt` (for v5):

```text
# <legacy-project> hadamard v1: prism.hadamard (normalized-sylvester-walsh-hadamard, input-last-dimension, sign_mode <identity|explicit>), written by tools/iq_pack.py
block <block_size>
signs <width> <+1/-1 ...>          # optional, repeated per width for explicit mode
layer <l> <gate0/1> <up0/1> <down0/1>
```

`block_size` must divide the rotated expert widths; gate and up must be folded
together; Q2_0 experts cannot be Hadamard-folded; active layers list which of
gate/up/down are folded. Explicit mode supplies sign vectors for every rotated
width.

### 3.4 Dense and conversion sidecars

`iq_pack.py` writes `dense.bin` (standalone) or reuses a base `dense.bin` plus
`extra.bin`. It may write:

```text
conversions.json
{
  "schema": 1,
  "tool": "tools/iq_pack.py",
  "compat_bf16": false,
  "source_shards": [{"name": "...", "size": 123}],
  "tensors": [{
    "name": "...", "shard": "...", "src_type": "F32", "dst_type": "BF16",
    "method": "...", "exact": true, "max_abs_err": 0.0,
    "source_sha256": "..."
  }]
}
```

`compat-bf16.json` records the rounded conversions; rows in `conversions.json`
for exact conversions may exist without a `compat-bf16.json` entry. Native
float tensors are converted to the engine's required form (BF16 routers,
norms, hyper-connection projections; F32/RMSNorm; F16 PLE conv; etc.) with
F16/F32/BF16 rules described in `iq_pack.py`'s `FORM`/`convert()` functions.
Every conversion record includes source bytes' SHA-256.

## 4. MTP runtime pack (`mtp_rt.py`)

The MTP drafter directory is independent of the main pack index formats:

- `dense.bin` + `dense.txt`: every non-expert tensor. Offsets are 256-byte
  aligned. `dense.txt` rows are:

  ```text
  <short-name> <kind> <rows> <cols> <offset> <bytes>
  ```

  `kind` is `q8_0`, `bf16`, or `f32`. `mtp.layers.0.` and `layers.0.` prefixes
  are stripped. F32 tensors (norm weights) get `+1.0` (Gemma RMSNorm
  convention) and are stored f32 with `rows=1, cols=size`. BF16 tensors whose
  short name is in the Q8 projection set are quantized to Q8_0: 32-element
  blocks of 34 bytes = 2-byte little-endian fp16 `d = amax/127` followed by
  32 int8 codes `sign(v) * floor(abs(v)+0.5)`; other BF16 tensors stay raw
  little-endian bf16.
- `experts.bin`:
  - Q2_0 gate/up and down: same S2 blob layout as §2.4 with `H`, `FF`, `NE`
    taken from the file's tensor shapes; blob bytes =
    `3 * (H * FF * 18 / 64)`; gate/up rows interleaved, codes plane then fp16
    scales plane. No `experts.txt` is written for this Q2_0 form
    (backward-compatible with older runtime directories).
  - Native types (Q4_0, IQ4_NL, Q8_0, etc.): `NativeExpertLayout` per expert =
    `[gate rows (FF rows) | up rows (FF rows) | down rows (H rows)]`, each row
    `(width / block_elems) * block_bytes` raw GGML blocks. `experts.txt`
    records:

    ```text
    format native
    gu_type <numeric GGML type id>
    d_type <numeric GGML type id>
    n_expert <n>
    n_embd <h>
    n_ff <ff>
    blob_bytes <bytes>
    ```

  Q2_0 `blob_of()` is identical in structure to the canonical S2 blob but
  takes the dimensions from the file; native blobs are raw source blocks, not
  canonical planes.

## 5. Shard rules

`iq_pack.py`'s `Model` and GGUF reader enforce split-file discipline:

1. The input shard 1 name must match `-<5-digit shard>-of-<5-digit total>.gguf`
   for split discovery. Every shard in the family must exist; missing shards
   are an error. A single-file model with metadata `split.count > 1` but no
   matching filename is refused.
2. Shard 1 (index 0) must carry `general.architecture`. Every shard must
   declare consistent `split.count` (equals number of files), `split.no`
   (zero-based), and `split.tensors.count` (if present). The sum of tensor
   counts across shards must equal `split.tensors.count` if declared.
3. Each tensor is read relative to that shard's own data-section start:
   `absolute_offset = data_start(shard) + tensor.offset`. `data_start` differs
   per shard and must not be reused across shards.
4. Duplicate tensor names across shards are refused; out-of-range or truncated
   tensors are refused.
5. Shards may split layers arbitrarily. A layer split across shards uses the
   `gate,up,down` shard column in `native_experts.txt`; `gate_off/up_off/
   down_off` are absolute offsets in their respective role shards. v4 is used
   only when at least one layer is split.
6. In canonical packs, shard 2 is not copied; `manifest.shard2_tensor` points
   to the PLE tensor (`per_layer_token_embd.weight`) in shard 2. `source`
   SHA-256 fields may be absent when `--skip-hash` was used; if present, a
   full verify checks them against the source shard.
7. The sidecar `experts.bin.src.json` records shard names/sizes and the hash of
   `native_experts.txt`; a reused experts file must match both the current
   model and the sampled blob check.

## 6. What BitInf needs for lazy loading

A BitInf loader should keep the following model and avoid slurping whole
packs:

1. **Detect family and version**
   - `manifest.json` + canonical `index.txt` -> canonical pack; parse the
     `pack_index.py` 3-line header (column names present) and 19-field rows.
   - `native_experts.txt` + `index.txt` -> native pack; parse `iq_pack.py`'s
     two-line header (no column header). Determine v3 vs v4 from the header
     and use row length (`19` vs `20`); tolerate a missing `ne2` as zero in v4
     (mixed-row anomaly above).
   - MTP runtime packs use `dense.txt` / `experts.txt` and have no main
     `index.txt`; parse those separately.
2. **Descriptor table, not payload**: load index rows into a `TensorRef`:
   `{name, file_id/source_path, src_off, src_bytes, dst_off, dst_bytes,
   shape:[ne0,ne1,ne2], kind, code_bits, code_bias, group_elems, codebook,
   has_offset, codes_bytes, scales_bytes, offset_bytes, scales_fp16, act_kind}`.
   For native `kind=0`, mark the tensor as `SourceGguf` and retain the name;
   resolve it by parsing the source shard metadata and locating the tensor in
   the shard's tensor table. For native `kind` 2/3/4/5, read bytes from the
   file named by `file_id`; `kind=3` narrows f32 source to f16 at load.
3. **Expert table**: parse `native_experts.txt` into per-layer entries with
   `{layer, gu_type, d_type, offset, blob_bytes, gate_off, up_off, down_off,
   per-role shard}`. Resolve each role's absolute offset with that shard's
   data-section start. For canonical packs, parse `manifest.experts` and use
   the fixed plane offsets / blob size from manifest, not hard-coded constants
   (supporting alternate geometries such as Q4S). For native packs, if
   `experts.bin` exists and its sidecar matches, read blob slices from it; else
   read each role slice directly from the named shard. NVFP4 requires the
   `experts.bin` tail.
4. **Lazy spans**: mmap or `pread` only the requested tensor/plane ranges;
   validate `src_off + src_bytes <= file_len`, `dst_off` alignment and plane
   sums before use. Keep small dense/norm tensors cached, and cache decoded
   expert blobs by `(layer, expert)`/`(layer, role)`. This is the key to
   avoiding loading multi-tens-of-GiB arenas.
5. **Decode rules**:
   - Canonical quantized tensors: read `codes` plane, unpack LSB-first
     (`per = 8 / code_bits`), read `scales` as f16/f32 per `scales_fp16`,
     read `offsets` if present (f16/f32 per manifest; canonical index lacks the
     offsets-width bit), apply `codebook(code) * scale + offset`. Use one
     consistent integer-bias-before-multiply order to preserve bit-exactness.
   - Canonical float kinds: 0 copy; 1 take high 16 bits of f32 (bf16); 2 copy
     f32; 3 real round-to-nearest-even f32->f16. Destination plane sizes from
     index may differ from source widths for quant/float conversion.
   - Native `kind=0`: hand the source tensor name to a native GGML reader over
     the shard; do not expect dense/embd bytes. Native converted kinds are raw
     f32/bf16/f16 (or f32 source that the loader narrows for kind 3).
6. **Validation gates**: verify header pool vs computed aligned destination,
   plane-sum/width consistency, `native_experts.txt`/sidecar hash, shard split
   keys/tensor count, and completion markers (`manifest.json` last for
   canonical; `native_experts.txt` last for native). Refuse stale
   `experts.bin`; do not let an old index pair with a new data file.
7. **Optional features to wire explicitly**: v5 Hadamard rotation from
   `hadamard.txt`; v6 Q4S per-expert rows; NVFP4 tail; `extra.bin` file ID 3;
   MTP Q8_0/BF16/F32 dense layouts; `engram_token_map.bin` as i4; `--base`
   dense hardlink/copy; and source shard 2 PLE lookup.

A minimal lazy-load API in BitInf should therefore expose:

```text
Pack::open(dir) -> { family, index, tensor_refs, expert_table, shard_map }
Pack::read_tensor(name) -> lazy decoded view or raw bytes per kind
Pack::read_expert(layer, expert, role) -> lazy raw blob or decoded view
Pack::read_dense_slice(name, offset, len) -> bytes for staged reads
```

The reader must not materialize `experts.bin` or source shards eagerly, and
must not assume all tensors live in one file.

## 7. Synthetic fixture plan and validation

`scripts/make-pack-fixture.py` creates small structural fixtures under
`--out` (default `/tmp/bitinf-pack-fixture`):

- `canonical/`:
  - `manifest.json` (`format: "bitinf-pack"`, align 64, one synthetic layer,
    2 experts, tiny `experts.bin` blob),
  - `dense.bin` with F32/P32, BF16/P32, Q2_0/S2, Q4_K/S4 (offset plane), and
    IQ4_NL/S4 (codebook) tensors,
  - `embd.bin` with F16/P16,
  - `experts.bin` with 2 synthetic expert blobs,
  - `index.txt` in canonical 19-column v3 layout with header `bitinf`.
- `native/`:
  - `dense.bin` with an f32 tensor,
  - `extra.bin` with a bf16 tensor,
  - `index.txt` in native v4 layout (20 columns, `ne2` present),
  - `experts.bin` with 2 experts × 64-byte synthetic blobs,
  - `native_experts.txt` v4 with per-role shard names,
  - `experts.bin.src.json` matching the table hash.

The script validates:

- all row field counts and header versions;
- alignment of every segment/plane offset;
- `pool_bytes` equals the computed aligned destination cursor;
- plane spans and plane byte sums match manifest/index declarations;
- `experts.bin` size equals `layers * n_expert * blob_bytes`;
- sidecar hash equals the exact `native_experts.txt` bytes.

The fixture is structural, not a real model: tiny shapes are intentionally not
the fixed 2560/640/512 geometry, fake shard names are not real GGUF files, and
no tensor decode is expected to match a model. It is intended to gate the
parser/lazy-descriptor code; real-pack validation should additionally run the
reference verifier against a real source shard when one is available.

## 8. Reference gaps and cautions

- No sample pack is checked into the reference tree; all examples above are
  code-derived. The reference verifier is the oracle for real packs.
- Canonical `index.txt` lacks `ne2` and `offsets_fp16`; canonical shapes are
  treated as 2-D, and f16 offsets are only representable in `manifest.json`.
  BitInf's canonical index extension should either read `manifest.json` or add
  explicit fields in a new version.
- Canonical index generation rejects non-contiguous quantized planes; the
  producer's 64-byte alignment works for real model dimensions but padding
  between planes would break the derived-width check.
- Native `index.txt` v3/v4 has two different `kind` namespaces from canonical
  `pack_index.py`; never dispatch on `kind` alone. Use the pack family and
  version.
- Native v4 mixed base/extra rows can have 19 fields while other rows have
  20; treat missing `ne2` as zero.
- `native_experts.txt` offsets are absolute shard offsets; the reader must
  compute per-shard data-section starts from GGUF metadata. A shard split can
  occur within one layer's roles.
- v5 Hadamard rotation, v6 Q4S per-expert tables, and NVFP4 tails are distinct
  layout/algorithm contracts; a loader that does not implement each must reject
  the corresponding pack rather than treat bytes as ordinary experts.
- MTP runtime has its own `dense.txt`/`experts.txt` schema and 256-byte dense
  alignment; do not feed it into the main pack index parser.
- The canonical builder's fixed Q2_0 geometry and the Q4S fix tool's fixed
  Q4_K blob are model-family-specific constants; the manifest/table fields are
  authoritative where present.
- `pack_index.py` relies on manifest JSON object order and the manifest builder
  writes insertion order; a JSON parser that reorders keys can change
  `dst_off` assignments. BitInf should sort/preserve explicitly or regenerate
  its own index with a stable order.
- The canonical index generator's float-row plane-size columns are zero despite
  its module docstring claiming `codes_bytes == dst_bytes`; use `dst_bytes` (see
  §2.5).
