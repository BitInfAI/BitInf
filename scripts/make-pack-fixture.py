#!/usr/bin/env python3
"""Create tiny structural BitInf pack fixtures and validate their layouts.

The fixtures are deliberately small and are not decodable real models.  They
exercise the canonical pack manifest/index/plane layout and the native pack
index/native_experts/sidecar layout described in docs/pack-format.md.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import struct
from pathlib import Path

ALIGN = 64
IQ4NL = [-127, -104, -83, -65, -49, -35, -22, -10,
         1, 13, 25, 38, 53, 69, 89, 113]


def align_up(value: int, align: int = ALIGN) -> int:
    return (value + align - 1) // align * align


def pack_codes(codes: list[int], bits: int) -> bytes:
    if bits == 8:
        return bytes(code & 0xFF for code in codes)
    per = 8 // bits
    if len(codes) % per:
        raise ValueError(f"{len(codes)} codes is not a multiple of {per}")
    out = bytearray()
    for index in range(0, len(codes), per):
        byte = 0
        for slot in range(per):
            byte |= (int(codes[index + slot]) & ((1 << bits) - 1)) << (slot * bits)
        out.append(byte)
    return bytes(out)


def put_plane(buf: bytearray, data: bytes) -> dict:
    pad = (-len(buf)) % ALIGN
    buf.extend(b"\0" * pad)
    offset = len(buf)
    buf.extend(data)
    return {"offset": offset, "bytes": len(data)}


def plane_bytes(scales: list[float], fp16: bool) -> bytes:
    if fp16:
        return struct.pack(f"<{len(scales)}e", *scales)
    return struct.pack(f"<{len(scales)}f", *scales)


def make_float(
    buf: bytearray,
    name: str,
    file: str,
    source_type: str,
    form: str,
    shape: list[int],
    values: bytes,
    values_fp16: bool,
    block_bytes: int,
) -> dict:
    plane = put_plane(buf, values)
    elements = shape[0] * (shape[1] if len(shape) > 1 else 1)
    return {
        "name": name,
        "source_type": source_type,
        "form": form,
        "codebook": None,
        "code_bias": 0,
        "has_offset": False,
        "block_elems": 1,
        "block_bytes": block_bytes,
        "group_elems": 1,
        "shape": shape,
        "source_offset": 0,
        "elements": elements,
        "values_fp16": values_fp16,
        "values": plane,
        "file": file,
    }


def make_quant(
    buf: bytearray,
    name: str,
    file: str,
    source_type: str,
    form: str,
    shape: list[int],
    codes: list[int],
    scales: list[float],
    offsets: list[float] | None,
    scales_fp16: bool,
    offsets_fp16: bool,
    code_bias: int,
    group_elems: int,
    codebook: str | None,
    has_offset: bool,
    block_elems: int,
    block_bytes: int,
) -> dict:
    elements = shape[0] * (shape[1] if len(shape) > 1 else 1)
    if len(codes) != elements:
        raise ValueError(f"{name}: {len(codes)} codes for {elements} elements")
    bits = {"S2": 2, "S4": 4, "S8": 8}[form]
    code_plane = put_plane(buf, pack_codes(codes, bits))
    scale_plane = put_plane(buf, plane_bytes(scales, scales_fp16))
    if scale_plane["offset"] != code_plane["offset"] + code_plane["bytes"]:
        raise ValueError(f"{name}: codes/scales planes are not contiguous")
    entry = {
        "name": name,
        "source_type": source_type,
        "form": form,
        "codebook": codebook,
        "code_bias": code_bias,
        "has_offset": has_offset,
        "block_elems": block_elems,
        "block_bytes": block_bytes,
        "group_elems": group_elems,
        "shape": shape,
        "source_offset": 0,
        "elements": elements,
        "code_bits": bits,
        "codes": code_plane,
        "scales": scale_plane,
        "scales_fp16": scales_fp16,
        "file": file,
    }
    if has_offset:
        if offsets is None:
            raise ValueError(f"{name}: has_offset without offsets")
        offset_plane = put_plane(buf, plane_bytes(offsets, offsets_fp16))
        if offset_plane["offset"] != scale_plane["offset"] + scale_plane["bytes"]:
            raise ValueError(f"{name}: scales/offsets planes are not contiguous")
        entry["offsets"] = offset_plane
        entry["offsets_fp16"] = offsets_fp16
    return entry


def canonical_row(
    name: str,
    entry: dict,
    dst_off: int,
) -> tuple[list[str], int]:
    shape = entry["shape"]
    ne0 = int(shape[0]) if len(shape) > 0 else 0
    ne1 = int(shape[1]) if len(shape) > 1 else 0
    elements = int(entry["elements"])
    source_type = entry["source_type"]
    codes_bytes = scales_bytes = offset_bytes = 0
    scales_fp16 = 0
    act_kind = 0
    if "values" in entry:
        src_off = int(entry["values"]["offset"])
        src_bytes = int(entry["values"]["bytes"])
    else:
        planes = [entry[k] for k in ("codes", "scales", "offsets") if k in entry]
        lo = min(int(plane["offset"]) for plane in planes)
        hi = max(int(plane["offset"]) + int(plane["bytes"]) for plane in planes)
        src_off, src_bytes = lo, hi - lo
        if src_bytes != sum(int(plane["bytes"]) for plane in planes):
            raise ValueError(f"{name}: source planes are not contiguous")
        codes_bytes = elements * int(entry["code_bits"]) // 8
        groups_per_row = ne0 // int(entry["group_elems"])
        scales_bytes = ne1 * groups_per_row * 4
        offset_bytes = ne1 * groups_per_row * 4 if entry.get("has_offset") else 0
        scales_fp16 = 1 if entry.get("scales_fp16") else 0
        if source_type in {"Q3_K", "Q4_K", "Q5_K", "Q6_K", "IQ4_XS"}:
            act_kind = 1
    values_fp16 = bool(entry.get("values_fp16"))
    if source_type == "BF16":
        kind, dst_bytes = 1, elements * 2
    elif source_type == "F16" and not values_fp16:
        kind, dst_bytes = 3, elements * 2
    elif source_type == "F16":
        kind, dst_bytes = 0, src_bytes
    elif source_type == "F32":
        kind, dst_bytes = 2, elements * 4
    else:
        kind, dst_bytes = 0, codes_bytes + scales_bytes + offset_bytes
    file_id = {"dense.bin": 0, "embd.bin": 1, "experts.bin": 2}[entry["file"]]
    row = [
        name, str(file_id), str(kind), str(src_off), str(src_bytes),
        str(dst_off), str(dst_bytes), str(ne0), str(ne1),
        str(int(entry.get("code_bits") or 0)), str(int(entry.get("code_bias") or 0)),
        str(int(entry.get("group_elems") or 0)),
        "1" if entry.get("codebook") == "IQ4NL" else "0",
        "1" if entry.get("has_offset") else "0",
        str(codes_bytes), str(scales_bytes), str(offset_bytes),
        str(scales_fp16), str(act_kind),
    ]
    return row, dst_bytes


def build_canonical(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    dense = bytearray()
    embd = bytearray()
    tensors: dict[str, dict] = {}

    def add(entry: dict) -> None:
        if entry["name"] in tensors:
            raise ValueError(f"duplicate tensor {entry['name']}")
        tensors[entry["name"]] = entry

    add(make_float(dense, "dense.f32", "dense.bin", "F32", "P32", [2, 2],
                   struct.pack("<4f", 1.0, -2.0, 0.5, 3.25), False, 4))
    add(make_float(dense, "dense.bf16", "dense.bin", "BF16", "P32", [2, 2],
                   struct.pack("<4f", 1.5, -0.25, 0.0, 2.0), False, 2))
    add(make_quant(dense, "dense.q2", "dense.bin", "Q2_0", "S2", [256, 1],
                   [(i * 7 + 1) % 4 for i in range(256)],
                   [1.0, 0.5, 0.25, 0.125], None, True, False,
                   -1, 64, None, False, 64, 18))
    add(make_quant(dense, "dense.q4k", "dense.bin", "Q4_K", "S4", [512, 1],
                   [(i * 5) % 16 for i in range(512)],
                   [0.25 + (g % 5) * 0.125 for g in range(16)],
                   [-0.5 + (g % 3) * 0.25 for g in range(16)],
                   False, False, 0, 32, None, True, 256, 144))
    add(make_quant(dense, "dense.iq4", "dense.bin", "IQ4_NL", "S4", [256, 1],
                   [(i * 3 + 2) % 16 for i in range(256)],
                   [0.125 * (g + 1) for g in range(8)],
                   None, False, False, 0, 32, "IQ4NL", False, 32, 18))
    add(make_float(embd, "token_embd.weight", "embd.bin", "F16", "P16", [4, 1],
                   struct.pack("<4e", 0.5, -1.0, 2.0, 0.0), True, 2))

    experts = bytes((i * 13) % 251 for i in range(256))
    manifest = {
        "format": "bitinf-pack",
        "format_version": 1,
        "source": {"shard1": "mini-00001-of-00002.gguf",
                   "shard2": "mini-00002-of-00002.gguf"},
        "n_layers": 1,
        "align": ALIGN,
        "codebooks": {"IQ4NL": IQ4NL},
        "tensors": tensors,
        "experts": {
            "blob_bytes": 128,
            "offsets": {"gate_up_codes": 0, "down_codes": 32,
                        "gate_up_scales": 96, "down_scales": 112},
            "layers": [{"layer": 0, "offset": 0,
                        "role_offsets": {"gate": 4096, "up": 8192, "down": 12288}}],
            "total_bytes": 256,
            "scales_fp16": True,
            "source_type": "Q2_0",
            "form": "S2",
        },
        "n_experts_per_layer": 2,
    }
    rows: list[list[str]] = []
    dst = 0
    for name, entry in tensors.items():
        row, dst_bytes = canonical_row(name, entry, dst)
        rows.append(row)
        dst = align_up(dst + dst_bytes)
    manifest["files"] = {"dense.bin": len(dense), "embd.bin": len(embd),
                         "experts.bin": len(experts)}
    (out / "dense.bin").write_bytes(dense)
    (out / "embd.bin").write_bytes(embd)
    (out / "experts.bin").write_bytes(experts)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    header = [
        "# bitinf pack index v3  --  generated by scripts/make-pack-fixture.py; do not hand-edit",
        f"# align {ALIGN} pool {dst} tensors {len(rows)}",
        "# name file kind src_off src_bytes dst_off dst_bytes ne0 ne1 code_bits code_bias "
        "group_elems codebook has_offset codes_bytes scales_bytes offset_bytes scales_fp16 act_kind",
    ]
    text = "\n".join(header + [" ".join(row) for row in rows]) + "\n"
    (out / "index.txt").write_text(text, encoding="utf-8", newline="\n")


def build_native(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    dense = struct.pack("<4f", 1.0, 2.0, 3.0, 4.0)
    extra = struct.pack("<4H", 0x3F80, 0xC000, 0x3F00, 0x4040)
    experts = bytes((i * 17) % 253 for i in range(128))
    (out / "dense.bin").write_bytes(dense)
    (out / "extra.bin").write_bytes(extra)
    (out / "experts.bin").write_bytes(experts)

    rows = [
        ["native.f32", "0", "2", "0", str(len(dense)), "0", str(len(dense)),
         "2", "2", "0", "0", "0", "1", "0", "0", "0", "0", "0", "0", "0"],
        ["native.served3d", "0", "0", "0", "0", "0", "0",
         "2", "2", "2", "8", "0", "32", "0", "0", "0", "0", "0", "0", "0"],
        ["native.bf16", "3", "4", "0", str(len(extra)), "0", str(len(extra)),
         "2", "2", "0", "0", "0", "1", "0", "0", "0", "0", "0", "0", "0"],
    ]
    dst = 0
    for row in rows:
        row[5] = str(dst)
        dst = align_up(dst + int(row[6]))
    header = [
        "# bitinf pack index v4 -- generated by scripts/make-pack-fixture.py (native experts) from mini-00001-of-00003.gguf",
        f"# align {ALIGN} pool {dst} tensors {len(rows)}",
    ]
    text = "\n".join(header + [" ".join(row) for row in rows]) + "\n"
    (out / "index.txt").write_text(text, encoding="utf-8", newline="\n")

    native_table = (
        "# bitinf native experts v4: layer gu_type d_type offset blob_bytes gate_off up_off down_off "
        "[shard | gate,up,down] (n_expert 2, total 128; absolute offsets in mini-00001-of-00003.gguf, "
        "or in the named shard beside it - per role where the column is gate,up,down)\n"
        "0 2 2 0 64 4096 8192 12288 gate,up,down\n"
    )
    (out / "native_experts.txt").write_text(native_table, encoding="utf-8", newline="\n")
    sidecar = {
        "schema": 1,
        "shards": [
            {"name": "mini-00001-of-00003.gguf", "size": 1048576},
            {"name": "mini-00002-of-00003.gguf", "size": 1048576},
            {"name": "mini-00003-of-00003.gguf", "size": 1048576},
        ],
        "native_experts_sha256": hashlib.sha256(native_table.encode("utf-8")).hexdigest(),
        "bytes": len(experts),
    }
    (out / "experts.bin.src.json").write_text(json.dumps(sidecar, indent=1) + "\n", encoding="utf-8")


def validate_canonical(out: Path) -> None:
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    lines = (out / "index.txt").read_text(encoding="utf-8").splitlines()
    if lines[0].split()[1:5] != ["bitinf", "pack", "index", "v3"]:
        raise ValueError("canonical header is not bitinf pack index v3")
    align = int(lines[1].split()[2])
    pool = int(lines[1].split()[4])
    count = int(lines[1].split()[6])
    rows = [line.split() for line in lines[3:] if line and not line.startswith("#")]
    if len(rows) != count or len(rows) != len(manifest["tensors"]):
        raise ValueError("canonical row count mismatch")
    if align != manifest["align"]:
        raise ValueError("canonical alignment mismatch")
    files = {0: out / "dense.bin", 1: out / "embd.bin", 2: out / "experts.bin"}
    for row in rows:
        if len(row) != 19:
            raise ValueError(f"canonical row has {len(row)} fields")
        name, file_id, src_off, src_bytes = row[0], int(row[1]), int(row[3]), int(row[4])
        dst_off, dst_bytes = int(row[5]), int(row[6])
        if dst_off % align:
            raise ValueError(f"{name}: destination offset is not aligned")
        data = files[file_id].read_bytes()
        if src_off + src_bytes > len(data):
            raise ValueError(f"{name}: source span is out of bounds")
        entry = manifest["tensors"][name]
        if "values" in entry:
            if entry["values"]["offset"] != src_off or entry["values"]["bytes"] != src_bytes:
                raise ValueError(f"{name}: values plane mismatch")
        else:
            planes = [entry[k] for k in ("codes", "scales", "offsets") if k in entry]
            if src_bytes != sum(p["bytes"] for p in planes):
                raise ValueError(f"{name}: canonical planes are not contiguous")
            if int(row[13]) != int(bool(entry.get("has_offset"))):
                raise ValueError(f"{name}: has_offset mismatch")
        if dst_off + dst_bytes > pool:
            raise ValueError(f"{name}: destination span exceeds pool")
    if manifest["files"]["experts.bin"] != len((out / "experts.bin").read_bytes()):
        raise ValueError("canonical experts.bin size mismatch")
    expected_pool = 0
    for row in rows:
        expected_pool = align_up(expected_pool + int(row[6]), align)
    if expected_pool != pool:
        raise ValueError(f"canonical pool {pool} != computed {expected_pool}")
    print(f"canonical: {len(rows)} tensors, pool {pool} B, dense {manifest['files']['dense.bin']} B, "
          f"embd {manifest['files']['embd.bin']} B, experts {manifest['files']['experts.bin']} B")


def validate_native(out: Path) -> None:
    lines = (out / "index.txt").read_text(encoding="utf-8").splitlines()
    if lines[0].split()[1:5] != ["bitinf", "pack", "index", "v4"]:
        raise ValueError("native header is not bitinf pack index v4")
    align = int(lines[1].split()[2])
    pool = int(lines[1].split()[4])
    count = int(lines[1].split()[6])
    rows = [line.split() for line in lines[2:] if line and not line.startswith("#")]
    if len(rows) != count:
        raise ValueError("native row count mismatch")
    for row in rows:
        if len(row) != 20:
            raise ValueError(f"native v4 row has {len(row)} fields")
        dst_off, dst_bytes = int(row[5]), int(row[6])
        if dst_off % align:
            raise ValueError(f"{row[0]}: destination offset is not aligned")
        if int(row[1]) in (0, 3):
            path = out / ("dense.bin" if row[1] == "0" else "extra.bin")
            data = path.read_bytes()
            if int(row[3]) + int(row[4]) > len(data):
                raise ValueError(f"{row[0]}: source span out of bounds")
    expected_pool = 0
    for row in rows:
        expected_pool = align_up(expected_pool + int(row[6]), align)
    if expected_pool != pool:
        raise ValueError(f"native pool {pool} != computed {expected_pool}")
    table = (out / "native_experts.txt").read_text(encoding="utf-8")
    header = table.splitlines()[0]
    if "native experts v4:" not in header:
        raise ValueError("native experts header is not v4")
    data_rows = [line.split() for line in table.splitlines() if line and not line.startswith("#")]
    if len(data_rows) != 1 or len(data_rows[0]) != 9:
        raise ValueError("native experts row shape mismatch")
    sidecar = json.loads((out / "experts.bin.src.json").read_text(encoding="utf-8"))
    if sidecar["native_experts_sha256"] != hashlib.sha256(table.encode("utf-8")).hexdigest():
        raise ValueError("native experts sidecar hash mismatch")
    if sidecar["bytes"] != len((out / "experts.bin").read_bytes()):
        raise ValueError("native experts.bin size mismatch")
    if len((out / "experts.bin").read_bytes()) != int(data_rows[0][4]) * 2:
        raise ValueError("native experts.bin does not match n_expert * blob_bytes")
    print(f"native: {len(rows)} index rows, pool {pool} B, experts {sidecar['bytes']} B")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="/tmp/bitinf-pack-fixture")
    args = parser.parse_args()
    root = Path(args.out)
    canonical = root / "canonical"
    native = root / "native"
    for path in (canonical, native):
        if path.exists():
            for child in sorted(path.rglob("*"), reverse=True):
                if child.is_file():
                    child.unlink()
                elif child.is_dir():
                    child.rmdir()
            path.rmdir()
    build_canonical(canonical)
    build_native(native)
    validate_canonical(canonical)
    validate_native(native)
    print(f"fixtures written to {root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
