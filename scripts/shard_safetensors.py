"""Split a single .safetensors file into HF-style shards under a size cap.

Writes ``model-NNNNN-of-MMMMM.safetensors`` files plus an
``model.safetensors.index.json`` next to the original. Pure stdlib — operates
directly on the safetensors binary layout (u64 LE header length, JSON header,
raw tensor bytes) so no torch/transformers install is required.
"""

from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

DEFAULT_MAX_SHARD_BYTES = 1_900_000_000  # stay clear of GitHub LFS 2 GiB cap


def read_header(path: Path) -> tuple[dict, int]:
    with path.open("rb") as f:
        (header_len,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(header_len).decode("utf-8"))
    data_start = 8 + header_len
    return header, data_start


def plan_shards(tensors: list[tuple[str, dict]], max_bytes: int) -> list[list[str]]:
    shards: list[list[str]] = [[]]
    sizes: list[int] = [0]
    for name, meta in tensors:
        start, end = meta["data_offsets"]
        size = end - start
        if size > max_bytes:
            raise ValueError(
                f"Tensor {name!r} is {size} bytes — larger than max_shard_size "
                f"({max_bytes}). Increase --max-shard-size or split the tensor."
            )
        if sizes[-1] + size > max_bytes and shards[-1]:
            shards.append([])
            sizes.append(0)
        shards[-1].append(name)
        sizes[-1] += size
    return shards


def write_shard(
    src_path: Path,
    src_header: dict,
    data_start: int,
    shard_names: list[str],
    out_path: Path,
    shard_metadata: dict | None,
) -> None:
    new_header: dict = {}
    if shard_metadata:
        new_header["__metadata__"] = shard_metadata

    offset = 0
    layout: list[tuple[str, int, int]] = []  # (name, src_start, size)
    for name in shard_names:
        meta = src_header[name]
        src_start, src_end = meta["data_offsets"]
        size = src_end - src_start
        new_header[name] = {
            "dtype": meta["dtype"],
            "shape": meta["shape"],
            "data_offsets": [offset, offset + size],
        }
        layout.append((name, src_start, size))
        offset += size

    header_bytes = json.dumps(new_header, separators=(",", ":")).encode("utf-8")
    # Pad header to 8-byte boundary for alignment (matches HF convention).
    pad = (-len(header_bytes)) % 8
    header_bytes += b" " * pad

    with src_path.open("rb") as src, out_path.open("wb") as dst:
        dst.write(struct.pack("<Q", len(header_bytes)))
        dst.write(header_bytes)
        buf_size = 8 * 1024 * 1024
        for _name, src_start, size in layout:
            src.seek(data_start + src_start)
            remaining = size
            while remaining:
                chunk = src.read(min(buf_size, remaining))
                if not chunk:
                    raise IOError("Unexpected EOF while copying tensor data")
                dst.write(chunk)
                remaining -= len(chunk)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("input", type=Path, help="Path to source model.safetensors")
    ap.add_argument(
        "--max-shard-size",
        type=int,
        default=DEFAULT_MAX_SHARD_BYTES,
        help=f"Max bytes per shard (default {DEFAULT_MAX_SHARD_BYTES:,})",
    )
    ap.add_argument(
        "--keep-original",
        action="store_true",
        help="Do not delete the source file after a successful shard.",
    )
    args = ap.parse_args()

    src: Path = args.input.resolve()
    if not src.is_file():
        raise SystemExit(f"Not a file: {src}")

    header, data_start = read_header(src)
    metadata = header.pop("__metadata__", None)
    tensors = [(name, meta) for name, meta in header.items()]

    total_size = sum(meta["data_offsets"][1] - meta["data_offsets"][0] for _, meta in tensors)
    print(f"Source: {src} ({total_size:,} bytes across {len(tensors)} tensors)")

    shards = plan_shards(tensors, args.max_shard_size)
    n = len(shards)
    print(f"Planned {n} shards (cap {args.max_shard_size:,} bytes/shard)")

    out_dir = src.parent
    base_stem = "model"  # HF convention
    weight_map: dict[str, str] = {}
    for i, shard_names in enumerate(shards, start=1):
        shard_name = f"{base_stem}-{i:05d}-of-{n:05d}.safetensors"
        out_path = out_dir / shard_name
        # Only attach __metadata__ to the first shard; HF loaders are tolerant either way.
        write_shard(src, header, data_start, shard_names, out_path,
                    shard_metadata=metadata if i == 1 else None)
        shard_size = out_path.stat().st_size
        print(f"  wrote {shard_name} ({shard_size:,} bytes, {len(shard_names)} tensors)")
        for tn in shard_names:
            weight_map[tn] = shard_name

    index = {
        "metadata": {"total_size": total_size},
        "weight_map": weight_map,
    }
    index_path = out_dir / f"{base_stem}.safetensors.index.json"
    index_path.write_text(json.dumps(index, indent=2) + "\n")
    print(f"  wrote {index_path.name}")

    if not args.keep_original:
        src.unlink()
        print(f"Deleted source: {src.name}")


if __name__ == "__main__":
    main()
