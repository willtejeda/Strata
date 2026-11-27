#!/usr/bin/env python3
"""Inventory or reference-pack the original Inkling 2 Mini native GGUF.

Pack v1 is little-endian: <8sIIQQQ = magic b'INKLPK1\\0', version 1,
flags 0, GGUF file size, manifest size, relative path byte length. It is
followed by the UTF-8 source path relative to the pack directory and the exact
GGUF bytes [0, data_start), including metadata, tokenizer, tensor directory,
and alignment padding. No weight payload is copied. Exact pack size is
40 + len(path_bytes) + data_start. Keep the original GGUF available and
immutable: the manifest and file length are pinned, but payload bytes are not
hashed, so same-size weight changes are not detected. The original GGUF remains
the tokenizer source. The 32-token chunk size is a runtime convention, not a
GGUF metadata field.
"""
from __future__ import annotations

import argparse
import collections
import itertools
import os
import struct
import sys
import tempfile
from pathlib import Path

from gguf_reader import GGUFFile

MAGIC = b"INKLPK1\0"
HEADER = struct.Struct("<8sIIQQQ")
MAX_MANIFEST = 256 * 1024 * 1024
MAX_PATH = 1024 * 1024


def schema():
    result = {}

    def add(name, shape, type_id):
        result[name] = (list(shape), type_id)

    add("output.weight", (2304, 201024), 13)
    add("output_norm.weight", (2304,), 0)
    add("output_res_query.weight", (2304,), 0)
    add("token_embd.weight", (2304, 201024), 8)
    add("token_embd_norm.weight", (2304,), 0)
    for i in range(24):
        p = f"blk.{i}."
        for name, shape, typ in (
            ("attn_gate.weight", (2304, 3072), 8),
            ("attn_k.weight", (2304, 1024), 8),
            ("attn_k_conv.weight", (4, 1024), 0),
            ("attn_output.weight", (3072, 2304), 8),
            ("attn_post_conv.weight", (4, 2304), 0),
            ("attn_q.weight", (2304, 3072), 8),
            ("attn_q_clip.weight", (128, 24), 0),
            ("attn_rel.weight", (2304, 384), 8),
            ("attn_rel_bias.weight", (16, 1024), 0),
            ("attn_rel_clip.weight", (16, 24), 0),
            ("attn_sink_proj.weight", (2304, 24), 0),
            ("attn_v.weight", (2304, 1024), 8),
            ("attn_v_conv.weight", (4, 1024), 0),
            ("exp_probs_b.bias", (128,), 0),
            ("ffn_down_exps.weight", (1152, 2304, 128), 2),
            ("ffn_gate_inp.weight", (2304, 128), 0),
            ("ffn_gate_up_exps.weight", (2304, 2304, 128), 11 if i < 4 else 10),
            ("ffn_norm.weight", (2304,), 0),
            ("ffn_post_conv.weight", (4, 2304), 0),
            ("ffn_res_query.weight", (2304,), 0),
        ):
            add(p + name, shape, typ)
        if i % 6 == 5:
            for name, shape in (
                ("attn_k_conv_proj.weight", (2304, 32)),
                ("attn_k_inp_norm.weight", (2304,)),
                ("attn_q_inp_norm.weight", (2304,)),
                ("attn_res_query.weight", (2304, 3)),
                ("attn_v_conv_proj.weight", (2304, 32)),
                ("attn_v_inp_norm.weight", (2304,)),
            ):
                add(p + name, shape, 0)
        else:
            add(p + "attn_norm.weight", (2304,), 0)
            if i:
                add(p + "attn_res_query.weight", (2304,), 0)
        if 6 <= i < 18:
            for part in ("ffn", "k", "q", "v"):
                ctrl = p + "loop_" + part + "_ctrl_"
                add(ctrl + "down.weight", (4608, 64), 0)
                add(ctrl + "forget.weight", (64, 2304), 0)
                add(ctrl + "gain.weight", (64, 2304), 0)
            add(p + "loop_msg_query.weight", (2304, 4), 0)
    return result


def validate(gguf):
    metadata = gguf.metadata
    if metadata.get("general.architecture") != "inkling2_loop":
        raise ValueError("invalid architecture")
    fields = {
        "block_count": 24, "embedding_length": 2304, "feed_forward_length": 1152,
        "vocab_size_unpadded": 200058, "vocab_size": 201024,
        "expert_count": 128, "expert_used_count": 8, "expert_feed_forward_length": 1152,
        "attention.key_length": 128, "attention.value_length": 128,
        "attention.key_length_swa": 128, "attention.value_length_swa": 128,
        "attention.sliding_window": 1024, "attention.relative_extent": 1024,
        "attention.relative_length": 16, "shortconv.l_cache": 4, "attn_res.block_size": 6,
        "attention.log_scale_floor": 8192, "rope.dimension_count": 0,
        "loop.start": 6, "loop.end": 18, "loop.count": 3, "loop.gate_rank": 64,
    }
    for key, expected in fields.items():
        value = metadata.get("inkling2_loop." + key)
        if type(value) is not int or value != expected:
            raise ValueError(f"invalid metadata: inkling2_loop.{key}")
    for key, expected in {
        "attention.layer_norm_rms_epsilon": 1e-6, "expert_weights_scale": 8.0,
        "activation.situ_beta": 4.0, "activation.situ_linear_beta": 25.0,
        "final_logit_softcapping": 30.0, "attention.qk_clip": 22.6274166,
        "attention.relative_clip": 8.0, "attention.log_scale_alpha": 0.1,
    }.items():
        value = metadata.get("inkling2_loop." + key)
        if type(value) is not float or struct.pack("<f", value) != struct.pack("<f", expected):
            raise ValueError(f"invalid metadata: inkling2_loop.{key}")
    if metadata.get("inkling2_loop.loop.varying") is not False:
        raise ValueError("varying loops are unsupported")
    pattern = metadata.get("inkling2_loop.attention.sliding_window_pattern")
    if not isinstance(pattern, list) or len(pattern) != 24 or any(
        item is not (i % 6 != 5) for i, item in enumerate(pattern)
    ):
        raise ValueError("invalid sliding-window pattern")
    # 24 physical blocks plus two extra passes over [6, 18) gives 48.
    for key, expected in (("attention.head_count", 24), ("attention.head_count_kv", 8)):
        value = metadata.get("inkling2_loop." + key)
        if not isinstance(value, list) or len(value) != 24 or any(type(x) is not int or x != expected for x in value):
            raise ValueError(f"invalid metadata: inkling2_loop.{key}")
    expected = schema()
    if len(gguf.tensors) != len(expected):
        raise ValueError("unexpected tensor count")
    if not 0 < gguf.data_start <= min(gguf._size, MAX_MANIFEST):
        raise ValueError("invalid or oversized GGUF manifest")
    seen = set()
    ranges = []
    inventory = collections.defaultdict(lambda: [0, 0])
    for tensor in gguf.tensors:
        if tensor.name in seen or expected.get(tensor.name) != (tensor.shape, tensor.type_id):
            raise ValueError(f"invalid tensor: {tensor.name}")
        seen.add(tensor.name)
        size = tensor.expected_bytes()
        if (not size or tensor.offset % gguf.alignment or
                tensor.offset + size > gguf._size - gguf.data_start):
            raise ValueError(f"invalid tensor range: {tensor.name}")
        ranges.append((tensor.offset, tensor.offset + size))
        inventory[(tensor.type_id, tensor.type_name)][0] += 1
        inventory[(tensor.type_id, tensor.type_name)][1] += size
    ranges.sort()
    if any(right[0] < left[1] for left, right in itertools.pairwise(ranges)):
        raise ValueError("overlapping tensor ranges")
    return inventory


def print_inventory(gguf, inventory):
    print(f"GGUF: {gguf.path} ({gguf._size:,} bytes)")
    print(f"Manifest: {gguf.data_start:,} bytes; tensors: {len(gguf.tensors)}")
    print("type       id    tensors        payload bytes")
    for (type_id, name), (count, size) in sorted(inventory.items()):
        print(f"{name:<10} {type_id:>2} {count:>10,} {size:>20,}")
    print("Source manifest and file size are pinned; tensor payload is not hashed.")


def create_pack(gguf, destination):
    destination = destination.absolute()
    source = gguf.path.resolve(strict=True)
    relative = os.path.relpath(source, destination.parent).encode("utf-8", "strict")
    if not relative or len(relative) > MAX_PATH or b"\0" in relative:
        raise ValueError("invalid source path")
    if destination.exists():
        raise FileExistsError(f"pack already exists: {destination}")
    header = HEADER.pack(MAGIC, 1, 0, gguf._size, gguf.data_start, len(relative))
    temp_name = None
    try:
        with source.open("rb") as src, tempfile.NamedTemporaryFile(dir=destination.parent, prefix=".inkling-pack-", delete=False) as out:
            temp_name = out.name
            before = os.fstat(src.fileno())
            if before.st_size != gguf._size:
                raise ValueError("source changed after inspection")
            out.write(header)
            out.write(relative)
            left = gguf.data_start
            while left:
                chunk = src.read(min(left, 1024 * 1024))
                if not chunk:
                    raise ValueError("source truncated while copying manifest")
                out.write(chunk)
                left -= len(chunk)
            after = os.fstat(src.fileno())
            if (before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (after.st_size, after.st_mtime_ns, after.st_ctime_ns):
                raise ValueError("source changed while copying manifest")
        # Hard-linking atomically refuses an existing destination, including races.
        os.link(temp_name, destination)
    finally:
        if temp_name is not None:
            os.unlink(temp_name)
    print(f"Pack: {destination} ({HEADER.size + len(relative) + gguf.data_start:,} bytes)")
    print(f"Relative GGUF: {relative.decode('utf-8')}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    inventory = sub.add_parser("inventory", help="validate and count native tensor types")
    inventory.add_argument("source", type=Path)
    pack = sub.add_parser("pack", help="write a small GGUF-backed reference pack")
    pack.add_argument("source", type=Path)
    pack.add_argument("destination", type=Path)
    args = parser.parse_args()
    try:
        gguf = GGUFFile(args.source)
        types = validate(gguf)
        print_inventory(gguf, types)
        if args.command == "pack":
            create_pack(gguf, args.destination)
    except (OSError, ValueError, UnicodeError, struct.error) as exc:
        print(f"inkling-pack: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
