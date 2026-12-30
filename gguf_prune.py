#!/usr/bin/env python3
"""Cut whole experts out of a quantized GGUF without re-quantizing the rest of it.

    gguf_prune.py model.gguf --keep 0,3,7,9 --out cut.gguf          one list, every layer
    gguf_prune.py model.gguf --keep-file keep.json --out cut.gguf   one list per layer

Every layer keeps the same number of experts. The router rows that select them are copied with
them, and every tensor that is not an expert is copied byte for byte. An expert tensor is sliced
along its expert axis: for a type stored one element per value (F32, BF16, ...) the kept bytes are
the source bytes; for a quantized type the blocks run along the expert axis inside each non-expert
row, so a keep list aligned to the block copies whole source blocks (kept experts' bytes identical
to the source) and an unaligned list re-encodes the kept experts in the same type.
"""
import argparse, json, pathlib, re
import numpy as np
from gguf import GGUFReader, GGUFWriter, dequantize, quantize
from gguf.constants import GGML_QUANT_SIZES, GGMLQuantizationType, GGUFValueType
from gguf.quants import Q4_K, Q5_K, Q6_K, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ1_M

KSIGNS = np.frombuffer(IQ2_XXS.ksigns, dtype=np.uint8)
SIGN_BEST = np.array([np.argmin([bin(int(p ^ k)).count("1") for k in KSIGNS]) for p in range(256)], dtype=np.uint8)


def _f16(x):
    return np.asarray(x, dtype=np.float16).reshape(-1, 1).view(np.uint8)


def _grid_cls(t):
    return {GGMLQuantizationType.IQ2_XXS: IQ2_XXS, GGMLQuantizationType.IQ2_XS: IQ2_XS, GGMLQuantizationType.IQ2_S: IQ2_S,
            GGMLQuantizationType.IQ3_XXS: IQ3_XXS, GGMLQuantizationType.IQ3_S: IQ3_S, GGMLQuantizationType.IQ1_M: IQ1_M}[t]

ELEMENT = {GGMLQuantizationType.F32: np.float32, GGMLQuantizationType.F64: np.float64, GGMLQuantizationType.F16: np.float16,
           GGMLQuantizationType.BF16: np.uint16, GGMLQuantizationType.I8: np.int8, GGMLQuantizationType.I16: np.int16,
           GGMLQuantizationType.I32: np.int32, GGMLQuantizationType.I64: np.int64}

EXPERT = re.compile(r"\.ffn_(gate|up|down)_exps\.weight$")        # one per layer, the expert axis is last
ROUTER = re.compile(r"\.ffn_gate_inp\.weight$")                    # one row per expert, same axis


def repack(values, t):
    """values (n, 256) float32 -> packed bytes (n, type_size) in type t. The gguf package can only
    encode BF16, Q8_0 and a few others; the rest are encoded here to match their dequantizers."""
    n = values.shape[0]
    if t == GGMLQuantizationType.Q8_0:
        return quantize(values, t)
    if t == GGMLQuantizationType.Q4_K:
        return _kq(values, 15)
    if t == GGMLQuantizationType.Q5_K:
        return _kq(values, 31)
    if t == GGMLQuantizationType.Q6_K:
        return _q6k(values)
    cls = _grid_cls(t)
    cls.init_grid()
    if t == GGMLQuantizationType.IQ1_M:
        return _iq1m(values, cls)
    rowlen = int(cls.grid.shape[-1])
    group = {IQ2_XXS: 32, IQ2_XS: 16, IQ2_S: 16, IQ3_XXS: 32, IQ3_S: 32}[cls]
    factor = {IQ2_XXS: 0.25, IQ2_XS: 0.25, IQ2_S: 0.25, IQ3_XXS: 0.5, IQ3_S: 2.0}[cls]
    grid = cls.grid.reshape(-1, rowlen).astype(np.float32)
    gmax = float(np.abs(grid).max())
    v = values.reshape(n, -1, group)
    G = v.shape[1]
    nc = group // rowlen
    vmax = np.abs(v).max(axis=2)                                             # (n, G)
    d = np.maximum(vmax.max(axis=1) / (gmax * (0.5 + 15) * factor), 1e-6)    # one f16 scale per block
    av = np.abs(v)
    gridT = np.ascontiguousarray(grid.T)
    gridnorm = (grid ** 2).sum(axis=1)                                        # (ncodes,)
    best_s = np.zeros((n, G), dtype=np.uint8)
    best_code = np.zeros((n, G, nc), dtype=np.uint16)
    best_err = np.full((n, G), np.inf)
    CH = max(1, (1 << 24) // (G * nc * 256))                                  # rows per chunk, ~64 MB per matmul
    for s in range(16):
        db = d[:, None] * ((0.5 + s) * factor)                                # (n, 1)
        target = av / db[:, :, None]                                          # (n, G, group)
        for start in range(0, n, CH):
            stop = min(n, start + CH)
            T = target[start:stop].reshape(-1, rowlen)                        # (M, rowlen)
            e = gridnorm[None, :] - 2 * (T @ gridT) + (T * T).sum(axis=1)[:, None]   # (M, ncodes) true squared error
            j = e.argmin(axis=1)
            err = np.take_along_axis(e, j[:, None], axis=1)[:, 0].reshape(stop - start, G, nc)
            total = err.sum(axis=2)
            better = total < best_err[start:stop]
            best_err[start:stop] = np.where(better, total, best_err[start:stop])
            best_s[start:stop] = np.where(better, s, best_s[start:stop]).astype(np.uint8)
            best_code[start:stop] = np.where(better[..., None], j.reshape(stop - start, G, nc), best_code[start:stop])
    # one sign byte per 8 values of a group, the closest pattern in the ksigns table
    neg = (np.sign(v) < 0).reshape(n, G, group)
    idx = np.zeros((n, G, group // 8), dtype=np.uint8)
    for b in range(group // 8):
        pat = (neg[..., b * 8:(b + 1) * 8] * (1 << np.arange(8))).sum(axis=2)
        idx[..., b] = SIGN_BEST[pat]
    return _pack_iq(d, best_s, best_code, idx, cls, rowlen, group)


def _pack_iq(d, s, code, idx, cls, rowlen, group):
    n = d.shape[0]
    if cls is IQ2_XXS:
        c32 = code.astype(np.uint32)
        lo = c32[..., 0] | (c32[..., 1] << 8) | (c32[..., 2] << 16) | (c32[..., 3] << 24)
        u32 = idx.astype(np.uint32)
        hi = (s.astype(np.uint32) << 28) | u32[..., 0] | (u32[..., 1] << 7) | (u32[..., 2] << 14) | (u32[..., 3] << 21)
        u = np.zeros((n, s.shape[1], 2), dtype=np.uint32)
        u[..., 0] = lo
        u[..., 1] = hi
        return np.concatenate([_f16(d), u.view(np.uint8).reshape(n, -1)], axis=1)
    if cls is IQ2_XS:
        u = (code | (idx.astype(np.uint16) << 9)).astype(np.uint16)              # one code and one sign index per 8 values
        sc = (s[..., 0::2] | (s[..., 1::2] << 4)).astype(np.uint8)
        return np.concatenate([_f16(d), u.reshape(n, -1).view(np.uint8), sc], axis=1)
    if cls is IQ2_S:
        sc = (s[..., 0::2] | (s[..., 1::2] << 4)).astype(np.uint8)
        return np.concatenate([_f16(d), (code & 0xFF).astype(np.uint8).reshape(n, -1), KSIGNS[idx].reshape(n, -1),
                               _nibbles((code >> 8).reshape(n, -1), 4), sc], axis=1)
    if cls is IQ3_XXS:
        u32 = idx.astype(np.uint32)
        hi = (s.astype(np.uint32) << 28) | u32[..., 0] | (u32[..., 1] << 7) | (u32[..., 2] << 14) | (u32[..., 3] << 21)
        return np.concatenate([_f16(d), code.astype(np.uint8).reshape(n, -1), hi.view(np.uint8).reshape(n, -1)], axis=1)
    sc = (s[..., 0::2] | (s[..., 1::2] << 4)).astype(np.uint8)                   # IQ3_S
    return np.concatenate([_f16(d), (code & 0xFF).astype(np.uint8).reshape(n, -1), _bits((code >> 8).reshape(n, -1), 8),
                           KSIGNS[idx].reshape(n, -1), sc], axis=1)


def _nibbles(x, per):
    """Pack the low 2 bits of `per` consecutive values into one byte."""
    n, m = x.shape
    out = np.zeros((n, m // per), dtype=np.uint8)
    for i in range(per):
        out |= (x[:, i::per] << (2 * i)).astype(np.uint8)
    return out


def _bits(x, per):
    n, m = x.shape
    out = np.zeros((n, m // per), dtype=np.uint8)
    for i in range(per):
        out |= ((x[:, i::per] & 1) << i).astype(np.uint8)
    return out


def _iq1m(values, cls):
    n = values.shape[0]
    grid = cls.grid.reshape(-1, 8).astype(np.float32)
    v = values.reshape(n, 32, 8)                                        # 32 codes of 8 values
    d = np.maximum(np.abs(v).max(axis=(1, 2)) / (15 * 1.125), 1e-6)     # one f16 scale per block, dl = d*(2*s+1)
    half = np.abs(values.reshape(n, 16, 16)).max(axis=2)                # a 3-bit scale per 16 values, shared by two codes
    s = np.clip(np.round((half / d[:, None] / 1.125 - 1) / 2), 0, 7).astype(np.uint8)
    dl = (d[:, None] * (2 * s.astype(np.float32) + 1))[:, np.arange(32) // 2]      # (n, 32) per code
    e = np.zeros((n, 32, 2 * 2048))
    for k in range(8):
        cand = np.stack([grid[:, k] + 0.125, grid[:, k] - 0.125], axis=0)          # (2, 2048)
        e += np.abs(dl[..., None, None] * cand[None, None] - v[..., k:k + 1][..., None]).reshape(n, 32, -1)
    j = e.argmin(axis=-1)                                                          # (n, 32) best grid row and sign
    code = (j & 2047).astype(np.uint16)
    dsign = (j >> 11).astype(np.uint8)
    qh4 = (code >> 8) | (dsign << 3)
    d16 = _f16(d)
    d_u16 = d16[:, 0].astype(np.uint16) | (d16[:, 1].astype(np.uint16) << 8)
    s16 = s.astype(np.uint16)
    scales = np.zeros((n, 4), dtype=np.uint16)
    for i in range(4):
        scales[:, i] = ((d_u16 >> (4 * i)) & 0x0F).astype(np.uint16) << 12 | \
            (s16[:, 4 * i] | (s16[:, 4 * i + 1] << 3) | (s16[:, 4 * i + 2] << 6) | (s16[:, 4 * i + 3] << 9))
    return np.concatenate([(code & 0xFF).astype(np.uint8),
                           (qh4[:, 0::2] | (qh4[:, 1::2] << 4)).astype(np.uint8), scales.view(np.uint8)], axis=1)


def _kq(values, levels):
    n = values.shape[0]
    v = values.reshape(n, 8, 32)
    mx, mn = v.max(axis=2), v.min(axis=2)
    a = (mx - mn) / (levels - 1)
    d = np.maximum(a.max(axis=1) / 63, 1e-6)
    sc = np.clip(np.round(a / d[:, None]).astype(int), 1, 63)
    dmin = np.maximum(np.maximum(-mn, 0).max(axis=1) / 63, 1e-6)
    m = np.where(mn >= 0, 0, np.clip(np.round(-mn / dmin[:, None]).astype(int), 0, 63))
    # sub-blocks 4..7 can only take the 16 values 17*p + 4*x; p is bits 2,3 of the matching sub-block 0..3
    grp = np.stack([17 * p + 4 * np.arange(4) for p in range(4)])              # (4, 4)
    cols = np.arange(4)
    p = np.abs(grp - sc[:, 4:8][:, :, None]).argmin(axis=1)                    # (n, 4) best group per sub-block
    sc[:, 0:4] = (sc[:, 0:4] & ~0x0C) | (p << 2)
    sc[:, 4:8] = grp[p, cols]
    pm = np.abs(grp - m[:, 4:8][:, :, None]).argmin(axis=1)
    m[:, 0:4] = (m[:, 0:4] & ~0x0C) | (pm << 2)
    m[:, 4:8] = grp[pm, cols]
    q = np.clip(np.round((v + dmin[:, None, None] * m[:, :, None]) / (d[:, None] * sc)[:, :, None]).astype(int), 0, levels - 1)
    scales = np.zeros((n, 12), dtype=np.uint8)
    scales[:, 0:4] = sc[:, 0:4] | ((sc[:, 4:8] & 0x03) << 6)
    scales[:, 4:8] = m[:, 0:4] | ((m[:, 4:8] & 0x03) << 6)
    scales[:, 8:12] = (m[:, 4:8].astype(np.uint8) << 4) | (sc[:, 4:8] & 0x0F)
    qs = np.zeros((n, 128), dtype=np.uint8)
    for i in range(4):
        qs[:, i * 32:(i + 1) * 32] = (q[:, 2 * i, :] & 0x0F) | ((q[:, 2 * i + 1, :] & 0x0F) << 4)   # sub-blocks 2i, 2i+1 share bytes
    if levels == 15:
        return np.concatenate([_f16(d), _f16(dmin), scales, qs.reshape(n, -1)], axis=1)
    qh = np.zeros((n, 32), dtype=np.uint8)
    for g in range(8):
        qh |= ((q[:, g, :] >> 4) & 1).astype(np.uint8) << g                     # bit g of byte b is value g*32 + b
    return np.concatenate([_f16(d), _f16(dmin), scales, qh, qs.reshape(n, -1)], axis=1)


def _q6k(values):
    n = values.shape[0]
    v = values.reshape(n, 16, 16)
    mx, mn = v.max(axis=2), v.min(axis=2)
    a = np.maximum(mx / 31, -mn / 32)
    a = np.maximum(a, 1e-6)
    d = np.maximum(a.max(axis=1) / 127, 1e-6)
    s = np.clip(np.round(a / d[:, None]).astype(int), -128, 127)
    q = np.clip(np.round(v / (d[:, None, None] * s[:, :, None])).astype(int), -32, 31)
    # 16 sub-blocks of 16 values; the quantizer reads 8 sub-blocks of 32, pairs sharing 64 bytes
    qs = np.zeros((n, 128), dtype=np.uint8)
    for sb in range(16):
        off = (sb // 8) * 64 + ((sb // 2) % 2) * 32 + (sb % 2) * 16
        h = (sb // 4) % 2
        paired = sb + 4 if h == 0 else sb - 4                       # the sub-block sharing each byte's other nibble
        qs[:, off:off + 16] = (((q[:, sb] + 32) & 0x0F) << (4 * h)) | (((q[:, paired] + 32) & 0x0F) << (4 * (1 - h)))
    qh = np.zeros((n, 64), dtype=np.uint8)
    for sub in range(16):
        base, h = (sub // 8) * 32 + (sub % 2) * 16, (sub // 2) % 4
        qh[:, base:base + 16] |= ((q[:, sub, :] + 32) >> 4).astype(np.uint8) << (2 * h)
    return np.concatenate([qs, qh, s.astype(np.int8).view(np.uint8), _f16(d)], axis=1)


def counts(reader):
    """(experts per layer, experts a token uses, layers), from the metadata and the tensor names."""
    def field(suffix):
        for key, f in reader.fields.items():
            if key.endswith(suffix) and f.types == [GGUFValueType.UINT32]:
                return int(f.contents())
        return None
    layers = max(int(m.group(1)) for t in reader.tensors if (m := re.match(r"blk\.(\d+)\.", t.name))) + 1
    n = field("expert_count")
    if n is None:
        raise ValueError("the metadata has no expert count")
    return n, field("expert_used_count") or 0, layers


def elements(tensor):
    """The tensor's values, one row per non-expert axis, in elements rather than bytes."""
    t, shape = tensor.tensor_type, tuple(int(d) for d in tensor.shape)
    if t in ELEMENT:
        return tensor.data.view(ELEMENT[t]).reshape(shape)
    block, size = GGML_QUANT_SIZES[t]
    return dequantize(tensor.data.reshape((-1, shape[-1] // block * size)), t).reshape(shape)


def slice_tensor(tensor, keep):
    """The kept experts, in the order given, as (values, dtype, shape) for the writer.
    The writer stores shapes the other way round, so the shape given here is reversed.
    Quantized tensors are sliced as packed bytes: the expert axis is the last reader axis, and
    blocks run along it inside each non-expert row, so a keep list aligned to the block copies
    whole source blocks (kept experts' bytes identical to the source); an unaligned list falls
    back to dequantize, slice and repack."""
    shape = tuple(int(d) for d in tensor.shape)                    # as the reader reports it, expert axis last
    written = (len(keep),) + shape[:-1][::-1]                      # as the writer wants it
    t = tensor.tensor_type
    if t in ELEMENT:
        return elements(tensor)[..., keep], ELEMENT[t], written
    block, size = GGML_QUANT_SIZES[t]
    data = tensor.data.reshape((-1, size))                         # (n_blocks, size), stored order
    rm, k = shape[-1], len(keep)
    bpr = rm // block                                              # source blocks per non-expert row
    rows = data.shape[0] // bpr
    if rm % block == 0 and k % block == 0 and keep[0] % block == 0:
        kbr = k // block                                           # new blocks per non-expert row
        b = np.arange(rows * kbr)
        src = (b // kbr) * bpr + keep[0] // block + (b % kbr)      # source block of each new block
        sliced = data[src]
    else:
        values = elements(tensor)[..., keep]
        sliced = repack(values.reshape((-1, block)), t)
    return sliced.reshape((*written[:-1], written[-1] // block * size)), np.uint8, (*written[:-1], written[-1] // block * size)


def check(keep, n, used, layers):
    """One list per layer, all the same length, at least as many experts as a token uses, no repeats or stray ids."""
    if len(keep) != layers:
        raise ValueError(f"{len(keep)} keep lists for {layers} layers")
    if len({len(k) for k in keep}) != 1:
        raise ValueError("every layer must keep the same number of experts")
    if len(keep[0]) < used:
        raise ValueError(f"keeping {len(keep[0])} experts, fewer than the {used} one token uses")
    for layer, ids in enumerate(keep):
        if len(set(ids)) != len(ids):
            raise ValueError(f"layer {layer} names an expert twice")
        if any(type(i) is not int or not 0 <= i < n for i in ids):
            raise ValueError(f"layer {layer} names an expert outside 0..{n - 1}")
    return len(keep[0])


def prune(source, out, keep):
    reader = GGUFReader(source)
    n, used, layers = counts(reader)
    if keep and all(type(i) is int for i in keep):
        keep = [list(keep)] * layers                           # one list, every layer
    k = check(keep, n, used, layers)
    out = pathlib.Path(out)
    if out.exists():
        raise ValueError(f"{out} already exists")
    tmp = out.with_name(out.name + ".tmp")
    writer = GGUFWriter(tmp, str(reader.fields["general.architecture"].contents()), use_temp_file=True)
    writer.add_custom_alignment(reader.alignment)
    for key, field in reader.fields.items():
        if key.startswith("GGUF.") or key in ("general.architecture", "general.alignment") or key.endswith("expert_count"):
            continue
        value, vtype = field.contents(), field.types[0]
        writer.add_key_value(key, value, vtype, field.types[-1] if vtype == GGUFValueType.ARRAY else None)
    writer.add_uint32(next(key for key in reader.fields if key.endswith("expert_count")), k)

    for tensor in reader.tensors:
        layer = re.match(r"blk\.(\d+)\.", tensor.name)
        if layer and (EXPERT.search(tensor.name) or ROUTER.search(tensor.name)):
            values, dtype, shape = slice_tensor(tensor, keep[int(layer.group(1))])
            writer.add_tensor(tensor.name, np.ascontiguousarray(values), raw_shape=shape, raw_dtype=tensor.tensor_type)
        else:
            writer.add_tensor(tensor.name, np.ascontiguousarray(tensor.data), raw_shape=tuple(int(d) for d in tensor.data.shape),
                              raw_dtype=tensor.tensor_type)
    writer.write_header_to_file(); writer.write_kv_data_to_file(); writer.write_tensors_to_file(); writer.close()
    tmp.replace(out)
    return k


def parse(ids):
    return [int(x) for x in re.split(r"[,\s]+", ids.strip()) if x]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("source"); p.add_argument("--out", required=True)
    p.add_argument("--keep", help="comma-separated expert ids, the same for every layer")
    p.add_argument("--keep-file", help="JSON list of per-layer lists of expert ids")
    a = p.parse_args()
    if bool(a.keep) == bool(a.keep_file):
        p.error("give one of --keep or --keep-file")
    keep = parse(a.keep) if a.keep else json.loads(pathlib.Path(a.keep_file).read_text())
    print(f"kept {prune(a.source, a.out, keep)} experts per layer: {a.out}")