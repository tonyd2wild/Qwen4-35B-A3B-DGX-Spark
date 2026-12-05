#!/usr/bin/env python3
"""Independent check of a hybrid checkpoint made by mx8_convert.py. Usage: mx8_verify.py SRC_DIR HYBRID_DIR
Decodes every MXFP8 tensor in the hybrid's extra shard the way the engine's kernels do (E4M3 code * 2^(scale - 127)),
compares it with the BF16 original, and checks that the index and the config agree with what is in the shard.
Exit code 0 only if every tensor is within the E4M3 error bound and the bookkeeping is consistent."""
import json, os, struct, sys
import numpy as np
import torch
from safetensors import safe_open

SRC, DST = (os.path.realpath(os.path.expanduser(x)) for x in sys.argv[1:3])
torch.set_num_threads(int(os.environ.get("MX8_THREADS", "2")))
SHARD = "mx8-dense.safetensors"
# decode table for all 256 codes: sign | 4-bit exponent | 3-bit mantissa (0x7F / 0xFF are NaN and must not appear)
tab = np.zeros(256, dtype=np.float32)
for c in range(256):
    e, m = (c >> 3) & 15, c & 7
    v = (m / 8) * 2.0 ** -6 if e == 0 else (1 + m / 8) * 2.0 ** (e - 7)
    tab[c] = -v if c & 0x80 else v
tab[0x7F] = tab[0xFF] = np.nan
TAB = torch.from_numpy(tab)

with open(os.path.join(DST, SHARD), "rb") as f:
    n = struct.unpack("<Q", f.read(8))[0]
    hdr = json.loads(f.read(n)); base = 8 + n
hdr.pop("__metadata__", None)
src_ix = json.load(open(os.path.join(SRC, "model.safetensors.index.json")))["weight_map"]
dst_ix = json.load(open(os.path.join(DST, "model.safetensors.index.json")))["weight_map"]
cfg = json.load(open(os.path.join(DST, "config.json")))["quantization_config"]["quantized_layers"]
weights = sorted(k for k in hdr if k.endswith(".weight"))
bad, worst, n_ok = [], 0.0, 0
mm = np.memmap(os.path.join(DST, SHARD), dtype=np.uint8, mode="r")
by_shard = {}
for name in weights: by_shard.setdefault(src_ix[name], []).append(name)
for shard, names in sorted(by_shard.items()):
    with safe_open(os.path.join(SRC, shard), "pt") as f:
        for name in names:
            w, s = hdr[name], hdr.get(name + "_scale")
            ref = f.get_tensor(name).float()
            rows, k = ref.shape
            ok = (w["dtype"] == "F8_E4M3" and w["shape"] == [rows, k] and k % 64 == 0 and s is not None and s["dtype"] == "U8"
                  and s["shape"] == [rows, k // 32] and dst_ix.get(name) == SHARD and dst_ix.get(name + "_scale") == SHARD
                  and cfg.get(name[:-len(".weight")]) == {"quant_algo": "MXFP8", "group_size": 32})
            codes = torch.from_numpy(np.array(mm[base + w["data_offsets"][0]: base + w["data_offsets"][1]])).long().view(rows, k)
            sc = torch.from_numpy(np.array(mm[base + s["data_offsets"][0]: base + s["data_offsets"][1]])).float().view(rows, k // 32, 1)
            dec = (TAB[codes].view(rows, k // 32, 32) * torch.exp2(sc - 127)).view(rows, k)
            rel = float((dec - ref).norm() / ref.norm().clamp_min(1e-30))
            # per element: half a mantissa step relative to the value (1/16), or half a subnormal step of the block scale
            lim = torch.maximum(ref.abs() / 16, (torch.exp2(sc - 127) * 2.0 ** -10).expand(rows, k // 32, 32).reshape(rows, k)) * 1.001
            elem_ok = bool(((dec - ref).abs() <= lim).all()) and not bool(torch.isnan(dec).any())
            worst = max(worst, rel)
            if ok and elem_ok and rel < 0.04: n_ok += 1
            else: bad.append((name, ok, elem_ok, round(rel, 4)))
extra = [k for k in cfg if cfg[k].get("quant_algo") == "MXFP8" and k + ".weight" not in hdr]
print(f"{n_ok}/{len(weights)} tensors verified, worst relative error {worst:.4f}; config MXFP8 entries without a tensor: {len(extra)}")
for b in bad[:10]: print("BAD", b)
sys.exit(0 if not bad and not extra and n_ok == len(weights) else 1)
