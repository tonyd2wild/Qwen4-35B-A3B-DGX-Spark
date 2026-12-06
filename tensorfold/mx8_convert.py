#!/usr/bin/env python3
"""Hybrid checkpoint: keep RadixArk's NVFP4 experts and FP8 n-gram table, convert dense BF16 weights
to MXFP8/32 (FP8 E4M3 codes + one UE8M0 power-of-two scale per 32 inputs). Nothing is rewritten: the
new tensors go in one extra shard and the index points at it.

Usage: mx8_convert.py SRC_DIR DST_DIR [--shared] [--in-only | --out-only] [--lm-head] [--hc] [--head-only] [--fast-plus]
  --shared     also convert the shared experts (2.65 GiB -> 1.37 GiB across 320 tensors; original `fast` profile)
  --in-only    attention input projections only (in_proj_*, q/k/v/indexer); out_proj / o_proj stay BF16
  --out-only   attention output projections only
  --lm-head    also convert lm_head.weight [248320, 2048] (0.95 GiB -> 0.49 GiB; requires patches/mxfp8-head-hc.diff)
  --hc         also convert hyper-connection mix weights (0.63 GiB -> 0.33 GiB; requires patches/mxfp8-head-hc.diff)
  --head-only  convert ONLY lm_head.weight (no attention/shared/HC); +7% single-stream speed, preserves stock arithmetic
  --fast-plus  convert attention + shared + lm_head + hyper-connections (563 tensors, 4.23 GiB -> 2.18 GiB)
"""
import json, os, re, struct, sys, time
import torch
from safetensors import safe_open

SRC, DST = os.path.realpath(os.path.expanduser(sys.argv[1])), os.path.expanduser(sys.argv[2])
FLAGS = set(sys.argv[3:])
FAST_PLUS = "--fast-plus" in FLAGS
HEAD_ONLY = "--head-only" in FLAGS
SHARED = ("--shared" in FLAGS) or FAST_PLUS
LM_HEAD = ("--lm-head" in FLAGS) or FAST_PLUS or HEAD_ONLY
HC = ("--hc" in FLAGS) or FAST_PLUS
ATTN_ON = not HEAD_ONLY
OUT = ("out_proj", "o_proj")
IN_ONLY, OUT_ONLY = "--in-only" in FLAGS, "--out-only" in FLAGS
torch.set_num_threads(int(os.environ.get("MX8_THREADS", "2")))
ATTN = {"linear_attn": ["in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "out_proj"],
        "self_attn": ["q_proj", "k_proj", "v_proj", "indexer.index_qk_proj", "o_proj"]}
SH = ["gate_proj", "up_proj", "down_proj"]
HC_PARTS = {"input_mix_weight_down", "block_inject_weight", "input_mix_weight_up"}
PAT = re.compile(r"^(?:model\.)?language_model\.(?:model\.)?layers\.(\d+)\.(linear_attn|self_attn|mlp\.shared_expert)\.(.+)\.weight$")
PAT_HC_LAYER = re.compile(r"^(?:model\.)?language_model\.(?:model\.)?layers\.(\d+)\.(attn_hyper_connection|mlp_hyper_connection)\.(.+)\.weight$")
PAT_HC_MIXER = re.compile(r"^(?:model\.)?language_model\.(?:model\.)?hyper_connection_mixer\.(.+)\.weight$")

# the 127 non-negative E4M3 values, in code order (code 0x7F is NaN)
vals = []
for c in range(127):
    e, m = c >> 3, c & 7
    vals.append((m / 8) * 2.0 ** -6 if e == 0 else (1 + m / 8) * 2.0 ** (e - 7))
T = torch.tensor(vals, dtype=torch.float32)
MID = (T[1:] + T[:-1]) / 2


def quant_chunk(w):
    """w [n,k] float32 -> codes uint8 [n,k], scales uint8 [n,k/32], sum_sq_err, sum_sq_w"""
    n, k = w.shape
    b = w.view(n, k // 32, 32)
    amax = b.abs().amax(dim=2, keepdim=True)
    e0 = torch.floor(torch.log2(amax.clamp_min(1e-38))) - 8
    best = None
    for de in (0, 1):
        e = (e0 + de).clamp(-126, 127)
        x = (b.abs() / torch.exp2(e)).clamp_max(448.0)
        idx = torch.bucketize(x, MID)
        q = T[idx] * torch.exp2(e)
        err = ((q - b.abs()) ** 2).sum(dim=2, keepdim=True)
        if best is None:
            best = (err, idx, e)
        else:
            pick = err < best[0]
            best = (torch.where(pick, err, best[0]), torch.where(pick, idx, best[1]), torch.where(pick, e, best[2]))
    err, idx, e = best
    zero = amax == 0
    idx = torch.where(zero, torch.zeros_like(idx), idx)
    e = torch.where(zero, torch.zeros_like(e), e)
    codes = (idx.to(torch.uint8) | ((b < 0).to(torch.uint8) << 7)).reshape(n, k)
    scales = (e + 127).to(torch.uint8).reshape(n, k // 32)
    return codes, scales, float(err.sum()), float((w ** 2).sum())


def quant(w, chunk_rows=16384):
    """w [n,k] -> codes uint8 [n,k], scales uint8 [n,k/32], relative error (chunked to cap RAM on lm_head)"""
    n, k = w.shape
    if n <= chunk_rows:
        c, s, es, ws = quant_chunk(w.float())
        return c, s, (es / max(ws, 1e-30)) ** 0.5
    cs, ss = [], []
    err_sum = w_sum = 0.0
    for r0 in range(0, n, chunk_rows):
        c, s, es, ws = quant_chunk(w[r0 : r0 + chunk_rows].float())
        cs.append(c); ss.append(s)
        err_sum += es; w_sum += ws
    return torch.cat(cs, dim=0), torch.cat(ss, dim=0), (err_sum / max(w_sum, 1e-30)) ** 0.5


ix = json.load(open(os.path.join(SRC, "model.safetensors.index.json")))
wm = ix["weight_map"]
todo = {}
for name, shard in wm.items():
    grp_key = None
    if ATTN_ON:
        m = PAT.match(name)
        if m:
            _, grp, part = int(m.group(1)), m.group(2), m.group(3)
            if grp == "mlp.shared_expert":
                if SHARED and part in SH:
                    grp_key = f"{grp}.{part}"
            elif part in ATTN[grp] and not ((IN_ONLY and part in OUT) or (OUT_ONLY and part not in OUT)):
                grp_key = f"{grp}.{part}"
    if grp_key is None and LM_HEAD and name in ("lm_head.weight", "language_model.lm_head.weight"):
        grp_key = "lm_head"
    if grp_key is None and HC:
        m = PAT_HC_LAYER.match(name)
        if m and m.group(3) in HC_PARTS:
            grp_key = f"{m.group(2)}.{m.group(3)}"
        else:
            m2 = PAT_HC_MIXER.match(name)
            if m2 and m2.group(1) in HC_PARTS:
                grp_key = f"hyper_connection_mixer.{m2.group(1)}"
    if grp_key is not None:
        todo.setdefault(shard, []).append((name, grp_key))

os.makedirs(DST, exist_ok=True)
SHARD = "mx8-dense.safetensors"
for f in os.listdir(SRC):
    if f in ("config.json", "model.safetensors.index.json", SHARD): continue
    d = os.path.join(DST, f)
    if not os.path.lexists(d): os.symlink(os.path.realpath(os.path.join(SRC, f)), d)

header, blobs, off, entries, rels, t0 = {}, [], 0, {}, {}, time.time()
src_bytes = 0
for shard in sorted(todo):
    with safe_open(os.path.join(SRC, shard), "pt") as f:
        for name, grp_key in sorted(todo[shard]):
            w = f.get_tensor(name)
            assert w.dtype == torch.bfloat16 and w.dim() == 2 and w.shape[1] % 64 == 0, (name, w.dtype, w.shape)
            src_bytes += w.numel() * 2
            codes, scales, rel = quant(w)
            rels.setdefault(grp_key, []).append(rel)
            for nm, arr, dt in ((name, codes, "F8_E4M3"), (name + "_scale", scales, "U8")):
                raw = arr.contiguous().numpy().tobytes()
                header[nm] = {"dtype": dt, "shape": list(arr.shape), "data_offsets": [off, off + len(raw)]}
                blobs.append(raw); off += len(raw)
                wm[nm] = SHARD
            entries[name[:-len(".weight")]] = {"quant_algo": "MXFP8", "group_size": 32}
    print(f"{shard}: {len(todo[shard])} tensors, {time.time() - t0:.0f}s", flush=True)

header["__metadata__"] = {"format": "pt", "note": "MXFP8/32 dense projections converted from BF16 by mx8_convert.py"}
hj = json.dumps(header, separators=(",", ":")).encode()
hj += b" " * ((8 - len(hj) % 8) % 8)
with open(os.path.join(DST, SHARD), "wb") as f:
    f.write(struct.pack("<Q", len(hj))); f.write(hj)
    for raw in blobs: f.write(raw)
json.dump(ix, open(os.path.join(DST, "model.safetensors.index.json"), "w"))
cfg = json.load(open(os.path.join(SRC, "config.json")))
cfg["quantization_config"]["quantized_layers"].update(entries)
json.dump(cfg, open(os.path.join(DST, "config.json"), "w"), indent=2)
print(f"converted {len(entries)} projections: {src_bytes / 2**30:.2f} GiB BF16 -> {off / 2**30:.2f} GiB MXFP8, {time.time() - t0:.0f}s")
for k, v in sorted(rels.items()):
    print(f"  {k:40s} n={len(v):3d} rel err mean {sum(v) / len(v):.4f} max {max(v):.4f}")
