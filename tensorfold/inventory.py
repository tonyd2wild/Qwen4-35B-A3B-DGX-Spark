#!/usr/bin/env python3
"""Checkpoint inventory: bytes by tensor family and dtype. Usage: inventory.py MODEL_DIR"""
import json, os, re, struct, sys, collections
D = os.path.expanduser(sys.argv[1])
ix = json.load(open(os.path.join(D, "model.safetensors.index.json")))["weight_map"]
hdr = {}
for shard in sorted(set(ix.values())):
    with open(os.path.join(D, shard), "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr[shard] = json.loads(f.read(n))
tot = collections.Counter(); cnt = collections.Counter(); shp = {}
for name, shard in ix.items():
    t = hdr[shard][name]
    key = re.sub(r"\.\d+\.", ".N.", name)
    key = re.sub(r"experts\.N\.", "experts.E.", key)
    k = (key, t["dtype"])
    tot[k] += t["data_offsets"][1] - t["data_offsets"][0]; cnt[k] += 1; shp[k] = t["shape"]
g = sum(tot.values())
print(f"total {g / 2**30:.2f} GiB in {len(ix)} tensors")
for k, v in tot.most_common(int(sys.argv[2]) if len(sys.argv) > 2 else 40):
    print(f"{v / 2**30:7.3f} GiB  {k[1]:8s} x{cnt[k]:<6d} {str(shp[k]):22s} {k[0]}")
