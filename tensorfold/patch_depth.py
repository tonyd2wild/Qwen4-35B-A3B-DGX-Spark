#!/usr/bin/env python3
"""Applies the depth-rule tuning patch to core/lanes/depth.zig (run inside the TensorFold checkout)."""
import sys
p = "zig/src/core/lanes/depth.zig"
s = open(p).read()

old_head = """    pub fn depth(r: *Rule, who: Who) !i64 {
        const most = @min(@as(i64, r.most_drafts), @max(1, who.draft_room - 1));
        if (most <= 0) return 0;
"""
new_head = old_head + """        // speed-run tuning (unset: upstream behaviour): a fixed depth, a floor under the rule's choice, the probe period
        if (tune("TFX_DEPTH_ALWAYS")) |n| return @min(most, @max(1, n));
        const floor: i64 = if (tune("TFX_MIN_DEPTH")) |n| @min(most, @max(0, n)) else 0;
        const probe_every: u64 = if (tune("TFX_PROBE_EVERY")) |n| @intCast(@max(1, n)) else r.k.depth_probe_every;
"""
assert s.count(old_head) == 1
s = s.replace(old_head, new_head)

old_mid = """        var best = (try r.bestRows(who, p, most, st.last)).rows;
        st.rounds += 1;
        if (best == 0) {"""
new_mid = """        var best = (try r.bestRows(who, p, most, st.last)).rows;
        st.rounds += 1;
        if (best < floor) best = floor;
        if (best == 0) {"""
assert s.count(old_mid) == 1
s = s.replace(old_mid, new_mid)

old_probe = """        if (best < most and st.rounds % r.k.depth_probe_every == 0) {"""
new_probe = """        if (best < most and st.rounds % probe_every == 0) {"""
assert s.count(old_probe) == 1
s = s.replace(old_probe, new_probe)

old_fn = """fn distance(a: u32, b: usize) usize {"""
new_fn = """/// A whole number from the environment (speed-run tuning knobs; unset or malformed: null).
fn tune(name: [*:0]const u8) ?i64 {
    const v = std.c.getenv(name) orelse return null;
    return std.fmt.parseInt(i64, std.mem.span(v), 10) catch null;
}

""" + old_fn
assert s.count(old_fn) == 1
s = s.replace(old_fn, new_fn)
open(p, "w").write(s)
print("patched", p)
