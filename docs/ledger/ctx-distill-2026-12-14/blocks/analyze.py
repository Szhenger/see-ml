"""The timing blocks of 2026-12-14, reduced by the pre-registered rules (PERF-PROTOCOL.md,
Amendment 2): a run is discarded when a foreign process is above 50 % CPU at the mid-run
sample, or when its GPU mean active state is more than 0.45 below the median of its arm's
runs in the block; a quad with a discarded run is dropped; the block's ratio is the median
of the kept quads' B / A; fewer than three kept quads is "not established".
Usage: analyze.py FILE [FILE...]   (several files are one block)"""
import re
import statistics
import sys

RUN = re.compile(r"([AB]) ([0-9.]+) g([0-9.\-]+) l([0-9.]+)(?::(\S+))?")

def quads(paths):
    out = []
    for path in paths:
        for line in open(path):
            if not line.startswith("quad"):
                continue
            runs = [(arm, float(ms), None if g == "-" else float(g), float(load), who or "")
                    for arm, ms, g, load, who in RUN.findall(line)]
            if len(runs) == 4:
                out.append(runs)
    return out

def reduce(paths):
    qs = quads(paths)
    med = {}
    for arm in "AB":
        g = [r[2] for q in qs for r in q if r[0] == arm and r[2] is not None and r[3] <= 50.0]
        med[arm] = statistics.median(g) if g else None
    kept, lines = [], []
    for i, q in enumerate(qs, 1):
        why = []
        for arm, ms, g, load, who in q:
            if load > 50.0:
                why.append(f"{arm} {ms:.2f}: {who or 'a process'} at {load:.0f} % CPU")
            elif g is not None and med[arm] is not None and g < med[arm] - 0.45:
                why.append(f"{arm} {ms:.2f}: GPU state {g:.2f} vs the arm's median {med[arm]:.2f}")
        a = sum(r[1] for r in q if r[0] == "A")
        b = sum(r[1] for r in q if r[0] == "B")
        ratio = b / a
        if why:
            lines.append(f"  quad {i}: {ratio:.4f}  DROPPED ({'; '.join(why)})")
        else:
            kept.append(ratio)
            lines.append(f"  quad {i}: {ratio:.4f}")
    return qs, kept, lines, med

if __name__ == "__main__":
    qs, kept, lines, med = reduce(sys.argv[1:])
    print("\n".join(lines))
    a = [r[1] for q in qs for r in q if r[0] == "A"]
    verdict = f"median {statistics.median(kept):.4f} of {len(kept)} kept quad(s), range {min(kept):.4f}-{max(kept):.4f}" if kept else "no quad kept"
    if len(kept) < 3:
        verdict += "  -> NOT ESTABLISHED (fewer than three kept quads)"
    print(f"  => B / A: {verdict}; arm A median step {statistics.median(a):.1f} ms")
