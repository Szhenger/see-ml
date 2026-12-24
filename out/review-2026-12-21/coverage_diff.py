"""Diffs each reviewer's Coverage table against the slice manifest it was given. Runs from anywhere:
slices/ and findings/ are read beside this file (from another folder it used to print a table of
zeros and exit 0)."""
import glob, os, re, itertools
os.chdir(os.path.dirname(os.path.abspath(__file__)))
def expand(s):
    m = re.search(r'\{([^{}]*)\}', s)
    if not m: return [s]
    out = []
    for alt in m.group(1).split(','):
        out += expand(s[:m.start()] + alt.strip() + s[m.end():])
    return out
tot = {"prod": [0, 0], "test": [0, 0, 0, 0]}
rows = []
for sl in sorted(glob.glob('slices/S*.txt')):
    name = os.path.basename(sl)[:-4]
    files = [l.strip() for l in open(sl) if l.strip()]
    text = open(f'findings/{name}.md', errors='replace').read()
    cov = text[text.rfind('## Coverage'):]
    status = {}
    for line in cov.splitlines():
        if not line.startswith('|') or set(line) <= set('|- '): continue
        cells = [c.strip() for c in line.strip('|').split('|')]
        if len(cells) < 2: continue
        st = ('FULL' if re.match(r'\**FULL', cells[1]) else
              'PARTIAL' if 'PARTIAL' in cells[1] else
              'NOT READ' if 'NOT READ' in cells[1] else None)
        if st is None: continue
        prev = None
        for tok in re.findall(r'[\w./{},\-*]+', cells[0].replace('`', '')):
            tok = tok.rstrip(',')
            if tok.startswith('.') and prev and '/' not in tok:   # "x.cc, .h" shorthand
                tok = os.path.splitext(prev)[0] + tok
            for path in expand(tok):
                status[path] = st
            prev = tok
    def lookup(f):
        if f in status: return status[f]
        base = os.path.basename(f)
        hits = {v for k, v in status.items() if os.path.basename(k) == base or f.endswith(k)}
        if len(hits) == 1: return hits.pop()
        d = os.path.dirname(f) + '/'
        if d in status: return status[d]
        return 'UNLISTED'
    prod = [f for f in files if not f.startswith('test/')]
    test = [f for f in files if f.startswith('test/')]
    ps = [lookup(f) for f in prod]; ts = [lookup(f) for f in test]
    tot["prod"][0] += len(prod); tot["prod"][1] += ps.count('FULL')
    for i, k in enumerate(('FULL', 'PARTIAL', 'NOT READ', 'UNLISTED')): tot["test"][i] += ts.count(k)
    notfull = [f"{f} ({s})" for f, s in zip(prod, ps) if s != 'FULL']
    rows.append((name, len(prod), ps.count('FULL'), len(test), ts.count('FULL'), ts.count('PARTIAL'),
                 ts.count('NOT READ'), ts.count('UNLISTED'), notfull))
if not rows:
    raise SystemExit("coverage_diff.py: no slices/S*.txt beside this file")
print("| Slice | Product files | read in full | Test files | full | partial | not read | unlisted |")
print("|---|---:|---:|---:|---:|---:|---:|---:|")
for r in rows: print(f"| {r[0]} | {r[1]} | {r[2]} | {r[3]} | {r[4]} | {r[5]} | {r[6]} | {r[7]} |")
print(f"| **all** | {tot['prod'][0]} | {tot['prod'][1]} | {sum(tot['test'])} | {tot['test'][0]} | {tot['test'][1]} | {tot['test'][2]} | {tot['test'][3]} |")
print("\nProduct files not read in full:")
for r in rows:
    for f in r[8]: print(f"- {r[0]}: {f}")
