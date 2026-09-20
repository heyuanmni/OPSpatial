"""Build additional ground-truth edge sets for the functional-clustering evaluation.

Existing: CORUM_filtered, CORUM_all (both via OmniPath), STRING_950.
Added here: STRING at 700 and 900 combined-score cutoffs, and STRING split by EVIDENCE CHANNEL so
that "functional clustering" is not tested only against one flavour of prior.

The channel split matters.  STRING's combined score mixes experimental, database, co-expression,
text-mining and genomic-context evidence.  Text-mining and database channels are partly derived from
the same literature that defines complexes, so a method can look good on them for circular reasons.
The experimental channel is the most independent test available here.
"""
import gzip, os, sys
import numpy as np, pandas as pd

GT = '/mnt/QPROF/groundtruth/'
GENES = set(np.load('/mnt/SPATIAL/step3/genes.npy', allow_pickle=True).astype(str))

# ENSP -> preferred gene symbol
info = {}
with gzip.open(GT + '9606.protein.info.v12.0.txt.gz', 'rt') as fh:
    next(fh)
    for line in fh:
        p = line.rstrip('\n').split('\t')
        info[p[0]] = p[1]
print(f'STRING protein.info: {len(info):,} proteins', flush=True)

detailed = GT + '9606.protein.links.detailed.v12.0.txt.gz'
have_detail = os.path.exists(detailed)
src = detailed if have_detail else GT + '9606.protein.links.v12.0.txt.gz'
print(f'using {os.path.basename(src)} (channel split {"available" if have_detail else "NOT available"})',
      flush=True)

CUTS = {'STRING_700': 700, 'STRING_900': 900, 'STRING_950': 950}
acc = {k: set() for k in CUTS}
chan = {}
n = 0
with gzip.open(src, 'rt') as fh:
    hdr = next(fh).split()
    ci = {c: i for i, c in enumerate(hdr)}
    for line in fh:
        p = line.split()
        a, b = info.get(p[0]), info.get(p[1])
        if a is None or b is None or a == b or a not in GENES or b not in GENES:
            continue
        n += 1
        key = (a, b) if a < b else (b, a)
        s = int(p[ci['combined_score']])
        for k, c in CUTS.items():
            if s >= c:
                acc[k].add(key)
        if have_detail:
            for ch in ('experimental', 'database', 'coexpression', 'textmining'):
                if int(p[ci[ch]]) >= 700:
                    chan.setdefault('STRINGch_' + ch, set()).add(key)
print(f'in-library protein pairs scanned: {n:,}', flush=True)

for k, s in list(acc.items()) + list(chan.items()):
    df = pd.DataFrame(sorted(s), columns=['gene_a', 'gene_b'])
    df.to_csv(GT + k.lower() + '_inlib.tsv', sep='\t', index=False)
    g = len(set(df.gene_a) | set(df.gene_b))
    print(f'  {k:24s} {len(df):8,d} pairs  {g:5d} genes -> {k.lower()}_inlib.tsv', flush=True)
