"""ASK 1 on PERISCOPE: does the spatial encoding improve functional clustering there too?

Builds the cell-autonomous baseline from the SAME panel the spatial encoder used (per-gene median
of robust-z features, clone-aware: the median is taken over PATCH means so a large clone cannot
dominate a gene's profile), then runs the identical retrieval comparison as Funk.

The numbers are NOT comparable to Funk's in absolute terms -- 20,422 genome-wide genes vs 5,072
essential ones changes CORUM/STRING coverage completely, and PERISCOPE has ~245 cells per guide
against Funk's ~1,500.  The only valid read is the INTERNAL contrast: CP-only vs CP+spatial,
within PERISCOPE.
"""
import os, sys, glob, json, csv
import numpy as np
sys.path.insert(0, '/mnt/SPATIAL/step16'); sys.path.insert(0, '/home/unix/hni/QPROF')
import s16_lib as L
from vendored_stats import paired_bootstrap, holm, BOOT_SEED
import re

GT = '/mnt/QPROF/groundtruth/'
PREP = os.environ.get('P_PREP', '/mnt/PERISCOPE/step19rich/prep')
ENC = os.environ.get('P_ENC', '/mnt/PERISCOPE/step19rich/encoding_HeLa.npz')
OUT = os.path.dirname(ENC)
GTS = ['corum_pairs_filtered_inlib', 'corum_pairs_all_human_inlib', 'string_700_inlib',
       'string_900_inlib', 'string_950_inlib', 'stringch_experimental_inlib',
       'stringch_database_inlib', 'stringch_coexpression_inlib', 'stringch_textmining_inlib']


def cp_profile(files, genes):
    """Per-gene median profile, clone-aware: median over PATCH means, not over cells."""
    gidx = {g: i for i, g in enumerate(genes)}
    names = np.load(files[0], allow_pickle=True)['featnames'].astype(str)
    pay = ~np.array([bool(re.search(r'AreaShape_Center_[XY]$', n)) or
                     n.endswith(('_Adjacent', '_2', '_10')) for n in names])
    F = int(pay.sum())
    num = np.zeros((len(genes), F)); den = np.zeros(len(genes))
    sq = np.zeros((len(genes), F))
    for f in files:
        z = np.load(f, allow_pickle=True)
        X = z['feats'][:, pay].astype(np.float64)
        med = np.median(X, 0); mad = 1.4826 * np.median(np.abs(X - med), 0); mad[mad <= 0] = 1.
        X = np.clip((X - med) / mad, -20, 20)
        patch = z['patch']; np_ = int(z['npatch'])
        pc = np.bincount(patch, minlength=np_)
        pm = np.empty((np_, F))
        for j in range(F):
            pm[:, j] = np.bincount(patch, weights=X[:, j], minlength=np_) / np.maximum(pc, 1)
        pg = np.zeros(np_, np.int64)
        gi = np.array([gidx[g] for g in z['gene']])
        pg[patch] = gi
        w = (pc > 0).astype(float)
        den += np.bincount(pg, weights=w, minlength=len(genes))
        for j in range(F):
            num[:, j] += np.bincount(pg, weights=pm[:, j] * w, minlength=len(genes))
    return num / np.maximum(den, 1)[:, None], den


def main():
    e = np.load(ENC, allow_pickle=True)
    Z = np.nan_to_num(e['Z']); GEN = e['genes'].astype(str); nb = e['n_band']
    files = sorted(glob.glob(f'{PREP}/HeLa__*.npz'))
    cache = f'{OUT}/cp_profile_HeLa.npz'
    if os.path.exists(cache):
        c = np.load(cache); CP = c['CP']
    else:
        CP, den = cp_profile(files, GEN)
        np.savez(cache, CP=CP, den=den, genes=GEN)
    CP = np.nan_to_num(CP)
    keep = (nb[:, 0] >= 50) & np.isfinite(CP).all(1)
    gk = GEN[keep]; CPk = CP[keep]; Zk = Z[keep]
    print(f'PERISCOPE HeLa: {len(GEN):,} genes -> {keep.sum():,} with >=50 contact pairs and a CP profile',
          flush=True)
    prep = lambda X: L.blockprep(X / L.mad_scale(X), 'rn')
    CPn, SPn = prep(CPk), prep(Zk)
    rng = np.random.default_rng(BOOT_SEED)
    arms = {'CP_only': CPn, 'SPATIAL_only': SPn, 'SPATIAL_permuted': prep(Zk[rng.permutation(len(gk))]),
            'CP+SPATIAL_w0.10': L.coembed(CPn, SPn, 0.10),
            'CP+SPATIAL_w0.20': L.coembed(CPn, SPn, 0.20)}
    COS = {k: L.cos(v) for k, v in arms.items()}
    gi = {g: i for i, g in enumerate(gk)}
    res = {}
    for gt in GTS:
        p = GT + gt + '.tsv'
        if not os.path.exists(p):
            continue
        adj = L.load_gt(p, gi)
        if len(adj) < 50:
            print(f'  {gt}: only {len(adj)} query genes, skipped'); continue
        q, A = L.adj_matrix(adj, len(gk))
        ap = {k: L.ap_fast(C, q, A) for k, C in COS.items()}
        row = {k: float(v.mean()) for k, v in ap.items()}
        pv = {k: paired_bootstrap(ap[k] - ap['CP_only'], np.random.default_rng(BOOT_SEED))['p']
              for k in ap if k != 'CP_only'}
        hp = holm(pv)
        for k in pv:
            row[k + '__p_holm'] = hp[k]['p_holm']; row[k + '__rej'] = bool(hp[k]['reject_at_0.05'])
        row['n_query'] = int(len(q)); res[gt] = row
        best = max(['CP+SPATIAL_w0.10', 'CP+SPATIAL_w0.20'], key=lambda k: row[k])
        print(f"  {gt:30s} n={len(q):5d}  CP {row['CP_only']:.4f}  "
              f"+sp {row[best]:.4f} ({row[best]-row['CP_only']:+.4f}, "
              f"p_holm {row[best+'__p_holm']:.4f} {'YES' if row[best+'__rej'] else 'no'})  "
              f"sp-only {row['SPATIAL_only']:.4f}  floor {row['SPATIAL_permuted']:.4f}", flush=True)
        json.dump(res, open(f'{OUT}/eval_HeLa.json', 'w'), indent=1)
    print('\nwrote', f'{OUT}/eval_HeLa.json')


if __name__ == '__main__':
    main()
