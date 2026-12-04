"""Dual-axis evaluation for the downstream DL ablations.

QUALITY  : mAP of a per-gene embedding vs the 9 CORUM/STRING priors (reused retrieval()).
VALIDITY : OR cutting-control genomic lambda + control-call count (from a per-gene z matrix).
The ablation grid ranks by mAP AMONG variants that pass VALIDITY (OR lambda ~1, no control calls).
"""
import os, sys, glob, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, '/mnt/SPATIAL/step16'); sys.path.insert(0, '/home/unix/hni/QPROF')
import vn_common as C
import s16_lib as L
from vn_eval import adjacency, retrieval

PRIORS = sorted(glob.glob('/mnt/QPROF/groundtruth/*_inlib.tsv'))

def score_embedding(X, sub=None, names=None):
    """X: (NG, d) per-gene embedding in C.genes() order. Returns {prior: mAP}."""
    names = C.genes() if names is None else names
    NG = len(names); gidx = np.arange(NG)
    Xd = np.nan_to_num(X.astype(np.float64))
    med = np.median(Xd, axis=0); mad = np.median(np.abs(Xd - med), axis=0) * 1.4826
    Xn = (Xd - med) / np.maximum(mad, 1e-9)
    if sub is None:
        sub = np.isfinite(X).all(1) & (np.linalg.norm(np.nan_to_num(X), axis=1) > 0)
    out = {}
    for p in PRIORS:
        adj = adjacency(p, gidx, names)
        r = retrieval(Xn, adj, sub)
        if r is not None:
            out[os.path.basename(p).replace('_inlib.tsv', '')] = float(r['ap'].mean())
    return out

def or_lambda(Z, names=None):
    """Genomic-control lambda on OR cutting controls from a per-gene z matrix (NG, k)."""
    import re
    names = C.genes() if names is None else names
    zmax = np.max(np.abs(Z), axis=1)
    isOR = np.array([bool(re.match(r'^OR\d+[A-Z]?\d*$', g)) for g in names])
    from scipy.stats import chi2
    z2 = zmax[isOR] ** 2
    lam = np.median(z2) / chi2.ppf(0.5, df=1) if isOR.sum() else np.nan
    calls = int((zmax[isOR] > 5.38).sum())
    return dict(lambda_OR=float(lam), OR_calls=calls, n_OR=int(isOR.sum()))

def _validate():
    # A = autonomous CP profile ; S = corrected spatial signature -> expect ~0.22 and ~0.11
    cp = np.load('/mnt/SPATIAL/step16/cp_profiles.npz', allow_pickle=True)
    gA = cp['genes'].astype(str); A = np.nan_to_num(cp['median_Z'])
    # align to C.genes()
    names = np.array(C.genes()); iA = {g: i for i, g in enumerate(gA)}
    Afull = np.zeros((len(names), A.shape[1])); m = np.array([g in iA for g in names])
    Afull[m] = A[[iA[g] for g in names[m]]]
    sp = np.load('/mnt/SPATIAL/vnext/perm/hard_clone_marginal_corrected.npz', allow_pickle=True)
    S = sp['E']                                          # per-gene effect (spatial signature)
    key = 'corum_pairs_filtered'
    a = score_embedding(Afull, sub=m); s = score_embedding(S)
    print(f"VALIDATION mAP (corum_pairs_filtered): A={a.get(key):.3f}  S={s.get(key):.3f}  (expect ~0.22 / ~0.11)")
    print("A all priors:", {k: round(v,3) for k,v in a.items()})
    print("S all priors:", {k: round(v,3) for k,v in s.items()})

if __name__ == '__main__':
    _validate()
