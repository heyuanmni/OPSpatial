"""vNext -- define Funk hits per CHANNEL (all channels, separately and together), then validate.

Funk images three stains (DAPI, tubulin, phalloidin) plus segmentation shape; PERISCOPE shares only
DAPI and phalloidin. We define the Funk neighbour-effect hit set on each channel separately, and as
the union across all channels, using a clone-size-stratified, degree-partialled permutation z on the
58 channel-resolved Funk features (DAPI/tubulin/phalloidin x 7 moments x 2 compartments + 16 shape).
Each hit set is then validated by DIRECTION replication in the 44-feature shared basis (all PERISCOPE
can measure), with a rotation null. This shows which channels' Funk hits actually reproduce.

usage: vn_channel_hits.py [nperm]
"""
import os, sys, time, re, json
import numpy as np
from scipy.stats import norm
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vn_common as C
import vn_kernels as K
from vn_fitness import patch_cells
import vn_replhits as VR

NPERM = int(sys.argv[1]) if len(sys.argv) > 1 else 200
MOM = ['mean','std','max','int','lower_quartile','upper_quartile','mad']
SHAPE = ['perimeter','eccentricity','solidity','compactness','extent','major_axis','minor_axis','area']

def build_feats():
    feats = []
    for pre in ('cell','nucleus'):
        for ch in ('dapi','tubulin','phalloidin'):
            for m in MOM: feats.append(f'{pre}_{ch}_{m}')
        for s in SHAPE: feats.append(f'{pre}_{s}')
    return feats

def channel_of(f):
    for ch in ('dapi','tubulin','phalloidin'):
        if ch in f: return ch
    return 'shape'

def funk_channel_z(feats):
    # monkeypatch the shared-basis loader onto the 58 channel-resolved Funk features
    VR.SHARED = [(f, f) for f in feats]; VR.NSH = len(feats)
    I = C.idx(); UG = I['UG'].astype(np.int64); BLOCK = I['BLOCK'].astype(np.int64)
    Up, Wp, _, _ = VR.funk_effect(True)                     # patch-level, degree-partialled
    Up = np.ascontiguousarray(Up.astype(np.float64)); NG = len(C.genes()); NU = len(UG)
    pc = patch_cells(); strat = BLOCK * 6 + np.digitize(pc, [2,3,5,9,17])
    def stat(lab):
        S = np.zeros((NG, len(feats))); n = np.zeros(NG)
        K.patch_to_gene(lab, Up, S); K.patch_to_gene_count(lab, Wp, n)
        return S / np.maximum(n, 1)[:, None]
    obs = stat(UG); base = np.argsort(strat, kind='stable')
    rng = np.random.default_rng(C.SEED_PERM_STRAT + 91); acc = np.zeros_like(obs); acc2 = np.zeros_like(obs); t0=time.time()
    for i in range(NPERM):
        key = strat * (1 << 22) + (rng.random(NU) * (1 << 22)).astype(np.int64)
        o = np.argsort(key, kind='stable'); lp = np.empty_like(UG); lp[base] = UG[o]
        e = stat(lp); acc += e; acc2 += e*e
        if (i+1) % 50 == 0: C.log(f'   chan perm {i+1}/{NPERM} [{time.time()-t0:.0f}s]')
    mu = acc/NPERM; sd = np.sqrt(np.maximum(acc2/NPERM - mu*mu, 1e-300))
    return (obs-mu)/sd, np.array(C.genes())

def main():
    feats = build_feats()
    Z, genes = funk_channel_z(feats)
    np.savez(f'{C.VN}/funk_channel_z.npz', Z=Z, feats=np.array(feats), genes=genes)
    chan = {c: [i for i, f in enumerate(feats) if channel_of(f) == c] for c in ('dapi','tubulin','phalloidin','shape')}
    # per-channel hits: per-block two-sided Bonferroni
    hits = {}
    for c, idx in chan.items():
        thr = norm.isf(0.025 / len(idx)); blockz = np.max(np.abs(Z[:, idx]), axis=1)
        hits[c] = set(genes[blockz > thr]); 
        C.log(f'[chan] {c:11s} {len(idx)} feats  thr z>{thr:.2f}  {len(hits[c])} hits')
    allz = np.max(np.abs(Z), axis=1); thr_all = norm.isf(0.025 / Z.shape[1])
    hits['union_all_channels'] = set(genes[allz > thr_all])
    # drop OR/NTC
    clean = lambda S: set(g for g in S if not re.match(r'^OR\d+', g) and 'nontarget' not in g.lower())
    hits = {k: clean(v) for k, v in hits.items()}

    # ---- validate each set by direction replication in the 44-feature shared basis ----
    r = np.load(f'{C.VN}/replhits_hela_full_phall.npz', allow_pickle=True)
    rg = r['genes'].astype(str); Ef = r['Ef']; Ep = r['Ep']; feats44 = r['features'].astype(str); cos = r['cosine']
    Efn = Ef - Ef.mean(0); Epn = Ep - Ep.mean(0)
    U = Efn / np.maximum(np.linalg.norm(Efn, axis=1), 1e-12)[:, None]
    V = Epn / np.maximum(np.linalg.norm(Epn, axis=1), 1e-12)[:, None]
    ch44 = {'shape': [i for i,f in enumerate(feats44) if any(k in f for k in ['eccentricity','solidity','compactness','extent','major_axis','minor_axis','perimeter'])],
            'dna': [i for i,f in enumerate(feats44) if 'dapi' in f],
            'actin': [i for i,f in enumerate(feats44) if 'phalloidin' in f]}
    def subcos(idx_genes, cidx):
        a = Ef[idx_genes][:, cidx]-Ef[idx_genes][:, cidx].mean(0); b = Ep[idx_genes][:, cidx]-Ep[idx_genes][:, cidx].mean(0)
        na = np.maximum(np.linalg.norm(a,axis=1),1e-12); nb=np.maximum(np.linalg.norm(b,axis=1),1e-12)
        return float(np.mean(np.einsum('ij,ij->i', a/na[:,None], b/nb[:,None])))
    gi = {g:i for i,g in enumerate(rg)}; rng = np.random.default_rng(5); out = {}
    for name, H in hits.items():
        idx = np.array([gi[g] for g in H if g in gi])
        if len(idx) < 10: out[name] = {'n_hits': len(H), 'n_in_basis': int(len(idx)), 'note':'too few in shared basis'}; continue
        c = cos[idx]; obs = c.mean()
        null = np.array([np.einsum('ij,ij->i', U[idx], V[rng.permutation(len(rg))[idx]]).mean() for _ in range(2000)])
        zz = (obs-null.mean())/max(null.std(),1e-12)
        out[name] = {'n_hits': len(H), 'n_in_basis': int(len(idx)), 'mean_cosine': float(obs),
                     'frac_concordant': float((c>0).mean()), 'rotation_null_z': float(zz),
                     'channel_cosine': {k: subcos(idx, v) for k, v in ch44.items()}}
        C.log(f"[val] {name:20s} n={len(idx):4d} cos={obs:+.3f} conc={100*(c>0).mean():.0f}% z={zz:+.1f} "
              f"dna={out[name]['channel_cosine']['dna']:+.2f} actin={out[name]['channel_cosine']['actin']:+.2f}")
    # overlap of channel hit sets
    out['_overlap'] = {c: {d: len(hits[c] & hits[d]) for d in ('dapi','tubulin','phalloidin','shape')}
                       for c in ('dapi','tubulin','phalloidin','shape')}
    C.jdump(out, f'{C.VN}/channel_hits_validation.json')
    C.log('[chan] wrote channel_hits_validation.json')

if __name__ == '__main__':
    main()
