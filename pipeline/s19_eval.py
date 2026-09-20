"""Step 19 part 3 - ASK 1: do the spatial features improve functional clustering?

Evaluated as retrieval of known gene-gene relationships (CORUM / STRING) by cosine similarity,
mean average precision, exactly the instrument Step 4 and Step 16 used so the numbers are comparable.

Arms:
  CP              the cell-autonomous median profile (473 features)      -- the baseline to beat
  SPATIAL         the Step-19 encoding, z-scored against the clone null  -- alone
  SPATIAL blocks  A bands / B heterogeneity / C moderation / D self      -- which block, if any, carries
  CP + SPATIAL    co-embedded at a range of spatial energy shares w
  PERMUTED        gene labels shuffled on the spatial block              -- the floor

PRIOR, stated before the numbers: Step 16 tested three spatial representations this way and every
one retrieved at the permutation floor (residualised spatial mAP 0.0052 vs permuted 0.0055), and the
best co-embedding gained +0.0021 mAP and failed Holm.  Step 19's encoding is richer -- range,
heterogeneity, moderation, self-organisation, none of which Step 16 encoded -- but the prior is
negative and is not being hidden.
"""
import os, sys, json
import numpy as np
sys.path.insert(0, '/mnt/SPATIAL/step16')
sys.path.insert(0, '/home/unix/hni/QPROF')
import s16_lib as L
from vendored_stats import paired_bootstrap, holm, BOOT_SEED

OUT = '/mnt/SPATIAL/step19'
NB, NPC = 3, 40
BLOCKS = {'A_bands': slice(0, NB * NPC), 'B_hetero': slice(NB * NPC, NB * NPC + NPC),
          'C_moderation': slice(NB * NPC + NPC, NB * NPC + 2 * NPC),
          'D_selforg': slice(NB * NPC + 2 * NPC, NB * NPC + 2 * NPC + 4)}


def prep(X):
    return L.blockprep(X / L.mad_scale(X), 'rn')


def main():
    enc = np.load(sys.argv[1] if len(sys.argv)>1 else f'{OUT}/encoding.npz')
    Z = enc['Z']
    qg = L.qgenes()                        # 5049 QPROF-order genes
    ridx = L.spatial_row_index(qg)
    ok = ridx >= 0
    Zq = np.zeros((len(qg), Z.shape[1])); Zq[ok] = Z[ridx[ok]]
    Zq = np.nan_to_num(Zq)
    CP = np.nan_to_num(L.cp_cache()['median_Z'].astype(np.float64))
    print(f'genes {len(qg)}  CP {CP.shape}  SPATIAL {Zq.shape}  mapped {ok.sum()}', flush=True)

    gts = L.all_gts(qg)
    CPn = prep(CP); SPn = prep(Zq)
    rng = np.random.default_rng(BOOT_SEED)
    perm = rng.permutation(len(qg))
    PMn = prep(Zq[perm])

    arms = {'CP_only': CPn, 'SPATIAL_only': SPn, 'SPATIAL_permuted': PMn}
    for b, s in BLOCKS.items():
        arms[f'SPATIAL_{b}'] = prep(Zq[:, s])
    for w in (0.02, 0.05, 0.10, 0.20, 0.30, 0.50):
        arms[f'CP+SPATIAL_w{w:.2f}'] = L.coembed(CPn, SPn, w)

    res = {}; ap_store = {}
    for gtname, adj in gts.items():
        q, A = L.adj_matrix(adj, len(qg))
        print(f'\n=== {gtname}: {len(q)} query genes ===', flush=True)
        for name, M in arms.items():
            C = L.cos(M)
            ap = L.ap_fast(C, q, A)
            res.setdefault(gtname, {})[name] = float(ap.mean())
            ap_store[(gtname, name)] = ap
            print(f'  {name:24s} mAP {ap.mean():.4f}', flush=True)
        base = ap_store[(gtname, 'CP_only')]
        pv = {}
        for name in arms:
            if name == 'CP_only':
                continue
            d = ap_store[(gtname, name)] - base
            r = paired_bootstrap(d, np.random.default_rng(BOOT_SEED))
            res[gtname][name + '__delta'] = r['mean_diff']
            res[gtname][name + '__ci'] = [r['ci_lo'], r['ci_hi']]
            pv[name] = r['p']
        hp = holm(pv)
        for k, v in hp.items():
            res[gtname][k + '__p_holm'] = v
        json.dump(res, open(f'{OUT}/eval.json', 'w'), indent=1)
    print('\nwrote', f'{OUT}/eval.json')


if __name__ == '__main__':
    main()
