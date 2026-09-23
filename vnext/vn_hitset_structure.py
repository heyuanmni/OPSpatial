"""Structure of the non-cell-autonomous phenotype (Results §17).

Reads the null-calibrated per-gene spatial signature (funk_shared_z.npz) and the autonomous CP
profile (step16/cp_profiles.npz), and characterises the STRUCTURE of the neighbour effect:
  [A] sender-strength vs autonomous-strength coupling + intercell enrichment
  [B] orthogonal (non-autonomous) component via cross-fit ridge A->S
  [C] spatial-effect communities (hierarchical clustering of senders)
  [D] channel-energy concentration (actin vs DNA vs shape)
  [E] directionality of the actin effect by module
  [F] CORUM complex enrichment among top senders
  [G] honest non-autonomy bound: does the actin effect survive orthogonalisation

Artefact: /mnt/SPATIAL/vnext/hitset_structure.npz
Run: python vnext/vn_hitset_structure.py
"""
import os, json, csv, collections
import numpy as np
from scipy.stats import spearmanr, hypergeom
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

VN = '/mnt/SPATIAL/vnext'
GT = '/mnt/QPROF/groundtruth'


def load():
    zs = np.load(f'{VN}/funk_shared_z.npz', allow_pickle=True)
    S = zs['Z'].astype(float)
    gs = np.array([str(x) for x in zs['genes']])
    feats = np.array([str(x) for x in zs['feats']])
    cp = np.load('/mnt/SPATIAL/step16/cp_profiles.npz', allow_pickle=True)
    A = cp['median_Z'].astype(float)
    ga = np.array([str(x) for x in cp['genes']])
    common = np.intersect1d(gs, ga)
    si = {g: i for i, g in enumerate(gs)}
    ai = {g: i for i, g in enumerate(ga)}
    Sc = S[[si[g] for g in common]]
    Ac = A[[ai[g] for g in common]]
    keep = np.array([not g.startswith(('NTC', 'nontarget', 'OR_', 'sg_')) for g in common])
    return common[keep], Sc[keep], Ac[keep], feats


def main():
    common, Sc, Ac, feats = load()
    print(f"aligned {len(common)} genes | spatial {Sc.shape} autonomous {Ac.shape}")
    smag = np.sqrt(np.mean(Sc ** 2, 1))
    amag = np.sqrt(np.mean(Ac ** 2, 1))
    rho, p = spearmanr(smag, amag)
    print(f"[A] sender vs autonomous strength: spearman rho={rho:+.3f} (p={p:.1e})")

    oi = json.load(open(f'{VN}/omnipath_intercell.json'))
    IC = {'ligand': {g for g, r in oi.items() if 'ligand' in r},
          'ecm': {g for g, r in oi.items() if 'ecm' in r},
          'any_intercell': set(oi)}

    def enrich(rankidx, geneset, K=300):
        top = set(common[rankidx[:K]]); n = len(set(common) & geneset); N = len(common)
        hit = len(top & geneset)
        return hit, K * n / N, hypergeom.sf(hit - 1, N, n, K)

    sp_rank = np.argsort(-smag)
    for nm, gset in IC.items():
        h, e, pp = enrich(sp_rank, gset)
        print(f"[A] top-300 senders enrich {nm}: {h}/{e:.1f} p={pp:.1e}")

    # [B] orthogonal component
    Sperp = np.zeros_like(Sc)
    for tr, te in KFold(5, shuffle=True, random_state=0).split(Sc):
        Sperp[te] = Sc[te] - Ridge(alpha=100.0).fit(Ac[tr], Sc[tr]).predict(Ac[te])
    print(f"[B] autonomous predicts {100*(1-np.var(Sperp)/np.var(Sc)):.1f}% of spatial variance")

    # [D] channel energy
    def grp(f):
        return 'actin' if 'phalloidin' in f else 'DNA' if 'dapi' in f else 'shape'
    g_of = np.array([grp(f) for f in feats])
    top = sp_rank[:400]; E = Sc[top] ** 2
    for k in ['actin', 'DNA', 'shape']:
        fr = E[:, g_of == k].sum() / E.sum()
        print(f"[D] {k}: {100*fr:.1f}% energy ({(g_of==k).sum()}/44 feats)")

    # [F] CORUM enrichment
    gene2cx = collections.defaultdict(set)
    with open(f'{GT}/corum_complexes_filtered.tsv') as fh:
        r = csv.reader(fh, delimiter='\t'); hdr = next(r)
        cols = [i for i, h in enumerate(hdr) if 'subunit' in h.lower() or 'gene' in h.lower()]
        for row in r:
            for ci in cols:
                for gg in row[ci].replace(';', ',').replace('|', ',').split(','):
                    if gg.strip():
                        gene2cx[row[0]].add(gg.strip())
    topset = set(common[sp_rank[:300]]); N = len(common); rows = []
    for cx, mem in gene2cx.items():
        m = mem & set(common)
        if len(m) < 4:
            continue
        hit = len(m & topset); exp = len(m) * 300 / N
        if hit >= 3 and hit > exp:
            rows.append((hypergeom.sf(hit - 1, N, len(m), 300), cx, hit, len(m)))
    for pp, cx, hit, tot in sorted(rows)[:10]:
        print(f"[F] {cx[:40]:40s} {hit}/{tot} p={pp:.1e}")

    # [C] communities
    X = Sc[top]; Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)
    D = 1 - Xn @ Xn.T; np.fill_diagonal(D, 0)
    cl = fcluster(linkage(squareform(D, checks=False), method='average'), t=0.85, criterion='distance')
    print(f"[C] {cl.max()} spatial-effect communities among top-400 senders")

    # [G] non-autonomy bound on neighbour actin
    actin = [i for i, f in enumerate(feats) if 'phalloidin' in f]
    mods = {'proteasome': ['PSMA1', 'PSMA6', 'PSMB2', 'PSMC2', 'PSMC6', 'PSMD1', 'PSMD2', 'PSMD4'],
            'Arp2/3+actin': ['ACTR2', 'ACTR3', 'ARPC2', 'ARPC3', 'CFL1', 'CAPZB', 'WDR1', 'TLN1']}
    for nm, gl in mods.items():
        idx = [np.where(common == g)[0][0] for g in gl if g in common]
        raw = np.sqrt(np.mean(Sc[idx][:, actin] ** 2))
        orth = np.sqrt(np.mean(Sperp[idx][:, actin] ** 2))
        print(f"[G] {nm}: neighbour-actin RAW z={raw:.2f} ORTH z={orth:.2f} ({100*orth**2/raw**2:.0f}% retained)")

    np.savez(f'{VN}/hitset_structure.npz', genes=common, smag=smag, amag=amag,
             Sc=Sc, Sperp=Sperp)
    print("wrote hitset_structure.npz")


if __name__ == '__main__':
    main()
