"""vNext -- biological read-out of the cross-lab replicating non-cell-autonomous signal.

Reads replhits_hela_full[_phall].npz (per-gene contact-band neighbour effect, DEGREE-PARTIALLED,
in the shared Funk/PERISCOPE basis) and asks three things, all against the honest confounds:

  1. Is the replication explained by essentiality (fitness) ?        -> corr(score, clone size)
  2. Do coherent modules replicate ABOVE a fitness-matched baseline ? -> curated set MWU on residuals
  3. WHICH shared channel carries it: DNA (DAPI) vs actin (phalloidin) vs shape (AreaShape) ?
  4. Unbiased UniProt category enrichment of the top replicating genes.

usage: vn_replanalysis.py [--phall]
"""
import os, sys, re, csv, json
import numpy as np
from scipy.stats import spearmanr, mannwhitneyu, fisher_exact
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vn_common as C

PH = '--phall' in sys.argv
tag = '_phall' if PH else ''

def bh(ps):
    ps = np.asarray(ps, float); n = len(ps); o = np.argsort(ps); q = np.empty(n); prev = 1.0
    for k in range(n - 1, -1, -1):
        prev = min(prev, ps[o[k]] * n / (k + 1)); q[o[k]] = prev
    return q

CATS = {'secreted': [r'\bSecreted\b'], 'plasma_membrane': [r'Cell membrane', r'\bCell surface\b'],
 'extracellular_matrix': [r'extracellular matrix', r'\bBasement membrane\b'],
 'cell_junction': [r'Cell junction', r'Tight junction', r'Adherens junction', r'Gap junction', r'Desmosome'],
 'receptor': [r'\bReceptor\b'], 'cell_adhesion': [r'Cell adhesion'],
 'growth_factor': [r'Growth factor', r'\bCytokine\b'],
 'actin_cytoskeleton': [r'\bActin\b', r'Cytoskeleton'],
 'proteasome': [r'\bProteasome\b'], 'ribosome': [r'\bRibosom'],
 'translation': [r'Protein biosynthesis', r'\bTranslation\b'], 'rRNA': [r'rRNA', r'Ribosome biogenesis']}

def load_ann():
    ann = {}
    with open('/tmp/uniprot_human.tsv') as fh:
        rd = csv.reader(fh, delimiter='\t'); next(rd, None)
        for row in rd:
            if len(row) < 3 or not row[0]: continue
            for g in row[0].split(): ann[g] = (row[1] or '') + ' ||| ' + (row[2] or '')
    return ann

ADH = {'ITGAV','ITGB1','ITGB5','TLN1','TLN2','RAC1','RHOA','CDC42','ACTR2','ACTR3','ARPC2','ARPC3',
       'NCKAP1','WASF2','CYFIP1','GJA3','GJA1','CDH1','CDH2','CTNNB1','VCL','PXN','ZYX','FN1','ITGA3'}
RIB = {'RPS24','RPS17','RPS29','RPS10','RPS19','RPS2','RPS7','RPS28','RPL18A','RPL27A','DDX21','POLR1B',
       'BUD23','UTP4','UTP3','RIOK2','TUT1','EIF3G','EIF4E','CCT2','CCT4','HSPE1','PRPF8','RPS3','RPL5'}

def main():
    z = np.load(f'{C.VN}/replhits_hela_full{tag}.npz', allow_pickle=True)
    genes = z['genes'].astype(str); cos = z['cosine']; magF = z['funk_mag']; magP = z['pscope_mag']
    Ef = z['Ef']; Ep = z['Ep']; feats = z['features'].astype(str)
    score = cos * np.sqrt(magF * magP)
    fz = np.load(f'{C.VN}/gene_fitness_proxy.npz', allow_pickle=True)
    fg = {g: s for g, s in zip(fz['genes'].astype(str), fz['mean_clone_size'])}
    csz = np.array([fg.get(g, np.nan) for g in genes]); ok = np.isfinite(csz)
    R = {'tag': tag, 'n_features': int(len(feats)), 'n_genes': int(len(genes))}

    R['essentiality'] = {'spearman_score_clonesize': float(spearmanr(score[ok], csz[ok]).statistic),
                         'spearman_cos_clonesize': float(spearmanr(cos[ok], csz[ok]).statistic)}

    # fitness-controlled module test
    X = np.column_stack([np.ones(ok.sum()), csz[ok]]); beta = np.linalg.lstsq(X, score[ok], rcond=None)[0]
    resid = score[ok] - X @ beta; gok = genes[ok]; ridx = {g: i for i, g in enumerate(gok)}
    R['modules'] = {}
    for nm, S in [('adhesion', ADH), ('ribosome', RIB)]:
        ii = np.array([ridx[g] for g in gok if g in S]); other = np.array([i for i in range(len(gok)) if gok[i] not in S])
        u = mannwhitneyu(resid[ii], resid[other], alternative='greater')
        R['modules'][nm] = {'n': int(len(ii)), 'resid_median': float(np.median(resid[ii])),
                            'rest_resid_median': float(np.median(resid[other])), 'mwu_p': float(u.pvalue),
                            'clone_size_median': float(np.nanmedian(csz[np.isin(genes, list(S))]))}

    # channel decomposition
    def sub(idx):
        a = Ef[:, idx] - Ef[:, idx].mean(0); b = Ep[:, idx] - Ep[:, idx].mean(0)
        na = np.maximum(np.linalg.norm(a, axis=1), 1e-12); nb = np.maximum(np.linalg.norm(b, axis=1), 1e-12)
        return np.einsum('ij,ij->i', a / na[:, None], b / nb[:, None])
    chan = {'shape': np.array([i for i, f in enumerate(feats) if any(k in f for k in
              ['eccentricity','solidity','compactness','extent','major_axis','minor_axis','perimeter'])]),
            'dna': np.array([i for i, f in enumerate(feats) if 'dapi' in f]),
            'actin': np.array([i for i, f in enumerate(feats) if 'phalloidin' in f]),
            'area': np.array([i for i, f in enumerate(feats) if f.endswith('_area')])}
    cc = {k: sub(v) for k, v in chan.items() if len(v)}
    adh = np.array([i for i, g in enumerate(genes) if g in ADH]); rib = np.array([i for i, g in enumerate(genes) if g in RIB])
    R['channels'] = {'n_per_channel': {k: int(len(v)) for k, v in chan.items()}}
    for nm, idx in [('adhesion', adh), ('ribosome', rib), ('ALL', np.arange(len(genes)))]:
        R['channels'][nm] = {k: float(np.mean(cc[k][idx])) for k in cc}

    # unbiased enrichment
    ann = load_ann(); bgs = set(g for g in genes if g in ann)
    order = genes[np.argsort(-score)]
    def has(g, pats): t = ann.get(g, ''); return any(re.search(p, t, re.I) for p in pats)
    R['enrichment'] = {}
    for TOP in (150, 300):
        top = set([g for g in order if g in ann][:TOP]); rows = []
        for c, pats in CATS.items():
            A = sum(1 for g in top if has(g, pats)); B = len(top) - A
            Cc = sum(1 for g in bgs if has(g, pats)) - A; D = len(bgs) - len(top) - Cc
            if A + Cc < 3: continue
            orr, p = fisher_exact([[A, B], [Cc, D]], alternative='greater'); rows.append([c, A, float(orr), float(p)])
        q = bh([r[3] for r in rows])
        R['enrichment'][f'top{TOP}'] = [dict(cat=c, n=A, OR=orr, p=p, q=float(qq))
                                        for (c, A, orr, p), qq in sorted(zip(rows, q), key=lambda x: x[1])]
    C.jdump(R, f'{C.VN}/replanalysis{tag}.json')
    # pretty print
    print(f"[{tag or 'dapi-only'}] features={R['n_features']}  ess rho(score,clonesize)={R['essentiality']['spearman_score_clonesize']:+.3f}")
    for nm, d in R['modules'].items():
        print(f"  module {nm:9s} n={d['n']:2d} resid_med {d['resid_median']:+.3f} vs {d['rest_resid_median']:+.3f}  p={d['mwu_p']:.1e}  clonesz {d['clone_size_median']:.2f}")
    print("  channel cosines:")
    for nm in ('adhesion','ribosome','ALL'):
        print(f"    {nm:9s} " + "  ".join(f"{k}={R['channels'][nm][k]:+.3f}" for k in cc))
    print("  enrichment top150:")
    for r in R['enrichment']['top150'][:8]:
        print(f"    {r['cat']:20s} n={r['n']:3d} OR={r['OR']:5.2f} q={r['q']:.1e}{'  <==' if r['q']<0.05 else ''}")

if __name__ == '__main__':
    main()
