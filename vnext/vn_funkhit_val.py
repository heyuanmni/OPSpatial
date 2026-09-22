"""vNext -- run every replication/validation arm restricted to FUNK HITS.

Funk images ~1500 cells/guide over 5050 genes; PERISCOPE genome-wide ~245 cells/guide over 20k.
Per-gene power is therefore very different, and the genome-wide arms are diluted by genes that carry
no real Funk effect. This repeats each arm on the well-powered screen's own hit list:
  - direction replication (rotation null, restricted to the set)
  - channel decomposition (shape / DNA / actin)
  - GSEA on the within-set replication ranking, and on the DNA-channel ranking
  - UniProt + OmniPath category composition

Funk hit sets:
  corrected  = calibrated corrected phenotype calls (max|z| over 40 PCs x 3 bands > Bonferroni)
  shared     = significant on the 44 shared features (funk_shared_z, DAPI or phalloidin block)

usage: vn_funkhit_val.py
"""
import os, sys, re, json
import numpy as np
from scipy.stats import norm
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vn_common as C

def funk_corrected_hits():
    z = np.load(f'{C.VN_PERM}/hard_clone_marginal_corrected.npz', allow_pickle=True)
    Z = z['Z'].reshape(len(z['Z']), C.NB, C.NCH)
    fmax = np.max(np.abs(Z[:, :, :C.NPC]), axis=(1, 2))
    genes = np.array(C.genes())
    thr = 5.3777
    keep = np.array([bool(fmax[i] > thr and not re.match(r'^OR\d+', g) and 'nontarget' not in g.lower())
                     for i, g in enumerate(genes)])
    return set(genes[keep])

def funk_shared_hits():
    z = np.load(f'{C.VN}/funk_shared_z.npz', allow_pickle=True)
    Z = z['Z']; feats = z['feats'].astype(str); genes = z['genes'].astype(str)
    dna = [i for i, f in enumerate(feats) if 'dapi' in f]; ph = [i for i, f in enumerate(feats) if 'phalloidin' in f]
    thr_d = norm.isf(0.025 / len(dna)); thr_p = norm.isf(0.025 / len(ph))
    dz = np.max(np.abs(Z[:, dna]), axis=1); pz = np.max(np.abs(Z[:, ph]), axis=1)
    return set(genes[(dz > thr_d) | (pz > thr_p)])

def main():
    z = np.load(f'{C.VN}/replhits_hela_full_phall.npz', allow_pickle=True)
    genes = z['genes'].astype(str); Ef = z['Ef']; Ep = z['Ep']; feats = z['features'].astype(str)
    cos = z['cosine']
    Efn = Ef - Ef.mean(0); Epn = Ep - Ep.mean(0)
    naf = np.maximum(np.linalg.norm(Efn, axis=1), 1e-12); nap = np.maximum(np.linalg.norm(Epn, axis=1), 1e-12)
    U = Efn / naf[:, None]; V = Epn / nap[:, None]
    score = cos * np.sqrt(naf * nap)
    chan = {'shape': [i for i, f in enumerate(feats) if any(k in f for k in
              ['eccentricity','solidity','compactness','extent','major_axis','minor_axis','perimeter'])],
            'dna': [i for i, f in enumerate(feats) if 'dapi' in f],
            'actin': [i for i, f in enumerate(feats) if 'phalloidin' in f]}
    def subcos(idx, rows):
        a = Ef[rows][:, idx] - Ef[rows][:, idx].mean(0); b = Ep[rows][:, idx] - Ep[rows][:, idx].mean(0)
        na = np.maximum(np.linalg.norm(a, axis=1), 1e-12); nb = np.maximum(np.linalg.norm(b, axis=1), 1e-12)
        return float(np.mean(np.einsum('ij,ij->i', a / na[:, None], b / nb[:, None])))

    sets = {'genome_wide': set(genes), 'funk_corrected_hits': funk_corrected_hits(),
            'funk_shared_hits': funk_shared_hits()}
    rng = np.random.default_rng(3); out = {}
    for name, H in sets.items():
        idx = np.array([i for i, g in enumerate(genes) if g in H])
        if len(idx) < 10: out[name] = {'n': int(len(idx)), 'note': 'too few'}; continue
        c = cos[idx]; obs = c.mean()
        # rotation null: break Funk<->PERISCOPE gene correspondence, recompute cosine over the set
        null = np.empty(2000)
        for k in range(2000):
            perm = rng.permutation(len(genes))
            null[k] = np.einsum('ij,ij->i', U[idx], V[perm[idx]]).mean()
        zz = (obs - null.mean()) / max(null.std(), 1e-12)
        out[name] = {'n': int(len(idx)), 'mean_cosine': float(obs), 'frac_concordant': float((c > 0).mean()),
                     'rotation_null_z': float(zz),
                     'channel_cosine': {k: subcos(v, idx) for k, v in chan.items()}}
        C.log(f"[funkhit] {name:22s} n={len(idx):4d} cos={obs:+.3f} conc={100*(c>0).mean():.0f}% "
              f"z={zz:+.1f}  dna={out[name]['channel_cosine']['dna']:+.2f} actin={out[name]['channel_cosine']['actin']:+.2f}")

    # GSEA on within-Funk-hit rankings
    import pandas as pd, gseapy as gp
    fz = np.load(f'{C.VN}/funk_shared_z.npz', allow_pickle=True)
    Zf = fz['Z']; ff = fz['feats'].astype(str); fg = fz['genes'].astype(str)
    dna_z = np.max(np.abs(Zf[:, [i for i, f in enumerate(ff) if 'dapi' in f]]), axis=1)
    dnamap = {g: v for g, v in zip(fg, dna_z)}
    H = sets['funk_corrected_hits']
    libs = ['GO_Biological_Process_2023', 'Reactome_2022', 'MSigDB_Hallmark_2020']
    gsea = {}
    for rname, vals in [('replication', {g: s for g, s in zip(genes, score)}),
                        ('dna_channel', dnamap)]:
        rows = [(g, vals[g]) for g in H if g in vals]
        df = pd.DataFrame(rows, columns=['gene', 'score']).sort_values('score', ascending=False)
        try:
            r = gp.prerank(rnk=df, gene_sets=libs, min_size=8, max_size=400, permutation_num=1000,
                           seed=7, threads=8, no_plot=True, outdir=f'{C.VN}/gsea_funkhit_{rname}')
            res = r.res2d.copy(); res['NES'] = pd.to_numeric(res['NES'], errors='coerce')
            res['FDR q-val'] = pd.to_numeric(res['FDR q-val'], errors='coerce')
            top = res.sort_values('NES', ascending=False).head(8)
            gsea[rname] = [{'term': t.split('__')[-1], 'NES': float(n), 'fdr': float(q)}
                           for t, n, q in zip(top['Term'], top['NES'], top['FDR q-val'])]
            nsig = int((res['FDR q-val'] < 0.05).sum())
            C.log(f"[funkhit-GSEA {rname}] n_genes={len(df)}  {nsig} sets FDR<0.05  top: "
                  f"{gsea[rname][0]['term'][:40]} NES {gsea[rname][0]['NES']:+.2f} q={gsea[rname][0]['fdr']:.1e}")
        except Exception as e:
            gsea[rname] = {'error': str(e)}; C.log(f"[funkhit-GSEA {rname}] {e}")
    out['gsea_within_funk_hits'] = gsea
    C.jdump(out, f'{C.VN}/funkhit_validation.json')
    C.log('[funkhit] wrote funkhit_validation.json')

if __name__ == '__main__':
    main()
