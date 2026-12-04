"""Cross-validation A: the AUTONOMOUS contrast against published tables and other modalities.

A1  Funk et al.'s own per-gene feature scores (their published analysis, vs non-targeting) against
    the magnitude of our OR-referenced, density-conditional contrast on the matching feature.
A2  Replogle K562 Perturb-seq: per-perturbation CIN score and number of DEGs against our DNA-damage
    foci contrast and our contrast magnitude.
A3  CZ Biohub A549 label-free (quantitative phase) gene embedding: do genes that are neighbours in
    our contrast space remain neighbours in an entirely different cell line and imaging modality?

Funk scores are non-negative magnitudes, so they are compared with |our contrast|, not the signed value.
"""
import numpy as np, pandas as pd, re, time
from scipy import stats
LOG = '/home/unix/hni/OPSpatial/docs/XVAL_LOG.md'
def xlog(s):
    print(s, flush=True)
    with open(LOG, 'a') as f: f.write(s + '\n')

VN = '/mnt/SPATIAL/vnext'
Z = np.load(f'{VN}/cond_guide_halves.npz', allow_pickle=True)
genes = Z['genes'].astype(str); V = Z['V']; orm = Z['orm'].astype(bool)
TG = np.load(f'{VN}/cond_cache_mknn4/_meta.npz', allow_pickle=True)['targets'].astype(str)
ti = {t: i for i, t in enumerate(TG)}
PCS = 0.5 * (Z['sg0'].astype(float) + Z['sg1'].astype(float))      # gene x 40 PCs, OR-referenced
FEAT_PCA = PCS @ V.T                                                # gene x 192
FEAT_M1N = np.load(f'{VN}/cond_interpret_M1n_d_self.npz', allow_pickle=True)['signal'].astype(float)
gi = {g: i for i, g in enumerate(genes)}
nb = np.minimum(Z['nbg0'], Z['nbg1']); ns = np.minimum(Z['nsg0'], Z['nsg1'])
scor = (nb > 0) & (ns > 0) & ~orm

# ----------------------------------------------------------------------------- A1
xlog('\n### A1. Funk et al. published per-gene scores vs our autonomous contrast')
d = pd.read_csv('/mnt/CZB_OPS/target_gene_selection/Funk_PhateMapping/Funk_Cheeseman_Phate_Data.csv', low_memory=False)
d.columns = [c.strip().lstrip('﻿') for c in d.columns]
cl = pd.to_numeric(d['interphase_cluster'], errors='coerce'); good = cl.notna() & (cl == cl.round())
d = d[good].reset_index(drop=True)
MAP = {'nucleus_DNA_integrated': 'nucleus_dapi_int', 'nucleus_DNA_mean': 'nucleus_dapi_mean',
       'cell_DNA_mass_displacement': 'cell_dapi_mass_displacement', 'nucleus_gH2AX_mean': 'nucleus_gh2ax_mean',
       'cell_tubulin_mean': 'cell_tubulin_mean', 'cell_tubulin_mass_displacement': 'cell_tubulin_mass_displacement',
       'cell_actin_mean': 'cell_phalloidin_mean', 'nucleus_area': 'nucleus_area',
       'nucleus_eccentricity': 'nucleus_eccentricity', 'nucleus_form_factor': 'nucleus_form_factor',
       'nucleus_solidity': 'nucleus_solidity', 'cell_area': 'cell_area', 'cell_eccentricity': 'cell_eccentricity',
       'nucleus_correlation_DNA_gH2AX': 'nucleus_K_dapi_gh2ax', 'cell_correlation_tubulin_actin': 'cell_K_tubulin_phalloidin',
       'cell_correlation_DNA_tubulin': 'cell_K_dapi_tubulin'}
sym = d['gene_symbol'].astype(str).to_numpy()
keep = np.array([s in gi and scor[gi[s]] for s in sym]); gx = np.array([gi[s] for s in sym[keep]])
xlog(f'{int(keep.sum()):,} genes shared with our scorable set')
xlog(f'| Funk feature | our feature | rho (PCA arm) | rho (M1n) |')
xlog(f'|---|---|---|---|')
rows = []
for fk, ok in MAP.items():
    sc = pd.to_numeric(d[f'interphase_{fk}_score'], errors='coerce').to_numpy()[keep]
    m = np.isfinite(sc)
    r1 = stats.spearmanr(sc[m], np.abs(FEAT_PCA[gx[m], ti[ok]]))[0]
    r2 = stats.spearmanr(sc[m], np.abs(FEAT_M1N[gx[m], ti[ok]]))[0]
    rows.append((fk, ok, r1, r2)); xlog(f'| {fk} | {ok} | {r1:+.3f} | {r2:+.3f} |')
r1s = np.array([r[2] for r in rows]); xlog(f'\nmedian rho {np.median(r1s):.3f} (PCA arm); {int((r1s > 0.3).sum())} of {len(r1s)} features have rho > 0.3; '
                                        f'{int((r1s < 0.1).sum())} below 0.1')
# overall effect size
tot = np.zeros(int(keep.sum())); cnt = 0
for fk in MAP:
    p = pd.to_numeric(d[f'interphase_{fk}_pvalue'], errors='coerce').to_numpy()[keep]
    tot += -np.log10(np.clip(np.nan_to_num(p, nan=1.0), 1e-300, 1)); cnt += 1
nrm = np.linalg.norm(PCS[gx], axis=1)
xlog(f'overall: Spearman(sum of -log10 p across Funk features, our contrast norm) = {stats.spearmanr(tot, nrm)[0]:+.3f}')

# ----------------------------------------------------------------------------- A2
xlog('\n### A2. Replogle K562 Perturb-seq (CIN score, number of DEGs) vs our autonomous contrast')
R = pd.read_csv('/mnt/CZB_OPS/target_gene_selection/Replogle_PerturbSeq/Replogle_K562_perturbations.csv', low_memory=False)
R.columns = [c.strip().lstrip('﻿') for c in R.columns]
R['gene'] = R['genetic perturbation'].astype(str).str.split('_').str[1]
R = R[R['core_control'].astype(str).str.upper() != 'TRUE'].drop_duplicates('gene')
cin = pd.to_numeric(R['Z-scored CIN score'], errors='coerce'); ndeg = pd.to_numeric(R['Number of DEGs (anderson-darling)'], errors='coerce')
kd = pd.to_numeric(R['percent knockdown'], errors='coerce')
shared = [(g, c, nd) for g, c, nd, k in zip(R['gene'], cin, ndeg, kd) if g in gi and scor[gi[g]] and np.isfinite(nd)]
xlog(f'{len(shared):,} perturbations shared; {sum(np.isfinite(c) for _, c, _ in shared):,} with a CIN score')
gg = np.array([gi[g] for g, _, _ in shared]); cn = np.array([c for _, c, _ in shared]); nd = np.array([n for _, _, n in shared])
foci = FEAT_PCA[gg, ti['cell_gh2ax_foci_count']]; focia = FEAT_PCA[gg, ti['cell_gh2ax_foci_area']]
gh = FEAT_PCA[gg, ti['nucleus_gh2ax_mean']]; nrm = np.linalg.norm(PCS[gg], axis=1)
m = np.isfinite(cn)
xlog(f'- CIN score vs our gH2AX FOCI COUNT contrast (signed): rho = {stats.spearmanr(cn[m], foci[m])[0]:+.3f}  (n={int(m.sum())})')
xlog(f'- CIN score vs our gH2AX foci AREA contrast        : rho = {stats.spearmanr(cn[m], focia[m])[0]:+.3f}')
xlog(f'- CIN score vs our nuclear gH2AX MEAN contrast      : rho = {stats.spearmanr(cn[m], gh[m])[0]:+.3f}')
xlog(f'- number of DEGs vs our contrast magnitude          : rho = {stats.spearmanr(nd, nrm)[0]:+.3f}  (n={len(nd)})')
# the expectation is mostly that both track general perturbation strength: control for it
sup = np.log10(nb[gg].astype(float) + 1)
xlog(f'- ... and vs support (cells/gene) alone              : rho = {stats.spearmanr(nrm, sup)[0]:+.3f}  (so partial on support below)')
def partial(a, b, c):
    ra, rb, rc = stats.rankdata(a), stats.rankdata(b), stats.rankdata(c)
    Zc = np.column_stack([np.ones(len(rc)), rc]); res = lambda v: v - Zc @ np.linalg.lstsq(Zc, v, rcond=None)[0]
    return np.corrcoef(res(ra), res(rb))[0, 1]
xlog(f'- DEGs vs contrast magnitude, partial on support    : rho = {partial(nd, nrm, sup):+.3f}')
xlog(f'- CIN vs foci count, partial on contrast magnitude  : rho = {partial(cn[m], foci[m], nrm[m]):+.3f}  (is the DDR link more than "bigger effect = bigger effect")')

# ----------------------------------------------------------------------------- A3
xlog('\n### A3. CZ Biohub A549 label-free phase embedding: do our neighbours stay neighbours?')
import anndata as ad
A = ad.read_h5ad('/mnt/CZB_OPS/figures/figure_5/ops_gene_embedding_phase_only_knn10_paper_v2.h5ad')
ag = np.array([str(x) for x in A.obs_names]); AX = np.asarray(A.X, float)
xi = {g: i for i, g in enumerate(ag)}
sh = [g for g in genes[scor] if g in xi]
xlog(f'{len(sh)} genes shared with their 1,000-gene panel (we have {int(scor.sum()):,}; they have {len(ag)})')
ours = PCS[[gi[g] for g in sh]]; theirs = AX[[xi[g] for g in sh]]
def unit(M): return M / np.maximum(np.linalg.norm(M, axis=1, keepdims=True), 1e-12)
def knn(M, k):
    M = unit(M - M.mean(0)); S = M @ M.T; np.fill_diagonal(S, -9); return np.argsort(-S, 1)[:, :k]
rng = np.random.default_rng(0)
for k in (5, 10, 20):
    a, b = knn(ours, k), knn(theirs, k)
    ov = np.mean([len(set(x) & set(y)) / k for x, y in zip(a, b)]); exp = k / (len(sh) - 1)
    null = np.mean([np.mean([len(set(x) & set(y)) / k for x, y in zip(a, b[rng.permutation(len(sh))])]) for _ in range(20)])
    xlog(f'- {k}-NN overlap between our contrast space and their phase space: {ov:.3f}  (chance {exp:.3f}, permuted {null:.3f}) -> {ov/exp:.1f}x')
# direction-only and magnitude
C1 = unit(ours - ours.mean(0)); C2 = unit(theirs - theirs.mean(0))
iu = np.triu_indices(len(sh), 1); S1 = (C1 @ C1.T)[iu]; S2 = (C2 @ C2.T)[iu]
xlog(f'- gene-gene cosine similarity, ours vs theirs (RSA): Spearman {stats.spearmanr(S1, S2)[0]:+.3f} over {len(S1):,} pairs')
for g in ('DNM2', 'PPP1CB', 'CDC42', 'RRM1', 'FBXW7'):
    xlog(f'- {g}: in their panel = {g in xi}')
xlog('')
