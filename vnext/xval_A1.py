"""A1 (corrected): signed comparison of Funk's published relative-change scores with our contrast.

Funk's score is a signed relative change versus controls (nucleus_area ranges -0.99..+1.83; rank 1 is the
largest increase). Our contrast is a signed standardised, tile-centred, OR-referenced difference, so the
two should agree in rank (Spearman) per feature. Reported for the PCA arm (closed form) and M1n.
Also: do our two PHATE poles correspond to Funk's own published phenotype axis?
"""
import numpy as np, pandas as pd
from scipy import stats
LOG = '/home/unix/hni/OPSpatial/docs/XVAL_LOG.md'
def xlog(s):
    print(s, flush=True); open(LOG, 'a').write(s + '\n')
VN = '/mnt/SPATIAL/vnext'
Z = np.load(f'{VN}/cond_guide_halves.npz', allow_pickle=True)
genes = Z['genes'].astype(str); V = Z['V']; orm = Z['orm'].astype(bool)
TG = np.load(f'{VN}/cond_cache_mknn4/_meta.npz', allow_pickle=True)['targets'].astype(str); ti = {t: i for i, t in enumerate(TG)}
PCS = 0.5 * (Z['sg0'].astype(float) + Z['sg1'].astype(float)); FP = PCS @ V.T
FM = np.load(f'{VN}/cond_interpret_M1n_d_self.npz', allow_pickle=True)['signal'].astype(float)
gi = {g: i for i, g in enumerate(genes)}
scor = (np.minimum(Z['nbg0'], Z['nbg1']) > 0) & (np.minimum(Z['nsg0'], Z['nsg1']) > 0) & ~orm
d = pd.read_csv('/mnt/CZB_OPS/target_gene_selection/Funk_PhateMapping/Funk_Cheeseman_Phate_Data.csv', low_memory=False)
d.columns = [c.strip().lstrip('﻿') for c in d.columns]
cl = pd.to_numeric(d['interphase_cluster'], errors='coerce'); d = d[cl.notna() & (cl == cl.round())].reset_index(drop=True)
sym = d['gene_symbol'].astype(str).to_numpy(); keep = np.array([s in gi and scor[gi[s]] for s in sym]); gx = np.array([gi[s] for s in sym[keep]])
MAP = {'nucleus_DNA_integrated': 'nucleus_dapi_int', 'nucleus_DNA_mean': 'nucleus_dapi_mean',
       'cell_DNA_mass_displacement': 'cell_dapi_mass_displacement', 'nucleus_gH2AX_mean': 'nucleus_gh2ax_mean',
       'cell_tubulin_mean': 'cell_tubulin_mean', 'cell_tubulin_mass_displacement': 'cell_tubulin_mass_displacement',
       'cell_actin_mean': 'cell_phalloidin_mean', 'nucleus_area': 'nucleus_area', 'nucleus_eccentricity': 'nucleus_eccentricity',
       'nucleus_form_factor': 'nucleus_form_factor', 'nucleus_solidity': 'nucleus_solidity', 'cell_area': 'cell_area',
       'cell_eccentricity': 'cell_eccentricity', 'nucleus_correlation_DNA_gH2AX': 'nucleus_K_dapi_gh2ax',
       'cell_correlation_tubulin_actin': 'cell_K_tubulin_phalloidin', 'cell_correlation_DNA_tubulin': 'cell_K_dapi_tubulin'}
xlog('\n### A1 (corrected). Funk published signed scores vs our signed autonomous contrast')
xlog(f'{int(keep.sum()):,} genes. Spearman across genes; bootstrap 95% CI for the PCA arm.')
xlog('| Funk feature | our feature | rho PCA arm [95% CI] | rho M1n |'); xlog('|---|---|---|---|')
rng = np.random.default_rng(0); R = []
for fk, ok in MAP.items():
    sc = pd.to_numeric(d[f'interphase_{fk}_score'], errors='coerce').to_numpy()[keep]; m = np.isfinite(sc)
    a, b = sc[m], FP[gx[m], ti[ok]]; r = stats.spearmanr(a, b)[0]
    bs = [stats.spearmanr(a[i], b[i])[0] for i in (rng.integers(0, len(a), len(a)) for _ in range(200))]
    r2 = stats.spearmanr(a, FM[gx[m], ti[ok]])[0]; R.append(r)
    xlog(f'| {fk} | {ok} | {r:+.3f} [{np.percentile(bs,2.5):+.3f}, {np.percentile(bs,97.5):+.3f}] | {r2:+.3f} |')
R = np.array(R); xlog(f'\nmedian rho {np.median(R):+.3f}; {int((R>0.5).sum())}/16 above 0.5, {int((R>0.3).sum())}/16 above 0.3, {int((R<0.1).sum())}/16 below 0.1')
# our PC1/PC2 of the autonomous contrast, read in Funk's own units
U, S_, Vt = np.linalg.svd(PCS[gx] - PCS[gx].mean(0), full_matrices=False)
xlog('\nOur autonomous PC1 / PC2 expressed in FUNK\'s published feature scores (Spearman):')
xlog('| Funk feature | PC1 | PC2 | PC3 |'); xlog('|---|---|---|---|')
for fk in MAP:
    sc = pd.to_numeric(d[f'interphase_{fk}_score'], errors='coerce').to_numpy()[keep]; m = np.isfinite(sc)
    xlog(f'| {fk} | ' + ' | '.join(f'{stats.spearmanr(sc[m], U[m, k])[0]:+.2f}' for k in range(3)) + ' |')
xlog('')
