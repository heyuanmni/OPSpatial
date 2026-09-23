"""Receiver side of the genetic bystander effect (reads the per-cell cache from vn_gh2ax.py).

For every recipient cell i: exposure x_i = number of contact-band, different-guide neighbours whose
gene is a DSB sender; outcome y_i = the recipient's degree-partialled gamma-H2AX.  x is tile-centred
and degree-partialled in the same way as y, so the slope is not a density effect.

Per recipient GENE r: slope b_r = sum x~ y~ / sum x~^2 over r's cells, tested against the pooled
slope.  Two questions:
  * Is susceptibility receiver-GENERAL (as for the competition axis, Results 17.9) or are there
    genotype-specific modifiers (e.g. checkpoint-deficient recipients responding more)?
  * H2AX-knockout recipients: the bystander gamma-H2AX signal must vanish in cells that lack the
    substrate.  Antibody/stain-specificity control, and a test that the signal lives in the
    RECIPIENT's chromatin rather than in bleed-through from the sender.

Two exposure definitions, both fixed without reference to the recipient outcome:
  REPL  pre-specified replication/DSB gene class (vn_gh2ax_analysis.REPL)
  AUTO  top-50 genes by their OWN (autonomous) gamma-H2AX
"""
import os, sys, glob, json
import numpy as np
from scipy.stats import norm
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

D = '/mnt/SPATIAL/vnext/gh2ax'
S = np.load(f'{D}/stat.npz', allow_pickle=True)
genes = S['genes'].astype(str); NG = len(genes); gi = {g: i for i, g in enumerate(genes)}
feats = list(S['feats'].astype(str)); auto = S['auto']; isor = S['is_or']
REPL = ['RRM1', 'RRM2', 'RPA1', 'RPA2', 'RPA3', 'POLA1', 'POLA2', 'PRIM1', 'PRIM2', 'POLD1', 'POLD2',
        'POLD3', 'POLE', 'POLE2', 'PCNA', 'RFC1', 'RFC2', 'RFC3', 'RFC4', 'RFC5', 'MCM2', 'MCM3', 'MCM4',
        'MCM5', 'MCM6', 'MCM7', 'CDC45', 'GINS1', 'GINS2', 'GINS3', 'GINS4', 'ORC1', 'ORC2', 'ORC3',
        'ORC4', 'ORC5', 'ORC6', 'CDC6', 'CDT1', 'CDC7', 'DBF4', 'TIMELESS', 'TIPIN', 'CLSPN', 'MMS22L',
        'TONSL', 'TOP1', 'TOP2A', 'TOP3A', 'DNA2', 'FEN1', 'LIG1', 'ATR', 'ATRIP', 'CHEK1', 'WEE1',
        'TOPBP1', 'RAD9A', 'HUS1', 'RAD1', 'RAD17', 'RAD51', 'RAD51C', 'RAD51D', 'XRCC2', 'XRCC3',
        'BRCA1', 'BRCA2', 'PALB2', 'SMC5', 'SMC6', 'NSMCE2']
real = np.array([not (isor[i] or g.startswith('nontarget')) for i, g in enumerate(genes)])
a = np.where(real, auto[:, feats.index('nucleus_gh2ax_mean')], -np.inf)
SETS = {'REPL': np.isin(genes, REPL), 'AUTO': np.isin(np.arange(NG), np.argsort(-a)[:50])}
YN = ['nucleus_gh2ax_mean', 'cell_gh2ax_foci_count', 'nucleus_gh2ax_int']


def centre(v, code):
    nc = int(code.max()) + 1
    return v - (np.bincount(code, weights=v, minlength=nc) / np.maximum(np.bincount(code, minlength=nc), 1))[code]


acc = {s: {arm: dict(sxy=np.zeros((NG, 3)), sxx=np.zeros(NG), syy=np.zeros((NG, 3)), n=np.zeros(NG),
                     nexp=np.zeros(NG)) for arm in ('yt', 'yd')} for s in SETS}
ymean = np.zeros((NG, 3)); ycnt = np.zeros(NG)
files = sorted(glob.glob(f'{D}/cells_*.npz'))
for fi, f in enumerate(files):
    z = np.load(f)
    g = z['gene'].astype(np.int64); ptr = z['ptr']; nbg = z['nbg'].astype(np.int64)
    tile = z['tile'].astype(np.int64); deg = z['deg0'].astype(np.float64)
    owner = np.repeat(np.arange(len(g)), np.diff(ptr))
    ymean += np.stack([np.bincount(g, weights=z['yt'][:, k], minlength=NG) for k in range(3)], 1)
    ycnt += np.bincount(g, minlength=NG)
    dc = centre(deg, tile)
    for s, mask in SETS.items():
        x = np.bincount(owner, weights=mask[nbg].astype(float), minlength=len(g))
        xc = centre(x, tile); xc = xc - dc * (dc @ xc) / max(dc @ dc, 1e-12)
        for arm in ('yt', 'yd'):
            Y = z[arm].astype(np.float64); A = acc[s][arm]
            A['sxy'] += np.stack([np.bincount(g, weights=xc * Y[:, k], minlength=NG) for k in range(3)], 1)
            A['sxx'] += np.bincount(g, weights=xc * xc, minlength=NG)
            A['syy'] += np.stack([np.bincount(g, weights=Y[:, k] ** 2, minlength=NG) for k in range(3)], 1)
            A['n'] += np.bincount(g, minlength=NG); A['nexp'] += np.bincount(g, weights=(x > 0), minlength=NG)
    print(f'  {fi+1}/{len(files)} {os.path.basename(f)}', flush=True)

ymean /= np.maximum(ycnt, 1)[:, None]
OUT = {}
FOCUS = ['H2AX', 'MDC1', 'ATR', 'CHEK1', 'WEE1', 'BRCA1', 'BRCA2', 'RAD51', 'TP53BP1', 'nontargeting']
for s in SETS:
    for arm in ('yt', 'yd'):
        A = acc[s][arm]
        for k, yn in enumerate(YN):
            sxx = A['sxx']; sxy = A['sxy'][:, k]
            B = sxy.sum() / sxx.sum()                              # pooled slope
            b = sxy / np.maximum(sxx, 1e-12)
            resvar = np.maximum(A['syy'][:, k] / np.maximum(A['n'], 1) - 0, 1e-12)   # y has ~unit scale
            se = np.sqrt(resvar / np.maximum(sxx, 1e-12))
            zd = (b - B) / se
            ok = real & (A['n'] > 200) & (sxx > 1)
            p = 2 * norm.sf(np.abs(zd[ok])); m = ok.sum()
            o = np.argsort(p); q = np.empty(m); q[o] = np.minimum.accumulate((p[o] * m / np.arange(1, m + 1))[::-1])[::-1]
            sig = np.where(ok)[0][q < 0.05]
            Bse = np.sqrt(np.sum(resvar * sxx) / sxx.sum() ** 2)
            rec = dict(pooled_slope=float(B), pooled_z=float(B / Bse), n_recipient_genes=int(m),
                       n_fdr05=int(len(sig)), fdr_genes=[(genes[i], float(b[i]), float(zd[i])) for i in sig[np.argsort(-np.abs(zd[sig]))][:25]],
                       focus={x: dict(slope=float(b[gi[x]]), se=float(se[gi[x]]), z_vs_pooled=float(zd[gi[x]]),
                                      n=int(A['n'][gi[x]]), n_exposed=int(A['nexp'][gi[x]]),
                                      own_mean=float(ymean[gi[x], k])) for x in FOCUS if x in gi})
            OUT[f'{s}|{arm}|{yn}'] = rec
            if yn in ('nucleus_gh2ax_mean', 'cell_gh2ax_foci_count'):
                h = rec['focus'].get('H2AX', {})
                print(f'{s} {arm} {yn:22s} pooled slope {B:+.4f} (z {B/Bse:+.1f}) | FDR<.05 modifiers '
                      f'{len(sig)}/{m} {[x[0] for x in rec["fdr_genes"][:8]]} | H2AX-KO recipients slope '
                      f'{h.get("slope", np.nan):+.4f}±{h.get("se", np.nan):.4f} (n {h.get("n")}, exposed {h.get("n_exposed")}), '
                      f'own level {h.get("own_mean", np.nan):+.2f} SD')
json.dump(OUT, open(f'{D}/receiver.json', 'w'), indent=1)
print(f'wrote {D}/receiver.json')
