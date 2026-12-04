"""vNext -- is the SPATIAL signature contained inside the within-guide VARIANCE?

The spatial signature is a structured, narrow projection of the per-cell residual: the component
that tracks neighbour identity. The dispersion signature is the same residual's second moment,
taken wholesale. If that framing is right, spatial's information should be largely CONTAINED in
dispersion, and the containment should be asymmetric -- dispersion carries much that spatial does
not, and spatial little that dispersion does not.

Each arm is reduced to its own best (whitened) readout, then residualised on the others with
L.crossfit_resid, which fits the projection on held-out genes so the residual is not fitted on the
genes it is scored on.
"""
import sys, re, json
import numpy as np
sys.path.insert(0, '/mnt/SPATIAL/step16')
import s16_lib as L
VN = '/mnt/SPATIAL/vnext'
SHRINK, RANKS = 0.10, (5, 10, 20, 40, 80, 150, 202)
H = np.load(f'{VN}/halfsplit.npz', allow_pickle=True)
A = np.load(f'{VN}/auto_split.npz', allow_pickle=True)
genes = H['genes'].astype(str)
orm = np.array([bool(re.match(r'^OR\d+[A-Z]\d*$', g)) for g in genes])
ntc = np.char.startswith(genes, 'nontarget')
nv = np.minimum(A['nvar_0'], A['nvar_1'])
ok = ~orm & ~ntc & (H['n0'] > 100) & (H['n1'] > 100) & (nv > 50)
cp = np.load('/mnt/SPATIAL/step16/cp_profiles.npz', allow_pickle=True)
ai = {g: i for i, g in enumerate(cp['genes'].astype(str))}
keep = np.array([i for i, g in enumerate(genes) if g in ai and ok[i]])
gk = genes[keep]; gts = L.all_gts(gk)
prp = lambda X: L.blockprep(np.nan_to_num(np.asarray(X, float)) /
                            L.mad_scale(np.nan_to_num(np.asarray(X, float))), 'mag')
mAP = lambda X: float(np.nanmean(L.ap_per_gene(L.cos(prp(X)), gts['CORUM_filtered'])[1]))
ctr = lambda X: X - X[orm].mean(0, keepdims=True)


def whiten_basis(Mf, Df, shrink=SHRINK):
    Wn = np.cov(Df[ok].T)/2.0
    Wn = (1-shrink)*Wn + shrink*np.eye(Wn.shape[0])*np.trace(Wn)/Wn.shape[0]
    Bt = np.cov(Mf[ok].T) - Wn/2.0
    ev, Ev = np.linalg.eigh(Wn); ev = np.maximum(ev, 1e-12)
    Wi = Ev @ np.diag(ev**-0.5) @ Ev.T
    Bw = 0.5*((Wi@Bt@Wi)+(Wi@Bt@Wi).T)
    lam, Vk = np.linalg.eigh(Bw); o = np.argsort(-lam)
    return Wi @ Vk[:, o], lam[o]


def rep(h0, h1):
    h0, h1 = ctr(np.asarray(h0, float)), ctr(np.asarray(h1, float))
    M, Dh = 0.5*(h0+h1), h0-h1
    P, _l = whiten_basis(M, Dh)
    best, bk = -1, None
    for k in RANKS:
        if k > M.shape[1]: continue
        v = mAP(prp((M @ P[:, :k])[keep]))
        if v > best: best, bk = v, k
    return prp((M @ P[:, :bk])[keep]), best


LV0 = np.log(np.asarray(A['var_0'], float)+1e-6); LV1 = np.log(np.asarray(A['var_1'], float)+1e-6)
Ae, aA = rep(A['auto_cond_0'], A['auto_cond_1'])
De, aD = rep(LV0, LV1)
Se, aS = rep(H['S0'], H['S1'])
print(f'{len(gk)} genes | alone:  MEAN {aA:.4f}   DISPERSION {aD:.4f}   SPATIAL {aS:.4f}\n')


def resid_on(X, *Ys):
    Y = np.concatenate([np.asarray(y) for y in Ys], 1)
    R, _r2, _p = L.crossfit_resid(X, prp(Y))
    return mAP(prp(R))


rows = [('SPATIAL   S', aS, [('S alone', aS),
                             ('S | MEAN', resid_on(Se, Ae)),
                             ('S | DISPERSION', resid_on(Se, De)),
                             ('S | MEAN + DISPERSION', resid_on(Se, Ae, De))]),
        ('DISPERSION D', aD, [('D alone', aD),
                              ('D | MEAN', resid_on(De, Ae)),
                              ('D | SPATIAL', resid_on(De, Se)),
                              ('D | MEAN + SPATIAL', resid_on(De, Ae, Se))]),
        ('MEAN   A', aA, [('A alone', aA),
                          ('A | DISPERSION', resid_on(Ae, De)),
                          ('A | SPATIAL', resid_on(Ae, Se)),
                          ('A | DISP + SPATIAL', resid_on(Ae, De, Se))])]
print(f'{"residualised arm":30s}{"mAP":>9}{"% of its own signal left":>26}')
print('-'*67)
out = {}
for nm, base, items in rows:
    for lab, v in items:
        print(f'{lab:30s}{v:>9.4f}{100*v/max(base,1e-9):>25.1f}%')
        out[lab] = v
    print()
print('noise floor (gene-shuffled, established): 0.0043')
json.dump(out, open(f'{VN}/nesting.json', 'w'), indent=1, default=float)
print(f'\nwrote {VN}/nesting.json')
