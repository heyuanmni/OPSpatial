"""vNext -- does Funk's conditional result replicate in PERISCOPE?

Two things, both of which the first scoring pass got wrong or left undone.

FAIR RELIABILITY. vn_pscope_score.py correlated raw 320-d contrasts and got 0.93-0.97, against
Funk's 0.60-0.70. Those are not the same measurement: the Funk numbers came from vn_cond_fair.py,
which projects onto a 40-PC basis first. Raw feature space is dominated by a few very
reproducible low-frequency axes (overall size, intensity), so it flatters every estimator.
Here BOTH screens are scored the same two ways -- raw, and in each screen's own top-40 PC basis --
so the comparison means something.

REPLICATION. The screens share ZERO feature names, so contrast vectors cannot be correlated.
4,868 of Funk's 5,050 genes are present in PERISCOPE, so what is testable is whether the same
GENES carry large sender effects. Reported as Spearman over shared genes, and as where Funk's
top senders actually land in PERISCOPE's ranking -- against a support-matched null, because
well-measured genes score high in both screens for reasons that have nothing to do with biology.

usage: vn_pscope_repl.py
"""
import os, sys, glob, re, json, time
import numpy as np
from scipy import stats

PV = '/mnt/PERISCOPE/vnext'; FV = '/mnt/SPATIAL/vnext'
CONTRASTS = ('d_self', 'd_nbr')
t0 = time.time()


def load(pat, ng):
    out = {}
    for f in sorted(glob.glob(pat)):
        z = np.load(f, allow_pickle=True)
        if 'd_self' not in z or int(z.get('perm', 0)) != 0 or int(z.get('rank', 0)) != 0:
            continue
        if str(z.get('edge', 'exclude')) != 'exclude' or str(z.get('agg', 'mean')) != 'mean':
            continue
        out[int(z['fold'])] = {k: np.asarray(z[k][:ng], np.float64) for k in CONTRASTS} | \
                              {'cnt': np.asarray(z['cnt'][:ng], np.float64)}
    return out


# ---- Funk ------------------------------------------------------------------------------------
fg = np.load(f'{FV}/fullfeat.npz', allow_pickle=True)['genes'].astype(str); NGF = len(fg)
form = np.array([bool(re.match(r'^OR\d+[A-Z]\d*$', g)) for g in fg])
fntc = np.char.startswith(np.char.lower(fg), 'nontarget')
FUNK = {'M1d': load(f'{FV}/cond_out_m1d/M1d_*.npz', NGF),
        'M1n': load(f'{FV}/cond_out_gpu/M1n_*.npz', NGF)}
# ---- PERISCOPE -------------------------------------------------------------------------------
pg = np.load(f'{PV}/cond_cache_mknn4/_meta.npz', allow_pickle=True)['genes'].astype(str); NGP = len(pg)
porm = np.array([bool(re.match(r'^OR\d+[A-Z]\d*$', g)) for g in pg])
pntc = np.char.startswith(np.char.lower(pg), 'nontarget')
PSC = {'M1d': load(f'{PV}/cond_out/M1d_*.npz', NGP), 'M1n': load(f'{PV}/cond_out/M1n_*.npz', NGP)}
for nm, D in (('Funk', FUNK), ('PERISCOPE', PSC)):
    for a in D:
        print(f'{nm:10s} {a}: folds {sorted(D[a])}', flush=True)

print(f'\n{"="*92}\nFAIR SPLIT-HALF RELIABILITY -- identical code, both screens, both bases')
print(f'{"screen":11s}{"contrast":10s}{"arch":6s}{"r raw":>10}{"r top40PC":>12}{"r PC,top dec":>15}')
print('-' * 64)
REL = {}
for nm, D, orm_, ntc_ in (('Funk', FUNK, form, fntc), ('PERISCOPE', PSC, porm, pntc)):
    NN = np.mean([D[a][f]['cnt'] for a in D for f in D[a]], 0)
    m = (~orm_) & (~ntc_) & (NN > 0)
    for k in CONTRASTS:
        for a in sorted(D):
            FO = sorted(D[a]); h = len(FO) // 2
            S = np.stack([D[a][f][k] for f in FO])
            S = S - S[:, orm_].mean(1, keepdims=True)
            A_, B_ = S[:h].mean(0), S[h:].mean(0)
            # a 40-PC basis built from the MEAN contrast, so both halves share one basis
            Mu = (A_ + B_) / 2
            C = np.cov(Mu[m].T)
            V = np.linalg.eigh(C)[1][:, ::-1][:, :40]

            def rr(X, Y, sel):
                x, y = X[sel] - X[sel].mean(0), Y[sel] - Y[sel].mean(0)
                return float(np.corrcoef(x.ravel(), y.ravel())[0, 1])
            Ap, Bp = A_ @ V, B_ @ V
            mag = np.linalg.norm(Mu @ V, axis=1)
            strong = m & (mag >= np.quantile(mag[m], .9))
            r_raw, r_pc, r_st = rr(A_, B_, m), rr(Ap, Bp, m), rr(Ap, Bp, strong)
            REL[f'{nm}|{k}|{a}'] = dict(raw=r_raw, pc40=r_pc, pc40_strong=r_st)
            lab = nm if (k == CONTRASTS[0] and a == sorted(D)[0]) else ''
            kk = k if a == sorted(D)[0] else ''
            print(f'{lab:11s}{kk:10s}{a:6s}{r_raw:>10.4f}{r_pc:>12.4f}{r_st:>15.4f}')
    print()

# ---- replication: gene-level sender magnitude -------------------------------------------------
print(f'{"="*92}\nREPLICATION -- Funk vs PERISCOPE, gene level (no shared feature basis exists)')
fi = {g: i for i, g in enumerate(fg)}
shared = np.array([g for g in pg if g in fi and not re.match(r'^OR\d+[A-Z]\d*$', g)
                   and not g.lower().startswith('nontarget')])
pi = {g: i for i, g in enumerate(pg)}
si_f = np.array([fi[g] for g in shared]); si_p = np.array([pi[g] for g in shared])
print(f'{len(shared):,} shared genes (of Funk {NGF:,} / PERISCOPE {NGP:,})\n')

NNf = np.mean([FUNK['M1d'][f]['cnt'] for f in FUNK['M1d']], 0)
NNp = np.mean([PSC['M1d'][f]['cnt'] for f in PSC['M1d']], 0)
REP = {}
print(f'{"contrast":10s}{"arch":6s}{"spearman":>11}{"p":>11}{"partial|support":>18}')
print('-' * 56)
for k in CONTRASTS:
    for a in ('M1d', 'M1n'):
        Sf = np.stack([FUNK[a][f][k] for f in sorted(FUNK[a])]).mean(0)
        Sf = Sf - Sf[form].mean(0)
        Sp = np.stack([PSC[a][f][k] for f in sorted(PSC[a])]).mean(0)
        Sp = Sp - Sp[porm].mean(0)
        xf = np.linalg.norm(Sf[si_f], axis=1); xp = np.linalg.norm(Sp[si_p], axis=1)
        rs, pv = stats.spearmanr(xf, xp)
        # support is the obvious confound: well-measured genes score high in both screens
        rf, rp = stats.rankdata(NNf[si_f]), stats.rankdata(NNp[si_p])
        Z = np.column_stack([np.ones(len(shared)), rf, rp, rf * rp])
        def res(v):
            v = stats.rankdata(v); return v - Z @ np.linalg.lstsq(Z, v, rcond=None)[0]
        rpart = float(np.corrcoef(res(xf), res(xp))[0, 1])
        REP[f'{k}|{a}'] = dict(spearman=float(rs), p=float(pv), partial_support=rpart)
        print(f'{k if a == "M1d" else "":10s}{a:6s}{rs:>11.4f}{pv:>11.2e}{rpart:>18.4f}')
print()

# ---- do Funk's named top senders land high in PERISCOPE? --------------------------------------
print(f'{"="*92}\nWHERE FUNK\'S TOP SENDERS LAND IN PERISCOPE (percentile, 100 = strongest)')
for a in ('M1d', 'M1n'):
    Sf = np.stack([FUNK[a][f]['d_nbr'] for f in sorted(FUNK[a])]).mean(0); Sf = Sf - Sf[form].mean(0)
    Sp = np.stack([PSC[a][f]['d_nbr'] for f in sorted(PSC[a])]).mean(0); Sp = Sp - Sp[porm].mean(0)
    xf = np.linalg.norm(Sf[si_f], axis=1); xp = np.linalg.norm(Sp[si_p], axis=1)
    top = np.argsort(-xf)[:20]
    pct = 100 * stats.rankdata(xp) / len(xp)
    print(f'\n  {a}:  Funk top-20 senders -> PERISCOPE percentile')
    print('   ' + '  '.join(f'{shared[i]}:{pct[i]:.0f}' for i in top))
    obs = float(np.median(pct[top]))
    rng = np.random.default_rng(7)
    nullmed = np.array([np.median(pct[rng.choice(len(xp), 20, replace=False)]) for _ in range(20000)])
    print(f'   median percentile {obs:.1f}  (null 50.0, two-sided p = '
          f'{2*min((nullmed>=obs).mean(),(nullmed<=obs).mean()):.4f})')
    REP[f'topsender|{a}'] = dict(median_pct=obs,
                                 p=float(2*min((nullmed>=obs).mean(), (nullmed<=obs).mean())))

json.dump({'reliability': REL, 'replication': REP}, open(f'{PV}/cond_pscope_repl.json', 'w'),
          indent=1, default=float)
print(f'\nwrote {PV}/cond_pscope_repl.json [{time.time()-t0:.0f}s]')
