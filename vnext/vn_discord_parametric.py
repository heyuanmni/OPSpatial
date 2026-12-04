"""vNext -- parametric version of the self-vs-neighbour discordance test.

The permutation null of the per-channel neighbour statistic is indistinguishable from normal
(skew <= 0.044, excess kurtosis ~ -0.03, KS p > 0.17, and the normal tail is slightly CONSERVATIVE
against the empirical one at alpha = 0.001).  So the whole analysis can be done in closed form.

TEST 1 -- discordance, by intersection-union.  Claiming a flip is a conjunction: the self effect is
negative AND the neighbour effect is positive (or vice versa).  The valid level-alpha test for a
conjunction is the intersection-union test, whose p-value is the MAXIMUM of the two one-sided
p-values -- no permutation, and no multiplicity correction between the two halves.
  * neighbour side: z against the permutation moments, treated as standard normal.
  * self side: the scale comes from the spread of only 28 cutting controls, so the reference is
    Student t with 27 df, not normal.  That is the conservative choice.

TEST 2 -- guide replication, by binomial.  Under the null that self and neighbour z are bivariate
normal with correlation rho, the chance of one guide landing in a SPECIFIC discordant quadrant is
the orthant probability
        p0 = 1/4 - arcsin(rho) / (2*pi)
rho is estimated from the data, so the contamination mirror is built into the null: bleedover makes
self and neighbour positively correlated, which makes discordance rarer under H0 and therefore
harder to claim by accident.  Agreement among a gene's guides is then an exact binomial test.

Artefacts: /mnt/SPATIAL/vnext/discord_parametric.csv, discord_parametric.json
usage: vn_discord_parametric.py
"""
import os, sys, csv, json, collections, re
import numpy as np
from scipy.stats import norm, t as tdist, binom, false_discovery_control
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

GD = '/mnt/SPATIAL/vnext/gh2ax'
S_ = np.load(f'{GD}/stat.npz', allow_pickle=True); DR = np.load(f'{GD}/draws.npz', allow_pickle=True)
feats = [str(x) for x in S_['feats']]; gh = set(str(x) for x in S_['gh'])
names = [str(x) for x in S_['names']]; CH = [f for f in feats if f not in gh]
sc = np.array([names.index(f'TOT_b0_{f}') for f in CH]); ac = np.array([feats.index(f) for f in CH])
genes = S_['genes'].astype(str); isor = S_['is_or']
ntc = np.array([g.startswith('nontarget') for g in genes]); real = ~isor & ~ntc
chan = np.array([('dapi' if 'dapi' in f else 'tubulin' if 'tubulin' in f
                  else 'phalloidin' if 'phalloidin' in f else 'shape') for f in CH])
CHS = ['dapi', 'tubulin', 'phalloidin', 'shape']
M = np.stack([(chan == c) / (chan == c).sum() for c in CHS])
Sp = S_['obs_or'][:, sc]; A = S_['auto'][:, ac]; A = A - A[isor].mean(0, keepdims=True)
Dc = np.einsum('dgf,cf->dgc', DR['draws_or'][:, :, sc], M)
mu = Dc.mean(0); sd = np.maximum(Dc.std(0), 1e-12)
Zn = (Sp @ M.T - mu) / sd                                   # neighbour z ~ N(0,1)
Ac_ = A @ M.T
NOR = int(isor.sum()); DF = NOR - 1
Za = Ac_ / np.maximum(Ac_[isor].std(0, ddof=1), 1e-12)      # self t, df = 27

# ---------------- TEST 1 : intersection-union ----------------
p_self = 2 * tdist.sf(np.abs(Za), DF)                        # two-sided, then halved per direction
p_self_dir = tdist.sf(np.abs(Za), DF)                        # one-sided in the observed direction
p_nbr_dir = norm.sf(np.abs(Zn))
flip = np.sign(Za) * np.sign(Zn) < 0
p_iut = np.where(flip, np.maximum(p_self_dir, p_nbr_dir), 1.0)
zmag = np.sqrt((((Sp - DR['draws_or'][:, :, sc].mean(0)) /
                 np.maximum(DR['draws_or'][:, :, sc].std(0), 1e-12)) ** 2).mean(1))
amag = np.sqrt((A ** 2).mean(1))
gate = real & (zmag >= 1.639) & (amag >= np.quantile(amag[real], 0.75))
gi = np.where(gate)[0]
P = p_iut[gi].ravel()
Q = false_discovery_control(P, method='bh').reshape(len(gi), 4)
print(f'[1] INTERSECTION-UNION TEST  (self: t_{DF}; neighbour: N(0,1)); '
      f'{gate.sum()} gated genes x 4 channels = {P.size} tests')
rows = []
for a, i in enumerate(gi):
    for k in range(4):
        if flip[i, k] and Q[a, k] < 0.05:
            rows.append(dict(gene=str(genes[i]), channel=CHS[k], self_t=float(Za[i, k]),
                             nbr_z=float(Zn[i, k]), p_self=float(p_self_dir[i, k]),
                             p_nbr=float(p_nbr_dir[i, k]), p_iut=float(p_iut[i, k]),
                             q=float(Q[a, k])))
rows.sort(key=lambda r: r['q'])
print(f'    {len(rows)} gene x channel flips at BH q < 0.05')
cnt = collections.Counter(r['channel'] for r in rows)
print(f'    by channel: {dict(cnt)}')
h = f'{"gene":<11}{"channel":>11}{"self t":>9}{"nbr z":>8}{"p_IUT":>10}{"q":>9}'
print(h); print('-' * len(h))
for r in rows[:22]:
    print(f'{r["gene"]:<11}{r["channel"]:>11}{r["self_t"]:>+9.2f}{r["nbr_z"]:>+8.2f}'
          f'{r["p_iut"]:>10.2e}{r["q"]:>9.4f}')

# compare with the permutation-based call
perm = {(r['gene'], r['channel']) for r in json.load(open('/mnt/SPATIAL/vnext/discord.json'))['genes']}
par = {(r['gene'], r['channel']) for r in rows}
print(f'\n    permutation-based call: {len(perm)}   parametric: {len(par)}   '
      f'shared: {len(perm & par)}   parametric-only: {len(par - perm)}   perm-only: {len(perm - par)}')

# ---------------- TEST 2 : binomial guide replication ----------------
G = np.load('/mnt/SPATIAL/vnext/guide_discord.npz', allow_pickle=True)
gn = G['gene_names'].astype(str); Zng = G['Z_neighbour']; Zag = G['Z_self']
okg = (G['gene_of_guide'] >= 0) & (G['n_edges'] >= 50) & (G['n_cells'] >= 50) & ~G['is_or']
rho = np.array([np.corrcoef(Zag[okg, k], Zng[okg, k])[0, 1] for k in range(4)])
p0 = 0.25 - np.arcsin(rho) / (2 * np.pi)
print(f'\n[2] BINOMIAL GUIDE REPLICATION')
print(f'    per-channel corr(self, neighbour) across guides: ' +
      '  '.join(f'{c} {r:+.3f}' for c, r in zip(CHS, rho)))
print(f'    orthant p0 = 1/4 - arcsin(rho)/2pi:              ' +
      '  '.join(f'{c} {p:.3f}' for c, p in zip(CHS, p0)))
byg = collections.defaultdict(list)
for i in np.where(okg)[0]: byg[gn[i]].append(i)
res = []
for r in rows:
    idx = np.array(byg.get(r['gene'], []))
    if len(idx) < 2: continue
    k = CHS.index(r['channel'])
    agree = int(((np.sign(Zag[idx, k]) == np.sign(r['self_t'])) &
                 (np.sign(Zng[idx, k]) == np.sign(r['nbr_z']))).sum())
    pb = float(binom.sf(agree - 1, len(idx), p0[k]))
    res.append(dict(**r, n_guides=int(len(idx)), n_agree=agree, p_binom=pb))
if res:
    qb = false_discovery_control([x['p_binom'] for x in res], method='bh')
    for x, q in zip(res, qb): x['q_binom'] = float(q)
    tot_k = sum(x['n_agree'] for x in res); tot_n = sum(x['n_guides'] for x in res)
    pw = float(p0.mean())
    print(f'    pooled: {tot_k}/{tot_n} guides agree; expected {pw*tot_n:.0f} under H0 '
          f'(p0={pw:.3f})  binomial p = {binom.sf(tot_k-1, tot_n, pw):.2e}')
    print(f'    {sum(1 for x in res if x["q_binom"] < 0.05)} of {len(res)} flips individually '
          f'significant at BH q < 0.05')
    h = f'{"gene":<11}{"channel":>11}{"agree":>7}{"p binom":>11}{"q":>9}'
    print(h); print('-' * len(h))
    for x in sorted(res, key=lambda r: r['q_binom'])[:16]:
        print(f'{x["gene"]:<11}{x["channel"]:>11}{x["n_agree"]}/{x["n_guides"]:<5}'
              f'{x["p_binom"]:>11.2e}{x["q_binom"]:>9.4f}')
with open('/mnt/SPATIAL/vnext/discord_parametric.csv', 'w', newline='') as fh:
    if res:
        w = csv.DictWriter(fh, fieldnames=list(res[0].keys())); w.writeheader()
        for x in res: w.writerow(x)
json.dump(dict(df_self=DF, rho=rho.tolist(), p0=p0.tolist(), n_flips=len(rows),
               by_channel=dict(cnt), flips=res), open('/mnt/SPATIAL/vnext/discord_parametric.json','w'),
          indent=1, default=float)
print('\nwrote discord_parametric.csv / .json')
