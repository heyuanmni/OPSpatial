"""vNext -- redo every concordance number against BOTH autonomous profiles.

A_cond  tile-centred AND band-0-degree partialled  (what fullfeat['auto'] is, and what every
        concordance number reported so far used)
A_total tile-centred only -- the TOTAL phenotype, with the geometry channel left in

Degree-partialling is right for the neighbour estimator (degree is a confounder of exposure) and
questionable for the gene's own phenotype (degree is plausibly a mediator: the perturbation changes
packing, packing changes morphology). If the two columns agree, the choice was immaterial; if they
diverge, every per-gene concordance statement has to be restated against the total phenotype.
"""
import numpy as np, re, json
VN = '/mnt/SPATIAL/vnext'
H = np.load(f'{VN}/halfsplit.npz', allow_pickle=True)
T = np.load(f'{VN}/auto_total.npz', allow_pickle=True)
genes = H['genes'].astype(str); feats = T['feats'].astype(str)
assert (genes == T['genes'].astype(str)).all()
orm = np.array([bool(re.match(r'^OR\d+[A-Z]\d*$', g)) for g in genes])
ntc = np.char.startswith(genes, 'nontarget')
ok = ~orm & ~ntc & (H['n0'] > 100) & (H['n1'] > 100)
ctr = lambda X: X - X[orm].mean(0, keepdims=True)
D = np.load(f'{VN}/discord_tables.npz', allow_pickle=True)
gm = {x: i for i, x in enumerate(D['genes'].astype(str))}
gate_all = np.array([bool(D['gate'][gm[x]]) if x in gm else False for x in genes])


def cls(f):
    f = f.lower()
    if re.search(r'feret|area|perimeter|radius|diameter|major|minor|axis', f): return 'SIZE'
    if re.search(r'eccentric|compact|extent|solidity|orient|euler|circular|form', f): return 'SHAPE'
    if re.search(r'int|mean|median|max|min|std|sum|mass|quantile|frac|_K_|corr', f): return 'INTENSITY'
    return 'other'


MOD = {'40S/60S ribosome': r'^RP[LS]\d+[AX]?$', 'proteasome': r'^PSM[ABCD]\d+$|^POMP$',
       'spliceosome/snRNP': r'^(SF3|SNRP|LSM|PRPF|PLRG|U2AF|EFTUD)',
       'actin/Arp2/3': r'^(ACTR2|ACTR3|ARPC\d|CFL1|CAPZB|WDR1|DNM2|TLN1|ITGAV)$',
       'RNA Pol II': r'^POLR2[A-L]$'}
PICK = ('ITGAV', 'EIF3B', 'DNM2', 'TLN1', 'PSMC6', 'RPL7', 'RBX1', 'PSMA6', 'SNRPD1', 'PSMD12')
res = {}
for tag, Araw in (('A_cond', T['auto_cond']), ('A_total', T['auto_total'])):
    Ar = ctr(np.asarray(Araw, float))
    mu = Ar[ok].mean(0); sd = np.maximum(Ar[ok].std(0), 1e-12); va = Ar[ok].std(0) > 1e-12
    z = lambda X: ((X - mu) / sd)[:, va]
    A = z(Ar)[ok]; h0 = z(ctr(H['S0']))[ok]; h1 = z(ctr(H['S1']))[ok]
    gk = genes[ok]; gate = gate_all[ok]
    cf = lambda M: (M*A).sum(1)/np.maximum(np.linalg.norm(M,axis=1)*np.linalg.norm(A,axis=1), 1e-12)
    c0, c1 = cf(h0), cf(h1); cm = .5*(c0+c1)
    Mn = .5*(h0+h1)
    slope = (Mn*A).sum(1)/np.maximum((A*A).sum(1), 1e-12)
    smag = np.linalg.norm(Mn, axis=1); amag = np.linalg.norm(A, axis=1)
    top = smag >= np.sort(smag)[-100]
    pf = np.array([np.corrcoef(Mn[:, j], A[:, j])[0, 1] for j in range(A.shape[1])])
    Cf = np.array([cls(f) for f in feats[va]])
    res[tag] = dict(gk=gk, cm=cm, c0=c0, c1=c1, slope=slope, smag=smag, amag=amag,
                    gate=gate, top=top, pf=pf, Cf=Cf, A=A)

g0 = res['A_cond']['gk']; gi = {x: i for i, x in enumerate(g0)}
rA = np.corrcoef(res['A_cond']['A'].ravel(), res['A_total']['A'].ravel())[0, 1]
print(f'{len(g0)} genes | A_cond vs A_total, z-scored: r = {rA:+.4f}\n')
print(f'{"quantity":42s}{"A_cond":>12}{"A_total":>12}')
print('-' * 66)
rows = []
for nm, fn in (
    ('median cos, all genes', lambda r: np.median(r['cm'])),
    ('median cos, gated', lambda r: np.median(r['cm'][r['gate']])),
    ('median cos, top 100 |S|', lambda r: np.median(r['cm'][r['top']])),
    ('% genes cos > 0 (gated)', lambda r: 100*(r['cm'][r['gate']] > 0).mean()),
    ('median slope, gated', lambda r: np.median(r['slope'][r['gate']])),
    ('split-half r of cos, all genes', lambda r: np.corrcoef(r['c0'], r['c1'])[0, 1]),
    ('split-half r of cos, gated', lambda r: np.corrcoef(r['c0'][r['gate']], r['c1'][r['gate']])[0, 1]),
    ('split-half r of cos, top 100', lambda r: np.corrcoef(r['c0'][r['top']], r['c1'][r['top']])[0, 1]),
    ('r(cos, |A|) gated', lambda r: np.corrcoef(r['cm'][r['gate']], r['amag'][r['gate']])[0, 1]),
):
    a, b = fn(res['A_cond']), fn(res['A_total'])
    print(f'{nm:42s}{a:>+12.3f}{b:>+12.3f}'); rows.append((nm, a, b))
print(f'\n{"per-feature concordance by class":42s}{"A_cond":>12}{"A_total":>12}')
print('-' * 66)
for c in ('SIZE', 'SHAPE', 'INTENSITY', 'other'):
    m = res['A_cond']['Cf'] == c
    if m.sum():
        print(f'   {c+f"  (n={m.sum()})":39s}{np.nanmean(res["A_cond"]["pf"][m]):>+12.3f}'
              f'{np.nanmean(res["A_total"]["pf"][m]):>+12.3f}')
print(f'\n{"median cos by module (gated)":42s}{"A_cond":>12}{"A_total":>12}')
print('-' * 66)
for nm, pat in MOD.items():
    k = res['A_cond']['gate'] & np.array([bool(re.match(pat, x)) for x in g0])
    if k.sum() >= 3:
        print(f'   {nm+f"  (n={k.sum()})":39s}{np.median(res["A_cond"]["cm"][k]):>+12.3f}'
              f'{np.median(res["A_total"]["cm"][k]):>+12.3f}')
print(f'\n{"per-gene cos":42s}{"A_cond":>12}{"A_total":>12}')
print('-' * 66)
for g_ in PICK:
    if g_ in gi:
        i = gi[g_]
        print(f'   {g_:39s}{res["A_cond"]["cm"][i]:>+12.3f}{res["A_total"]["cm"][i]:>+12.3f}')
json.dump({'r_A': float(rA), 'rows': [[n, float(a), float(b)] for n, a, b in rows]},
          open(f'{VN}/concordance_recheck.json', 'w'), indent=1)
print(f'\nwrote {VN}/concordance_recheck.json')
