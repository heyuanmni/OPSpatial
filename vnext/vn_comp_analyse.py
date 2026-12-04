"""How big is the composition term, and does it manufacture the self-vs-neighbour concordance?"""
import numpy as np, re, json
VN = '/mnt/SPATIAL/vnext'
H = np.load(f'{VN}/halfsplit.npz', allow_pickle=True)
F = np.load(f'{VN}/fullfeat.npz', allow_pickle=True)
Z = np.load(f'{VN}/composition_term.npz', allow_pickle=True)
genes = H['genes'].astype(str)
assert (genes == Z['genes'].astype(str)).all()
orm = np.array([bool(re.match(r'^OR\d+[A-Z]\d*$', g)) for g in genes])
ntc = np.char.startswith(genes, 'nontarget')
ok = ~orm & ~ntc & (H['n0'] > 100) & (H['n1'] > 100)
ctr = lambda X: X - X[orm].mean(0, keepdims=True)
Ar = ctr(np.asarray(F['auto'], float))
Sr = ctr(0.5*(H['S0'] + H['S1']))
Cr = ctr(np.asarray(Z['Cterm'], float))
mu = Ar[ok].mean(0); sd = np.maximum(Ar[ok].std(0), 1e-12); va = Ar[ok].std(0) > 1e-12
z = lambda X: ((X - mu)/sd)[:, va]
A, S, Cc = z(Ar)[ok], z(Sr)[ok], z(Cr)[ok]
gk = genes[ok]
D = np.load(f'{VN}/discord_tables.npz', allow_pickle=True)
gm = {x: i for i, x in enumerate(D['genes'].astype(str))}
gate = np.array([bool(D['gate'][gm[x]]) if x in gm else False for x in gk])
nrm = lambda M: np.linalg.norm(M, axis=1)
cosf = lambda M, N: (M*N).sum(1)/np.maximum(nrm(M)*nrm(N), 1e-12)

print(f'{len(gk)} genes, {gate.sum()} gated\n')
print('SIZE of the composition term C[g] = mean autonomous profile of g\'s NEIGHBOURS')
print(f'{"":26s}{"median |.|":>12}{"ratio to |S|":>14}')
print('-' * 52)
for nm, M in (('|A[g]| autonomous', A), ('|S[g]| neighbour', S), ('|C[g]| composition', Cc)):
    print(f'{nm:26s}{np.median(nrm(M)):>12.2f}'
          f'{np.median(nrm(M))/np.median(nrm(S)):>14.2f}')
print(f'\nDoes C[g] point along A[g]?  (this is what would manufacture concordance)')
print(f'{"set":26s}{"median cos(C, A)":>18}{"median cos(S, A)":>18}')
print('-' * 62)
for nm, m in (('all genes', np.ones(len(gk), bool)), ('gated', gate)):
    print(f'{nm:26s}{np.median(cosf(Cc, A)[m]):>+18.3f}{np.median(cosf(S, A)[m]):>+18.3f}')
# the corrected estimator: subtract the composition term
Scorr = S - Cc
print(f'\nEFFECT ON THE REPORTED CONCORDANCE')
print(f'{"":26s}{"median cos(.,A) gated":>24}{"% > 0":>9}')
print('-' * 60)
for nm, M in (('S as reported', S), ('S - C  (corrected)', Scorr)):
    c = cosf(M, A)[gate]
    print(f'{nm:26s}{np.median(c):>+24.3f}{100*(c > 0).mean():>9.1f}')
MOD = {'40S/60S ribosome': r'^RP[LS]\d+[AX]?$', 'proteasome': r'^PSM[ABCD]\d+$|^POMP$',
       'spliceosome/snRNP': r'^(SF3|SNRP|LSM|PRPF|PLRG|U2AF|EFTUD)',
       'actin/Arp2/3': r'^(ACTR2|ACTR3|ARPC\d|CFL1|CAPZB|WDR1|DNM2|TLN1|ITGAV)$',
       'RNA Pol II': r'^POLR2[A-L]$'}
print(f'\n{"module (gated)":22s}{"n":>4}{"cos(S,A)":>11}{"cos(S-C,A)":>13}{"cos(C,A)":>11}')
print('-' * 61)
cS, cSc, cC = cosf(S, A), cosf(Scorr, A), cosf(Cc, A)
for nm, pat in MOD.items():
    k = gate & np.array([bool(re.match(pat, x)) for x in gk])
    if k.sum() >= 3:
        print(f'{nm:22s}{k.sum():>4}{np.median(cS[k]):>+11.2f}{np.median(cSc[k]):>+13.2f}'
              f'{np.median(cC[k]):>+11.2f}')
gi = {x: i for i, x in enumerate(gk)}
print(f'\n{"gene":12s}{"cos(S,A)":>11}{"cos(S-C,A)":>13}{"cos(C,A)":>11}{"|C|/|S|":>10}')
print('-' * 57)
for g_ in ('ITGAV', 'EIF3B', 'DNM2', 'TLN1', 'PSMC6', 'RPL7', 'RBX1', 'PSMA6', 'SNRPD1', 'PSMD12'):
    if g_ in gi:
        i = gi[g_]
        print(f'{g_:12s}{cS[i]:>+11.2f}{cSc[i]:>+13.2f}{cC[i]:>+11.2f}'
              f'{nrm(Cc)[i]/max(nrm(S)[i],1e-9):>10.2f}')
json.dump(dict(med_cos_S=float(np.median(cS[gate])), med_cos_Scorr=float(np.median(cSc[gate])),
               med_cos_C=float(np.median(cC[gate])),
               med_ratio=float(np.median(nrm(Cc))/np.median(nrm(S)))),
          open(f'{VN}/comp_analyse.json', 'w'), indent=1)
print(f'\nwrote {VN}/comp_analyse.json')
