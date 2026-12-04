"""vNext -- is any gene's SPATIAL signature opposed to its own CELL-AUTONOMOUS signature?

This is the contamination-immune test.  Perturbation miscalling can only ADD a positive multiple of
the sender's own profile (S += eps*A, eps > 0): it pulls a gene's spatial signature TOWARD its
autonomous one and can never push it away.  So a gene that is genuinely ANTI-correlated with its own
autonomous profile cannot be produced by any miscall rate.

TWO TRAPS this guards against, both of which make a naive "most negative cosine" list meaningless:

 1. SIGNAL FLOOR.  A cosine between two near-zero vectors is noise.  Every gene is gated on real
    signal on BOTH sides.
 2. THE NULL COSINE IS NOT ZERO.  The spatial statistic has a dominant mean direction (the
    competition axis), so a gene whose autonomous vector is anti-aligned with that axis is EXPECTED
    to score negative.  Several genes with the most negative raw cosine are in fact MORE concordant
    than their own null.  Each gene is therefore scored against its own null built from the 200
    permutation draws, holding the autonomous vector fixed.

Per-gene cosine turns out to be badly underpowered (null s.d. ~0.3-0.5), so the same test is also
run at COMPLEX level, where averaging over subunits gives real power.

Artefact: /mnt/SPATIAL/vnext/discordant_genes.csv, discordant.json
usage: vn_discordant.py
"""
import os, sys, csv, json, collections, re
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

GD = '/mnt/SPATIAL/vnext/gh2ax'; GT = '/mnt/QPROF/groundtruth'
S_ = np.load(f'{GD}/stat.npz', allow_pickle=True); DR = np.load(f'{GD}/draws.npz', allow_pickle=True)
feats = [str(x) for x in S_['feats']]; gh = set(str(x) for x in S_['gh'])
names = [str(x) for x in S_['names']]; CH = [f for f in feats if f not in gh]
sc = np.array([names.index(f'TOT_b0_{f}') for f in CH]); ac = np.array([feats.index(f) for f in CH])
genes = S_['genes'].astype(str); isor = S_['is_or']
ntc = np.array([g.startswith('nontarget') for g in genes]); real = ~isor & ~ntc
Sp = S_['obs_or'][:, sc]; A = S_['auto'][:, ac]; A = A - A[isor].mean(0, keepdims=True)
Dn = DR['draws_or'][:, :, sc]; NP = Dn.shape[0]
mu = Dn.mean(0); sd = np.maximum(Dn.std(0), 1e-12)
zmag = np.sqrt((((Sp - mu) / sd) ** 2).mean(1)); amag = np.sqrt((A ** 2).mean(1))


def cos(a, b):
    return (a * b).sum(-1) / np.maximum(np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1), 1e-12)


oc = cos(A, Sp); nc = np.stack([cos(A, Dn[d]) for d in range(NP)])
nm_, ns_ = nc.mean(0), np.maximum(nc.std(0), 1e-12)
zc = (oc - nm_) / ns_
p1 = np.maximum((nc <= oc[None, :]).mean(0), 1.0 / (NP + 1))
GATE_Z, GATE_A = 1.639, float(np.quantile(amag[real], 0.75))
keep = real & (zmag >= GATE_Z) & (amag >= GATE_A)
print(f'[gate] spatial RMS z >= {GATE_Z} and autonomous RMS >= {GATE_A:.3f} -> {keep.sum()} genes\n')

g2c = collections.defaultdict(set)
with open(f'{GT}/corum_complexes_filtered.tsv') as fh:
    r = csv.reader(fh, delimiter='\t'); hdr = next(r)
    ci = [i for i, h in enumerate(hdr) if 'subunit' in h.lower() or 'gene' in h.lower()]
    for row in r:
        for i in ci:
            for x in row[i].replace(';', ',').replace('|', ',').split(','):
                if x.strip():
                    g2c[x.strip()].add(row[0])
SPL = re.compile(r'^(SF3|SNRP|LSM|PRPF|EFTUD|SMU1|SNU13|PLRG|CRNKL|AQR|ISY1|XAB2|BUD31|RBM22|SYF)')


def ann(g):
    if SPL.match(g): return 'spliceosome/snRNP'
    cs = g2c.get(g, set())
    for k, l in (('proteasome', 'proteasome'), ('ribosom', 'ribosome'), ('Arp2/3', 'Arp2/3'),
                 ('CCT', 'TRiC/CCT'), ('Cullin', 'cullin-RING'), ('polymerase', 'RNA pol'),
                 ('spliceosom', 'spliceosome/snRNP')):
        for c in cs:
            if k.lower() in c.lower(): return l
    return sorted(cs)[0][:30] if cs else ''


k = np.where(keep)[0]
neg = k[oc[k] < 0]
neg = neg[np.argsort(zc[neg])]
print(f'Genes with NEGATIVE raw cosine among the {keep.sum()} gated: {len(neg)}')
print('Ranked by z against their OWN null (not by raw cosine), most-opposed first.\n')
h = (f'{"gene":<10}{"cos":>8}{"null":>8}{"z":>7}{"p":>7}{"|A|":>8}{"sp z":>7}  annotation')
print(h); print('-' * (len(h) + 4))
rows = []
for i in neg:
    print(f'{genes[i]:<10}{oc[i]:>8.3f}{nm_[i]:>8.3f}{zc[i]:>7.2f}{p1[i]:>7.3f}'
          f'{amag[i]:>8.3f}{zmag[i]:>7.2f}  {ann(genes[i])}')
    rows.append(dict(gene=str(genes[i]), cosine=float(oc[i]), null_mean=float(nm_[i]),
                     null_sd=float(ns_[i]), z=float(zc[i]), p=float(p1[i]),
                     autonomous_rms=float(amag[i]), spatial_rms_z=float(zmag[i]),
                     annotation=ann(genes[i]),
                     more_opposed_than_null=bool(zc[i] < 0)))
nsig = int((p1[k] <= 0.05).sum())
print(f'\nSIGNIFICANCE: {nsig} of {keep.sum()} gated genes reach p <= 0.05; '
      f'{int((zc[k] < -1.64).sum())} reach z < -1.64.')
print(f'  median null s.d. of the cosine among gated genes: {np.median(ns_[k]):.3f} '
      f'-- per-gene cosine is underpowered.')
print(f'  {int((zc[neg] > 0).sum())} of the {len(neg)} negative-cosine genes are actually MORE '
      f'concordant than their own null.')

# ---------------- complex level, where there is power ----------------
print('\n[complex level] mean member cosine vs the same statistic under the null')
cx = {c: sorted({g for g in m if g in set(genes[keep])}) for c, m in
      ((c, {x for x, cs in g2c.items() if c in cs}) for c in {c for cs in g2c.values() for c in cs})}
cx = {c: m for c, m in cx.items() if len(m) >= 4}
gi = {g: i for i, g in enumerate(genes)}
spl = sorted({g for g in genes[keep] if SPL.match(g)})
if len(spl) >= 4:
    cx['spliceosome/snRNP (name-matched)'] = spl
out = []
for c, m in cx.items():
    ii = np.array([gi[g] for g in m])
    o_ = float(oc[ii].mean()); nn = nc[:, ii].mean(1)
    z_ = (o_ - nn.mean()) / max(nn.std(), 1e-12)
    p_ = float(max((nn <= o_).mean(), 1.0 / (NP + 1)))
    out.append((z_, c, len(m), o_, float(nn.mean()), p_))
out.sort()
print(f'{"complex":<46}{"n":>4}{"cos":>8}{"null":>8}{"z":>7}{"p":>7}')
for z_, c, n_, o_, nnm, p_ in out[:12]:
    print(f'{c[:45]:<46}{n_:>4}{o_:>8.3f}{nnm:>8.3f}{z_:>7.2f}{p_:>7.3f}')
print('  ... most-concordant end ...')
for z_, c, n_, o_, nnm, p_ in out[-4:]:
    print(f'{c[:45]:<46}{n_:>4}{o_:>8.3f}{nnm:>8.3f}{z_:>7.2f}{p_:>7.3f}')

with open('/mnt/SPATIAL/vnext/discordant_genes.csv', 'w', newline='') as fh:
    w = csv.writer(fh)
    w.writerow(['gene', 'cosine', 'null_mean_cosine', 'null_sd', 'z_vs_null', 'p_one_sided',
                'autonomous_rms', 'spatial_rms_z', 'more_opposed_than_null', 'annotation'])
    for r_ in rows:
        w.writerow([r_['gene'], f"{r_['cosine']:.4f}", f"{r_['null_mean']:.4f}",
                    f"{r_['null_sd']:.4f}", f"{r_['z']:.3f}", f"{r_['p']:.4f}",
                    f"{r_['autonomous_rms']:.4f}", f"{r_['spatial_rms_z']:.3f}",
                    r_['more_opposed_than_null'], r_['annotation']])
json.dump(dict(gate=dict(z=GATE_Z, a=GATE_A, n=int(keep.sum())), n_negative=len(rows),
               n_significant=nsig, genes=rows,
               complexes=[dict(complex=c, n=n_, cosine=o_, null=nnm, z=z_, p=p_)
                          for z_, c, n_, o_, nnm, p_ in out]),
          open('/mnt/SPATIAL/vnext/discordant.json', 'w'), indent=1, default=float)
print('\nwrote discordant_genes.csv / discordant.json')
