"""vNext -- sweep every CORUM complex (and every gene) for SELF-vs-NEIGHBOUR channel discordance.

The contamination-immune signature.  Perturbation miscalling adds a positive multiple of the
sender's OWN profile to its neighbour statistic, so it can only pull self and neighbour toward the
same sign.  A channel where a perturbation moves its own cells one way and its neighbours' the other
cannot be produced by any miscall rate.

The full 58-dim cosine hides these: it is dominated by whichever channel carries the largest norm
(phalloidin), so a sign flip confined to one channel averages away.  This sweep therefore works
CHANNEL BY CHANNEL, which is where the proteasome DAPI flip lives.

Both sides are OR-referenced and in the identical feature space.  Neighbour z comes from the exact
200-draw permutation null; self z from the spread of the 28 cutting controls.

Artefacts: /mnt/SPATIAL/vnext/discord_complexes.csv, discord_genes_channel.csv
usage: vn_complex_discord.py
"""
import os, sys, csv, json, re, collections
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
GD = '/mnt/SPATIAL/vnext/gh2ax'; GT = '/mnt/QPROF/groundtruth'
S_ = np.load(f'{GD}/stat.npz', allow_pickle=True); DR = np.load(f'{GD}/draws.npz', allow_pickle=True)
feats = [str(x) for x in S_['feats']]; gh = set(str(x) for x in S_['gh'])
names = [str(x) for x in S_['names']]; CH = [f for f in feats if f not in gh]
sc = np.array([names.index(f'TOT_b0_{f}') for f in CH]); ac = np.array([feats.index(f) for f in CH])
genes = S_['genes'].astype(str); isor = S_['is_or']; gi = {g: i for i, g in enumerate(genes)}
ntc = np.array([g.startswith('nontarget') for g in genes]); real = ~isor & ~ntc
Sp = S_['obs_or'][:, sc]; A = S_['auto'][:, ac]; A = A - A[isor].mean(0, keepdims=True)
Dn = DR['draws_or'][:, :, sc]; NP = Dn.shape[0]
chan = np.array([('dapi' if 'dapi' in f else 'tubulin' if 'tubulin' in f
                  else 'phalloidin' if 'phalloidin' in f else 'shape') for f in CH])
CHS = ['dapi', 'tubulin', 'phalloidin', 'shape']
M = np.stack([(chan == c) / (chan == c).sum() for c in CHS])            # (4,58)
Sc_ = Sp @ M.T; Ac_ = A @ M.T; Dc = np.einsum('dgf,cf->dgc', Dn, M)
mu = Dc.mean(0); sd = np.maximum(Dc.std(0), 1e-12)
Zn = (Sc_ - mu) / sd
Za = Ac_ / np.maximum(Ac_[isor].std(0, ddof=1), 1e-12)

g2c = collections.defaultdict(set)
with open(f'{GT}/corum_complexes_filtered.tsv') as fh:
    r = csv.reader(fh, delimiter='\t'); hdr = next(r)
    ci = [i for i, h in enumerate(hdr) if 'subunit' in h.lower() or 'gene' in h.lower()]
    for row in r:
        for i in ci:
            for x in row[i].replace(';', ',').replace('|', ',').split(','):
                if x.strip():
                    g2c[row[0]].add(x.strip())
cx = {c: sorted(m & set(genes[real])) for c, m in g2c.items()}
cx = {c: m for c, m in cx.items() if len(m) >= 4}
SPL = re.compile(r'^(SF3|SNRP|LSM|PRPF|EFTUD|SMU1|SNU13|PLRG|CRNKL|AQR|ISY1|XAB2|BUD31|RBM22)')
cx['spliceosome/snRNP (name)'] = sorted([g for g in genes[real] if SPL.match(g)])
cx['40S+60S ribosome (name)'] = sorted([g for g in genes[real] if re.match(r'^RP[LS]\d+[AX]?$', g)])
cx['proteasome (name)'] = sorted([g for g in genes[real] if re.match(r'^PSM[ABCD]\d+$', g)])
print(f'{len(cx)} complexes with >=4 measurable members\n')

rows = []
for c, m in cx.items():
    ii = np.array([gi[g] for g in m])
    for k, ch in enumerate(CHS):
        o = float(Zn[ii, k].mean())
        nul = ((Dc[:, ii, k] - mu[ii, k]) / sd[ii, k]).mean(1)
        zz = (o - nul.mean()) / max(nul.std(), 1e-12)
        p = float(max((np.abs(nul - nul.mean()) >= abs(o - nul.mean())).mean(), 1 / (NP + 1)))
        a = float(Za[ii, k].mean())
        bs = np.array([Za[np.random.default_rng(s).choice(ii, len(ii)), k].mean()
                       for s in range(300)])
        a_lo, a_hi = float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
        rows.append(dict(complex=c, n=len(m), channel=ch, self_z=a, self_lo=a_lo, self_hi=a_hi,
                         nbr_z=o, nbr_setz=float(zz), nbr_p=p,
                         flip=bool(a * o < 0 and a_lo * a_hi > 0 and p < 0.05)))
flips = [r for r in rows if r['flip']]
flips.sort(key=lambda r: -abs(r['self_z']) * abs(r['nbr_z']))
print('=== COMPLEX-LEVEL CHANNEL DISCORDANCE (self and neighbour opposite, both significant) ===')
h = f'{"complex":<40}{"n":>3}{"channel":>12}{"self z":>9}{"nbr z":>8}{"set z":>8}{"p":>7}'
print(h); print('-' * len(h))
for r in flips:
    print(f'{r["complex"][:39]:<40}{r["n"]:>3}{r["channel"]:>12}{r["self_z"]:>+9.2f}'
          f'{r["nbr_z"]:>+8.2f}{r["nbr_setz"]:>+8.2f}{r["nbr_p"]:>7.3f}')
print(f'\n{len(flips)} discordant complex x channel pairs out of {len(rows)} tested')
with open('/mnt/SPATIAL/vnext/discord_complexes.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader()
    for r in rows: w.writerow(r)

# ---------------- gene level, channel-wise ----------------
zmag = np.sqrt((((Sp - Dn.mean(0)) / np.maximum(Dn.std(0), 1e-12)) ** 2).mean(1))
amag = np.sqrt((A ** 2).mean(1))
gate = real & (zmag >= 1.639) & (amag >= np.quantile(amag[real], 0.75))
pn = np.minimum(2 * np.minimum((Dc >= Sc_[None]).mean(0), (Dc <= Sc_[None]).mean(0)), 1.0)
pn = np.maximum(pn, 1.0 / (NP + 1))
grows = []
for i in np.where(gate)[0]:
    for k, ch in enumerate(CHS):
        if Za[i, k] * Zn[i, k] < 0 and abs(Za[i, k]) > 2 and pn[i, k] < 0.05:
            grows.append(dict(gene=str(genes[i]), channel=ch, self_z=float(Za[i, k]),
                              nbr_z=float(Zn[i, k]), p=float(pn[i, k]),
                              autonomous_rms=float(amag[i]), spatial_rms_z=float(zmag[i])))
grows.sort(key=lambda r: r['p'])
print(f'\n=== GENE-LEVEL CHANNEL DISCORDANCE (gated {gate.sum()} genes) ===')
print(f'{len(grows)} gene x channel flips with |self z|>2 and neighbour p<0.05')
h = f'{"gene":<11}{"channel":>12}{"self z":>9}{"nbr z":>8}{"p":>7}'
print(h); print('-' * len(h))
for r in grows[:30]:
    print(f'{r["gene"]:<11}{r["channel"]:>12}{r["self_z"]:>+9.2f}{r["nbr_z"]:>+8.2f}{r["p"]:>7.3f}')
cnt = collections.Counter(r['channel'] for r in grows)
print(f'\nby channel: {dict(cnt)}')
with open('/mnt/SPATIAL/vnext/discord_genes_channel.csv', 'w', newline='') as fh:
    if grows:
        w = csv.DictWriter(fh, fieldnames=list(grows[0].keys())); w.writeheader()
        for r in grows: w.writerow(r)
np.savez('/mnt/SPATIAL/vnext/discord_tables.npz', genes=genes, Z_self=Za, Z_nbr=Zn,
         channels=np.array(CHS), gate=gate, zmag=zmag, amag=amag)
json.dump(dict(complexes=rows, genes=grows), open('/mnt/SPATIAL/vnext/discord.json', 'w'),
          indent=1, default=float)
print('\nwrote discord_complexes.csv, discord_genes_channel.csv, discord_tables.npz')
