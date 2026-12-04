"""vNext -- rebuild the poster panel payload from durable artefacts.

The panel script previously read a JSON blob from a session scratchpad, which does not survive the
session, so the poster could not be regenerated.  This assembles the same structure from files that
are actually on disk, making the figure set reproducible from the pipeline alone.

usage: vn_poster_payload.py
"""
import json, re, sys
import numpy as np

VN = '/mnt/SPATIAL/vnext'
SO = f'{VN}/spatial_only'
CH = ['dapi', 'tubulin', 'phalloidin', 'shape']
OUT = f'{VN}/poster_payload.json'

hits = json.load(open(f'{SO}/hits.json'))
thr = json.load(open(f'{SO}/mag_thresholds.json'))
_cr = json.load(open(f'{SO}/crossscreen_pc.json'))
cross = {'funk': {'hits': _cr['global']['funk_hits']},
         'pscope': {'hits': _cr['global']['pscope_hits']},
         'chan': [{'c': nm, 'rho_repl': _cr[k]['spearman_repl'],
                   'rho_gw': _cr[k]['spearman_gw'], 'top': _cr[k]['top']}
                  for k, nm in (('dapi', 'DAPI'), ('phalloidin', 'Phalloidin'))],
         'global': _cr['global']}
gh = json.load(open(f'{VN}/gh2ax/summary.json'))
arms = json.load(open(f'{VN}/arm_comparison.json'))
Z = np.load(f'{SO}/zmag.npz', allow_pickle=True)
genes = Z['genes'].astype(str)

# --- B: Jaccard overlap between per-channel hit lists (diagonal = list size) ---
sets = {c: set(hits['per_channel'][c]['called_genes']) for c in CH}
chan_overlap = {a: {b: (float(len(sets[a])) if a == b else
                        len(sets[a] & sets[b]) / max(len(sets[a] | sets[b]), 1))
                    for b in CH} for a in CH}

# --- C: channel composition of the global PCs ---
_ve = hits['global']['var_explained']
global_pc_channel = [{**r, 'pc': i + 1, 've': float(_ve[i])}
                     for i, r in enumerate(hits['global']['pc_channel'])]

# --- F: module labels for the magnitude scatter, aligned to zmag gene order ---
MOD = {'40S/60S ribosome': r'^RP[LS]\d+[AX]?$',
       'proteasome': r'^PSM[ABCD]\d+$|^POMP$',
       'Arp2/3': r'^(ACTR2|ACTR3|ARPC\d)$'}
lab = np.array(['other'] * len(genes), dtype=object)
for nm, pat in MOD.items():
    lab[[bool(re.match(pat, g)) for g in genes]] = nm

# --- I/J/K: gamma-H2AX set tests, contamination ceiling, cell-cycle selectivity ---
FEAT = [('nucleus_gh2ax_mean', 'nucleus'), ('cell_gh2ax_foci_count', 'cell'),
        ('nucleus_gh2ax_int', 'nucleus')]
CLS = [('replication/DSB', 'DSB'), ('ribosome', 'ribosome'), ('proteasome', 'proteasome')]
st = gh['set_tests']


def _z(d):
    if isinstance(d, dict):
        for k in ('z', 'set_z', 'zset', 'stat'):
            if k in d:
                return float(d[k])
        for v in d.values():
            if isinstance(v, (int, float)):
                return float(v)
    return float(d)


gh2ax_sets = []
for f, cmp_ in FEAT:
    row = {'feat': f.replace('nucleus_', 'γH2AX ').replace('cell_', 'γH2AX '), 'cmp': cmp_}
    for key, short in CLS:
        k = f'{f}|{key}'
        row[short] = _z(st[k]) if k in st else 0.0
    gh2ax_sets.append(row)

cont = gh['contamination']
bound = cont['bound']
gh2ax_ceiling = []
for f, cmp_ in FEAT:
    k = f'{f}|replication/DSB'
    fe = bound[k]['frac_explained'] if k in bound else np.nan
    gh2ax_ceiling.append({'f': f.replace('nucleus_', 'γH2AX ').replace('cell_', 'γH2AX '),
                          'cmp': cmp_, 'pct': float(fe) * 100})

# K: selectivity = set-level gamma-H2AX z (TOT arm) divided by the DNA-conditioned z, per class.
# summary.json only stored the cell-cycle arm for DSB, so the other classes are recomputed from
# draws.npz, which holds the per-draw per-gene statistic for every arm x feature.
sys.path.insert(0, '/home/unix/hni/OPSpatial/vnext')
from vn_gh2ax_analysis import CLASSES

_S = np.load(f'{VN}/gh2ax/stat.npz', allow_pickle=True)
_D = np.load(f'{VN}/gh2ax/draws.npz', allow_pickle=True)
_g = _S['genes'].astype(str); _nm = list(_S['names'].astype(str))
_gi = {g: i for i, g in enumerate(_g)}


def set_z(arm, feat, members):
    """Exact set-level z against the stored permutation draws."""
    col = _nm.index(f'{arm}_b0_{feat}')
    idx = np.array([_gi[x] for x in members if x in _gi])
    if len(idx) == 0:
        return np.nan
    obs = float(_S['obs_or'][idx, col].mean())
    nul = _D['draws_or'][:, idx, col].mean(1)
    return (obs - nul.mean()) / max(nul.std(), 1e-12)


gh2ax_norm = []
for key, short in CLS:
    mem = CLASSES.get(key, [])
    rs = [set_z('TOT', f, mem) / set_z('DNA', f, mem)
          for f, _ in FEAT if abs(set_z('DNA', f, mem)) > 1e-9]
    rs = [r for r in rs if np.isfinite(r)]
    if rs:
        gh2ax_norm.append({'cls': short, 'ratio': float(np.mean(rs))})

# L: own -> neighbour Spearman per channel, then the misassignment control
pc = hits['auto_vs_spatial']['per_channel']
own_nbr = [{'k': c, 'v': float(pc[c])} for c in ['phalloidin', 'dapi', 'tubulin', 'shape']]
try:
    bo = json.load(open(f'{VN}/bleedover2.json'))
    own_nbr.append({'k': 'guide-concordant pairs', 'v': float(bo['per_gene_strong']['median'])})
    own_nbr.append({'k': 'barcode misassignment', 'v': float(bo['conc_q0.5']['median'])})
except Exception:
    pass

# --- P: external replication by gene set ---
if isinstance(arms, list):
    arms_sets = [{'set': a.get('set', a.get('name', '?')),
                  'n': int(a.get('n', 0)), 'rb': float(a.get('rb', a.get('rank_biserial', 0.0)))}
                 for a in arms if isinstance(a, dict) and ('rb' in a or 'rank_biserial' in a)]
else:
    arms_sets = [{'set': k, 'n': int(v.get('n', 0)),
                  'rb': float(v.get('rb', v.get('rank_biserial', 0.0)))}
                 for k, v in arms.items() if isinstance(v, dict)]

D = dict(hits=hits, thr=thr, cross=cross, chan_overlap=chan_overlap,
         global_pc_channel=global_pc_channel, scatter={'lab': [str(x) for x in lab]},
         gh2ax_sets=gh2ax_sets, gh2ax_ceiling=gh2ax_ceiling, gh2ax_norm=gh2ax_norm,
         own_nbr=own_nbr, arms_sets=arms_sets)
json.dump(D, open(OUT, 'w'), indent=1, default=float)
print(f'wrote {OUT}')
for k, v in D.items():
    print(f'   {k:<20} {type(v).__name__} '
          f'{len(v) if hasattr(v, "__len__") else ""}')
