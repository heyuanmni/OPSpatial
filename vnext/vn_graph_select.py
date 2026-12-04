"""vNext -- rank graph constructions on SIGNAL, with pre-registered protection.

Selection is on signal rather than on agreement with CellProfiler adjacency, because CP adjacency
will not exist in a raw-image pipeline or a different segmentation tool; choosing the graph by it
would make the method non-portable.

Signal-first risks picking a graph on the quantity we later report. That is controlled by the
gene-disjoint split in graph_gene_split.npz, fixed by md5 of the gene NAME before any graph was
built (so nothing measured here could influence it):

  selection set  every number used to CHOOSE a graph
  report set     every number that will be reported later; never consulted here

Per graph:
  coverage       % of cells with no neighbour            HARD GATE, reject > 5%
  or_ratio       OR-control signature magnitude / real-gene magnitude, edge-count matched.
                 A graph that inflates cutting controls relative to real genes is breaking the
                 null and is rejected however much "signal" it shows.  (Screening proxy; the full
                 clone-block permutation calibration is run on the winner only.)
  reliability    split-half cosine between independent plate groups, SELECTION genes
  lambda_1       leading generalised eigenvalue of (B, W), SELECTION genes -- the ranking statistic
  cp_spearman    agreement with cell_number_neighbors_1 -- REPORTED, never used to select

usage: vn_graph_select.py [n_wells]
"""
import os, sys, json, time
import numpy as np
import scipy.sparse as sp
from scipy.stats import spearmanr
import pyarrow.parquet as pq
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vn_common as C
import vn_graphs as G
from vn_shared import prep

NW = int(sys.argv[1]) if len(sys.argv) > 1 else 12
VN = '/mnt/SPATIAL/vnext'
SPECS = [s for s in G.SPECS if s != 'adapt1.0']      # numerically identical to knn3
SP = np.load(f'{VN}/graph_gene_split.npz', allow_pickle=True)
genes = SP['genes'].astype(str); SEL = SP['sel'] == 0
NG = len(genes)
import re as _re
orm = np.array([bool(_re.match(r'^OR\d+[A-Z]\d*$', g)) for g in genes])
ntc = np.array([g.lower().startswith('nontarget') for g in genes])
META = {'sgRNA_0','plate','tile','well','label','cell_0','i_0','j_0','site','cell_1','i_1','j_1',
        'gene_symbol_0','group_0','class_predict_0','class_predict_1','nucleus_i','nucleus_j',
        'cell_i','cell_j'}
sch = pq.ParquetFile(f'{C.BYTILE}/{C.wells()[0]}.parquet').schema_arrow
FE = [n for n, t in zip(sch.names, [str(x) for x in sch.types])
      if ('double' in t or 'float' in t or 'int' in t) and n not in META and 'bounds' not in n]
NF = len(FE)
I = C.idx(); UG = I['UG'].astype(np.int64)
plates = C.plates(); GRP = np.array([0, 0, 0, 0, 1, 1, 1, 1])
wells = C.wells()
g0 = [w for w in wells if GRP[plates.index(C.plate_of(w))] == 0][:NW // 2]
g1 = [w for w in wells if GRP[plates.index(C.plate_of(w))] == 1][:NW // 2]
USE = g0 + g1
print(f'{len(SPECS)} graphs | {len(USE)} wells | {NF} features | '
      f'{int(SEL.sum()):,} selection genes', flush=True)


def partial1(R, deg, code):
    nc = int(code.max()) + 1
    cnt = np.maximum(np.bincount(code, minlength=nc), 1).astype(float)
    def ctr(X):
        return X - (np.stack([np.bincount(code, weights=X[:, c], minlength=nc)
                              for c in range(X.shape[1])], 1) / cnt[:, None])[code]
    Rc = ctr(R); Dc = ctr(np.asarray(deg, float).reshape(-1, 1))
    Gm = Dc.T @ Dc; Gm[np.diag_indices_from(Gm)] += 1e-9 * max(np.trace(Gm) / Gm.shape[0], 1e-12)
    return Rc - Dc @ np.linalg.solve(Gm, Dc.T @ Rc)


S = {s: [np.zeros((NG, NF)) for _ in range(2)] for s in SPECS}
W = {s: [np.zeros(NG) for _ in range(2)] for s in SPECS}
CPS = {s: [] for s in SPECS}
COV = {s: [] for s in SPECS}
t0 = time.time()
for w in USE:
    grp = int(GRP[plates.index(C.plate_of(w))])
    b = np.load(f'{C.B14}/{w}.npz'); ci = b['cellidx'].astype(np.int64)
    t = pq.ParquetFile(f'{C.BYTILE}/{w}.parquet').read(columns=FE + ['cell_number_neighbors_1'])
    M0 = np.column_stack([t.column(c).to_numpy().astype(np.float64) for c in FE])[ci]
    cpn = t.column('cell_number_neighbors_1').to_numpy().astype(np.float64)[ci]
    tile = b['tile'].astype(np.int64); gid = b['gid'].astype(np.int64); pat = b['pat'].astype(np.int64)
    lo, _ = C.well_slice(w)
    own = UG[pat + lo]
    Rbase = prep(M0, tile); del M0, t
    for s in SPECS:
        e, a, d, n = G.build(w, s)
        deg = np.bincount(e, minlength=n).astype(float)
        COV[s].append(float((deg == 0).mean()))
        CPS[s].append(float(spearmanr(deg, cpn).statistic))
        R = partial1(Rbase, deg, tile)            # degree partialled under THIS graph
        k = gid[e] != gid[a]                      # different-guide only, as always
        ee, dg = e[k], own[a[k]]
        Mx = sp.csr_matrix((np.ones(len(ee)), (dg, ee)), shape=(NG, n))
        S[s][grp] += Mx @ R
        W[s][grp] += np.asarray(Mx.sum(1)).ravel()
        del R, Mx
    del b, Rbase
    print(f'   {w} grp={grp} [{time.time()-t0:.0f}s]', flush=True)


def lam1(Mm, Dd, mask, sh=0.10):
    Wn = np.cov(Dd[mask].T) / 2.0
    Wn = (1 - sh) * Wn + sh * np.eye(Wn.shape[0]) * np.trace(Wn) / Wn.shape[0]
    Bt = np.cov(Mm[mask].T) - Wn / 2.0
    ev, Ev = np.linalg.eigh(Wn); ev = np.maximum(ev, 1e-12)
    Wi = Ev @ np.diag(ev ** -0.5) @ Ev.T
    Bw = Wi @ Bt @ Wi
    return np.sort(np.linalg.eigvalsh(0.5 * (Bw + Bw.T)))[::-1]


# persist per-graph signatures so the winner can be stress-tested against re-drawn gene splits
# without repeating the 25-minute accumulation pass
np.savez(f'{VN}/graph_select_sigs.npz',
         genes=genes, specs=np.array(SPECS),
         **{f'S0_{s}': S[s][0] for s in SPECS}, **{f'S1_{s}': S[s][1] for s in SPECS},
         **{f'n0_{s}': W[s][0] for s in SPECS}, **{f'n1_{s}': W[s][1] for s in SPECS},
         **{f'cp_{s}': np.array(CPS[s]) for s in SPECS},
         **{f'iso_{s}': np.array(COV[s]) for s in SPECS})
print(f'wrote {VN}/graph_select_sigs.npz')

res = {}
print(f'\n{"spec":<12}{"deg":>6}{"isol%":>7}{"cp_rho":>8}{"or_ratio":>10}'
      f'{"reliab":>9}{"lambda1":>9}{"#eig>0":>8}')
print('-' * 69)
for s in SPECS:
    s0 = S[s][0] / np.maximum(W[s][0], 1)[:, None]
    s1 = S[s][1] / np.maximum(W[s][1], 1)[:, None]
    s0 -= s0[orm].mean(0, keepdims=True); s1 -= s1[orm].mean(0, keepdims=True)
    nk = W[s][0] + W[s][1]
    Mm = 0.5 * (s0 + s1); Dd = s0 - s1
    real = ~orm & ~ntc & (W[s][0] > 30) & (W[s][1] > 30)
    msel = real & SEL
    def un(A): return A / np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-12)
    rel = float((un(s0[msel]) * un(s1[msel])).sum(1).mean()) if msel.sum() > 50 else np.nan
    lam = lam1(Mm, Dd, msel) if msel.sum() > 50 else np.array([np.nan])
    orm_ok = orm & (nk > 30)
    # edge-count-matched OR vs real magnitude: |M| falls as 1/sqrt(n), so match on n first
    if orm_ok.sum() >= 5 and real.sum() > 50:
        tgt = np.log(np.maximum(nk[orm_ok], 1)); pool = np.where(real)[0]
        lp = np.log(np.maximum(nk[pool], 1))
        mt = np.array([pool[np.argsort(np.abs(lp - x))[:40]] for x in tgt]).ravel()
        orr = float(np.linalg.norm(Mm[orm_ok], axis=1).mean() /
                    max(np.linalg.norm(Mm[mt], axis=1).mean(), 1e-12))
    else:
        orr = np.nan
    res[s] = dict(degree=float(np.mean([np.nan])) if False else None,
                  isolated=float(np.mean(COV[s])), cp_spearman=float(np.mean(CPS[s])),
                  or_ratio=orr, reliability=rel, lam1=float(lam[0]),
                  n_pos=int((lam > 0).sum()), edges_per_gene=float(np.median(nk[real])))
    dg = float(np.median(nk[real]))
    print(f'{s:<12}{dg:>6.0f}{100*np.mean(COV[s]):>6.1f}%{np.mean(CPS[s]):>8.3f}'
          f'{orr:>10.3f}{rel:>9.4f}{lam[0]:>9.3f}{int((lam>0).sum()):>8}')

pas = {s: v for s, v in res.items() if v['isolated'] <= 0.05 and v['or_ratio'] < 1.15}
print(f'\ngates: isolated <= 5%, or_ratio < 1.15  ->  {len(pas)}/{len(SPECS)} pass')
for s, v in res.items():
    if s not in pas:
        why = []
        if v['isolated'] > 0.05: why.append(f'isolated {100*v["isolated"]:.1f}%')
        if not (v['or_ratio'] < 1.15): why.append(f'or_ratio {v["or_ratio"]:.2f}')
        print(f'   REJECT {s:<12} {", ".join(why)}')
if pas:
    win = max(pas, key=lambda s: pas[s]['lam1'])
    print(f'\nWINNER on selection-set lambda_1: {win}  (lam1 {pas[win]["lam1"]:.3f}, '
          f'reliability {pas[win]["reliability"]:.4f}, cp_rho {pas[win]["cp_spearman"]:.3f})')
    base = res.get('r16', {})
    if base:
        print(f'  current default r16: lam1 {base["lam1"]:.3f} '
              f'(isolated {100*base["isolated"]:.1f}% -> {"REJECTED by coverage gate" if base["isolated"]>0.05 else "passes"})')
    top = sorted(res, key=lambda s: -res[s]['cp_spearman'])[0]
    print(f'  CP-fidelity would have picked: {top} (rho {res[top]["cp_spearman"]:.3f}) -> '
          f'{"AGREES" if top == win else "DISAGREES with the signal choice"}')
    json.dump(dict(winner=win, results=res, wells=USE), open(f'{VN}/graph_select.json', 'w'),
              indent=1, default=float)
    print(f'\nwrote {VN}/graph_select.json')
