"""vNext -- official N-hop titration on the selected graph.

Replaces the exploratory 12-well band-0 run. Differences that matter:
  * runs on the graph chosen by vn_graph_select.py, not the unvalidated band-0 default
  * all wells, not a 12-well subsample
  * every reported number comes from the REPORT half of the gene split, which played no part in
    choosing the graph
  * adds the redundancy test: lambda_1 of hop-k after linearly projecting out hops < k. This is
    what decides whether a multi-hop model can add anything, as opposed to re-reading hop-1
  * same-guide exclusion at EVERY hop -- clones are spatially contiguous, so a donor's clone-mates
    are MORE likely to appear at hop 2 than hop 1, not less

Raw effect magnitude is not comparable across hops (hop-k edge counts differ, so |effect| falls as
1/sqrt(n) even under a pure null), hence lambda_1 and split-half reliability rather than magnitude.

usage: vn_nhop_official.py [spec] [max_hop] [n_wells]
"""
import os, sys, json, time
import numpy as np
import scipy.sparse as sp
import pyarrow.parquet as pq
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vn_common as C
import vn_graphs as G
from vn_shared import prep

VN = '/mnt/SPATIAL/vnext'
SPEC = sys.argv[1] if len(sys.argv) > 1 else json.load(open(f'{VN}/graph_select.json'))['winner']
K = int(sys.argv[2]) if len(sys.argv) > 2 else 5
NW = int(sys.argv[3]) if len(sys.argv) > 3 else 0
MAXNNZ = 220_000_000
SP = np.load(f'{VN}/graph_gene_split.npz', allow_pickle=True)
genes = SP['genes'].astype(str); REPORT = SP['sel'] == 1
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
wells = C.wells() if NW == 0 else C.wells()[:NW]
print(f'graph={SPEC} | hops 1..{K} | {len(wells)} wells | {int(REPORT.sum()):,} report genes',
      flush=True)


def partial1(R, deg, code):
    nc = int(code.max()) + 1
    cnt = np.maximum(np.bincount(code, minlength=nc), 1).astype(float)
    def ctr(X):
        return X - (np.stack([np.bincount(code, weights=X[:, c], minlength=nc)
                              for c in range(X.shape[1])], 1) / cnt[:, None])[code]
    Rc = ctr(R); Dc = ctr(np.asarray(deg, float).reshape(-1, 1))
    Gm = Dc.T @ Dc; Gm[np.diag_indices_from(Gm)] += 1e-9 * max(np.trace(Gm) / Gm.shape[0], 1e-12)
    return Rc - Dc @ np.linalg.solve(Gm, Dc.T @ Rc)


S = {k: [np.zeros((NG, NF)) for _ in range(2)] for k in range(1, K + 1)}
W = {k: [np.zeros(NG) for _ in range(2)] for k in range(1, K + 1)}
skipped = set()
t0 = time.time()
for w in wells:
    grp = int(GRP[plates.index(C.plate_of(w))])
    b = np.load(f'{C.B14}/{w}.npz'); ci = b['cellidx'].astype(np.int64)
    t = pq.ParquetFile(f'{C.BYTILE}/{w}.parquet').read(columns=FE)
    M0 = np.column_stack([t.column(c).to_numpy().astype(np.float64) for c in FE])[ci]
    tile = b['tile'].astype(np.int64); gid = b['gid'].astype(np.int64); pat = b['pat'].astype(np.int64)
    lo, _ = C.well_slice(w)
    own = UG[pat + lo]
    e1, a1, d1, n = G.build(w, SPEC)
    deg = np.bincount(e1, minlength=n).astype(float)
    R = partial1(prep(M0, tile), deg, tile); del M0, t
    A = sp.csr_matrix((np.ones(len(e1), np.int8), (e1, a1)), shape=(n, n)).astype(bool)
    A.setdiag(False); A.eliminate_zeros()
    reach = A.copy(); cur = A.copy()
    for k in range(1, K + 1):
        if k > 1:
            if cur.nnz * max(1, int(A.nnz / n)) > MAXNNZ:
                skipped.add(k); continue
            nxt = (cur @ A).astype(bool)
            Hk = (nxt.astype(np.int8) - nxt.multiply(reach).astype(np.int8)).tocsr()
            Hk.data = (Hk.data > 0).astype(np.int8); Hk.eliminate_zeros()
            Hk = Hk.astype(bool); Hk.setdiag(False); Hk.eliminate_zeros()
            reach = (reach + Hk).astype(bool); cur = Hk
        else:
            Hk = A
        Hc = Hk.tocoo(); e, a = Hc.row.astype(np.int64), Hc.col.astype(np.int64)
        m = gid[e] != gid[a]                      # same-guide excluded at EVERY hop
        e, dg = e[m], own[a[m]]
        Mx = sp.csr_matrix((np.ones(len(e)), (dg, e)), shape=(NG, n))
        S[k][grp] += Mx @ R
        W[k][grp] += np.asarray(Mx.sum(1)).ravel()
        del Hc, Mx
    del b, R, A, reach, cur
    print(f'   {w} grp={grp} [{time.time()-t0:.0f}s]', flush=True)
if skipped:
    print(f'\nNOTE hops skipped for exceeding the {MAXNNZ:,} nnz guard: {sorted(skipped)}')


def whiten(Mm, Dd, mask, sh=0.10):
    Wn = np.cov(Dd[mask].T) / 2.0
    Wn = (1 - sh) * Wn + sh * np.eye(Wn.shape[0]) * np.trace(Wn) / Wn.shape[0]
    Bt = np.cov(Mm[mask].T) - Wn / 2.0
    ev, Ev = np.linalg.eigh(Wn); ev = np.maximum(ev, 1e-12)
    Wi = Ev @ np.diag(ev ** -0.5) @ Ev.T
    Bw = Wi @ Bt @ Wi
    return np.sort(np.linalg.eigvalsh(0.5 * (Bw + Bw.T)))[::-1]


MM, DD, OKK = {}, {}, {}
print(f'\n{"hop":<5}{"edges/gene":>12}{"reliability":>13}{"lambda_1":>11}{"#eig>0":>9}{"or_ratio":>10}')
print('-' * 62)
res = {}
for k in range(1, K + 1):
    if k in skipped:
        continue
    s0 = S[k][0] / np.maximum(W[k][0], 1)[:, None]
    s1 = S[k][1] / np.maximum(W[k][1], 1)[:, None]
    s0 -= s0[orm].mean(0, keepdims=True); s1 -= s1[orm].mean(0, keepdims=True)
    nk = W[k][0] + W[k][1]
    ok = ~orm & ~ntc & REPORT & (W[k][0] > 30) & (W[k][1] > 30)
    Mm = 0.5 * (s0 + s1); Dd = s0 - s1
    MM[k], DD[k], OKK[k] = Mm, Dd, ok
    def un(A): return A / np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-12)
    rel = float((un(s0[ok]) * un(s1[ok])).sum(1).mean())
    lam = whiten(Mm, Dd, ok)
    oo = orm & (nk > 30)
    if oo.sum() >= 5:
        tgt = np.log(np.maximum(nk[oo], 1)); pool = np.where(ok)[0]
        lp = np.log(np.maximum(nk[pool], 1))
        mt = np.array([pool[np.argsort(np.abs(lp - x))[:40]] for x in tgt]).ravel()
        orr = float(np.linalg.norm(Mm[oo], axis=1).mean() /
                    max(np.linalg.norm(Mm[mt], axis=1).mean(), 1e-12))
    else:
        orr = np.nan
    res[k] = dict(edges_per_gene=float(np.median(nk[ok])), reliability=rel, lam1=float(lam[0]),
                  n_pos=int((lam > 0).sum()), or_ratio=orr, n_genes=int(ok.sum()))
    print(f'{k:<5}{np.median(nk[ok]):>12.0f}{rel:>13.4f}{lam[0]:>11.3f}{int((lam>0).sum()):>9}'
          f'{orr:>10.3f}')

print('\n=== redundancy: does hop-k carry anything hops < k do not? ===')
for k in sorted(MM):
    if k == 1:
        continue
    ok = OKK[k] & OKK[1]
    Xp = np.hstack([MM[j][ok] for j in sorted(MM) if j < k])
    Y = MM[k][ok]
    Wc = np.linalg.solve(Xp.T @ Xp + 1e-6 * np.trace(Xp.T @ Xp) / Xp.shape[1] * np.eye(Xp.shape[1]),
                         Xp.T @ Y)
    r2 = 1 - ((Y - Xp @ Wc) ** 2).sum() / ((Y - Y.mean(0)) ** 2).sum()
    resid = np.zeros_like(MM[k]); resid[ok] = Y - Xp @ Wc
    lr = whiten(resid, DD[k], ok)[0]; l0 = whiten(MM[k], DD[k], ok)[0]
    res[k]['explained_by_lower_hops_r2'] = float(r2)
    res[k]['lam1_after_removing_lower'] = float(lr)
    res[k]['lam1_retained_pct'] = float(100 * lr / max(l0, 1e-9))
    print(f'  hop{k}: lower hops explain {100*r2:.1f}% | lambda_1 {l0:.3f} -> {lr:.3f} '
          f'({100*lr/max(l0,1e-9):.0f}% retained)')

json.dump(dict(spec=SPEC, wells=len(wells), skipped=sorted(skipped), hops=res),
          open(f'{VN}/nhop_official_{SPEC}.json', 'w'), indent=1, default=float)
print(f'\nwrote {VN}/nhop_official_{SPEC}.json')
