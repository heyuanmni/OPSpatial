"""vNext -- does the learned model beat PCA where support is THIN?

PCA + group means beat the network on all three contrasts (lambda 0.466/0.718/1.001 vs
0.904/7.432/3.178, and more calls on two of three). The one place the network should still win is
the sparse tail: it shares a single sender embedding table across all 5,050 genes, so it borrows
strength where a per-gene mean is noisy, whereas PCA estimates each gene independently. Median
support is ~4,300 edges/gene but the tail is far thinner.

Test: split-half reliability of the contrast (folds 0-3 vs folds 4-7) within quintiles of support.
Reliability, not calls, because calls confound power with calibration and the two estimators are
not equally calibrated.

  network wins in the low bins  -> shrinkage is real; but then check PCA + James-Stein first,
                                   because that captures shrinkage with no network at all
  no bin where it wins          -> the network is dominated outright on this deliverable

usage: vn_cond_sparse.py [nbin]
"""
import os, sys, glob, re, json
import numpy as np

VN = '/mnt/SPATIAL/vnext'
NB = int(sys.argv[1]) if len(sys.argv) > 1 else 5
genes = np.load(f'{VN}/fullfeat.npz', allow_pickle=True)['genes'].astype(str)
NG = len(genes)
orm = np.array([bool(re.match(r'^OR\d+[A-Z]\d*$', g)) for g in genes])
ntc = np.char.startswith(genes, 'nontarget')

# ---- learned model: per-fold contrasts ----
dl = {}
for f in glob.glob(f'{VN}/cond_out_gpu/M1n_*.npz'):
    z = np.load(f, allow_pickle=True)
    if 'd_self' not in z or int(z.get('perm', 0)) != 0: continue
    dl[int(z['fold'])] = ({k: z[k][:NG] for k in ('d_self', 'd_nbr')}, z['cnt'][:NG])
FO = sorted(dl)
支 = np.mean([dl[f][1] for f in FO], 0)          # support: held-out cells per gene
# ---- PCA: per-fold contrasts ----
pf = np.load(f'{VN}/cond_pca_perfold.npz')
NFold = len([k for k in pf.files if k.startswith('d_self_f')])
print(f'{len(FO)} learned folds | {NFold} PCA folds\n')

m = (~orm) & (~ntc) & (支 > 0)
q = np.quantile(支[m], np.linspace(0, 1, NB + 1))
bin_ = np.clip(np.digitize(支, q[1:-1]), 0, NB - 1)


def splithalf(get, k):
    """correlation between the folds-0..3 and folds-4..7 estimates, per support bin"""
    h = NFold // 2
    A = np.mean([get(k, i) for i in range(h)], 0)
    B = np.mean([get(k, i) for i in range(h, NFold)], 0)
    out = []
    for b in range(NB):
        s = m & (bin_ == b)
        x, y = A[s] - A[s].mean(0), B[s] - B[s].mean(0)
        out.append(float(np.corrcoef(x.ravel(), y.ravel())[0, 1]))
    return out


dl_get = lambda k, i: dl[FO[i]][0][k]
pca_get = lambda k, i: pf[f'{k}_f{i}']
print(f'split-half reliability of the contrast, by support quintile')
print(f'{"contrast":10s}{"bin":>5}{"n":>7}{"median support":>16}{"PCA":>9}{"learned":>10}{"winner":>10}')
print('-' * 72)
res = {}
for k in ('d_self', 'd_nbr'):
    p_, d_ = splithalf(pca_get, k), splithalf(dl_get, k)
    for b in range(NB):
        s = m & (bin_ == b)
        w = 'learned' if d_[b] > p_[b] + .01 else ('PCA' if p_[b] > d_[b] + .01 else 'tie')
        print(f'{k if b == 0 else "":10s}{b:>5}{int(s.sum()):>7}{np.median(支[s]):>16.0f}'
              f'{p_[b]:>9.3f}{d_[b]:>10.3f}{w:>10}')
    res[k] = dict(pca=p_, learned=d_)
    print()
json.dump(res, open(f'{VN}/cond_sparse.json', 'w'), indent=1, default=float)
print('if the learned model never wins a bin, it is dominated outright on this deliverable;')
print('if it wins the low bins, test PCA + James-Stein before crediting the network.')
print(f'\nwrote {VN}/cond_sparse.json')
