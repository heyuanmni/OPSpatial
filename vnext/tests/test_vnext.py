"""vNext unit tests.

pytest-compatible, but `python run_tests.py` runs them without pytest installed.
Tests that need the real Funk artefacts are skipped automatically when /mnt is absent.
"""
import os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import vn_common as C
import vn_kernels as K

HAVE_DATA = os.path.exists(C.IDXP)


# ---------------------------------------------------------------- fold integrity
def test_fold_plate_disjoint():
    """Every plate maps to exactly one fold, and folds partition the plates."""
    pf, nfold = C.plate_folds()
    assert len(pf) == 8 and nfold == 8
    assert sorted(pf.values()) == list(range(8))


def test_patch_never_spans_a_fold():
    """THE load-bearing property: a clone patch lives in one well, hence one plate, hence one fold.

    If this ever failed, every 'cross-fitted' residual would be contaminated by the very clone it
    is supposed to be held out from.
    """
    if not HAVE_DATA:
        return 'skipped (no /mnt data)'
    I = C.idx()
    fold, nfold = C.patch_fold()
    # patches are stored contiguously per well; check each well's block is single-valued
    for i, w in enumerate(I['wells']):
        lo, hi = int(I['off'][i]), int(I['off'][i + 1])
        assert len(np.unique(fold[lo:hi])) == 1, f'{w}: patches span >1 fold'
    assert len(fold) == len(I['UG'])


def test_block_ids_do_not_straddle_wells():
    """Tile (BLOCK) ids must be well-disjoint or within-tile permutation would mix wells."""
    if not HAVE_DATA:
        return 'skipped (no /mnt data)'
    I = C.idx()
    seen_max = -1
    for i, w in enumerate(I['wells']):
        lo, hi = int(I['off'][i]), int(I['off'][i + 1])
        b = I['BLOCK'][lo:hi]
        assert b.min() > seen_max, f'{w}: BLOCK ids overlap an earlier well'
        seen_max = int(b.max())


# ---------------------------------------------------------------- sparse aggregation
def _rand_csr(rng, n, P, maxnnz=6):
    dense = np.zeros((n, P))
    ip = [0]; ind = []; dat = []
    for i in range(n):
        k = int(rng.integers(0, maxnnz))
        if k:
            cols = np.sort(rng.choice(P, k, replace=False))
            v = rng.standard_normal(k)
            dense[i, cols] = v
            ind += list(cols); dat += list(v)
        ip.append(len(ind))
    return (np.array(ip, np.int64), np.array(ind, np.int32), np.array(dat, float)), dense


def test_sparse_gram_matches_dense():
    rng = np.random.default_rng(1)
    (ip, ind, dat), dense = _rand_csr(rng, 400, 37)
    w = rng.random(400)
    G = np.zeros((37, 37)); K.csr_gram_upper(ip, ind, dat, w, G); K.symmetrise(G)
    assert np.abs(G - dense.T @ (dense * w[:, None])).max() < 1e-10


def test_sparse_gram_robust_to_unsorted_columns():
    """The kernel must not silently depend on ascending column order within a row."""
    rng = np.random.default_rng(2)
    n, P = 200, 23
    dense = np.zeros((n, P)); ip = [0]; ind = []; dat = []
    for i in range(n):
        cols = rng.choice(P, 4, replace=False)          # deliberately unsorted
        v = rng.standard_normal(4)
        dense[i, cols] = v; ind += list(cols); dat += list(v); ip.append(len(ind))
    w = np.ones(n)
    G = np.zeros((P, P))
    K.csr_gram_upper(np.array(ip, np.int64), np.array(ind, np.int32), np.array(dat), w, G)
    K.symmetrise(G)
    assert np.abs(G - dense.T @ dense).max() < 1e-10


def test_sparse_cross_matches_dense():
    rng = np.random.default_rng(3)
    (ip, ind, dat), dense = _rand_csr(rng, 300, 29)
    Y = rng.standard_normal((300, 5)); w = rng.random(300)
    out = np.zeros((29, 5)); K.csr_cross(ip, ind, dat, w, Y, out)
    assert np.abs(out - dense.T @ (Y * w[:, None])).max() < 1e-10


def test_block_centring_identity():
    """Etilde^T Etilde == E^T E - sum_t (1/n_t) S_t S_t^T, and Etilde^T Rtilde == E^T Rtilde.

    Both identities are what let the model carry block fixed effects without densifying E.
    """
    rng = np.random.default_rng(4)
    n, P, nt = 240, 17, 6
    (ip, ind, dat), dense = _rand_csr(rng, n, P)
    tile = rng.integers(0, nt, n)
    R = rng.standard_normal((n, 3))
    cnt = np.bincount(tile, minlength=nt).astype(float)
    m = np.stack([np.bincount(tile, weights=dense[:, c], minlength=nt) for c in range(P)], 1) / cnt[:, None]
    rbar = np.stack([np.bincount(tile, weights=R[:, c], minlength=nt) for c in range(3)], 1) / cnt[:, None]
    Et = dense - m[tile]; Rt = R - rbar[tile]
    S = m * cnt[:, None]
    assert np.abs(Et.T @ Et - (dense.T @ dense - (S.T / cnt) @ S)).max() < 1e-9
    assert np.abs(Et.T @ Rt - dense.T @ Rt).max() < 1e-9


# ---------------------------------------------------------------- exposure / masking
def test_exposure_hand_computed():
    """A hand-built 4-cell graph, checked entry by entry."""
    import vn_q as Q
    # cells 0,1 share guide 7 and patch 0; cell 2 guide 9 patch 1; cell 3 guide 9 patch 2
    gid = np.array([7, 7, 9, 9]); pat = np.array([0, 0, 1, 2])
    ego = np.array([0, 0, 0]); alt = np.array([1, 2, 3])
    band = np.array([0, 0, 1]); psize = np.array([2, 1, 1])
    q_hard = Q.apply_q('hard_clone', gid[ego], gid[alt], pat[ego], pat[alt], band, psize[pat[alt]])
    assert list(q_hard) == [0.0, 1.0, 1.0], 'hard_clone must drop the same-guide neighbour'
    q_lin = Q.apply_q('known_lineage', gid[ego], gid[alt], pat[ego], pat[alt], band, psize[pat[alt]])
    assert list(q_lin) == [0.0, 1.0, 1.0], 'same patch must always be q=0'
    qt = np.full((C.NB, 6), 0.25)
    q_ad = Q.apply_q('adaptive', gid[ego], gid[alt], pat[ego], pat[alt], band, psize[pat[alt]], qt)
    assert q_ad[0] == 0.0, 'same patch stays 0 under adaptive'
    assert q_ad[1] == 1.0 and q_ad[2] == 1.0, 'different guide stays 1'


def test_adaptive_weights_same_guide_different_patch():
    import vn_q as Q
    gid = np.array([5, 5]); pat = np.array([0, 1])
    ego = np.array([0]); alt = np.array([1]); band = np.array([2]); psize = np.array([3, 3])
    qt = np.zeros((C.NB, 6)); qt[2, :] = 0.37
    q = Q.apply_q('adaptive', gid[ego], gid[alt], pat[ego], pat[alt], band, psize[pat[alt]], qt)
    assert abs(q[0] - 0.37) < 1e-12
    assert Q.apply_q('hard_clone', gid[ego], gid[alt], pat[ego], pat[alt], band, psize[pat[alt]])[0] == 0.0
    assert Q.apply_q('known_lineage', gid[ego], gid[alt], pat[ego], pat[alt], band, psize[pat[alt]])[0] == 1.0


def test_no_self_edges_in_candidate_graph():
    if not HAVE_DATA:
        return 'skipped (no /mnt data)'
    import vn_q as Q
    ego, alt, band, b = Q.edges(C.wells()[0])
    assert not (ego == alt).any()


def test_exposure_matches_dense_reference():
    """Rebuild one well's exposure rows densely for a handful of cells and compare."""
    if not HAVE_DATA or not os.path.exists(f'{C.VN_EXP}_hard_clone/{C.wells()[0]}.npz'):
        return 'skipped (exposure not built)'
    import vn_q as Q
    w = C.wells()[0]
    z = np.load(f'{C.VN_EXP}_hard_clone/{w}.npz')
    ip, ind, dat = z['indptr'], z['indices'], z['data']
    ego, alt, band, b = Q.edges(w)
    gid = b['gid'].astype(np.int64); pat = b['pat'].astype(np.int64)
    lo, hi = C.well_slice(w)
    UG = C.idx()['UG'][lo:hi].astype(np.int64)
    m = gid[ego] != gid[alt]
    for ci in (5, 1000, 50000, 300000):
        sel = m & (ego == ci)
        ref = {}
        for a, bb in zip(alt[sel], band[sel]):
            ref[(UG[pat[a]], int(bb))] = ref.get((UG[pat[a]], int(bb)), 0) + 1
        got = {(int(ind[k]) // C.NB, int(ind[k]) % C.NB): float(dat[k])
               for k in range(ip[ci], ip[ci + 1])}
        assert got == {k: float(v) for k, v in ref.items()}, f'cell {ci} mismatch'


# ---------------------------------------------------------------- permutation behaviour
def _permute(labels, block, rng):
    base = np.argsort(block, kind='stable')
    key = block.astype(np.int64) * (1 << 22) + (rng.random(len(labels)) * (1 << 22)).astype(np.int64)
    o = np.argsort(key, kind='stable')
    out = np.empty_like(labels); out[base] = labels[o]
    return out


def test_permutation_is_within_block():
    """A permuted draw must preserve the multiset of labels inside every block."""
    rng = np.random.default_rng(5)
    n = 5000
    block = rng.integers(0, 50, n)
    lab = rng.integers(0, 20, n)
    p = _permute(lab, block, rng)
    for bl in np.unique(block):
        assert sorted(lab[block == bl]) == sorted(p[block == bl])


def test_permutation_moves_labels():
    rng = np.random.default_rng(6)
    n = 5000
    block = rng.integers(0, 10, n)
    lab = rng.integers(0, 20, n)
    p = _permute(lab, block, rng)
    assert (p != lab).mean() > 0.5, 'permutation barely moved anything'


def test_permuted_statistic_is_null_centred():
    """Aggregating a label-independent per-unit statistic must have ~zero mean under permutation."""
    rng = np.random.default_rng(7)
    nunit, NGl = 4000, 25
    block = rng.integers(0, 40, nunit)
    lab = rng.integers(0, NGl, nunit)
    stat = rng.standard_normal(nunit)                 # independent of the labels
    obs = np.bincount(lab, weights=stat, minlength=NGl) / np.maximum(np.bincount(lab, minlength=NGl), 1)
    draws = []
    for _ in range(200):
        lp = _permute(lab, block, rng)
        draws.append(np.bincount(lp, weights=stat, minlength=NGl) /
                     np.maximum(np.bincount(lp, minlength=NGl), 1))
    D = np.array(draws)
    z = (obs - D.mean(0)) / np.maximum(D.std(0), 1e-12)
    assert abs(float(np.mean(z))) < 0.5, 'permutation null is not centred'
    assert abs(float(np.std(z)) - 1.0) < 0.5, 'permutation null has the wrong spread'


# ---------------------------------------------------------------- residual IO contract
def test_resid_contract_rejects_missing_fold_metadata(tmpdir=None):
    import tempfile
    d = tempfile.mkdtemp()
    np.savez(f'{d}/w.npz', R=np.zeros((3, 4)))          # deliberately incomplete
    try:
        C.load_resid('w', root=d)
    except ValueError as e:
        assert 'fold metadata' in str(e)
        return
    raise AssertionError('load_resid accepted a file with no fold metadata')


def test_resid_contract_rejects_in_sample_by_default():
    import tempfile
    d = tempfile.mkdtemp()
    np.savez(f'{d}/w.npz', R=np.zeros((3, 4), np.float32), fold=np.zeros(3, np.int8),
             nfold=np.int64(8), mode=np.str_('insample:total'),
             cellidx=np.arange(3, dtype=np.int32), crossfit=np.bool_(False))
    try:
        C.load_resid('w', root=d)
    except ValueError as e:
        assert 'IN SAMPLE' in str(e)
    else:
        raise AssertionError('load_resid accepted an in-sample residual as cross-fitted')
    C.load_resid('w', require_crossfit=False, root=d)     # explicit opt-in must work


# ---------------------------------------------------------------- admission / calibration
def test_admission_rule():
    n = np.zeros(len(C.genes())); n[:10] = 100; n[10:20] = 5
    a, real = C.admit(n)
    assert a[:10].all() and not a[10:20].any()
    assert not real[C.ntc_index()]
    assert not (real & C.or_control_mask()).any(), 'OR controls must be excluded from `real`'
    assert (a & C.or_control_mask()).sum() == (C.or_control_mask() & (n >= 50)).sum()


def test_genomic_lambda_on_standard_normal():
    rng = np.random.default_rng(8)
    lam = C.genomic_lambda(rng.standard_normal(200000))
    assert abs(lam - 1.0) < 0.05, f'lambda on N(0,1) should be ~1, got {lam}'


def test_range_penalty_shape():
    import vn_joint as J
    L = J.range_penalty_block(3)
    assert np.allclose(L, np.array([[1., -1, 0], [-1, 2, -1], [0, -1, 1]]))
    assert np.allclose(L @ np.ones(3), 0), 'a flat band profile must be unpenalised'
