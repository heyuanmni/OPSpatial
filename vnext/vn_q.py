"""vNext [2] -- clone-adaptive independent-founder weights q_ij, and the well-mixed diagnostic.

THE PROBLEM.  The baseline drops EVERY same-guide pair (s19_pairs.py:51).  That is the right
conservative move in a heavily clonal screen -- a donor's siblings sit adjacent, so a same-guide
neighbour leaks the recipient's own genotype -- but it is strictly wasteful when two cells share a
guide by chance rather than by descent, which is what happens in a well-mixed culture.  The
all-or-nothing rule therefore cannot span the clonality continuum the project claims to cover, and
README limitation 4 concedes the well-mixed branch has never been exercised.

q_ij estimates P(i and j derive from INDEPENDENT founders):

    same patch                     -> q = 0     known common founder
    different patch, different guide-> q = 1     cannot be clonal
    different patch, same guide    -> q = q_s   estimated, per stratum

THE ESTIMATOR.  Within a stratum s, some between-patch same-guide edges are two genuinely
independent clones that happen to carry the same guide, and the rest are one physical clone the
patch-finder split in two.  Label permutation gives the chance rate directly:

    q_s = clip( E_null[same-guide between-patch edges | s] / Obs[same-guide between-patch edges | s], 0, 1 )

with pseudo-count shrinkage toward the band-level estimate for thin strata.  The null permutes
patch -> guide labels WITHIN TILE, i.e. the same design blocks the inference uses, and preserves
clone structure (cells in a patch always share their patch's label).  NO PHENOTYPE is used
anywhere in estimating q -- q is a property of the assignment mechanism and the graph only.

Highly clonal data: observed same-guide edges >> null, so q -> 0 and the estimator approaches the
baseline's hard exclusion.  Well mixed: observed and expected agree, q -> 1, founder units become
singletons and the effective sample size rises to ~n cells.

Modes: hard_clone (reproduces the baseline) | known_lineage | adaptive.

usage:  vn_q.py [nperm] [nproc]
"""
import os, sys, time
import numpy as np
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vn_common as C

QTAB     = f'{C.VN_Q}/qtable.npz'
QDIAG    = f'{C.VN_Q}/q_diagnostics.json'
SIZE_EDGES = [1, 2, 3, 5, 9, 17]          # clone-component-size bins: 1,2,3-4,5-8,9-16,17+
NSZ       = len(SIZE_EDGES)
KAPPA_Q   = 200.0                          # predeclared shrinkage pseudo-count (edges)
WELLMIXED_FOLD = 2.0                       # EFFECT-SIZE rule, not a p-value (see below)


def size_bin(n):
    return np.clip(np.searchsorted(SIZE_EDGES, n, side='right') - 1, 0, NSZ - 1)


def edges(well):
    """Directed (ego, alter) edges from the PRE-EXCLUSION candidate graph.

    Deliberately NOT read from step19/pairs -- that layer has already dropped every same-guide
    edge, which is exactly the population q must be estimated on.
    """
    b = np.load(f'{C.B14}/{well}.npz')
    cand, cdist = b['cand'], b['cdist']
    n, K = cand.shape
    ego = np.repeat(np.arange(n, dtype=np.int64), K)
    alt = cand.ravel().astype(np.int64)
    d = cdist.ravel().astype(np.float64) * C.PX_UM
    m = (alt >= 0) & np.isfinite(d) & (d >= 0) & (d <= C.RMAX_UM)
    ego, alt, d = ego[m], alt[m], d[m]
    band = C.banded(d)
    k = band >= 0
    return ego[k], alt[k], band[k].astype(np.int64), b


def _one(args):
    well, nperm = args
    ego, alt, band, b = edges(well)
    gid = b['gid'].astype(np.int64); pat = b['pat'].astype(np.int64)
    lo, hi = C.well_slice(well)
    I = C.idx()
    BLOCK = I['BLOCK'][lo:hi]; UGD = I['UGD'][lo:hi].astype(np.int64)
    nu = hi - lo
    psize = np.bincount(pat, minlength=nu).astype(np.int64)      # cells per patch, this well

    same_patch = pat[ego] == pat[alt]
    sb = size_bin(psize[pat[alt]])                               # stratum by DONOR patch size
    key = band * NSZ + sb
    ML = C.NB * NSZ

    tot  = np.bincount(key, minlength=ML).astype(np.float64)
    within= np.bincount(key[same_patch], minlength=ML).astype(np.float64)
    bp = ~same_patch                                             # between-patch edges
    obs = np.bincount(key[bp & (gid[ego] == gid[alt])], minlength=ML).astype(np.float64)
    nbp = np.bincount(key[bp], minlength=ML).astype(np.float64)

    # ---- null A (CELL-level): shuffle guide across cells within tile, BREAKING clone structure.
    # This is the clonality diagnostic and the README-comparable number: it answers "how enriched
    # are same-guide contacts over a culture with the same guide composition and no outgrowth".
    ctile = b['tile'].astype(np.int64)
    rngc = np.random.default_rng(C.SEED_QNULL + 7 + abs(hash(well)) % 10000)
    cbase = np.argsort(ctile, kind='stable')
    ncell = len(gid)
    cellnull = np.zeros(ML)
    for _ in range(nperm):
        kc = ctile * (1 << 22) + (rngc.random(ncell) * (1 << 22)).astype(np.int64)
        oc = np.argsort(kc, kind='stable')
        Gc = np.empty(ncell, np.int64); Gc[cbase] = gid[oc]
        cellnull += np.bincount(key[Gc[ego] == Gc[alt]], minlength=ML)
    cellnull /= max(nperm, 1)

    # ---- null B (PATCH-level): shuffle patch -> guide WITHIN TILE, PRESERVING clone structure.
    # This is the correct null for q: among BETWEEN-PATCH same-guide edges, how many are chance
    # co-assignment of two independent founders rather than one clone the patch-finder split?
    rng = np.random.default_rng(C.SEED_QNULL + abs(hash(well)) % 10000)
    base = np.argsort(BLOCK, kind='stable')
    kb = key[bp]
    ego_b, alt_b = ego[bp], alt[bp]
    nul = np.zeros(ML)
    for _ in range(nperm):
        k2 = BLOCK * (1 << 22) + (rng.random(nu) * (1 << 22)).astype(np.int64)
        o = np.argsort(k2, kind='stable')
        Gp = np.empty(nu, np.int64); Gp[base] = UGD[o]            # permuted patch -> guide
        nul += np.bincount(kb[Gp[pat[ego_b]] == Gp[pat[alt_b]]], minlength=ML)
    nul /= max(nperm, 1)
    return well, tot, within, obs, nbp, nul, cellnull


def main():
    nperm = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    nproc = int(sys.argv[2]) if len(sys.argv) > 2 else 12
    os.makedirs(C.VN_Q, exist_ok=True)
    ML = C.NB * NSZ
    tot = np.zeros(ML); within = np.zeros(ML); obs = np.zeros(ML); nbp = np.zeros(ML)
    nul = np.zeros(ML); cnul = np.zeros(ML)
    ws = C.wells(); t0 = time.time()
    C.log(f'[q] pre-exclusion candidate graph, {len(ws)} wells, {nperm} null draws each')
    with Pool(nproc) as p:
        for i, (w, a, b_, c_, d_, e_, f_) in enumerate(p.imap_unordered(_one, [(w, nperm) for w in ws])):
            tot += a; within += b_; obs += c_; nbp += d_; nul += e_; cnul += f_
            C.log(f'   [{i+1:2d}/{len(ws)}] {w} [{time.time()-t0:.0f}s]')

    T = tot.reshape(C.NB, NSZ); W = within.reshape(C.NB, NSZ)
    O = obs.reshape(C.NB, NSZ); N = nbp.reshape(C.NB, NSZ); E = nul.reshape(C.NB, NSZ)
    CE = cnul.reshape(C.NB, NSZ)

    # band-level pooled estimate, then pseudo-count shrinkage of each stratum toward it
    q_band = np.clip(E.sum(1) / np.maximum(O.sum(1), 1e-9), 0, 1)
    q = np.clip((E + KAPPA_Q * q_band[:, None]) / np.maximum(O + KAPPA_Q, 1e-9), 0, 1)

    # ---- well-mixed diagnostic ------------------------------------------------------------
    # Uses the CELL-level null (null A), which breaks clone structure -- the only null that can
    # answer "is this culture clonal at all".  The patch-level null cannot: it preserves clones by
    # construction, so within-patch edges stay same-guide in every draw and the fold is ~1 by
    # arithmetic, not by biology.
    #
    # With ~2e8 edges ANY enrichment is significant, so the rule is an EFFECT SIZE, not a p-value.
    # Reported, never used to silently switch regime.
    same_all  = O + W
    frac_same = same_all.sum(1) / np.maximum(T.sum(1), 1e-9)
    frac_null = CE.sum(1)       / np.maximum(T.sum(1), 1e-9)
    fold_clonal = same_all.sum(1) / np.maximum(CE.sum(1), 1e-9)
    fold_bp     = O.sum(1)        / np.maximum(E.sum(1), 1e-9)

    # Band 0 is STRUCTURALLY DEGENERATE for the between-patch question: s12_patch links same-guide
    # cells within RLINK = 15.9375 um, which is band 0's upper edge (15.94 um).  So a same-guide
    # contact edge is within-patch by construction and the between-patch population is empty.
    # q for band 0 is therefore irrelevant -- hard exclusion and adaptive q agree there exactly.
    # Relative rule: between-patch same-guide edges as a share of ALL same-guide edges in the
    # band.  An absolute count threshold is useless here -- band 0 has ~300 such edges against
    # ~62M within-patch ones, which is empty in every sense that matters.
    bp_share = O.sum(1) / np.maximum(same_all.sum(1), 1e-9)
    bp_degenerate = bp_share < 1e-3
    wellmixed = bool(fold_clonal[0] < WELLMIXED_FOLD)

    np.savez(QTAB, q=q, q_band=q_band, obs=O, null=E, cellnull=CE, nbetween=N, within=W, tot=T,
             bp_degenerate=bp_degenerate,
             size_edges=np.array(SIZE_EDGES), kappa=np.float64(KAPPA_Q), nperm=np.int64(nperm))
    diag = dict(
        nperm=nperm, kappa_q=KAPPA_Q, wellmixed_fold_rule=WELLMIXED_FOLD,
        bands_um=[list(x) for x in C.BANDS_UM],
        total_edges=float(T.sum()), within_patch_edges=float(W.sum()),
        same_guide_frac_by_band=[float(x) for x in frac_same],
        same_guide_frac_cellnull_by_band=[float(x) for x in frac_null],
        fold_clonal_by_band=[float(x) for x in fold_clonal],
        fold_enrichment_betweenpatch_by_band=[float(x) for x in fold_bp],
        betweenpatch_degenerate_by_band=[bool(x) for x in bp_degenerate],
        betweenpatch_share_of_sameguide_by_band=[float(x) for x in bp_share],
        band0_note=('band 0 between-patch same-guide population is empty BY CONSTRUCTION: the '
                    'patch link radius (15.9375 um) equals band 0 upper edge (15.94 um), so '
                    'same-guide contact edges are always within-patch. hard_clone and adaptive '
                    'agree exactly at contact range.'),
        q_band=[float(x) for x in q_band],
        q_by_band_sizebin=q.tolist(),
        verdict=('WELL-MIXED: same-guide contact enrichment below %.1fx over the clone-breaking '
                 'null; founder units are effectively singletons' % WELLMIXED_FOLD if wellmixed else
                 'CLONAL: same-guide contact edges enriched %.1fx over the clone-breaking null; '
                 'clonal correction is required' % fold_clonal[0]),
        wellmixed=wellmixed)
    C.jdump(diag, QDIAG)

    C.log('')
    C.log(f'[q] total candidate edges {T.sum():,.0f}  within-patch {W.sum():,.0f} '
          f'({100*W.sum()/T.sum():.1f}%)')
    for b in range(C.NB):
        deg = '  [between-patch DEGENERATE by construction]' if bp_degenerate[b] else ''
        C.log(f'    band {b} ({C.BANDS_UM[b][0]:5.2f}-{C.BANDS_UM[b][1]:5.2f} um): '
              f'same-guide {100*frac_same[b]:5.2f}% vs cell-null {100*frac_null[b]:.3f}% '
              f'-> {fold_clonal[b]:7.1f}x clonal | between-patch fold {fold_bp[b]:8.2f}x '
              f'q_band {q_band[b]:.4f}{deg}')
    C.log(f'[q] verdict: {diag["verdict"]}')
    C.log(f'[q] wrote {QTAB} and {QDIAG} [{time.time()-t0:.0f}s]')


# ------------------------------------------------------------------ application
def load_q():
    z = np.load(QTAB)
    return z['q'], z['size_edges']


def apply_q(mode, gid_ego, gid_alt, pat_ego, pat_alt, band, donor_psize, qtab=None):
    """q_ij for a set of directed edges.  Self-edges must already be absent (asserted by caller)."""
    same_g = gid_ego == gid_alt
    same_p = pat_ego == pat_alt
    if mode == 'none':
        # NO clone handling at all -- every edge counts, same-guide neighbours included.  This is
        # the ablation that shows what the whole design is protecting against; it is never a
        # primary arm.
        return np.ones(len(band), np.float64)
    if mode == 'hard_clone':
        return (~same_g).astype(np.float64)
    if mode == 'known_lineage':
        return (~same_p).astype(np.float64)
    if mode == 'adaptive':
        q = np.ones(len(band), np.float64)
        q[same_p] = 0.0
        m = same_g & ~same_p
        if m.any():
            sb = size_bin(donor_psize[m])
            q[m] = qtab[band[m], sb]
        return q
    raise ValueError(mode)


if __name__ == '__main__':
    main()
