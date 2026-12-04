"""vNext -- is the spatial signal enriched for genes that COULD act non-cell-autonomously?

CORUM asks whether two genes sit in the same protein complex.  There is no reason a spillover
effect should be organised that way: a secreted ligand, an ECM remodeler and a gap-junction
component can produce near-identical neighbourhood effects while sharing no complex.  Complex
membership is the wrong axis for a non-cell-autonomous readout.

The right prior class is mechanistic: proteins that are secreted, at the plasma membrane, in the
extracellular matrix, at cell junctions, or acting as receptors are the ones that CAN plausibly
affect a neighbour.  If the spatial calls carry real non-cell-autonomous biology they should be
enriched for these relative to a matched background.

THE CONTRAST THAT MATTERS is not "called vs all genes" -- that mostly measures expression and
essentiality.  It is "spatially called" against "strong AUTONOMOUS effect but no spatial call",
which holds constant the fact that the gene does something detectable at all.

Categories are pre-declared below and matched against UniProt subcellular-location and keyword
fields (reviewed human proteome).  Fisher exact, Benjamini-Hochberg across categories.

usage:  vn_annot.py [uniprot_tsv]
"""
import os, sys, csv, re
import numpy as np
from scipy.stats import fisher_exact, norm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, '/mnt/SPATIAL/step16')
sys.path.insert(0, '/home/unix/hni/QPROF')
import vn_common as C

# Pre-declared. Each is a set of regexes matched against "location ||| keywords".
CATS = {
    'secreted':          [r'\bSecreted\b'],
    'plasma_membrane':   [r'Cell membrane', r'\bCell surface\b'],
    'extracellular_matrix': [r'extracellular matrix', r'\bBasement membrane\b'],
    'cell_junction':     [r'Cell junction', r'Tight junction', r'Adherens junction',
                          r'Gap junction', r'Desmosome'],
    'receptor':          [r'\bReceptor\b'],
    'cell_adhesion':     [r'Cell adhesion'],
    'growth_factor':     [r'Growth factor', r'\bCytokine\b'],
    # NOT negative controls.  Proteasome and ribosome loss can genuinely produce a spatial
    # phenotype -- proteostasis collapse changes secretome, stress signalling, cell size and
    # packing, all plausible routes to a neighbour effect.  They are listed because they are
    # strongly FITNESS-ENTANGLED, so enrichment here is ambiguous between real spatial biology
    # and residual growth confounding, and must be read against a fitness-conditioned null.
    # The genuine negative controls in this project are the OR cutting controls and nontargeting.
    'proteasome_fitness_entangled': [r'\bProteasome\b'],
    'ribosome_fitness_entangled':   [r'\bRibosom'],
    'nucleus_broad':                [r'\bNucleus\b'],
}


def load_annot(path):
    ann = {}
    with open(path) as fh:
        rd = csv.reader(fh, delimiter='\t'); next(rd, None)
        for row in rd:
            if len(row) < 3 or not row[0]:
                continue
            for g in row[0].split():
                ann[g] = (row[1] or '') + ' ||| ' + (row[2] or '')
    return ann


def main():
    up = sys.argv[1] if len(sys.argv) > 1 else '/tmp/uniprot_human.tsv'
    permf = sys.argv[2] if len(sys.argv) > 2 else 'hard_clone_marginal_block'
    ann = load_annot(up)
    genes = np.array(C.genes())

    z = np.load(f'{C.VN_PERM}/{permf}.npz', allow_pickle=True)
    Z = np.nan_to_num(z['Z']); nb = z['n_band']
    adm, real = C.admit(nb[:, 0])
    NCH, NB, NPC = C.NCH, C.NB, C.NPC
    ph = np.array([b * NCH + f for b in range(NB) for f in range(NPC)])
    zb = float(norm.isf(0.05 / (2 * real.sum() * Z.shape[1])))
    spatial = real & (np.abs(Z[:, ph]) > zb).any(1)

    # autonomous strength, for the matched background
    import s16_lib as L
    cp = L.cp_cache(); qg = cp['genes'].astype(str)
    CP = np.nan_to_num(cp['median_Z'].astype(np.float64))
    r = L.spatial_row_index(qg)
    A = np.zeros((len(genes), CP.shape[1])); ok = r >= 0
    A[r[ok]] = CP[ok]
    astr = np.linalg.norm(A - A[real].mean(0), axis=1)
    # "autonomous-strong but not spatially called", size-matched to the spatial set
    cand = real & ~spatial
    thr = np.sort(astr[cand])[::-1][min(spatial.sum(), cand.sum()) - 1]
    auto_only = cand & (astr >= thr)

    has = np.array([g in ann for g in genes])
    C.log(f'[annot] {has[real].sum()}/{real.sum()} testable genes annotated in UniProt')
    C.log(f'[annot] spatial calls {spatial.sum()}  |  autonomous-only matched set '
          f'{auto_only.sum()}')

    def hit(mask, pats):
        rx = re.compile('|'.join(pats), re.I)
        return np.array([bool(has[i] and rx.search(ann[genes[i]])) for i in np.flatnonzero(mask)])

    rows = []
    for cat, pats in CATS.items():
        a = hit(spatial & has, pats); b = hit(auto_only & has, pats)
        if len(a) == 0 or len(b) == 0:
            continue
        tab = [[int(a.sum()), int((~a).sum())], [int(b.sum()), int((~b).sum())]]
        orr, p = fisher_exact(tab, alternative='two-sided')
        rows.append(dict(category=cat, spatial_frac=float(a.mean()), spatial_n=int(a.sum()),
                         auto_frac=float(b.mean()), auto_n=int(b.sum()),
                         odds_ratio=float(orr), p=float(p)))
    # Benjamini-Hochberg
    ps = np.array([r['p'] for r in rows]); o = np.argsort(ps)
    q = np.empty(len(ps)); q[o] = np.minimum.accumulate(
        (ps[o] * len(ps) / (np.arange(len(ps)) + 1))[::-1])[::-1]
    for i, rr in enumerate(rows):
        rr['q'] = float(min(q[i], 1.0)); rr['significant'] = bool(q[i] < 0.05)

    C.log('')
    C.log(f"  {'category':<22} {'spatial':>9} {'auto-only':>10} {'OR':>7} {'q':>9}")
    for rr in sorted(rows, key=lambda x: -x['odds_ratio']):
        star = ' *' if rr['significant'] else ''
        C.log(f"  {rr['category']:<22} {rr['spatial_frac']:>8.3f} {rr['auto_frac']:>10.3f} "
              f"{rr['odds_ratio']:>7.2f} {rr['q']:>9.3f}{star}")
    C.jdump(dict(n_spatial=int(spatial.sum()), n_auto_only=int(auto_only.sum()),
                 categories=rows, source='UniProt reviewed human, subcellular location + keywords',
                 contrast='spatially called vs autonomous-strong-but-not-spatially-called',
                 note=('proteasome/ribosome are NOT negative controls -- their loss can '
                       'genuinely produce a spatial phenotype. They are flagged as '
                       'fitness-entangled, so enrichment there is ambiguous until read against a '
                       'fitness-conditioned null. The real negative controls are the OR cutting '
                       'controls and nontargeting.')),
            f'{C.VN}/annotation_enrichment_{permf}.json')
    C.log(f'[annot] wrote {C.VN}/annotation_enrichment_{permf}.json')


if __name__ == '__main__':
    main()
