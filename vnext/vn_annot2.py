"""vNext -- band-resolved, rank-based annotation enrichment.

Two upgrades on vn_annot.py, both aimed at the same weakness: a 141-vs-141 binary contrast over
ten categories has very little power, so a real signal can sit at q = 0.1 and be dismissed.

  1. RANK-BASED over ALL testable genes.  Instead of "called vs matched background", ask whether
     annotated genes sit higher in the spatial-effect ranking than unannotated ones
     (Mann-Whitney, rank-biserial effect size).  Uses all 5,021 genes rather than 282.

  2. BAND-RESOLVED, which makes it a falsifiable prediction rather than a description.
     If the surviving signal is genuinely CONTACT-mediated, enrichment for junction / plasma
     membrane / adhesion proteins must be STRONGEST in band 0 (0-15.94 um) and WEAKEN outward.
     A confound that merely tracks cell density would not respect that ordering, and a diffusible
     mechanism would do the opposite.

Reported for the fitness-adjusted statistic and the unadjusted one side by side, so the effect of
conditioning is visible rather than asserted.

usage:  vn_annot2.py [uniprot_tsv]
"""
import os, sys, csv, re
import numpy as np
from scipy.stats import mannwhitneyu

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vn_common as C
from vn_annot import CATS, load_annot

NB, NCH, NPC = C.NB, C.NCH, C.NPC


def rank_enrich(score, hit, keep):
    """Rank-biserial effect size + p, for annotated vs unannotated genes within `keep`."""
    a = score[keep & hit]; b = score[keep & ~hit]
    if len(a) < 10 or len(b) < 10:
        return dict(n=int(len(a)), rb=float('nan'), p=float('nan'))
    u = mannwhitneyu(a, b, alternative='two-sided')
    rb = 2 * u.statistic / (len(a) * len(b)) - 1
    return dict(n=int(len(a)), rb=float(rb), p=float(u.pvalue))


def main():
    up = sys.argv[1] if len(sys.argv) > 1 else '/tmp/uniprot_human.tsv'
    ann = load_annot(up)
    genes = np.array(C.genes())
    has = np.array([g in ann for g in genes])

    arms = {'unadjusted': 'hard_clone_marginal_block',
            'fitness-adjusted': 'hard_clone_marginal_block_fitadj'}
    out = {}
    for arm, f in arms.items():
        z = np.load(f'{C.VN_PERM}/{f}.npz', allow_pickle=True)
        Z = np.nan_to_num(z['Z']); nb = z['n_band']
        keep = C.admit(nb[:, 0])[1] & has
        out[arm] = {}
        for cat, pats in CATS.items():
            rx = re.compile('|'.join(pats), re.I)
            hit = np.array([bool(has[i] and rx.search(ann[genes[i]]))
                            for i in range(len(genes))])
            row = {}
            for b in range(NB):
                cols = np.array([b * NCH + k for k in range(NPC)])
                row[f'band{b}'] = rank_enrich(np.abs(Z[:, cols]).max(1), hit, keep)
            cols = np.array([b * NCH + k for b in range(NB) for k in range(NPC)])
            row['all_bands'] = rank_enrich(np.abs(Z[:, cols]).max(1), hit, keep)
            out[arm][cat] = row

    C.log('')
    C.log('Rank-biserial effect size (annotated vs not), over all testable genes.')
    C.log('A CONTACT-mediated signal must be strongest in band 0 and weaken outward.\n')
    for arm in arms:
        C.log(f'  --- {arm} ---')
        C.log(f"  {'category':<22} {'band0':>9} {'band1':>9} {'band2':>9}   {'decays?':>8}")
        for cat in CATS:
            r = out[arm][cat]
            v = [r[f'band{b}']['rb'] for b in range(NB)]
            if not np.isfinite(v).all():
                continue
            dec = 'YES' if (v[0] > v[1] > v[2]) else ('flat/rev' if v[0] <= v[2] else 'partial')
            star = '*' if r['band0']['p'] < 0.05 else ' '
            C.log(f"  {cat:<22} {v[0]:>+9.4f}{star}{v[1]:>+8.4f} {v[2]:>+9.4f}   {dec:>8}")
        C.log('')

    C.jdump(dict(arms=out, n_genes_annotated=int(has.sum()),
                 note=('Rank-biserial of |z| for annotated vs unannotated genes, over all '
                       'testable genes. Band-resolved: a contact-mediated effect must decay '
                       'outward; a density confound need not, and a diffusible one would rise.')),
            f'{C.VN}/annotation_band_resolved.json')
    C.log(f'[annot2] wrote {C.VN}/annotation_band_resolved.json')


if __name__ == '__main__':
    main()
