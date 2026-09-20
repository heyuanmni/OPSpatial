"""PERISCOPE step-0 checks.  Each can kill the transfer arm, so they run before anything is built.

1. CLONALITY  - is the same-guide-neighbour enrichment that Funk shows (27.9% of contact edges,
                54x the permutation null, 84% of cells in a same-guide patch) present here?
                If not, the clone machinery is unnecessary for PERISCOPE and the tool's headline
                contribution narrows to Funk-like screens.
2. CONTROLS   - OR-referencing needs cutting controls.  Funk has 28 olfactory-receptor genes;
                PERISCOPE reportedly uses zero-TPM genes.  Count what is actually present.
3. COMPLETENESS - distribution of Metadata_Foci_Cell_Quality, the analogue of Funk's p_hat = 0.574.
4. SCALE      - PERISCOPE sites are ~5500 px vs Funk's 2960, so the pixel size differs.  Calibrate
                it by matching the median first-neighbour distance against Funk's known 0.2125 um/px.

Reads /mnt/PERISCOPE/raw/*.parquet only.  Writes /mnt/PERISCOPE/checks.json.
"""
import sys, os, re, json, glob
import numpy as np, pandas as pd, pyarrow.parquet as pq
from scipy.spatial import cKDTree

ORPAT = re.compile(r'^OR\d+[A-Z]\d*$')
FUNK_PX = 0.2125
COLS = ['Metadata_Foci_plate', 'Metadata_Foci_well', 'Metadata_Foci_site_location',
        'Metadata_Foci_site',
        'Metadata_Foci_Barcode_MatchedTo_GeneCode', 'Metadata_Foci_Barcode_MatchedTo_Barcode',
        'Metadata_Foci_Cell_Quality', 'Cells_AreaShape_Center_X', 'Cells_AreaShape_Center_Y',
        'Cells_Neighbors_FirstClosestDistance_Adjacent',
        'Cells_Neighbors_NumberOfNeighbors_Adjacent']


def clonality(df, rcontact_px, nperm=20, seed=7, max_sites=60):
    """Same-guide edge fraction at contact range, against a within-site label-permutation null."""
    obs_n = obs_s = 0; null = []
    # Metadata_Foci_site is the UNIQUE key (plate-well-site).  Metadata_Foci_site_location is only
    # the site INDEX and repeats across ~5.9 wells per plate; grouping on it pools six wells into
    # one pseudo-site, inflating local density and inventing cross-well "neighbours".
    sites = df.Metadata_Foci_site.unique()[:max_sites]
    rng = np.random.default_rng(seed)
    perm_acc = np.zeros(nperm)
    for s in sites:
        d = df[df.Metadata_Foci_site == s]
        d = d[np.isfinite(d.Cells_AreaShape_Center_X.values)
              & np.isfinite(d.Cells_AreaShape_Center_Y.values)]
        if len(d) < 50:
            continue
        P = np.c_[d.Cells_AreaShape_Center_X.values, d.Cells_AreaShape_Center_Y.values]
        g = pd.factorize(d.Metadata_Foci_Barcode_MatchedTo_Barcode.values)[0]
        pr = cKDTree(P).query_pairs(rcontact_px, output_type='ndarray')
        if not len(pr):
            continue
        obs_n += len(pr); obs_s += int((g[pr[:, 0]] == g[pr[:, 1]]).sum())
        for k in range(nperm):
            gp = rng.permutation(g)
            perm_acc[k] += int((gp[pr[:, 0]] == gp[pr[:, 1]]).sum())
    null = perm_acc / max(obs_n, 1)
    return dict(edges=int(obs_n), same_guide=int(obs_s),
                frac=float(obs_s / max(obs_n, 1)), null_frac=float(null.mean()),
                null_sd=float(null.std(ddof=1)) if nperm > 1 else 0.0,
                fold=float((obs_s / max(obs_n, 1)) / max(null.mean(), 1e-12)))


def main():
    files = sorted(glob.glob('/mnt/PERISCOPE/raw/*.parquet'))
    if not files:
        print('no extracted plates yet'); return

    import json as _j
    out = _j.load(open('/mnt/PERISCOPE/checks.json')) if os.path.exists('/mnt/PERISCOPE/checks.json') else {}
    for f in files:
        tag = os.path.basename(f)[:-8]
        if tag in out: print('skip', tag, flush=True); continue
        df = pq.read_table(f, columns=COLS).to_pandas()
        gene = df.Metadata_Foci_Barcode_MatchedTo_GeneCode.astype(str)
        genes = gene.unique()
        ors = [g for g in genes if ORPAT.match(g)]
        fnd = df.Cells_Neighbors_FirstClosestDistance_Adjacent.values
        fnd = fnd[np.isfinite(fnd) & (fnd > 0)]
        med_px = float(np.median(fnd))
        r = dict(rows=int(len(df)), genes=int(len(genes)),
                 wells=sorted(df.Metadata_Foci_well.astype(str).unique().tolist()),
                 sites=int(df.Metadata_Foci_site.nunique()),
                 site_indices=int(df.Metadata_Foci_site_location.nunique()),
                 or_genes=len(ors), or_examples=sorted(ors)[:8],
                 n_nontargeting=int((gene == 'nontargeting').sum()),
                 quality=df.Metadata_Foci_Cell_Quality.astype(str).value_counts().to_dict(),
                 median_first_neighbor_px=med_px,
                 x_max=float(df.Cells_AreaShape_Center_X.max()),
                 y_max=float(df.Cells_AreaShape_Center_Y.max()),
                 mean_contact_degree=float(np.nanmean(df.Cells_Neighbors_NumberOfNeighbors_Adjacent)))
        # contact radius: Funk used 75 px = 15.94 um.  Scale by the first-neighbour ratio.
        r['implied_px_um'] = None
        r['clonality'] = clonality(df, rcontact_px=med_px * (75.0 / 65.0))
        out[tag] = r
        print(json.dumps({tag: r}, indent=1), flush=True)
        json.dump(out, open('/mnt/PERISCOPE/checks.json', 'w'), indent=1)
    print('\nwrote /mnt/PERISCOPE/checks.json')


if __name__ == '__main__':
    main()
