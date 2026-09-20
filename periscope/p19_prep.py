"""PERISCOPE arm - ingest, graph, clone patches, pairs.  The out-of-the-box test of the pipeline.

Nothing about the encoder changes.  What changes is everything upstream of it, which is exactly the
part a pipeline has to get right to be usable on someone else's screen:

  panel      PERISCOPE is 5-channel Cell Painting (DAPI/ConA/Mito/Phalloidin/WGA); Funk is 4-channel
             (DAPI/gH2AX/phalloidin/tubulin).  Only the AreaShape block is shared, so the phenotype
             space is re-derived per dataset by its own PCA.  The ENCODER is panel-agnostic; only
             the readout is re-fit.
  geometry   sites are ~5,470 px at 0.3351 um/px (calibrated from nearest-neighbour spacing among
             barcode-mapped cells; see p_calib.py), against Funk's 2,960 px at 0.2125.  All radii
             are therefore specified in MICRONS and converted per dataset.
  key        Metadata_Foci_site is the unique plate-well-site key.  Metadata_Foci_site_location is
             only the site INDEX and repeats across ~5.9 wells per plate -- grouping on it pools six
             wells into one pseudo-site and invents cross-well neighbours.
  clonality  measured, not assumed.  PERISCOPE runs ~50% same-guide contact edges at ~900x the
             permutation null, roughly twice Funk's 27.9% / 54x.

Writes /mnt/PERISCOPE/step19/ only.
"""
import os, sys, time, glob
import numpy as np, pandas as pd, pyarrow.parquet as pq
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from multiprocessing import Pool

RAW = os.environ.get('P_SRC', '/mnt/PERISCOPE/raw')
OUT = os.environ.get('P_OUT', '/mnt/PERISCOPE/step19')
PX_UM = 0.3351                                   # calibrated, p_calib.py
BANDS_UM = [(0.0, 15.94), (15.94, 23.90), (23.90, 31.87)]   # identical PHYSICAL bands to Funk
RMAX_UM = BANDS_UM[-1][1]
RCLONE_UM = 15.94                                # patch linkage radius = contact radius
KC = 24
GENE = 'Metadata_Foci_Barcode_MatchedTo_GeneCode'
GUIDE = 'Metadata_Foci_Barcode_MatchedTo_Barcode'
SITE = 'Metadata_Foci_site'
XY = ['Cells_AreaShape_Center_X', 'Cells_AreaShape_Center_Y']
SHAPE = ['Cells_AreaShape_Area', 'Cells_AreaShape_Eccentricity', 'Cells_AreaShape_Solidity',
         'Cells_AreaShape_Extent', 'Cells_AreaShape_FormFactor', 'Cells_AreaShape_Compactness',
         'Cells_AreaShape_Perimeter', 'Cells_AreaShape_MajorAxisLength',
         'Cells_AreaShape_MinorAxisLength',
         'Nuclei_AreaShape_Area', 'Nuclei_AreaShape_Eccentricity', 'Nuclei_AreaShape_Solidity',
         'Nuclei_AreaShape_Extent', 'Nuclei_AreaShape_FormFactor', 'Nuclei_AreaShape_Compactness',
         'Nuclei_AreaShape_Perimeter', 'Nuclei_AreaShape_MajorAxisLength',
         'Nuclei_AreaShape_MinorAxisLength']
NBR = ['Cells_Neighbors_NumberOfNeighbors_Adjacent', 'Cells_Neighbors_PercentTouching_Adjacent',
       'Cells_Neighbors_FirstClosestDistance_Adjacent',
       'Cells_Neighbors_SecondClosestDistance_Adjacent',
       'Cells_Neighbors_AngleBetweenNeighbors_Adjacent']
META = [SITE, GENE, GUIDE, 'Metadata_Foci_well', 'Metadata_Foci_Cell_Quality']


def columns(f):
    """Phenotype payload = every non-metadata, non-coordinate column present in the source.
    The rich extraction carries 318 of them (shape, intensity, channel-correlation, granularity);
    the lean one carries 18.  Neighbour columns are kept here because the graph layer needs them,
    and excluded from the PAYLOAD downstream in p19_encode.phenotype_pca."""
    have = set(pq.ParquetFile(f).schema_arrow.names)
    meta = [c for c in META if c in have]
    xy = [c for c in XY if c in have]
    feat = [c for c in have if c not in set(meta) | set(xy)
            and not c.startswith('Metadata_')]
    return meta, xy, sorted(feat)


def prep_plate(f):
    tag = os.path.basename(f)[:-8]
    o = f'{OUT}/prep/{tag}.npz'
    if os.path.exists(o):
        return tag, -1
    meta, xy_c, FEAT = columns(f)
    df = pq.read_table(f, columns=meta + xy_c + FEAT).to_pandas()
    xy = df[XY].values.astype(np.float64)
    good = np.isfinite(xy).all(1) & df[GENE].notna().values & df[GUIDE].notna().values
    df = df[good].reset_index(drop=True); xy = xy[good]
    site = pd.factorize(df[SITE].astype(str))[0]
    guide = pd.factorize(df[GUIDE].astype(str))[0]
    gene = df[GENE].astype(str).values

    rmax = RMAX_UM / PX_UM; rcl = RCLONE_UM / PX_UM
    N = len(df)
    cand = np.full((N, KC), -1, np.int32); cdist = np.full((N, KC), np.inf, np.float32)
    patch = np.full(N, -1, np.int64); poff = 0
    for s in np.unique(site):
        idx = np.flatnonzero(site == s)
        if len(idx) < 5:
            patch[idx] = poff + np.arange(len(idx)); poff += len(idx); continue
        P = xy[idx]
        tree = cKDTree(P)
        dd, ii = tree.query(P, k=min(KC + 1, len(idx)), distance_upper_bound=rmax, workers=-1)
        dd, ii = dd[:, 1:], ii[:, 1:]
        val = np.isfinite(dd) & (ii < len(idx))
        loc = np.where(val, idx[np.clip(ii, 0, len(idx) - 1)], -1)
        cand[idx, :loc.shape[1]] = loc
        cdist[idx, :dd.shape[1]] = np.where(val, dd, np.inf)
        # clonal patches: same-guide cells within the contact radius, connected components
        pr = tree.query_pairs(rcl, output_type='ndarray')
        if len(pr):
            same = guide[idx[pr[:, 0]]] == guide[idx[pr[:, 1]]]
            pr = pr[same]
        g = coo_matrix((np.ones(len(pr)), (pr[:, 0], pr[:, 1])), shape=(len(idx), len(idx)))
        ncomp, lab = connected_components(g, directed=False)
        patch[idx] = poff + lab; poff += ncomp
    np.savez(o, cand=cand, cdist=cdist, patch=patch, guide=guide, gene=gene, site=site,
             xy=xy.astype(np.float32),
             feats=df[FEAT].values.astype(np.float32),
             featnames=np.array(FEAT),
             quality=df['Metadata_Foci_Cell_Quality'].astype(str).values,
             well=df['Metadata_Foci_well'].astype(str).values, npatch=np.int64(poff))
    return tag, len(df)


if __name__ == '__main__':
    os.makedirs(f'{OUT}/prep', exist_ok=True)
    files = sorted(glob.glob(f'{RAW}/*.parquet'))
    only = sys.argv[2] if len(sys.argv) > 2 else None
    if only:
        files = [f for f in files if only in f]
    print(f'{len(files)} plates; px {PX_UM} um, rmax {RMAX_UM} um = {RMAX_UM/PX_UM:.1f} px',
          flush=True)
    t0 = time.time()
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 6) as p:
        for k, (tag, n) in enumerate(p.imap_unordered(prep_plate, files)):
            print(f'  [{k+1:2d}/{len(files)}] {tag} {"cached" if n<0 else f"{n:,} cells"} '
                  f'[{time.time()-t0:.0f}s]', flush=True)
