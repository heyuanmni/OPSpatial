"""Calibrate the PERISCOPE pixel size.  This is load-bearing: the encoder's learned length scale is
50 px in Funk (= 10.6 um at 0.2125 um/px) and must convert correctly to transfer.

Two independent estimates, deliberately not sharing an assumption:

 A. CELL AREA.  Cells_AreaShape_Area is in px^2.  Funk et al. report a median cell area of
    319-583 um^2 for HeLa.  px_um = sqrt(area_um2 / area_px2).  Absolute, but relies on the
    published area range.
 B. NEAREST-NEIGHBOUR SPACING among BARCODE-MAPPED cells only, rebuilt by cKDTree per site --
    the identical construction to Funk's base Z[:,3], whose pooled mean is 65.025 px = 13.82 um.
    Apples to apples, but assumes comparable confluence between the two experiments.

Agreement between A and B is the check; disagreement is reported, not averaged away.
"""
import glob, os, json
import numpy as np, pandas as pd, pyarrow.parquet as pq
from scipy.spatial import cKDTree

FUNK_PX = 0.2125
FUNK_FNN_PX = 65.025          # pooled mean of base Z[:,3], mapped cells only
FUNK_AREA_UM2 = (319., 583.)  # published median cell-area range, HeLa
COLS = ['Metadata_Foci_site', 'Cells_AreaShape_Center_X', 'Cells_AreaShape_Center_Y',
        'Cells_AreaShape_Area', 'Cells_Neighbors_FirstClosestDistance_Adjacent']

out = {}
for f in sorted(glob.glob('/mnt/PERISCOPE/raw/*.parquet')):
    tag = os.path.basename(f)[:-8]
    if not tag.startswith('HeLa'):
        continue                                   # calibrate on HeLa: same cell line as Funk
    df = pq.read_table(f, columns=COLS).to_pandas()
    ar = df.Cells_AreaShape_Area.values
    ar = ar[np.isfinite(ar) & (ar > 0)]
    med_area_px2 = float(np.median(ar))
    pxA = (np.sqrt(FUNK_AREA_UM2[0] / med_area_px2), np.sqrt(FUNK_AREA_UM2[1] / med_area_px2))

    # B: first-neighbour distance among mapped cells, per site, same construction as Funk's base
    d = df[np.isfinite(df.Cells_AreaShape_Center_X.values)
           & np.isfinite(df.Cells_AreaShape_Center_Y.values)]
    fnn = []
    # unique plate-well-site key, NOT site_location (which is just the index and repeats per well)
    for s in d.Metadata_Foci_site.unique()[:40]:
        q = d[d.Metadata_Foci_site == s]
        if len(q) < 50:
            continue
        P = np.c_[q.Cells_AreaShape_Center_X.values, q.Cells_AreaShape_Center_Y.values]
        dd, _ = cKDTree(P).query(P, k=2, workers=-1)
        fnn.append(dd[:, 1])
    fnn = np.concatenate(fnn)
    mean_fnn_px = float(fnn.mean())
    pxB = FUNK_FNN_PX * FUNK_PX / mean_fnn_px

    # CellProfiler's own full-segmentation first-neighbour distance, for reference
    cp = df.Cells_Neighbors_FirstClosestDistance_Adjacent.values
    cp = cp[np.isfinite(cp) & (cp > 0)]
    out[tag] = dict(median_area_px2=med_area_px2, px_um_from_area=list(pxA),
                    mean_fnn_mapped_px=mean_fnn_px, px_um_from_spacing=pxB,
                    median_cp_fnn_full_px=float(np.median(cp)),
                    incompleteness_ratio=float(mean_fnn_px / np.median(cp)))
    print(f'{tag}: area {med_area_px2:.0f} px^2 -> px {pxA[0]:.4f}-{pxA[1]:.4f} um | '
          f'mapped 1-NN {mean_fnn_px:.1f} px -> px {pxB:.4f} um | '
          f'full-seg 1-NN {np.median(cp):.1f} px | mapped/full {mean_fnn_px/np.median(cp):.3f}',
          flush=True)
    json.dump(out, open('/mnt/PERISCOPE/calib.json', 'w'), indent=1)

A = np.array([v['px_um_from_area'] for v in out.values()])
B = np.array([v['px_um_from_spacing'] for v in out.values()])
R = np.array([v['incompleteness_ratio'] for v in out.values()])
print(f'\n=== HeLa, {len(out)} plates ===')
print(f'  A  px from cell area     : {A[:,0].mean():.4f} - {A[:,1].mean():.4f} um/px')
print(f'  B  px from 1-NN spacing   : {B.mean():.4f} um/px  (sd {B.std():.4f})')
print(f'  agreement: B sits {"INSIDE" if A[:,0].mean()<=B.mean()<=A[:,1].mean() else "OUTSIDE"} '
      f'the range implied by the published cell area')
print(f'  mapped/full 1-NN ratio    : {R.mean():.3f}  -> implied barcode completeness '
      f'p_hat = {1/R.mean()**2:.3f}  (Funk measured 0.574)')
print(f'  Funk contact radius 75 px = {75*FUNK_PX:.2f} um -> PERISCOPE {75*FUNK_PX/B.mean():.1f} px')
print(f'  Funk kernel length 50 px  = {50*FUNK_PX:.2f} um -> PERISCOPE {50*FUNK_PX/B.mean():.1f} px')
