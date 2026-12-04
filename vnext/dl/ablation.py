"""Ablation grid: toggle each built-in invariance, score dual-axis (mAP quality + OR-lambda validity).
Rank by mAP AMONG variants passing validity (OR-lambda ~1, no OR calls).
"""
import os, sys, glob, json, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vn_common as C
from train import train_model
from eval import score_embedding, or_lambda
DL = f'{C.VN}/dl'

CONFIGS = {
 'full            (all invariances)': dict(degree_norm=True, tile_center=True, adv=True, perm=True),
 'no_degree_norm  (density leaks)  ': dict(degree_norm=False, tile_center=True, adv=True, perm=True),
 'no_tile_center  (field leaks)    ': dict(degree_norm=True, tile_center=False, adv=True, perm=True),
 'no_adversary    (genotype leaks) ': dict(degree_norm=True, tile_center=True, adv=False, perm=True),
 'no_perm         (no null signal) ': dict(degree_norm=True, tile_center=True, adv=True, perm=False),
 'linear_baseline (deg only, no adv)': dict(degree_norm=True, tile_center=True, adv=False, perm=False),
}

def main():
    wells = [os.path.basename(f)[:-4] for f in sorted(glob.glob(f'{DL}/*.npz'))]
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    epochs = int(sys.argv[1]) if len(sys.argv) > 1 else 15
    C.log(f'[ablation] {len(wells)} wells, device={dev}, epochs={epochs}, {len(CONFIGS)} variants')
    rows = []; t0 = time.time()
    for name, cfg in CONFIGS.items():
        C.log(f'--- {name.strip()} ---')
        tau = train_model(cfg, wells, dev, epochs=epochs, log=True)
        mAP = score_embedding(tau)
        # per-gene z from tau norms for OR-lambda validity
        zmax = np.abs(tau) / np.maximum(np.median(np.abs(tau), 0), 1e-9)
        val = or_lambda(zmax)
        row = dict(variant=name.strip(), corum=mAP.get('corum_pairs_filtered'),
                   mAP_mean=float(np.mean(list(mAP.values()))), OR_lambda=val['lambda_OR'],
                   OR_calls=val['OR_calls'], mAP=mAP)
        rows.append(row)
        C.log(f"    corum mAP={row['corum']:.3f}  mean mAP={row['mAP_mean']:.3f}  OR-lambda={row['OR_lambda']:.2f}  OR-calls={row['OR_calls']}")
        np.save(f'{DL}/tau_{name.split()[0]}.npy', tau)
    # rank by mAP among validity-passing (OR-lambda in [0.8,1.3], OR_calls==0)
    ok = [r for r in rows if 0.7 <= r['OR_lambda'] <= 1.4 and r['OR_calls'] == 0]
    ok.sort(key=lambda r: -r['corum'])
    out = dict(rows=rows, passing_ranked=[r['variant'] for r in ok],
               best=ok[0]['variant'] if ok else None, epochs=epochs,
               note='rank by corum mAP AMONG OR-lambda-passing; a variant with higher mAP but broken OR-lambda = leakage')
    C.jdump(out, f'{C.VN}/dl_ablation.json')
    C.log(f'[ablation] wrote dl_ablation.json [{time.time()-t0:.0f}s]')
    print('\n=== ABLATION TABLE (rank by mAP among OR-lambda-passing) ===')
    print(f"{'variant':34s} {'corumAP':>8s} {'meanAP':>7s} {'OR-lam':>7s} {'ORcall':>6s} {'valid':>6s}")
    for r in rows:
        v = 'OK' if (0.7<=r['OR_lambda']<=1.4 and r['OR_calls']==0) else 'LEAK'
        print(f"{r['variant']:34s} {r['corum']:8.3f} {r['mAP_mean']:7.3f} {r['OR_lambda']:7.2f} {r['OR_calls']:6d} {v:>6s}")

if __name__ == '__main__':
    main()
