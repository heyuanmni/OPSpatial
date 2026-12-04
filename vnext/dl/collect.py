"""Collect trained tau_*.npy, run dual-axis eval (mAP + OR-lambda validity), emit ranked table.
usage: collect.py <dir_of_tau_npy>"""
import os, sys, glob, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vn_common as C
from eval import score_embedding, or_lambda
D = sys.argv[1]
rows = []
for f in sorted(glob.glob(f'{D}/tau_*.npy')):
    name = os.path.basename(f)[4:-4]
    tau = np.load(f)
    mAP = score_embedding(tau)
    z = np.abs(tau) / np.maximum(np.median(np.abs(tau), 0), 1e-9)
    val = or_lambda(z)
    rows.append(dict(variant=name, corum=mAP.get('corum_pairs_filtered'),
        meanAP=float(np.mean(list(mAP.values()))), OR_lambda=val['lambda_OR'],
        OR_calls=val['OR_calls'], mAP=mAP))
ok = [r for r in rows if 0.7 <= r['OR_lambda'] <= 1.4 and r['OR_calls'] == 0]
ok.sort(key=lambda r: -r['corum'])
# order rows for display
order = ['full','no_degree','no_tile','no_adv','no_perm','linear']
rows.sort(key=lambda r: order.index(r['variant']) if r['variant'] in order else 99)
C.jdump(dict(rows=rows, passing_ranked=[r['variant'] for r in ok],
    best=ok[0]['variant'] if ok else None), f'{C.VN}/dl_ablation.json')
print('\n=== DL ABLATION (dual-axis; rank by mAP among validity-passing) ===')
print(f"{'variant':11s} {'corumAP':>8s} {'meanAP':>7s} {'OR-lam':>7s} {'ORcalls':>7s} {'valid':>6s}")
for r in rows:
    v = 'OK' if (0.7 <= r['OR_lambda'] <= 1.4 and r['OR_calls'] == 0) else 'LEAK'
    print(f"{r['variant']:11s} {r['corum']:8.3f} {r['meanAP']:7.3f} {r['OR_lambda']:7.2f} {r['OR_calls']:7d} {v:>6s}")
# minimized-effective analysis: full vs each drop; a dropped invariance is "unnecessary" if removing
# it keeps mAP within noise AND stays valid; "load-bearing" if removing it breaks validity or mAP.
full = next((r for r in rows if r['variant']=='full'), None)
if full:
    print(f"\nfull: corumAP={full['corum']:.3f} valid={'OK' if 0.7<=full['OR_lambda']<=1.4 and full['OR_calls']==0 else 'LEAK'}")
    print("effect of DROPPING each invariance (vs full):")
    for r in rows:
        if r['variant'].startswith('no_'):
            d = r['corum'] - full['corum']
            valid = 0.7<=r['OR_lambda']<=1.4 and r['OR_calls']==0
            role = 'LOAD-BEARING (breaks validity)' if not valid else ('unnecessary (mAP unchanged)' if abs(d)<0.005 else f'affects mAP {d:+.3f}')
            print(f"  drop {r['variant'][3:]:10s}: dmAP={d:+.3f} OR-lam={r['OR_lambda']:.2f} -> {role}")
print('\nbest valid variant:', ok[0]['variant'] if ok else None)
