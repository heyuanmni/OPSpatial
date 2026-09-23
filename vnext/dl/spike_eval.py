"""Evaluate spike-in ablation: detection POWER (recover the 200 spiked sender genes) + CALIBRATION
(OR cutting-controls stay null). The RIGHT criterion for a non-cell-autonomous estimator.
usage: spike_eval.py <dir_of_spike_tau_npy>"""
import os, sys, glob, re
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import vn_common as C
from scipy.stats import rankdata
D = sys.argv[1]
genes = np.array(C.genes()); NG = len(genes)
spike = np.load('/mnt/SPATIAL/vnext/dl/spike_genes.npy'); is_spike = np.zeros(NG, bool); is_spike[spike] = True
isOR = np.array([bool(re.match(r'^OR\d+[A-Z]?\d*$', g)) for g in genes])
print(f"spiked senders: {is_spike.sum()}, OR controls: {isOR.sum()}, delta=0.1 (channel 0)\n")
print(f"{'variant':11s} {'AUC(spike)':>10s} {'power@FDR10':>11s} {'OR%ile':>7s} {'calib':>6s}")
rows=[]
for f in sorted(glob.glob(f'{D}/tau_*.npy')):
    name = os.path.basename(f)[4:-4]
    tau = np.load(f)
    s = tau[:, 0]                                          # the spiked direction (channel 0)
    # detection AUC: are spike genes elevated on channel 0 vs the rest?
    from scipy.stats import mannwhitneyu
    u = mannwhitneyu(s[is_spike], s[~is_spike & ~isOR], alternative='greater')
    auc = u.statistic / (is_spike.sum() * (~is_spike & ~isOR).sum())
    # power at 10% FDR: threshold where 10% of calls are non-spike; count spike recovered
    order = np.argsort(-s); called = []; fp = 0; tp = 0; thr_i = 0
    for i in order:
        if isOR[i]: continue
        if is_spike[i]: tp += 1
        else: fp += 1
        if fp/(tp+fp+1e-9) > 0.10 and (tp+fp) > 20: break
    power = tp / is_spike.sum()
    # calibration: OR-control channel-0 percentile
    pct = rankdata(s)/NG*100; or_pct = float(np.median(pct[isOR]))
    calib = 'OK' if or_pct <= 65 else 'HIGH'
    rows.append((name, auc, power, or_pct, calib))
    print(f"{name:11s} {auc:10.3f} {power:11.2f} {or_pct:7.0f} {calib:>6s}")
ok = [r for r in rows if r[3] <= 65]; ok.sort(key=lambda r: -r[1])
print(f"\nbest detection among calibrated: {ok[0][0] if ok else None} (AUC {ok[0][1]:.3f})" if ok else "none calibrated")
print("interpretation: an invariance is load-bearing if removing it RAISES power via broken calibration (OR%ile high),")
print("                or unnecessary if power/calibration unchanged when removed.")
