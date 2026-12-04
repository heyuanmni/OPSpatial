"""vNext -- standalone HTML report: every figure plus the headline numbers, in one file.

Images are embedded as base64 so the file works with no server and no sibling directories.

usage: vn_html_report.py [out.html]
"""
import base64, json, os, sys, datetime

OUT = sys.argv[1] if len(sys.argv) > 1 else '/home/unix/hni/OPSpatial/docs/vnext_report.html'
FIG = '/home/unix/hni/OPSpatial/docs/figures'
VN = '/mnt/SPATIAL/vnext'


def img(path, width='100%'):
    if not os.path.exists(path):
        return f'<p class="miss">missing: {os.path.basename(path)}</p>'
    b = base64.b64encode(open(path, 'rb').read()).decode()
    return f'<img src="data:image/png;base64,{b}" style="width:{width}">'


def jload(p, d=None):
    try:
        return json.load(open(p))
    except Exception:
        return d


lda = jload(f'{VN}/lda_grid.json', {})
ldae = jload(f'{VN}/lda_ae.json', {})
quad = jload(f'{VN}/quad_grid.json', {})
hits = jload(f'{VN}/spatial_only/hits.json', {})
cross = jload(f'{VN}/spatial_only/crossscreen_pc.json', {})

POSTER = [('A_per_channel_hits', 'Per-channel PCA hit calls'),
          ('B_channel_overlap', 'Channel hit-list overlap'),
          ('C_global_pc_composition', 'Global PC channel composition'),
          ('D_global_top_genes', 'Global PC top genes'),
          ('E_autonomous_vs_spatial', 'Autonomous vs spatial magnitude'),
          ('F_autonomous_share', 'Autonomous share of spatial'),
          ('G_phate', 'PHATE embeddings'),
          ('H_corum_purity', 'CORUM purity'),
          ('I_gh2ax_setlevel', 'γH2AX set-level z'),
          ('J_gh2ax_ceiling', 'γH2AX contamination ceiling'),
          ('K_gh2ax_selectivity', 'γH2AX selectivity'),
          ('L_own_to_neighbour', 'Own → neighbour'),
          ('M_crossscreen_hits', 'Cross-screen PC hits'),
          ('N_crossscreen_channels', 'Shared-stain agreement'),
          ('O_phalloidin_replicating', 'Phalloidin replicating set'),
          ('P_replication_by_set', 'Replication by gene set')]
POSTER += [(n[:-4], n[:-4].split('_', 1)[-1].replace('_', ' '))
           for n in sorted(os.listdir(f'{FIG}/poster'))
           if n.endswith('.png') and n[0] in 'QRST']
SVG = [('phate_autonomous_vs_spatial', 'PHATE: autonomous vs spatial, functional clusters'),
       ('volcano_spatial_over_autonomous', 'Spatial Z over autonomous Z'),
       ('modules_autonomous_vs_spatial', 'Functional clusters: autonomous vs spatial Z'),
       ('cdc7_analysis', 'CDC7')]


def rank_table():
    a = lda.get('all_genes', {})
    if not a:
        return ''
    rows = ''.join(
        f'<tr><td>{k}</td><td>{v["pca"]:.4f}</td><td>{v["whitened"]:.4f}</td>'
        f'<td class="{"g" if v["whitened"]>v["pca"] else ""}">{v["whitened"]-v["pca"]:+.4f}</td></tr>'
        for k, v in sorted(a.items(), key=lambda kv: int(kv[0])))
    return ('<table><tr><th>rank</th><th>PCA (vNext)</th><th>noise-whitened</th><th>Δ</th></tr>'
            + rows + '</table>')


head = f"""<!doctype html><meta charset="utf-8"><title>OPSpatial vNext report</title>
<style>
 :root{{--ink:#12151a;--mut:#5b6472;--line:#e3e7ee;--acc:#1f6feb;--good:#0b8457;--bg:#fff}}
 @media (prefers-color-scheme:dark){{:root:not([data-theme=light]){{--ink:#e6e9ef;--mut:#9aa4b2;
   --line:#242a33;--acc:#6ea8ff;--good:#3ecf8e;--bg:#0f1216}}}}
 body{{background:var(--bg);color:var(--ink);font:15px/1.6 -apple-system,BlinkMacSystemFont,
   "Segoe UI",Roboto,sans-serif;margin:0;padding:0 16px 80px}}
 .wrap{{max-width:1080px;margin:0 auto}}
 h1{{font-size:26px;margin:32px 0 4px}} h2{{font-size:19px;margin:38px 0 6px;
   padding-top:14px;border-top:1px solid var(--line)}} h3{{font-size:15px;margin:22px 0 4px}}
 .sub{{color:var(--mut);margin:0 0 18px}}
 table{{border-collapse:collapse;margin:12px 0;font-size:14px;width:100%;max-width:560px}}
 th,td{{text-align:left;padding:5px 12px 5px 0;border-bottom:1px solid var(--line)}}
 th{{color:var(--mut);font-weight:600}} td.g{{color:var(--good);font-weight:600}}
 figure{{margin:18px 0 26px}} figcaption{{color:var(--mut);font-size:13px;margin-top:6px}}
 img{{border:1px solid var(--line);border-radius:6px;background:#fff}}
 .grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(330px,1fr));gap:22px}}
 .key{{background:color-mix(in srgb,var(--acc) 8%,transparent);border-left:3px solid var(--acc);
   padding:10px 14px;border-radius:0 6px 6px 0;margin:14px 0}}
 code{{font-size:13px}} .miss{{color:#c33}}
</style>
<div class="wrap">
<h1>OPSpatial vNext</h1>
<p class="sub">Calibrated non-cell-autonomous effects in optical pooled screens ·
Funk et al. HeLa, 5,050 genes · generated {datetime.date.today()}</p>

<div class="key"><b>Headline.</b> Replacing PC truncation with a readout whitened by the
estimator's own noise raises spatial-only retrieval mAP from
{lda.get('all_genes',{}).get('40',{}).get('pca',float('nan')):.4f} to
{max((v['whitened'] for v in lda.get('all_genes',{}).values()), default=float('nan')):.4f}.
PCA ranks directions by variance; retrieval needs signal-to-noise, and the two differ because
estimator noise is strongly anisotropic.</div>

<h2>1 · The readout</h2>
{rank_table()}
<p class="sub">Split-half signatures come from independent plate groups, so
<code>W = cov(S0−S1)/2</code> is pure estimator noise and <code>B = cov(M) − W/2</code> is signal.
The optimal linear readout is the leading generalized eigenvectors of (B, W).</p>
"""

body = []
if ldae:
    rows = ''.join(f'<tr><td>{k}</td><td>{v["dim"]}</td><td>{v["pca_best"]:.4f}</td>'
                   f'<td>{v["whitened_best"]:.4f}</td><td>{v["n_pos_eig"]}</td></tr>'
                   for k, v in ldae.items())
    body.append('<h3>Learned basis on top of whitening</h3><table>'
                '<tr><th>representation</th><th>dim</th><th>PCA best</th>'
                '<th>whitened best</th><th>#eig&gt;0</th></tr>' + rows + '</table>'
                '<p class="sub">Under gene-disjoint fitting the autoencoder gives −5.7% alone and '
                '−0.6% combined, so the gain comes from the noise model, not the network.</p>')
if quad:
    rows = ''.join(f'<tr><td>{k}</td><td>{v["dim"]}</td><td>{v["CORUM_filtered"]:.4f}</td>'
                   f'<td>{v["vs_lin20_pct"]:+.1f}%</td></tr>' for k, v in quad['blocks'].items())
    body.append('<h3>Is there higher-moment structure?</h3><table><tr><th>block</th><th>dim</th>'
                '<th>mAP</th><th>vs linear</th></tr>' + rows + '</table>'
                '<p class="sub">A mean over squares is a neighbour variance response. Its failure '
                'says the effect is a pure mean shift, which bounds any per-cell encoder.</p>')

body.append('<h2>2 · Main figures</h2>')
for i in (1, 2, 3, 4, 5):
    body.append(f'<figure>{img(f"{FIG}/figure{i}.png")}'
                f'<figcaption>Figure {i}</figcaption></figure>')

body.append('<h2>3 · Requested SVG panels</h2><div class="grid">')
for n, t in SVG:
    body.append(f'<figure>{img(f"{FIG}/svg/{n}.png")}<figcaption>{t}</figcaption></figure>')
body.append('</div>')

body.append('<h2>4 · Spatial-only analyses (poster panels)</h2><div class="grid">')
for n, t in POSTER:
    body.append(f'<figure>{img(f"{FIG}/poster/{n}.png")}<figcaption>{n[0]} · {t}</figcaption></figure>')
body.append('</div>')

if hits:
    pc = hits.get('per_channel', {})
    rows = ''.join(f'<tr><td>{c}</td><td>{d["n_feats"]}</td><td>{d["cum_ve"]:.2f}</td>'
                   f'<td>{d["n_called"]}</td><td>{d["n_control_called"]}</td></tr>'
                   for c, d in pc.items())
    g = hits.get('global', {})
    rows += (f'<tr><td><b>global</b></td><td>{g.get("n_feats","")}</td>'
             f'<td>{g.get("cum_ve",0):.2f}</td><td>{g.get("n_called","")}</td>'
             f'<td>{g.get("n_control_called","")}</td></tr>')
    body.append('<h2>5 · Hit calls</h2><table><tr><th>channel</th><th>features</th>'
                '<th>cum VE</th><th>called</th><th>OR-control calls</th></tr>' + rows + '</table>')
if cross.get('global'):
    cg = cross['global']
    body.append(f'<h2>6 · Cross-screen</h2><p>Funk {cg["funk_hits"]} hits, PERISCOPE '
                f'{cg["pscope_hits"]} hits over {cg["n_shared"]} shared genes; rank-based '
                f'replicating set {len(cg.get("replicating_rank",[]))} genes at '
                f'{cg.get("rank_fold",0):.2f}× expected (p={cg.get("rank_p",1):.3f}).</p>')

open(OUT, 'w').write(head + '\n'.join(body) + '</div>')
print(f'wrote {OUT}  ({os.path.getsize(OUT)/1e6:.1f} MB)')
