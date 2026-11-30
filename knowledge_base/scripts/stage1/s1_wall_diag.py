"""Diagnostic (30 Nov 2026, user request): how well do the W wall-tissue definitions separate the wall of a hollow organ from its
lumen? CT: -20..150 HU inside the organ core (current W); MR: two-class Otsu on the core's own intensities, wall = class nearer the
core boundary (W1 of claude/stage1_final_feature_round_plan_2026-11-30.md). No expert wall labels exist in these collections, so the
check is anatomical plausibility: share of the core called wall (a hollow organ with a lumen should have a thin wall shell), wall
thickness (median and 90th percentile of 2 x EDT of the wall mask; normal walls are a few mm), and how close wall voxels lie to the
organ boundary; plus one image panel per organ (slice through the organ centre: image, core outline, wall mask).
Step-4g code is executed unchanged (s1_paper_example_extract dump, with the image loaded for MR too). Design set scans only.
Output: ledger/decision_s1/wall_diag/{wall_diag.csv, png/}. Usage: python s1_wall_diag.py --only ds/case,..."""
import os, sys, argparse, json
import numpy as np, pandas as pd
from scipy import ndimage
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import s1_paper_example_extract as E   # noqa: E402  (exec'd copy of s1_graph_v3.one that returns its internal state)
G = E.G
OD = os.path.join(G.paths.ledger_dir(), 'decision_s1', 'wall_diag')


def metrics(core, wall, sp):
    out = dict(core_ml=float(core.sum() * np.prod(sp) / 1000), wall_share=float(wall.sum() / max(core.sum(), 1)))
    if wall.sum() < 50: return out
    t = 2 * ndimage.distance_transform_edt(np.pad(wall, 1), sampling=sp)[1:-1, 1:-1, 1:-1][wall]
    d = ndimage.distance_transform_edt(np.pad(core, 1), sampling=sp)[1:-1, 1:-1, 1:-1]
    out.update(wall_thick_med=float(np.median(t)), wall_thick_q90=float(np.percentile(t, 90)),
               wall_depth_med=float(np.median(d[wall])), lumen_depth_med=float(np.median(d[core & ~wall])) if (core & ~wall).any() else np.nan,
               core_depth_max=float(d.max()))
    return out


def panel(path, I, core, wall, sax, title, mod):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    z = int(np.round(np.argwhere(core)[:, sax].mean()))
    sl = lambda a: np.take(a, z, axis=sax)
    img, c2, w2 = sl(I), sl(core), sl(wall)
    box = np.argwhere(c2); (r0, q0), (r1, q1) = box.min(0) - 12, box.max(0) + 12
    r0, q0 = max(r0, 0), max(q0, 0); img, c2, w2 = img[r0:r1, q0:q1], c2[r0:r1, q0:q1], w2[r0:r1, q0:q1]
    lo, hi = (-160, 240) if mod == 'CT' else np.percentile(I[core], [1, 99.5])
    fig, ax = plt.subplots(1, 2, figsize=(6, 3))
    for a in ax: a.imshow(img.T, cmap='gray', vmin=lo, vmax=hi, origin='lower'); a.axis('off')
    ax[0].contour(c2.T.astype(float), [0.5], colors=['#ffd400'], linewidths=0.8, origin='lower'); ax[0].set_title('organ core', fontsize=7)
    rgba = np.zeros(w2.T.shape + (4,)); rgba[w2.T] = (0.9, 0.2, 0.2, 0.55)
    ax[1].imshow(rgba, origin='lower'); ax[1].contour(c2.T.astype(float), [0.5], colors=['#ffd400'], linewidths=0.6, origin='lower')
    ax[1].set_title('wall tissue (red)', fontsize=7); fig.suptitle(title, fontsize=7); fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--only', required=True); ap.add_argument('--min_ml', type=float, default=5.0); a = ap.parse_args()
    os.makedirs(os.path.join(OD, 'png'), exist_ok=True); out = os.path.join(OD, 'wall_diag.csv')
    kb = G.KnowledgeBase.load(f'{G.KBD}/knowledge_base'); E.NS['WA'] = True
    E.NS['appearance'] = lambda *x, **k: {}                       # not needed here (saves time)
    rows = []
    for item in a.only.split(','):
        ds, case = item.split('/')
        E.NS['_DUMP'].clear()
        try:
            E.ONE(kb, ds, case, False)
        except Exception as e:
            print('error', item, repr(e)[:100], flush=True); continue
        D = E.NS['_DUMP']; I = D.get('I')
        if I is None: print('no image', item); continue
        mod = D['mod']; sp = D['sp']
        for w, cb in D['W_core'].items():
            if D['W_cat'].get(w) not in G.HOLLOW: continue
            core = cb.full()
            if core.sum() * np.prod(sp) / 1000 < a.min_ml: continue
            if mod == 'CT':
                wall = core & (I >= -20) & (I <= 150)
            else:
                wm = G.otsu_wall(I, cb, sp); wall = core & wm if wm is not None else np.zeros_like(core)
            r = dict(ds=ds, case=case, mod=mod, organ=w, **metrics(core, wall, sp))
            rows.append(r)
            panel(os.path.join(OD, 'png', f'{ds}__{case}__{w}.png'), I, core, wall, D['sax'],
                  f"{ds} {case} {w} ({mod}): wall share {r['wall_share']:.2f}, wall thickness median {r.get('wall_thick_med', np.nan):.1f} mm", mod)
        print('done', item, flush=True)
    df = pd.DataFrame(rows)
    if os.path.exists(out): df = pd.concat([pd.read_csv(out), df]).drop_duplicates(['ds', 'case', 'organ'], keep='last')
    df.to_csv(out, index=False)
    print(df.groupby(['mod', 'organ'])[['core_ml', 'wall_share', 'wall_thick_med', 'wall_thick_q90', 'wall_depth_med', 'lumen_depth_med']].median().round(2).to_string())


if __name__ == '__main__':
    main()
