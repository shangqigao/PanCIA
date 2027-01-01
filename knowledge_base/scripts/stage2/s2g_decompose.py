"""Why is the stage-2 posterior piecewise flat? (user, 6 Dec; descriptive diagnostic, no decision). For one accepted group, as
s2g_example.py (held-out fold fit, ID_loso q curve, held-out beta; Bayes factor skipped), the converged mean-field update of a
voxel's tumour log-odds is split exactly into its three terms (vb.Model.run):
  logit p_v = [log pi_v - log(1 - pi_v)]                                         prior (spatial prior)
            + [logsumexp_k (L_vk + E log rho_k) - logsumexp_c (L_vc + E log lambda_{type(v),c})]   appearance (Student-t likelihood ratio,
                                                                                  tumour components vs the voxel's allowed background classes)
            + [c0_v - c1_v]                                                       coupling (Potts: E[omega] s-weighted neighbours)
Three runs: the fitted model; A = no coupling (a_w ~ 0); B = no coupling and a flat prior pi = 1/2 (eta = 0; appearance alone).
Outputs stage2/validation_g/examples/<tag>__decomp.{png,json}: maps of the three terms on the slice with the largest expert area,
their distributions inside xi / in a +-5 mm band around xi / outside, and the posterior of runs A and B.
Usage: python s2g_decompose.py Cervix_Tumor_00 CCTH-A08_MR3_SAG_T2 BP+VT 0"""
import os, sys, json, copy
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..', '..'))); sys.path.insert(0, HERE)
from pancia_kb import KnowledgeBase                                                  # noqa: E402
from pancia_kb.stage2 import paths, expert as EX, run as RN, interface as IF, interface_g as IG, host_g as HG, vb, features as F   # noqa: E402
import s2g_build as SB                                                               # noqa: E402

TESTBED = ('Kidney_Tumor_00', 'Liver_Tumor_00', 'Pancreas_Tumor_00', 'Lung_Tumor_01', 'Cervix_Tumor_00')
LAST = []
_run = vb.Model.run


def _run_keep(self, *a, **k):
    r = _run(self, *a, **k); LAST.append(self); return r


vb.Model.run = _run_keep


def lse(A, axis=1):
    m = np.max(A, axis=axis, keepdims=True); m = np.where(np.isfinite(m), m, 0.0)
    return (m + np.log(np.sum(np.exp(A - m), axis=axis, keepdims=True))).squeeze(axis)


def terms(m):
    K = m.K; p = m.p().astype(np.float64)
    L, _ = m._ell(update_nu=False); L = L.astype(np.float64)
    prior = np.log(m.pi) - np.log1p(-m.pi)
    tum = lse(L[:, :K] + m.Elrho[None, :]); bgl = L[:, K:] + m.Ellam[m.types]
    app = tum - lse(bgl)
    if m.edges is not None:
        c1, c0, _ = m._coupling(p); cpl = c0 - c1
    else:
        cpl = np.zeros(m.n)
    return dict(p=p, prior=prior, app=app, cpl=cpl)


def solve(s1, Ls, fit):
    # max_grow = 0: the three runs share the initial region R_L (without coupling or prior the posterior can spread to the region
    # boundary and trigger growth; the comparison is on the same voxels)
    g_ = IF.stride_cluster(s1, Ls); LAST.clear()
    res = RN.solve_cluster(g_['img'], g_['lesions'], g_['organs'], fit, g_['sp'], s1['mod'], g_['thick'], g_['ax'], g_['body'], g_['shape'],
                           bayes=False, seq=s1['seq'], max_grow=0)
    return res, LAST[-1], g_


def main():
    ds, case, st, grp = sys.argv[1], sys.argv[2], sys.argv[3], str(sys.argv[4])
    site = EX.SITE_OF[ds]; O = paths.out_dir('validation_g', 'examples'); tag = f'{ds}__{case}__{st}__g{grp}__decomp'
    fit = json.load(open(os.path.join(paths.out_dir('validation_g', 'folds'), f'fit_{site}.json')))
    kb = KnowledgeBase.load(os.path.join(paths.kb_dir(), 'knowledge_base'))
    c = pd.read_csv(os.path.join(SB.RUN, 'cands.csv'), low_memory=False); g = pd.read_csv(os.path.join(SB.RUN, 'groups.csv'), low_memory=False)
    for x in (c, g): x['case'] = x.case.astype(str); x['group'] = x.group.astype(str)
    c = c[(c.ds == ds) & (c.case == case)]; g = g[(g.ds == ds) & (g.case == case) & (g.tumour_free.astype(str) != 'True')]
    beta = HG.load_beta(held_out=ds) if ds in TESTBED else HG.load_beta()
    s1 = IG.Stage1G(kb, c, g, IG.load_curve('ID', site), beta, st, 'det').series(ds, case, load_image=True)
    i0 = next(i for i, L in enumerate(s1['lesions']) if str(L['group']) == grp)
    cl, _ = IF.clusters(s1['lesions'], s1['organs'], s1['body'], float(fit['r_mm']), s1['shape'], s1['sp'])
    clu = next(x for x in cl if i0 in x); Ls = [s1['lesions'][i] for i in clu]
    runs = {}
    fA = dict(fit, a_w=1e-9); fB = dict(fA, eta=[0.0] * len(fit['eta']))
    for nm, f_ in (('fitted', fit), ('A_no_coupling', fA), ('B_flat_prior_no_coupling', fB)):
        t0 = __import__('time').time(); res, m, g_ = solve(s1, [copy.copy(L) for L in Ls], f_)
        print(nm, 'iters', m.iters, 'n', m.n, round(__import__('time').time() - t0, 1), 's', flush=True)
        if any(q > 1 for q in g_['fac']): sys.exit('strided cluster: pick a smaller example (maps would need upsampling per term)')
        runs[nm] = (res, m, terms(m))
    res, m, T = runs['fitted']; W = res['W']; ROI = res['ROI']; sp = np.asarray(s1['sp'], float)
    L = s1['lesions'][i0]; xi = RN.win(L['xi'], W)
    E = SB.expert(ds, case, tuple(s1['shape'])); ids = SB.truth_of(ds, E, L['xi'], s1['sp'])[1]
    G = np.isin(SB.on_box(E, W), ids) if ids else np.zeros(xi.shape, bool)
    sd = F.signed_distance(xi, sp)[ROI]; t = G[ROI]
    zones = dict(inside=sd <= -5, band=np.abs(sd) < 5, outside=sd >= 5)
    stats = {}
    for zn, z in zones.items():
        for tt, tn in ((1, 'tumour'), (0, 'non-tumour')):
            s_ = z & (t == tt)
            if s_.sum() < 20: continue
            stats[f'{zn} / {tn}'] = dict(n=int(s_.sum()), **{k: [round(float(np.percentile(T[k][s_], q)), 2) for q in (10, 50, 90)] for k in ('prior', 'app', 'cpl')},
                                         p_fitted=round(float(T['p'][s_].mean()), 3), p_A=round(float(runs['A_no_coupling'][2]['p'][s_].mean()), 3),
                                         p_B=round(float(runs['B_flat_prior_no_coupling'][2]['p'][s_].mean()), 3))
    info = dict(ds=ds, case=case, setting=st, group=grp, site=site, mod=s1['mod'], a_w=fit['a_w'], b_w=fit['b_w'],
                E_omega_median=round(float(np.median(m.Ew)), 3) if getattr(m, 'Ew', None) is not None else None,
                n_neighbours_mean=None, k_eff={nm: r[0]['model']['k_eff'] for nm, r in runs.items()},
                dice_vs_G={nm: round(float(2 * ((r[2]['p'] >= 0.5) & t).sum() / max((r[2]['p'] >= 0.5).sum() + t.sum(), 1)), 4) for nm, r in runs.items()},
                dice_xi=round(float(2 * (xi[ROI] & t).sum() / max(xi[ROI].sum() + t.sum(), 1)), 4),
                terms_by_zone='percentiles 10/50/90 of each log-odds term; mean p of each run', stats=stats)
    json.dump(info, open(os.path.join(O, tag + '.json'), 'w'), indent=1)
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    ax = s1['ax']; area = (G | xi).sum(axis=tuple(k for k in range(3) if k != ax)); k = int(np.argmax(area))
    full = lambda v: (lambda A: (A.__setitem__(ROI, v), A)[1])(np.full(ROI.shape, np.nan, np.float32))
    sl = lambda A: np.rot90(np.take(A, k, axis=ax))
    im = sl(s1['X'][W].astype(np.float32)); lo, hi = np.nanpercentile(im, [1, 99]); im = np.clip((im - lo) / max(hi - lo, 1e-6), 0, 1)
    fig, axs = plt.subplots(2, 4, figsize=(17, 8.4))
    def panel(a, A, t_, cm, vr):
        a.imshow(im, cmap='gray'); h = a.imshow(sl(A), cmap=cm, vmin=vr[0], vmax=vr[1], alpha=0.8); a.axis('off'); a.set_title(t_, fontsize=9)
        a.contour(sl(G.astype(float)), [0.5], colors='lime', linewidths=0.6); a.contour(sl(xi.astype(float)), [0.5], colors='yellow', linewidths=0.6)
        plt.colorbar(h, ax=a, fraction=0.04)
    panel(axs[0, 0], full(T['prior']), 'prior log-odds  log π/(1−π)', 'RdBu_r', (-10, 10))
    panel(axs[0, 1], full(T['app']), 'appearance log-likelihood ratio', 'RdBu_r', (-10, 10))
    panel(axs[0, 2], full(T['cpl']), 'coupling term  c0 − c1', 'RdBu_r', (-10, 10))
    panel(axs[0, 3], full(T['p']), 'posterior p (fitted)', 'magma', (0, 1))
    panel(axs[1, 0], full(runs['A_no_coupling'][2]['p']), 'p, run A: no coupling', 'magma', (0, 1))
    panel(axs[1, 1], full(runs['B_flat_prior_no_coupling'][2]['p']), 'p, run B: flat prior, no coupling (appearance only)', 'magma', (0, 1))
    a = axs[1, 2]; bins = np.linspace(-20, 20, 81)
    for key, col in (('prior', 'tab:blue'), ('app', 'tab:orange'), ('cpl', 'tab:green')):
        a.hist(np.clip(T[key][zones['band']], -20, 20), bins=bins, histtype='step', color=col, label=key, density=True)
    a.set_title('log-odds terms in the ±5 mm band around ξ', fontsize=9); a.legend(fontsize=8)
    a = axs[1, 3]
    for key, col in (('prior', 'tab:blue'), ('app', 'tab:orange'), ('cpl', 'tab:green')):
        a.hist(np.clip(T[key][zones['inside']], -20, 20), bins=bins, histtype='step', color=col, label=key, density=True)
    a.set_title('log-odds terms ≥5 mm inside ξ', fontsize=9); a.legend(fontsize=8)
    fig.suptitle(f'{ds} {case} {st} g{grp}: logit p = prior + appearance + coupling (yellow ξ, green expert G); Dice vs G {info["dice_vs_G"]}; ξ {info["dice_xi"]}', fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(O, tag + '.png'), dpi=105)
    print(json.dumps(info, indent=1)[:4000]); print('wrote', os.path.join(O, tag + '.png'))


if __name__ == '__main__':
    main()
