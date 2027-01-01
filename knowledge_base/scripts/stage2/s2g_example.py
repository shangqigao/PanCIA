"""Visual check of stage 2 (interface g) on one accepted group (user, 6 Dec: does the posterior map show spatial heterogeneity?).
Held-out setting as S7: fold fit without the scan's site (validation_g/folds/fit_<site>.json), q curve ID_loso[site], host beta held
out by collection for the testbed collections. Bayes factor skipped (not needed for the maps). Descriptive only; no decision.
Panels on the slice (thick-slice axis) with the largest expert-tumour area of the group: image with the outline xi, the expert
tumour G and Z = {p >= 1/2} meeting a member; the spatial prior pi; the posterior p; p - pi; the tumour components (argmax, shown
where p >= 0.1, opacity p); the atypicality 1 / E[u] where p >= 0.1. Writes stage2/validation_g/examples/<ds>__<case>__<setting>__g<group>.{png,npz,json}.
Usage: python s2g_example.py Liver_Tumor_00 FLARE23_0994 BP+VT 14"""
import os, sys, json, time
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..', '..'))); sys.path.insert(0, HERE)
from pancia_kb import KnowledgeBase                                                  # noqa: E402
from pancia_kb.stage2 import paths, expert as EX, run as RN, interface as IF, interface_g as IG, host_g as HG   # noqa: E402
import s2g_build as SB                                                               # noqa: E402

TESTBED = ('Kidney_Tumor_00', 'Liver_Tumor_00', 'Pancreas_Tumor_00', 'Lung_Tumor_01', 'Cervix_Tumor_00')


def up(A, fac, Wf):
    A = np.asarray(A)
    for k, q in enumerate(fac):
        if q > 1: A = np.repeat(A, q, axis=k)
    return A[tuple(slice(0, w.stop - w.start) for w in Wf)]


def main():
    ds, case, st, grp = sys.argv[1], sys.argv[2], sys.argv[3], str(sys.argv[4])
    site = EX.SITE_OF[ds]; O = paths.out_dir('validation_g', 'examples'); tag = f'{ds}__{case}__{st}__g{grp}'
    fit = json.load(open(os.path.join(paths.out_dir('validation_g', 'folds'), f'fit_{site}.json')))
    if os.environ.get('S2F_FIELD'):
        # 6 Dec (F1 visual check): label-field model with the hyperparameters in S2F_FIELD (JSON), fold fit with nu refitted without v3
        fit = json.load(open(os.path.join(paths.out_dir('validation_g', 'folds_nov3'), f'fit_{site}.json')))
        fit['spatial'] = 'field'; fit['field'] = json.loads(os.environ['S2F_FIELD']); tag += '__field'
    kb = KnowledgeBase.load(os.path.join(paths.kb_dir(), 'knowledge_base'))
    c = pd.read_csv(os.path.join(SB.RUN, 'cands.csv'), low_memory=False); g = pd.read_csv(os.path.join(SB.RUN, 'groups.csv'), low_memory=False)
    for x in (c, g): x['case'] = x.case.astype(str); x['group'] = x.group.astype(str)
    c = c[(c.ds == ds) & (c.case == case)]; g = g[(g.ds == ds) & (g.case == case) & (g.tumour_free.astype(str) != 'True')]
    beta = HG.load_beta(held_out=ds) if ds in TESTBED else HG.load_beta()
    t0 = time.time(); s1 = IG.Stage1G(kb, c, g, IG.load_curve('ID', site), beta, st, 'det').series(ds, case, load_image=True)
    idx = [i for i, L in enumerate(s1['lesions']) if str(L['group']) == grp]
    if not idx: sys.exit(f'group {grp} not accepted in {st}')
    cl, _ = IF.clusters(s1['lesions'], s1['organs'], s1['body'], float(fit['r_mm']), s1['shape'], s1['sp'])
    clu = next(x for x in cl if idx[0] in x); Ls = [s1['lesions'][i] for i in clu]; j = clu.index(idx[0])
    g_ = IF.stride_cluster(s1, Ls)
    res = RN.solve_cluster(g_['img'], g_['lesions'], g_['organs'], fit, g_['sp'], s1['mod'], g_['thick'], g_['ax'], g_['body'], g_['shape'],
                           bayes=False, seq=s1['seq'])
    fac = g_["fac"]; pi_s = g_['lesions'][j]['_pi_w']
    res = IF.upsample_result(res, fac, s1['shape']); W = res['W']
    pi = up(pi_s, fac, W) if any(q > 1 for q in fac) else pi_s
    L = s1['lesions'][idx[0]]; xi = RN.win(L['xi'], W); ZL = res['ZL'][j]
    E = SB.expert(ds, case, tuple(s1['shape'])); ids = SB.truth_of(ds, E, L['xi'], s1['sp'])[1]
    G = np.isin(SB.on_box(E, W), ids) if ids else np.zeros(xi.shape, bool)
    X = s1['X'][W]; p, comp, atyp = res['p'], res['comp'], res['atyp']
    ax = s1['ax']; area = (G | xi).sum(axis=tuple(k for k in range(3) if k != ax)); k = int(np.argmax(area))
    sl = lambda A: np.take(A, k, axis=ax)
    mdl = res['model']; Lr = res['lesions'][j]
    info = dict(ds=ds, case=case, setting=st, group=grp, site=site, mod=s1['mod'], stride=list(fac), h_map=L['h_map'], host_prior=L['PhL'],
                S=L['S_P'], vol_xi=Lr.get('vol_xi'), vol_Z=Lr.get('vol_Z'), G_ml=round(float(G.sum()) * float(np.prod(s1['sp'])) / 1000, 2),
                iters=mdl.get('iters'), converged=mdl.get('converged'), phase_iters=mdl.get('phase_iters'), sec_solve=mdl.get('sec_solve'), n_vox=mdl.get('n_vox'), n_vox_h=mdl.get('n_vox_h'), k_eff=mdl.get('k_eff'), rho=mdl.get('rho'), nu_tumour=mdl.get('nu_tumour'), comp_means=mdl.get('comp_means'),
                comp_frac_Z=Lr.get('comp_frac'), atyp_median_Z=Lr.get('atyp_median_Z'), atyp_q90_Z=Lr.get('atyp_q90_Z'), sec=round(time.time() - t0, 1))
    json.dump(info, open(os.path.join(O, tag + '.json'), 'w'), indent=1, default=str)
    np.savez_compressed(os.path.join(O, tag + '.npz'), X=sl(X).astype(np.float32), xi=sl(xi), G=sl(G), Z=sl(ZL), pi=sl(pi).astype(np.float32),
                        p=sl(p).astype(np.float32), comp=sl(comp), atyp=sl(atyp).astype(np.float32), slice=k, axis=ax)
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    im = sl(X).astype(np.float32); lo, hi = np.percentile(im, [1, 99]); im = np.clip((im - lo) / max(hi - lo, 1e-6), 0, 1)
    rot = lambda A: np.rot90(A)
    fig, axs = plt.subplots(2, 3, figsize=(13, 8.6))
    def base(a, t):
        a.imshow(rot(im), cmap='gray'); a.set_title(t, fontsize=10); a.axis('off')
    base(axs[0, 0], 'image: outline ξ (yellow), expert G (green), Ẑ (red)')
    for M, col in ((sl(xi), 'yellow'), (sl(G), 'lime'), (sl(ZL), 'red')):
        if M.any(): axs[0, 0].contour(rot(M.astype(float)), [0.5], colors=col, linewidths=1.0)
    for a, A, t, cm, vr in ((axs[0, 1], sl(pi), 'spatial prior π', 'magma', (0, 1)), (axs[0, 2], sl(p), 'posterior p', 'magma', (0, 1)),
                            (axs[1, 0], sl(p) - sl(pi), 'p − π', 'RdBu_r', (-1, 1))):
        base(a, t); h = a.imshow(rot(A), cmap=cm, vmin=vr[0], vmax=vr[1], alpha=0.75); plt.colorbar(h, ax=a, fraction=0.04)
        a.contour(rot(sl(G).astype(float)), [0.5], colors='lime', linewidths=0.6)
    P = sl(p); show = P >= 0.1
    base(axs[1, 1], f'tumour components (k_eff {info["k_eff"]}; opacity p)')
    cmap = ListedColormap(['#e41a1c', '#377eb8', '#4daf4a', '#984ea3'])
    Cm = np.ma.masked_where(~show, sl(comp).astype(float) - 1)
    axs[1, 1].imshow(rot(Cm), cmap=cmap, vmin=-0.5, vmax=3.5, alpha=np.clip(rot(np.where(show, P, 0)), 0, 1), interpolation='nearest')
    base(axs[1, 2], 'atypicality 1/E[u] (p ≥ 0.1)')
    Am = np.ma.masked_where(~show, sl(atyp)); h = axs[1, 2].imshow(rot(Am), cmap='viridis', vmin=0.5, vmax=3, alpha=0.85); plt.colorbar(h, ax=axs[1, 2], fraction=0.04)
    fig.suptitle(f'{ds} {case} {st} group {grp} (held-out fit without {site}); host {L["h_map"]}; ξ {info["vol_xi"]} ml, Ẑ {info["vol_Z"]} ml, '
                 f'G {info["G_ml"]} ml; ρ {info["rho"]}; ν {info["nu_tumour"]}', fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(O, tag + '.png'), dpi=110); print(json.dumps(info, default=str)[:1500]); print('wrote', os.path.join(O, tag + '.png'))


if __name__ == '__main__':
    main()
