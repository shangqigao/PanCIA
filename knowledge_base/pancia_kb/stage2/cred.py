"""Stage 2, graph v20 (30 Dec 2026): credibility of the outline of an accepted group L (the agent as an unreliable observer).

    g_in  = share of the outline that is expert tumour (precision),      g_out = share of the lesion's expert tumour inside the outline (recall)
    g_in is defined for EVERY accepted group, true or false (user, 30 Dec): a false accepted group has g_in = 0. Its distribution has a mass at 0:
    q(g_in | x, b_o) = (1 - s) delta_0 + s Beta(mu phi, (1 - mu) phi),   s = calibrated stage-1 probability of the group (a component of x),
    logit mu = logit mu_hat(x) + b_o,   b_o ~ N(0, tau^2)   (organ-level offset).   g_out is defined when g_in > 0: Beta, same construction.
    The likelihood on all accepted groups separates: the zero part uses every group, the Beta part the groups with g_in > 0, so the Beta is
    fitted on those groups (the false groups carry no information on mu, phi). s is taken from stage 1 as it is (a re-fit in stage 2 was worse).
    mu_hat: boosted trees on x = stage-1 geometry + tumour-host contrast of the group's largest member + geometry relative to the credible host set
    route ID  (organ type seen in training):   b_o = 0
    route OOD (organ type not seen):           b_o integrated out (Gauss-Hermite)
Effect on the voxels (inference model (b)): inside the outline logit pi~ = logit pi + delta, delta such that the mean of pi~ inside is g_in;
outside pi~ = pi; g_out acts on the volume only, V = V_in / g_out.
pi is fitted to expert labels, so it is P(t_v = 1); the mean of the tumour latent is KT * Phi^-1(pi~), KT = sqrt(1 + sigma_e^2 + tau_e^2),
so that the predicted expert-label probability is pi~ (the expert perturbation is counted once).
Unit: the accepted group, one (g_in, g_out) per group. Weights: sites equal, scans equal within a site, groups equal within a scan."""
import os, json, glob
import numpy as np
import pandas as pd
from scipy.special import gammaln, expit, logit, ndtri
from scipy.stats import beta as Beta
from scipy.optimize import minimize_scalar
from . import paths, expert as EX

SIGMA_E = 0.25; TAU_E = 0.3; KT = float(np.sqrt(1 + SIGMA_E ** 2 + TAU_E ** 2))
TARGETS = ('g_in', 'g_out'); Q_NODES = np.array([0.1, 0.3, 0.5, 0.7, 0.9]); MU_CLIP = (0.03, 0.97)
GEO = ['lml', 'lel', 'sph', 'lthick', 'lnsl', 'lld', 'measurable', 'dom_share', 'V', 'R', 'lgn', 'lp']
CON = ['a_dloc_I', 'a_dlogs_I', 'a_dlogs_D1', 'a_dlogs_LoG', 'a_dlognu_I', 'a_dlognu_D1', 'a_dlognu_LoG', 'a_lognu_ring_I', 'a_lognu_ring_D1',
       'a_dloc_shell_I', 'a_dlogs_shell_I', 'a_core_rim_I', 'abs_dloc', 'abs_shell']
_HG = ['lvr', 'occ', 'in_share', 'rel_thick', 'rel_depth', 'rel_depth_max', 'border', 'out_mm']
HOST = ['w_' + k for k in _HG] + ['top_' + k for k in _HG] + ['n_hosts', 'sp_max', 'sp_entropy', 'hg_lvox']
FEAT = ['n_mem', 'ltot'] + GEO + CON + HOST


def stage1_candidates():
    """candidate table of stage 1 (training scans): design, shape descriptors and the out-of-fold stage-1 score"""
    L = paths.ledger_dir(); d = pd.read_csv(os.path.join(L, 'graph_v3', 'design4_wa.csv'), low_memory=False)
    r = pd.read_csv(os.path.join(L, 'decision_s1', 'augment_d4', 'real.csv'), low_memory=False)
    if 'real' in set(r.source.astype(str)): r = r[r.source == 'real']
    c = pd.read_csv(os.path.join(L, 'decision_s1', 'clf_decide_lesion_noproto_nohost_noloc_cvscan__design4_wa', 'cands.csv'), low_memory=False)
    for x in (d, r, c): x['case'] = x.case.astype(str)
    k = ['ds', 'case', 'mode', 'cid']
    d = d.merge(r[k + ['elong', 'nsl', 'sph']].drop_duplicates(k), on=k, how='left').merge(c[k + ['p']].drop_duplicates(k), on=k, how='left')
    p = np.clip(pd.to_numeric(d.p, errors='coerce'), 1e-4, 1 - 1e-4); d['lp'] = np.log(p / (1 - p))
    d['lml'] = np.log(np.clip(d.ml, 1e-3, None)); d['lel'] = np.log(np.clip(d.elong, 1, 1e4)); d['lld'] = np.log(np.clip(d.ld_mm, 0.5, None))
    d['lnsl'] = np.log(np.clip(d.nsl, 1, None)); d['lthick'] = np.log(np.clip(d.thick_mm, 0.5, None)); d['lgn'] = np.log(np.clip(d.group_n, 1, None))
    d['group'] = d.group.astype(str)
    for c_ in GEO + CON:
        if c_ in d: d[c_] = pd.to_numeric(d[c_], errors='coerce')
    d['abs_dloc'] = d.a_dloc_I.abs(); d['abs_shell'] = d.a_dloc_shell_I.abs()
    return d


def host_rows(route='ID'):
    """geometry relative to the credible host set, one row per (scan, setting, group): output of s2q_hostgeo.py"""
    H = {}
    for f in sorted(glob.glob(os.path.join(paths.out_dir('credibility'), f'hostgeo_{route}.part*.jsonl'))):
        for l in open(f):
            r = json.loads(l)
            for x in r.get('rows', []): H[(r['scan'], x['setting'], str(x['group']))] = x
    return H


def group_targets(z, meta):
    """g_in, g_out of every accepted group of one prior-fit sample file (rows = sampled voxels with weights w).
    An expert-tumour voxel belongs to the group whose outline is nearest (signed distance), or to the group it lies inside."""
    t = np.asarray(z['t']) > 0; w = np.asarray(z['w'], float); ins = np.asarray(z['mL']) >= 0; near = np.argmin(np.asarray(z['sdL'], float), axis=1); out = []
    for j in range(int(meta['n_lesions'])):
        m = ins[:, j]; win = w[m].sum(); own = t & ((near == j) | m); tot = w[own].sum()
        out.append(dict(g_in=float((w[m] * t[m]).sum() / win) if win > 0 else np.nan, g_out=float(w[t & m].sum() / tot) if tot > 0 else np.nan, w_in=float(win), rows_in=int(m.sum())))
    return out


def group_features(m, h):
    """features of one accepted group: m = its stage-1 candidate rows (stage1_candidates), h = its host-relative row (host_rows) or {}"""
    top = m.sort_values('ml').iloc[-1]; r = dict(n_mem=len(m), ltot=float(np.log(max(m.ml.sum(), 1e-3))))
    r.update({k: (float(top[k]) if k in top and pd.notna(top[k]) else np.nan) for k in GEO + CON})
    r.update({k: (float(h[k]) if h.get(k) is not None else np.nan) for k in HOST if k != 'hg_lvox'}); r['hg_lvox'] = float(np.log(h['vox'])) if h.get('vox') else np.nan
    return r


def build_table(samples='g_samples2', route='ID', exclude=(), min_rows=10):
    """one row per accepted group of the training scans: targets and features"""
    d = stage1_candidates(); idx = {k: g for k, g in d.groupby(['ds', 'case', 'mode'])}; H = host_rows(route); ex = {tuple(e) for e in exclude}; rows = []
    for f in sorted(glob.glob(os.path.join(paths.out_dir(samples, 'samples'), '*.npz'))):
        ds, case, st = os.path.basename(f)[:-4].split('__')
        if (ds, case) in ex: continue
        g = idx.get((ds, case, st))
        if g is None: continue
        z = np.load(f, allow_pickle=True); meta = json.loads(str(z['meta'])); tg = group_targets(z, meta)
        for j, gid in enumerate(meta['groups']):
            m = g[g.group == str(gid)]
            if not len(m) or tg[j]['rows_in'] < min_rows: continue
            r = dict(ds=ds, case=case, setting=st, group=str(gid), site=EX.SITE_OF.get(ds), n_groups=int(meta['n_lesions']), **tg[j])
            r.update(group_features(m, H.get((f'{ds}/{case}', st, str(gid)), {}))); rows.append(r)
    return pd.DataFrame(rows)


def weights(T):
    """sites equal; scans (scan x outline version) equal within a site; groups equal within a scan"""
    f = T.ds + '/' + T.case + '|' + T.setting; ng = f.map(f.value_counts()); nf = T.site.map(T.assign(f=f).groupby('site').f.nunique())
    return (1.0 / (T.site.nunique() * nf * ng)).values


def trees():
    try: from sklearn.experimental import enable_hist_gradient_boosting  # noqa: F401  (needed by scikit-learn < 1.0, harmless later)
    except Exception: pass
    from sklearn.ensemble import HistGradientBoostingRegressor
    return HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_leaf_nodes=8, min_samples_leaf=40, l2_regularization=1.0)


def fit_mean(T, tg, w, rows=None):
    s = T[tg].notna().values if rows is None else (T[tg].notna().values & rows)
    m = trees(); m.fit(T[FEAT][s], np.clip(T[tg].values[s], 0.01, 0.99), sample_weight=w[s]); return m


def predict_mean(m, T):
    return np.clip(m.predict(T[FEAT]), *MU_CLIP)


def beta_logpdf(y, mu, phi):
    a = mu * phi; b = (1 - mu) * phi; return gammaln(phi) - gammaln(a) - gammaln(b) + (a - 1) * np.log(y) + (b - 1) * np.log(1 - y)


def fit_phi(y, mu, w):
    """one precision of the Beta by weighted maximum likelihood, given the means"""
    y = np.clip(y, 0.01, 0.99); return float(np.exp(minimize_scalar(lambda l: -np.sum(w * beta_logpdf(y, mu, np.exp(l))), bounds=(-1, 5), method='bounded').x))


def apply_offset(mu, b, scale='logit'):
    """the organ-level offset moves the mean on the logit scale (default) or on the scale of g"""
    mu = np.asarray(mu, float); return np.clip(expit(logit(mu) + b) if scale == 'logit' else mu + b, *MU_CLIP)


def site_offsets(y, mu, w, site, scale='logit'):
    """per site: the offset b for which the weighted mean of the shifted predictions equals the weighted mean of the actual values, and its standard error"""
    out = {}
    for s in sorted(set(site)):
        k = site == s; ww = w[k] / w[k].sum(); m = mu[k]; target = float((ww * y[k]).sum())
        if scale == 'logit':
            lo, hi = -8.0, 8.0
            for _ in range(50):
                mid = 0.5 * (lo + hi)
                if (ww * expit(logit(m) + mid)).sum() < target: lo = mid
                else: hi = mid
            b = 0.5 * (lo + hi); ms = expit(logit(m) + b); se = float(np.sqrt((ww ** 2 * (y[k] - ms) ** 2).sum()) / max((ww * ms * (1 - ms)).sum(), 1e-6))
        else:
            b = target - float((ww * m).sum()); se = float(np.sqrt((ww ** 2 * (y[k] - m - b) ** 2).sum()))
        out[s] = (float(b), se)
    return out


def fit_tau(off):
    """SD of the organ-level offset across sites, sampling variance removed (never below 0)"""
    b = np.array([v[0] for v in off.values()]); se = np.array([v[1] for v in off.values()]); return float(np.sqrt(max(np.mean(b ** 2) - np.mean(se ** 2), 0.0)))


def offsets(tau, n=7):
    """nodes and weights for b_o ~ N(0, tau^2); a single node 0 when tau = 0 (route ID)"""
    if not tau: return np.zeros(1), np.ones(1)
    x, w = np.polynomial.hermite_e.hermegauss(n); return tau * x, w / w.sum()


def mixture(mu, phi, tau=0.0, scale='logit'):
    b, wb = offsets(tau); m = apply_offset(np.asarray(mu, float)[..., None], b, scale); return m * phi, (1 - m) * phi, wb


def logpdf(y, mu, phi, tau=0.0, scale='logit'):
    a, b, wb = mixture(mu, phi, tau, scale); y = np.clip(np.asarray(y, float), 0.01, 0.99)[..., None]
    return np.log(np.sum(wb * np.exp(gammaln(a + b) - gammaln(a) - gammaln(b) + (a - 1) * np.log(y) + (b - 1) * np.log(1 - y)), axis=-1))


def quantile(p, mu, phi, tau=0.0, scale='logit', grid=np.linspace(0.0005, 0.9995, 2000)):
    """quantiles of q(g): Beta mixed over the organ-level offset"""
    a, b, wb = mixture(np.atleast_1d(mu), phi, tau, scale); cdf = np.sum(wb[None, None, :] * Beta.cdf(grid[None, :, None], a[:, None, :], b[:, None, :]), axis=-1)
    return np.array([[grid[min(np.searchsorted(c, q), len(grid) - 1)] for q in np.atleast_1d(p)] for c in cdf])


def nodes(mu, phi, tau=0.0, scale='logit', lo=0.02, hi=0.98):
    """values and weights of g for the integration: Beta quantile nodes for every offset node"""
    a, b, wb = mixture(float(mu), phi, tau, scale); v = np.clip(Beta.ppf(Q_NODES[None, :], a[:, None], b[:, None]), lo, hi)
    return v.ravel(), np.repeat(wb / len(Q_NODES), len(Q_NODES))


def shift_inside(p, inside, w, g_in):
    """pi~: one constant on the logit scale inside the outline so that the weighted mean inside equals g_in; outside unchanged"""
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6); q = p.copy()
    if not inside.any(): return q
    lp = logit(p[inside]); ww = w[inside] / w[inside].sum(); lo, hi = -12.0, 12.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if (ww * expit(lp + mid)).sum() < g_in: lo = mid
        else: hi = mid
    q[inside] = expit(lp + 0.5 * (lo + hi)); return q


def latent_mean(p):
    """mean of the tumour latent a_v for which the predicted expert-label probability is p"""
    return KT * ndtri(np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6))



def field_fit():
    """sigma_zeta and ell of the residual field (knowledge_base/stage2/stage2_field_fit.json, fitted by s2v_field_fit2.py)"""
    f = json.load(open(paths.param_path('stage2_field_fit.json'))); return float(f['sigma_zeta']), float(f['ell_mm'])

# ---------------------------------------------------------------------------------------------------------------- use on a window
def rho_group(p_cal):
    """s_L = P(g_in > 0), the weight of the Beta part of q(g_in): the calibrated stage-1 probability of the group (its largest member probability)"""
    return float(np.max(np.asarray(p_cal, float)))


def expect_shift(pi, inside, vals, wts):
    """E[pi~] over the nodes of g_in (pi~ of shift_inside, voxels equal)"""
    one = np.ones(len(pi)); out = np.zeros(len(pi))
    for v, w in zip(vals, wts): out += w * shift_inside(pi, inside, one, v)
    return out


def noisy_or(ps):
    om = np.ones(len(ps[0]))
    for p in ps: om *= 1.0 - np.asarray(p, float)
    return 1.0 - om


def draw_g(mu, phi, tau, rng, k, scale='logit', lo=0.02, hi=0.98):
    """k draws of g from the Beta mixed over the organ-level offset"""
    b = tau * rng.standard_normal(k) if tau else np.zeros(k); m = apply_offset(mu, b, scale); return np.clip(rng.beta(m * phi, (1 - m) * phi), lo, hi)


class Model:
    """fitted credibility model (s2c_cred_fit.py --final). params(X, route, site) -> {target: (mu, phi, tau)} for the rows of X.
    Route ID: model of all sites, b_o = 0. Route OOD: b_o integrated; for a site of the training set (held-out evaluation) the model, the
    precision and tau fitted without that site are used."""
    def __init__(self, path=None):
        import joblib
        fz = paths.frozen_dir()          # a frozen version is read from its folder and checked against its manifest (frozen.verify)
        f = path or os.environ.get('PANCIA_CRED_MODEL') or (os.path.join(fz, 'cred_model.joblib') if fz else os.path.join(paths.out_dir('credibility'), 'cred_model.joblib'))          # the pickle is tied to the machine that fitted it
        try: J = joblib.load(f)
        except Exception as ex:          # the pickled trees are tied to the numpy / scikit-learn of the machine that fitted them
            raise RuntimeError(f'{f} cannot be read here ({type(ex).__name__}: {ex}); ' + ('a frozen model is read on the machine that froze it' if fz else 'fit it on this machine: python s2c_cred_fit.py --final')) from ex
        self.models, self.loso, self.fit = J['models'], J.get('loso', {}), J['fit']
        self.folds, self.fold_of = J.get('folds', {}), J.get('fold_of', {})

    def params(self, X, route='ID', site=None, scan=None):
        """scan ('<ds>/<case>'): a training scan is predicted on route ID by the fold model that did not see it"""
        out = {}
        for tg in TARGETS:
            f = self.fit['targets'][tg]
            if route == 'ID': m, phi, tau = (self.folds[tg][self.fold_of[scan]] if scan in self.fold_of else self.models[tg]), f['phi_id'], 0.0
            elif site in self.loso.get(tg, {}): l = self.loso[tg][site]; m, phi, tau = l['model'], l['phi'], l['tau']
            else: m, phi, tau = self.models[tg], f['phi_ood'], f['tau']
            out[tg] = (predict_mean(m, X), float(phi), float(tau))
        return out
