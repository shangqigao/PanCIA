"""Quick experiment (29 Nov 2026, user request): can a non-linear classifier on the features ALREADY computed separate true from
false agent candidates better than elongation alone, and does it generalise across sites and agent modes? DESIGN SET ONLY
(v1 + v2 jobs); jobs_v3.csv never read. Exploratory: nothing here is frozen.

Rows: real candidates of the design tumour scans, in scope, strict truth T / F (P excluded), three modes pooled; tumour-free design
scans are only scored (evaluation reference, never trained on).
Features (graph building facts; no site, no organ name, no agent / mode, no role, no truth-derived column):
  geometry: log10 ml, log10 elongation (e2), sphericity, thickness (mm and / largest spacing), slices spanned / and x spacing,
            RECIST longest diameter (log10), measurable; acquisition: largest spacing, CT / MR;
  location: dominant region (one-hot) and its share, host category (one-hot), V / W / R, member (one-hot), O1 enclosure / contact;
  fragment group: members, group total ml (log10), group max longest diameter.
  Size features are allowed (user, 29 Nov) and reported as an ablation ('no size').
Model: sklearn HistGradientBoostingClassifier (default depth, 300 iterations, learning rate 0.05, L2 1.0), sample weights equal per
site and class. Validation:
  LOSO      : 9 folds, each site held out;
  LOSO+LOMO : fold = (site s, mode m): trained without site s AND without mode m's candidates, tested on site s, mode m.
Baseline: elongation logLR (LOSO, e2). Metrics: AUC per mode (pooled), mean within-site AUC, per site; tumour-free scans: score
distribution relative to tumour-scan false candidates; operating point = Youden J on the out-of-fold scores, and its spread across
folds (robustness). Group score = max member probability.
Output: ledger/decision_s1/clf_quick/{report.txt, oof.csv, importance.csv}. Usage: python s1_clf_quick.py"""
import os, sys, warnings
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from scipy.stats import rankdata
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..', '..')))
from pancia_kb.stage2 import paths   # noqa: E402

L = paths.ledger_dir(); OD = os.path.join(L, 'decision_s1', 'clf_quick')
SIZE = ['lml', 'lld', 'measurable', 'g_lml', 'g_ld', 'thick_mm', 'nsl_mm']
# 30 Nov (claude/stage1_final_feature_round_plan_2026-11-30.md): step-4g output to read (env S1_GRAPH; default design_r.csv) and the
# new graph features of the --wa run (explanation quantities, appearance relative to the host ring); absent columns are skipped.
GRAPH = os.environ.get('S1_GRAPH', 'design_r.csv')
WFEAT = ['v_ratio', 'r_protr', 'r_rim']
AFEAT = ['a_dloc_I', 'a_dlogs_I', 'a_dlogs_D1', 'a_dlogs_LoG', 'a_dlognu_I', 'a_dlognu_D1', 'a_dlognu_LoG', 'a_lognu_ring_I',
         'a_lognu_ring_D1', 'a_dloc_shell_I', 'a_dlogs_shell_I', 'a_core_rim_I']
NEWF = WFEAT + AFEAT
# 1 Dec 2026 (user, VT false-group audit): the tumour-free reference is read from the cohort file at build time, so a correction of the
# cohort file applies to every design and v3 analysis without touching the step-4g outputs or the jobs files. Scans marked tumour-free
# in the 4g output whose cohort status is no longer 'negative' (3 NSCLC-Radiomics scans with an empty label -> 'unannotated'; the
# duplicate Prostate158 image 071_t2 -> 'duplicate') are dropped: they are neither labelled tumour scans nor tumour-free.
TF_COHORT = os.path.join(os.path.dirname(L), 'cohort', 'r2seg_tumour_free.csv')


def tf_negative():
    t = pd.read_csv(TF_COHORT, dtype={'case': str}); t = t[t.status == 'negative']
    return set(zip(t.ds, t.case))


def auc(y, s):
    y = np.asarray(y); s = np.asarray(s, float); n1 = y.sum(); n0 = len(y) - n1
    if n1 < 5 or n0 < 5: return np.nan
    r = rankdata(s); return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


AUG = os.environ.get('S1_AUG', 'augment_e2j')                          # 2 Dec: candidate-feature folder (v4 extension: augment_d4)


def build(graph=None, aug=None):
    """graph: step-4g csv (default GRAPH); aug: augmentation folder with real.csv / real_tf.csv (1 Dec: both overridable for extra samples)"""
    aug = aug or AUG
    d = pd.read_csv(os.path.join(L, 'graph_v3', graph or GRAPH), low_memory=False); d = d[d.note.isna() | (d.note == '')].copy()
    f = pd.concat([pd.read_csv(os.path.join(L, 'decision_s1', aug, x), low_memory=False) for x in ('real.csv', 'real_tf.csv')
                   if os.path.exists(os.path.join(L, 'decision_s1', aug, x))])
    f = f[f.note.isna() | (f.note == '')]
    e = pd.read_csv(os.path.join(L, 'decision_s1', 'elong_lr_e2j', 'candidates.csv'), low_memory=False)
    for x in (d, f, e): x['case'] = x.case.astype(str); x['cid'] = x.cid.astype(int)
    k = ['ds', 'case', 'mode', 'cid']
    d = d.merge(f[k + ['elong', 'sph', 'nsl', 'maxsp']], on=k, how='left').merge(e[k + ['llr']], on=k, how='left')
    for c in ('in_scope', 'tumour_free', 'measurable', 'V', 'W', 'R'): d[c] = d[c].astype(str) == 'True'
    neg = tf_negative(); drop = d.tumour_free & ~pd.Series([(a, b) in neg for a, b in zip(d.ds, d.case)], index=d.index)
    d = d[~drop].copy()                                               # 1 Dec 2026: tumour-free reference from the cohort file (see TF_COHORT)
    d['lml'] = np.log10(d.ml); d['lel'] = np.log10(d.elong.clip(lower=1)); d['lld'] = np.log10(d.ld_mm.clip(lower=0.1))
    d['thk_rel'] = d.thick_mm / d.maxsp; d['nsl_mm'] = d.nsl * d.maxsp; d['ct'] = (d['mod'] == 'CT').astype(int)
    gk = ['ds', 'case', 'mode', 'group']
    d['g_lml'] = np.log10(d.groupby(gk).ml.transform('sum')); d['g_ld'] = d.groupby(gk).ld_mm.transform('max')
    X = d[['lml', 'lel', 'sph', 'thick_mm', 'thk_rel', 'nsl', 'nsl_mm', 'lld', 'measurable', 'maxsp', 'ct', 'dom_share', 'V', 'W', 'R',
           'group_n', 'g_lml', 'g_ld']].astype(float).copy()
    X['bord_encl'] = d.bord_encl.fillna(-1); X['bord_cont'] = d.bord_cont.fillna(-1)
    for col, vals in (('dom', d.dom.unique()), ('host_cat', d.host_cat.fillna('none').unique()), ('member', d.member.unique())):
        for v in vals: X[f'{col}={v}'] = (d[col].fillna('none') == v).astype(float)
    for c in NEWF:                                                     # NaN kept (HistGradientBoosting handles missing values)
        if c in d: X[c] = pd.to_numeric(d[c], errors='coerce')
    return d.reset_index(drop=True), X.reset_index(drop=True)


# 1 Dec 2026 (user): imbalance diagnostic. S1_WEIGHTS=mode additionally gives the agent settings (modes) equal weight within each
# site and class (VT has ~800 training rows vs ~2,200 for BP and BP+VT). Default (unset): sites equal within class, rows equal within
# a site (the adopted weighting). Diagnostic only; nothing adopted from it (claude/mode_weight_diagnostic_plan_2026-12-01.md).
WEIGHTS = os.environ.get('S1_WEIGHTS', '')


def weights(d):
    w = np.zeros(len(d)); y = (d.lab == 'T').to_numpy(); s = d.site.to_numpy(); md = d['mode'].to_numpy()
    for c in (True, False):
        ss = np.unique(s[y == c])
        for q in ss:
            m = (y == c) & (s == q)
            if WEIGHTS == 'mode':
                ms = np.unique(md[m])
                for k in ms:
                    mk = m & (md == k); w[mk] = 1.0 / (mk.sum() * len(ms) * len(ss))
            else:
                w[m] = 1.0 / (m.sum() * len(ss))
    return w * len(d) / w.sum()


def model():
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, l2_regularization=1.0, random_state=0)


def run(d, X, cols, tag):
    tr_all = (~d.tumour_free) & d.in_scope & d.lab.isin(['T', 'F'])
    oof = pd.Series(np.nan, index=d.index); oof_lomo = pd.Series(np.nan, index=d.index); ops = []
    for s in sorted(d[tr_all].site.unique()):
        tr = tr_all & (d.site != s); te = d.site == s
        m = model().fit(X.loc[tr, cols], (d.lab[tr] == 'T').astype(int), sample_weight=weights(d[tr]))
        oof[te] = m.predict_proba(X.loc[te, cols])[:, 1]
        for mode in ('BP', 'VT', 'BP+VT'):
            tr2 = tr & (d['mode'] != mode); te2 = te & (d['mode'] == mode)
            if te2.sum() == 0: continue
            m2 = model().fit(X.loc[tr2, cols], (d.lab[tr2] == 'T').astype(int), sample_weight=weights(d[tr2]))
            oof_lomo[te2] = m2.predict_proba(X.loc[te2, cols])[:, 1]
    return oof, oof_lomo


def report(d, sc, name):
    x = d[(~d.tumour_free) & d.in_scope & d.lab.isin(['T', 'F'])].copy(); x['y'] = (x.lab == 'T').astype(int); x['s'] = sc[x.index]
    rows = []
    for mode, g in x.groupby('mode'):
        ws = [auc(h.y, h.s) for _, h in g.groupby('site')]
        rows.append(dict(score=name, mode=mode, auc_pooled=round(auc(g.y, g.s), 3), auc_within_site=round(np.nanmean(ws), 3),
                         worst_site=round(np.nanmin(ws), 3)))
    return rows, x


def youden(y, s):
    o = np.argsort(-s); ys = np.asarray(y)[o]; ss = np.asarray(s)[o]
    tp = np.cumsum(ys) / ys.sum(); fp = np.cumsum(1 - ys) / (len(ys) - ys.sum()); j = tp - fp; k = int(np.argmax(j))
    return float(ss[k]), float(j[k])


def main():
    os.makedirs(OD, exist_ok=True)
    d, X = build(); out = []
    cols_all = list(X.columns); cols_nosize = [c for c in cols_all if c not in SIZE]
    out.append(f'rows {len(d)}; training rows (in scope, tumour scans, T/F, 3 modes): {((~d.tumour_free) & d.in_scope & d.lab.isin(["T","F"])).sum()}; features {len(cols_all)}')
    res = {}
    for tag, cols in (('clf_all', cols_all), ('clf_nosize', cols_nosize)):
        oof, lomo = run(d, X, cols, tag); res[tag] = oof; res[tag + '_lomo'] = lomo
        d[tag] = oof; d[tag + '_lomo'] = lomo
    rows = []
    for name in ('llr', 'clf_all', 'clf_all_lomo', 'clf_nosize', 'clf_nosize_lomo'):
        sc = d[name] if name != 'llr' else d.llr
        r, _ = report(d, sc, name); rows += r
    R = pd.DataFrame(rows); out += ['\nAUC (in scope, tumour scans; LOSO; _lomo = also without the tested mode):', R.to_string(index=False)]
    # per site, clf_all vs llr
    x = d[(~d.tumour_free) & d.in_scope & d.lab.isin(['T', 'F'])].copy(); x['y'] = (x.lab == 'T').astype(int)
    ps = []
    for (mode, site), g in x.groupby(['mode', 'site']):
        ps.append(dict(mode=mode, site=site, nT=int(g.y.sum()), nF=int((1 - g.y).sum()), llr=round(auc(g.y, g.llr), 3),
                       clf_all=round(auc(g.y, g.clf_all), 3), clf_all_lomo=round(auc(g.y, g.clf_all_lomo), 3), clf_nosize=round(auc(g.y, g.clf_nosize), 3)))
    out += ['\nPer site:', pd.DataFrame(ps).to_string(index=False)]
    # operating point (Youden, pooled out-of-fold) and its spread across held-out sites
    for name in ('clf_all', 'clf_nosize'):
        thr, j = youden(x.y, x[name]); per = []
        for s, g in x.groupby('site'):
            if g.y.sum() >= 5 and (1 - g.y).sum() >= 5: per.append(youden(g.y, g[name])[0])
        tf = d[d.tumour_free]
        out.append(f'\n{name}: Youden threshold {thr:.3f} (J {j:.2f}); per-site Youden thresholds: median {np.median(per):.2f}, IQR {np.quantile(per,.25):.2f}-{np.quantile(per,.75):.2f}')
        for mode, g in x.groupby('mode'):
            T, F = g[g.y == 1], g[g.y == 0]; t = tf[tf['mode'] == mode]
            out.append(f'  [{mode}] at {thr:.3f}: T above {(T[name] >= thr).mean()*100:.1f}% | F above {(F[name] >= thr).mean()*100:.1f}% | '
                       f'tumour-free candidates above per scan {(t[name] >= thr).sum()/139:.2f}, scans with any {t[t[name] >= thr][["ds","case"]].drop_duplicates().shape[0]}/139')
    # permutation importance on one full fit (descriptive)
    tr = (~d.tumour_free) & d.in_scope & d.lab.isin(['T', 'F'])
    m = model().fit(X.loc[tr, cols_all], (d.lab[tr] == 'T').astype(int), sample_weight=weights(d[tr]))
    pi = permutation_importance(m, X.loc[tr, cols_all], (d.lab[tr] == 'T').astype(int), n_repeats=3, random_state=0, scoring='roc_auc')
    imp = pd.Series(pi.importances_mean, index=cols_all).sort_values(ascending=False)
    imp.to_csv(os.path.join(OD, 'importance.csv')); out += ['\nPermutation importance (AUC drop, in-sample fit, top 15):', imp.head(15).round(4).to_string()]
    d[['ds', 'case', 'site', 'tumour_free', 'mode', 'cid', 'group', 'lab', 'in_scope', 'llr', 'clf_all', 'clf_all_lomo', 'clf_nosize', 'clf_nosize_lomo']].to_csv(os.path.join(OD, 'oof.csv'), index=False)
    txt = '\n'.join(out); print(txt); open(os.path.join(OD, 'report.txt'), 'w').write(txt)


if __name__ == '__main__':
    main()
