"""Classifier validation (29 Nov 2026, user: "verify thoroughly, adopt only if reliable"). DESIGN SET ONLY; jobs_v3.csv never read.
Builds on s1_clf_quick.py (same rows, features, model, site-equal weights; claude/clf_quick_results_2026-11-29.md).

Check 1 - dataset proxies: feature sets
  all      : the 45 quick-test features;
  nosize   : without log ml, RECIST diameter, measurable, group ml / diameter, thickness (mm), slices x spacing;
  noacq    : without acquisition-linked features: largest spacing, CT / MR, slices, slices x spacing, thickness / spacing;
  noacq_nosize : both removed.
  Proxy probe: how well each set predicts the SITE (macro one-vs-rest AUC, 5-fold by scan) - high = the set can carry dataset identity.
Check 2 - calibration and a robust operating point, with no information from the held-out site:
  outer LOSO (9 sites); inside each outer fold an inner leave-one-site-out over the 8 training sites gives out-of-fold scores, an
  isotonic map (site-equal weights) is fitted on them and applied to the held-out site; the fold's operating point = Youden J on the
  inner calibrated scores (training sites only). Reported per held-out site and mode: sensitivity / specificity at the fold's own
  threshold, the spread of thresholds across folds, J flatness (J at threshold +- 0.05), pooled vs within-site AUC after calibration.
  Mode generalisation: the same with each mode also left out of training (LOSO + LOMO), for the two best sets.
  Group / scan level at the fold threshold: a group is positive if its best member is; tumour scans with >= 1 positive true group;
  tumour scans whose true groups are all negative; tumour-free scans with any positive group (scored by the fold that left their
  site out; tumour-free scans are never trained on and never used to choose anything).
  Uncertainty: scan bootstrap (300) of the mean within-site AUC difference classifier - elongation logLR, per mode.
Output: ledger/decision_s1/clf_validate/{report.txt, oof_<set>.csv}. Usage: python s1_clf_validate.py [--sets all,nosize,noacq,noacq_nosize]"""
import os, sys, argparse, warnings, time
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.ensemble import HistGradientBoostingClassifier
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import s1_clf_quick as Q   # noqa: E402

OD = os.path.join(Q.L, 'decision_s1', 'clf_validate' + ('' if Q.GRAPH == 'design_r.csv' else '__' + Q.GRAPH[:-4]))   # 30 Nov: separate folder per 4g output
SIZE = ['lml', 'lld', 'measurable', 'g_lml', 'g_ld', 'thick_mm', 'nsl_mm']
ACQ = ['maxsp', 'ct', 'nsl', 'nsl_mm', 'thk_rel']
PROTO = ['maxsp', 'ct', 'nsl', 'thk_rel', 'W']   # acquisition protocol: spacing, modality, slice count, thickness in slices; W can fire on CT only


def sets(cols):
    new = [c for c in cols if c in Q.NEWF]; cols = [c for c in cols if c not in Q.NEWF]   # earlier sets never see the 30 Nov features
    base = [c for c in cols if c not in PROTO and not c.startswith(('host_cat=', 'dom=', 'member='))]
    out = _sets(cols)
    # 30 Nov final feature round (claude/stage1_final_feature_round_plan_2026-11-30.md): S0 + explanation quantities / appearance
    out.update(noloc_w=base + [c for c in new if c in Q.WFEAT], noloc_a=base + [c for c in new if c in Q.AFEAT],
               noloc_wa=base + [c for c in new if c in Q.WFEAT + Q.AFEAT], a_only=[c for c in new if c in Q.AFEAT])
    return out


def _sets(cols):
    return {'all': cols, 'nosize': [c for c in cols if c not in SIZE], 'noacq': [c for c in cols if c not in ACQ],
            'noacq_nosize': [c for c in cols if c not in SIZE + ACQ],
            # 29 Nov (user): protocol-only features are confounders / shortcuts; physical mm measurements are kept
            'noproto': [c for c in cols if c not in PROTO],
            'noproto_nosize_mm': [c for c in cols if c not in PROTO and (c not in SIZE or c in ('thick_mm', 'nsl_mm'))],
            # 29 Nov (bladder failure analysis): the host KB category lumps the urinary bladder with bowel ('hollow_organ'); trained
            # without bladder it penalises bladder tumours (median score 0.58 -> 0.87 without it) and acts as a site proxy
            'noproto_nohost': [c for c in cols if c not in PROTO and not c.startswith('host_cat=')],
            # 29 Nov (category coverage check): control without the discrete location one-hots (dominant region, member class);
            # their per-site T fractions differ (liver core 0.85 vs colon 0.10) and act as site intercepts under LOSO
            'noproto_nohost_noloc': [c for c in cols if c not in PROTO and not c.startswith(('host_cat=', 'dom=', 'member='))]}


def fit(X, y, w):
    return Q.model().fit(X, y, sample_weight=w)


def youden(y, s):
    o = np.argsort(-s); ys = np.asarray(y)[o]; ss = np.asarray(s)[o]
    tp = np.cumsum(ys) / max(ys.sum(), 1); fp = np.cumsum(1 - ys) / max(len(ys) - ys.sum(), 1); j = tp - fp; k = int(np.argmax(j))
    return float(ss[k]), float(j[k])


def jat(y, s, t):
    y = np.asarray(y); s = np.asarray(s); return float((s[y == 1] >= t).mean() - (s[y == 0] >= t).mean())


def outer(d, X, cols, tr_all, drop_mode=False):
    """returns calibrated out-of-fold scores (Series over all rows of held-out sites / modes) and fold thresholds"""
    cal = pd.Series(np.nan, index=d.index); raw = pd.Series(np.nan, index=d.index); thr = {}
    y_all = (d.lab == 'T').astype(int)
    modes = ('BP', 'VT', 'BP+VT') if drop_mode else (None,)
    for s in sorted(d[tr_all].site.unique()):
        for mo in modes:
            tr = tr_all & (d.site != s) & ((d['mode'] != mo) if mo else True)
            te = (d.site == s) & ((d['mode'] == mo) if mo else True)
            if te.sum() == 0: continue
            inner = pd.Series(np.nan, index=d.index)
            for s2 in sorted(d[tr].site.unique()):
                a = tr & (d.site != s2); b = tr & (d.site == s2)
                inner[b] = fit(X.loc[a, cols], y_all[a], Q.weights(d[a])).predict_proba(X.loc[b, cols])[:, 1]
            w = Q.weights(d[tr]); iso = IsotonicRegression(out_of_bounds='clip', y_min=0, y_max=1).fit(inner[tr], y_all[tr], sample_weight=w)
            m = fit(X.loc[tr, cols], y_all[tr], w)
            p = m.predict_proba(X.loc[te, cols])[:, 1]; raw[te] = p; cal[te] = iso.predict(p)
            t, _ = youden(y_all[tr].to_numpy(), iso.predict(inner[tr].to_numpy())); thr[(s, mo)] = t
    return cal, raw, thr


def evaluate(d, sc, thr, name, drop_mode=False):
    out = []; x = d[(~d.tumour_free) & d.in_scope & d.lab.isin(['T', 'F'])].copy(); x['y'] = (x.lab == 'T').astype(int); x['s'] = sc[x.index]
    x['t'] = [thr.get((si, mo if drop_mode else None), np.nan) for si, mo in zip(x.site, x['mode'])]
    rows = []
    for mode, g in x.groupby('mode'):
        ws = [Q.auc(h.y, h.s) for _, h in g.groupby('site')]
        sens = [(h[h.y == 1].s >= h[h.y == 1].t).mean() for _, h in g.groupby('site') if h.y.sum() >= 5]
        spec = [(h[h.y == 0].s < h[h.y == 0].t).mean() for _, h in g.groupby('site') if (1 - h.y).sum() >= 5]
        rows.append(dict(set=name, mode=mode, auc_pooled=round(Q.auc(g.y, g.s), 3), auc_within=round(np.nanmean(ws), 3), auc_worst=round(np.nanmin(ws), 3),
                         sens_med=round(np.median(sens), 2), sens_min=round(min(sens), 2), spec_med=round(np.median(spec), 2), spec_min=round(min(spec), 2)))
    ts = np.array([v for v in thr.values()])
    # flatness: J at fold threshold vs +-0.05, pooled over held-out sites
    fl = []
    for (si, mo), t in thr.items():
        h = x[(x.site == si) & ((x['mode'] == mo) if drop_mode else True)]
        if h.y.sum() >= 5 and (1 - h.y).sum() >= 5: fl.append((jat(h.y, h.s, t - .05), jat(h.y, h.s, t), jat(h.y, h.s, t + .05)))
    fl = np.array(fl)
    # group / scan level
    gk = ['ds', 'case', 'mode', 'group']
    dd = d.assign(s=sc, t=[thr.get((si, mo if drop_mode else None), np.nan) for si, mo in zip(d.site, d['mode'])])
    dd['gpos'] = dd.groupby(gk).s.transform('max') >= dd.t
    sl = []
    for mode, g in dd.groupby('mode'):
        T = g[(~g.tumour_free) & g.in_scope & (g.lab == 'T')]; tf = g[g.tumour_free]
        sc_ = T.groupby(['ds', 'case']).gpos.any()
        sl.append(dict(set=name, mode=mode, tumour_scans_with_pos_T=round(sc_.mean() * 100, 1), tumour_scans_all_T_neg=round((~sc_).mean() * 100, 1),
                       tf_pos_groups_per_scan=round(tf[tf.gpos].drop_duplicates(gk).shape[0] / 139, 2),
                       tf_scans_any_pos=int(tf[tf.gpos][['ds', 'case']].drop_duplicates().shape[0])))
    out += [pd.DataFrame(rows).to_string(index=False),
            f'  fold thresholds: median {np.median(ts):.3f}, IQR {np.quantile(ts, .25):.3f}-{np.quantile(ts, .75):.3f}, range {ts.min():.3f}-{ts.max():.3f}',
            f'  J flatness (median over held-out folds): J(t-0.05) {np.median(fl[:, 0]):.2f}, J(t) {np.median(fl[:, 1]):.2f}, J(t+0.05) {np.median(fl[:, 2]):.2f}' if len(fl) else '',
            '  group / scan level at the fold threshold:', pd.DataFrame(sl).to_string(index=False)]
    return out, rows


def boot(d, sc, ref, n=300, seed=0):
    x = d[(~d.tumour_free) & d.in_scope & d.lab.isin(['T', 'F'])].copy(); x['y'] = (x.lab == 'T').astype(int); x['a'] = sc[x.index]; x['b'] = ref[x.index]
    rng = np.random.default_rng(seed); res = {}
    for mode, g in x.groupby('mode'):
        scans = g[['ds', 'case']].drop_duplicates().to_numpy(); idx = {tuple(k): v.index.to_numpy() for k, v in g.groupby(['ds', 'case'])}
        diffs = []
        for _ in range(n):
            pick = scans[rng.integers(len(scans), size=len(scans))]
            h = g.loc[np.concatenate([idx[tuple(k)] for k in pick])]
            da = [Q.auc(q.y, q.a) - Q.auc(q.y, q.b) for _, q in h.groupby('site')]
            diffs.append(np.nanmean(da))
        res[mode] = (round(float(np.median(diffs)), 3), round(float(np.quantile(diffs, .025)), 3), round(float(np.quantile(diffs, .975)), 3))
    return res


def site_probe(d, X, cols):
    from sklearn.metrics import roc_auc_score
    x = d[(~d.tumour_free) & d.in_scope & d.lab.isin(['T', 'F'])]
    import zlib
    fold = (x.ds + '/' + x.case).map(lambda c: zlib.crc32(c.encode()) % 5); y = x.site.to_numpy(); p = np.zeros((len(x), len(np.unique(y)))); cl = np.unique(y)
    for k in range(5):
        tr, te = (fold != k).to_numpy(), (fold == k).to_numpy()
        m = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, random_state=0).fit(X.loc[x.index[tr], cols], y[tr])
        pp = m.predict_proba(X.loc[x.index[te], cols]); p[np.ix_(te, np.searchsorted(cl, m.classes_))] = pp
    return round(float(np.mean([roc_auc_score(y == c, p[:, i]) for i, c in enumerate(cl)])), 3)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--sets', default='all,nosize,noacq,noacq_nosize'); ap.add_argument('--lomo', default='')
    a = ap.parse_args(); os.makedirs(OD, exist_ok=True)
    d, X = Q.build(); S = sets(list(X.columns)); tr_all = (~d.tumour_free) & d.in_scope & d.lab.isin(['T', 'F'])
    rep = os.path.join(OD, 'report.txt'); log = open(rep, 'a')
    def say(t): print(t, flush=True); log.write(t + '\n'); log.flush()
    say(f'==== {time.strftime("%F %T")} sets {a.sets} lomo {a.lomo or "-"}')
    for name in a.sets.split(','):
        if not name: continue
        cols = S[name]; t0 = time.time()
        say(f'\n### set {name}: {len(cols)} features; site probe (macro AUC predicting the site) {site_probe(d, X, cols)}')
        cal, raw, thr = outer(d, X, cols, tr_all)
        txt, _ = evaluate(d, cal, thr, name); say('\n'.join(txt))
        say(f'  raw (uncalibrated) pooled AUC per mode: ' + str({m: round(Q.auc((g.lab == "T").astype(int), raw[g.index]), 3) for m, g in d[tr_all].groupby("mode")}))
        say(f'  bootstrap mean within-site AUC gain vs elongation logLR (median, 95% CI): {boot(d, cal, d.llr)}  [{time.time() - t0:.0f}s]')
        pd.DataFrame(dict(cal=cal, raw=raw)).join(d[['ds', 'case', 'site', 'tumour_free', 'mode', 'cid', 'group', 'lab', 'in_scope']]).to_csv(os.path.join(OD, f'oof_{name}.csv'), index=False)
    for name in a.lomo.split(','):
        if not name: continue
        cols = S[name]; t0 = time.time()
        cal, raw, thr = outer(d, X, cols, tr_all, drop_mode=True)
        txt, _ = evaluate(d, cal, thr, name + ' (LOSO+LOMO)', drop_mode=True); say(f'\n### {name}, LOSO + leave-one-mode-out\n' + '\n'.join(txt) + f'  [{time.time() - t0:.0f}s]')
        pd.DataFrame(dict(cal=cal, raw=raw)).join(d[['ds', 'case', 'site', 'tumour_free', 'mode', 'cid', 'group', 'lab', 'in_scope']]).to_csv(os.path.join(OD, f'oof_{name}_lomo.csv'), index=False)
    log.close()


if __name__ == '__main__':
    main()
