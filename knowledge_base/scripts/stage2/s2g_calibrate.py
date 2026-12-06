"""S1 of claude/stage2_interface_g_plan_2026-12-05.md (approved 5 Dec 2026): calibration of the frozen S0+ member scores for the stage-2
spatial input q (definitions: claude/stage2_model_review_for_new_stage1_2026-12-03.md, "DECIDED: q"). CSV only; no model is fit or
applied; the tumour-free reference is never used.
Population: members (candidates) of fragment groups ACCEPTED IN DETECTION MODE, in tumour scans, in scope, strict truth T or F (P excluded),
from the nested out-of-fold runs of S0+ (noproto_nohost_noloc) on the training set (design4_wa):
  ID  = 5-fold by patient (clf_decide_lesion_noproto_nohost_noloc_cvscan__design4_wa), acceptance by the fold thresholds
  OOD = leave-one-site-out   (clf_decide_lesion_noproto_nohost_noloc__design4_wa)
Curve: isotonic regression of 1[T] on the raw member score p, sites equal (weight 1 / (n_sites x n_rows of the site)), the three agent
settings pooled (one curve; user 3 Dec). Stored as breakpoints (x, y); apply by linear interpolation, clipped at the ends.
Also curves without each site (<set>_loso.json: {site: curve}), used only by the stage-2 validation (S7), never deployed.
q (stage 2) = p~_c / max over the group's members of p~ (normalised within the group); reported here for multi-member groups.
Outputs: decision_s1/frozen/calibration/{ID,OOD}.json, {ID,OOD}_loso.json, report.txt
Usage: python s2g_calibrate.py"""
import os, sys, json, hashlib, time
import numpy as np, pandas as pd
from sklearn.isotonic import IsotonicRegression
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'stage1'))
import s1_clf_quick as Q   # noqa: E402  (ledger path only)
LD = os.path.join(Q.L, 'decision_s1'); OD = os.path.join(LD, 'frozen', 'calibration')
RUNS = {'ID': 'clf_decide_lesion_noproto_nohost_noloc_cvscan__design4_wa', 'OOD': 'clf_decide_lesion_noproto_nohost_noloc__design4_wa'}
K = ['ds', 'case', 'mode', 'cid']


def md5(p):
    h = hashlib.md5()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''): h.update(b)
    return h.hexdigest()


def population(run, scope):
    D = os.path.join(LD, run)
    c = pd.read_csv(os.path.join(D, 'cands.csv'), low_memory=False); g = pd.read_csv(os.path.join(D, 'groups.csv'), low_memory=False)
    for x in (c, g): x['case'] = x.case.astype(str); x['group'] = x.group.astype(str)
    g = g[(g.tumour_free.astype(str) != 'True') & (g.dec_det == 'accepted')][['ds', 'case', 'mode', 'group']]
    m = c.merge(g, on=['ds', 'case', 'mode', 'group']).merge(scope, on=K, how='left')
    assert m.in_scope.notna().all(), 'members without a 4g row'
    return m, c, g


def weights(site):
    n = site.map(site.value_counts()); return (1.0 / (site.nunique() * n)).to_numpy()


def fit(x):
    iso = IsotonicRegression(out_of_bounds='clip', y_min=0.0, y_max=1.0).fit(x.p.to_numpy(), (x.lab == 'T').astype(float).to_numpy(),
                                                                             sample_weight=weights(x.site))
    return dict(x=[float(v) for v in iso.X_thresholds_], y=[float(v) for v in iso.y_thresholds_])


def apply(curve, p):
    return np.interp(np.asarray(p, float), curve['x'], curve['y'])


def main():
    os.makedirs(OD, exist_ok=True); out = [f'S2g q calibration, {time.strftime("%Y-%m-%d %H:%M")}']
    sc = pd.read_csv(os.path.join(Q.L, 'graph_v3', 'design4_wa.csv'), usecols=K + ['in_scope'], low_memory=False)
    sc['case'] = sc.case.astype(str); sc = sc.drop_duplicates(K)
    for name, run in RUNS.items():
        m, c, g = population(run, sc)
        x = m[m.in_scope.astype(bool) & m.lab.isin(['T', 'F'])].copy()
        cur = fit(x); json.dump(dict(curve=cur, run=run, n=len(x), sites=sorted(x.site.unique()),
                                     inputs_md5={f: md5(os.path.join(LD, run, f)) for f in ('cands.csv', 'groups.csv')},
                                     rule='isotonic, sites equal, settings pooled, members of detection-accepted groups'),
                                open(os.path.join(OD, f'{name}.json'), 'w'), indent=1)
        loso = {s: fit(x[x.site != s]) for s in sorted(x.site.unique())}
        json.dump(loso, open(os.path.join(OD, f'{name}_loso.json'), 'w'))
        x['pc'] = apply(cur, x.p)
        out.append(f'\n== {name} ({run}) ==\naccepted groups (tumour scans) {len(g)}; members {len(m)}; calibration rows (in scope, T/F) {len(x)} '
                   f'(T {int((x.lab == "T").sum())}); excluded: out of scope {int((~m.in_scope.astype(bool)).sum())}, P {int((m.lab == "P").sum())}')
        out.append(f'curve: {len(cur["x"])} breakpoints; p~ range {min(cur["y"]):.3f}-{max(cur["y"]):.3f}')
        rel = x.groupby('site').apply(lambda h: pd.Series({'n': len(h), 'true_share': round((h.lab == 'T').mean(), 3),
                                                          'mean_p_raw': round(h.p.mean(), 3), 'mean_p_cal': round(h.pc.mean(), 3)}), include_groups=False)
        out.append('reliability by site (in-sample curve):\n' + rel.to_string())
        bins = pd.cut(x.pc, [0, .1, .3, .5, .7, .9, 1.0001], include_lowest=True)
        out.append('calibrated bins (pooled; observed true share):\n' + x.groupby(bins, observed=True).agg(n=('lab', 'size'), obs=('lab', lambda s: round((s == 'T').mean(), 3))).to_string())
        # normalised q in multi-member groups (all members of accepted groups, the stage-2 input)
        m['pc'] = apply(cur, m.p); mx = m.groupby(['ds', 'case', 'mode', 'group']).pc.transform('max'); m['q'] = m.pc / mx.where(mx > 0, 1)
        mm = m[m.groupby(['ds', 'case', 'mode', 'group']).cid.transform('size') > 1]
        out.append(f'members in multi-member accepted groups: {len(mm)} of {len(m)}; normalised q of the non-maximal members: '
                   + str(mm[mm.q < 1].q.describe().round(3).to_dict()))
        out.append('normalised q by truth (non-maximal members): ' + str(mm[mm.q < 1].groupby('lab').q.median().round(3).to_dict()))
    open(os.path.join(OD, 'report.txt'), 'w').write('\n'.join(out)); print('\n'.join(out))


if __name__ == '__main__':
    main()
