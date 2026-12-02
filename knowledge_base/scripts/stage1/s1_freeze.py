"""Phase A1 (claude/stage1_freeze_and_v3_plan_2026-12-01.md; approved by the user 1 Dec 2026): freeze the two stage-1 versions.
DESIGN SET ONLY; jobs_v3.csv is not read.
  S0 = noproto_nohost_noloc (15 features: geometry + graph), SA = noloc_a (S0 + 12 appearance features relative to the host).
Model per version: HistGradientBoosting as adopted (s1_clf_quick.model), trained ONCE on all in-scope true / false candidates of
the 340 design tumour scans (three agent settings pooled; sites equal within class: s1_clf_quick.weights, default weighting).
Two threshold sets per version, from the stored out-of-fold scores of the nested runs (no refit; sites equal; alpha = 0.05), with
the definitions of s1_clf_decide_lesion.run:
  ID  (seen cancer types)   : 5-fold-by-scan out-of-fold scores  clf_decide_lesion_<set>_cvscan__design_wa/
  OOD (unseen cancer types) : leave-one-site-out out-of-fold scores clf_decide_lesion_<set>__design_wa/
  t_det = alpha-quantile of the scores of decidable expert lesions (lesion score = largest S_elig of the groups reaching it);
  t_scr = (1 - alpha)-quantile of the scores S of false groups (tumour scans, not all members explained).
Checks: thresholds vs the median fold thresholds of the nested runs; the saved model reloaded gives identical probabilities.
Output: ledger/decision_s1/frozen/<S0|SA>/{model.joblib, features.json, thresholds.json, training_counts.csv, manifest.json}
Usage: S1_GRAPH=design_wa.csv python s1_freeze.py
2 Dec 2026 (user: adopt the v4 extension): S1_FREEZE_TAG=2 freezes S0-2 / SA-2 on the extended design set (v1 + v2 + v4, 838 scans;
graph_v3/design4_wa.csv, augment_d4, lesions_d4); thresholds from the nested runs ..._design4_wa (5-fold grouped by patient; LOSO).
Usage: S1_FREEZE_TAG=2 S1_GRAPH=design4_wa.csv S1_AUG=augment_d4 S1_LESIONS=lesions_d4 python s1_freeze.py
An existing frozen version is never overwritten (the script stops)."""
import os, sys, json, hashlib, time, warnings
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, joblib, sklearn
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import s1_clf_quick as Q, s1_clf_validate as V, s1_clf_decide as CD   # noqa: E402

TAG = os.environ.get('S1_FREEZE_TAG', '')
CFG = {'': dict(graph='design_wa.csv', aug='augment_e2j', lesions='lesions', suffix='design_wa'),
       '2': dict(graph='design4_wa.csv', aug='augment_d4', lesions='lesions_d4', suffix='design4_wa')}[TAG]
VERSIONS = {('S0' + (f'-{TAG}' if TAG else '')): 'noproto_nohost_noloc', ('SA' + (f'-{TAG}' if TAG else '')): 'noloc_a'}
LD = os.path.join(Q.L, 'decision_s1'); FZ = os.path.join(LD, 'frozen')
CODE = ['s1_clf_quick.py', 's1_clf_validate.py', 's1_clf_decide.py', 's1_clf_decide_lesion.py', 's1_freeze.py', 's1_apply_frozen.py']


def md5(p):
    h = hashlib.md5()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''): h.update(b)
    return h.hexdigest()


def oof_thresholds(folder):
    """t_det, t_scr from the stored out-of-fold decisions of one nested run (all folds pooled, sites equal)"""
    D = os.path.join(LD, folder)
    l = pd.read_csv(os.path.join(D, 'lesions.csv'), low_memory=False); g = pd.read_csv(os.path.join(D, 'groups.csv'), low_memory=False)
    l['decidable'] = l.decidable.astype(str) == 'True'; g['all_expl'] = g.all_expl.astype(str) == 'True'
    li = l[l.decidable]; F = g[(g.truth == 'F') & ~g.all_expl]
    t_det = CD.wq(li.acc_score.to_numpy(), (1.0 / li.groupby('site').site.transform('size')).to_numpy(), CD.ALPHA)
    t_scr = CD.wq(F.S.to_numpy(), (1.0 / F.groupby('site').site.transform('size')).to_numpy(), 1 - CD.ALPHA)
    folds = g[['t_det', 't_scr']].drop_duplicates()
    return dict(t_det=round(t_det, 6), t_scr=round(t_scr, 6), n_decidable_lesions=int(len(li)), n_false_groups=int(len(F)),
                fold_median_t_det=round(float(folds.t_det.median()), 4), fold_median_t_scr=round(float(folds.t_scr.median()), 4),
                source=folder, groups_md5=md5(os.path.join(D, 'groups.csv')), lesions_md5=md5(os.path.join(D, 'lesions.csv')))


def main():
    assert Q.GRAPH == CFG['graph'] and Q.AUG == CFG['aug'], f'run with S1_GRAPH={CFG["graph"]} S1_AUG={CFG["aug"]}'
    assert os.environ.get('S1_LESIONS', 'lesions') == CFG['lesions'], f'run with S1_LESIONS={CFG["lesions"]}'
    assert not Q.WEIGHTS, 'S1_WEIGHTS must be unset (adopted weighting)'
    for ver in VERSIONS:
        assert not os.path.exists(os.path.join(FZ, ver, 'model.joblib')), f'frozen/{ver} exists: never overwritten'
    d, X = Q.build(); S = V.sets(list(X.columns))
    les = pd.read_csv(os.path.join(LD, CFG['lesions'], 'lesions.csv'), low_memory=False); les = les[les.note.isna() | (les.note == '')]
    scans = set(zip(les.ds, les.case.astype(str)))
    tr = (~d.tumour_free) & d.in_scope & d.lab.isin(['T', 'F']) & pd.Series([(u, v) in scans for u, v in zip(d.ds, d.case)], index=d.index)
    y = (d.lab == 'T').astype(int)
    print(f'training rows {int(tr.sum())} (true {int(y[tr].sum())}) from {d[tr][["ds", "case"]].drop_duplicates().shape[0]} tumour scans', flush=True)
    for ver, name in VERSIONS.items():
        od = os.path.join(FZ, ver); os.makedirs(od, exist_ok=True); cols = list(S[name])
        m = Q.model().fit(X.loc[tr, cols], y[tr], sample_weight=Q.weights(d[tr]))
        joblib.dump(m, os.path.join(od, 'model.joblib'))
        p1 = m.predict_proba(X.loc[tr, cols])[:, 1]; p2 = joblib.load(os.path.join(od, 'model.joblib')).predict_proba(X.loc[tr, cols])[:, 1]
        assert np.array_equal(p1, p2), 'reloaded model differs'
        json.dump(cols, open(os.path.join(od, 'features.json'), 'w'), indent=1)
        thr = dict(alpha=CD.ALPHA, ID=oof_thresholds(f'clf_decide_lesion_{name}_cvscan__{CFG["suffix"]}'),
                   OOD=oof_thresholds(f'clf_decide_lesion_{name}__{CFG["suffix"]}'),
                   rule=('decision(g): rejected if every member is explained or S < t_det; accepted if S_elig >= t (t = t_det in '
                         'detection mode, max(t_det, t_scr) in screening mode); uncertain otherwise'),
                   routing='stated cancer type among the nine training sites -> ID thresholds; otherwise S0 with OOD thresholds (default version for seen types: see the v3 gate)')
        json.dump(thr, open(os.path.join(od, 'thresholds.json'), 'w'), indent=1)
        c = d[tr].assign(cls=np.where(y[tr] == 1, 'T', 'F')).groupby(['site', 'mode', 'cls']).size().unstack(fill_value=0)
        c.to_csv(os.path.join(od, 'training_counts.csv'))
        man = dict(version=ver, feature_set=name, n_features=len(cols), frozen=time.strftime('%Y-%m-%d %H:%M:%S'),
                   sklearn=sklearn.__version__, model_params=m.get_params(), training_rows=int(tr.sum()), training_true=int(y[tr].sum()),
                   tumour_free_reference=len(Q.tf_negative()),
                   code_md5={f: md5(os.path.join(HERE, f)) for f in CODE if os.path.exists(os.path.join(HERE, f))},
                   training_scans=int(d[tr][['ds', 'case']].drop_duplicates().shape[0]),
                   input_md5={f'graph_v3/{CFG["graph"]}': md5(os.path.join(Q.L, 'graph_v3', CFG['graph'])),
                              f'decision_s1/{CFG["aug"]}/real.csv': md5(os.path.join(LD, CFG['aug'], 'real.csv')),
                              f'decision_s1/{CFG["lesions"]}/lesions.csv': md5(os.path.join(LD, CFG['lesions'], 'lesions.csv')),
                              'cohort/r2seg_tumour_free.csv': md5(Q.TF_COHORT)},
                   files_md5={f: md5(os.path.join(od, f)) for f in ('model.joblib', 'features.json', 'thresholds.json')})
        json.dump(man, open(os.path.join(od, 'manifest.json'), 'w'), indent=1, default=str)
        print(f'{ver} ({name}, {len(cols)} features): ID t_det {thr["ID"]["t_det"]:.4f} (fold median {thr["ID"]["fold_median_t_det"]}), '
              f't_scr {thr["ID"]["t_scr"]:.4f} ({thr["ID"]["fold_median_t_scr"]}); OOD t_det {thr["OOD"]["t_det"]:.4f} '
              f'({thr["OOD"]["fold_median_t_det"]}), t_scr {thr["OOD"]["t_scr"]:.4f} ({thr["OOD"]["fold_median_t_scr"]}); saved {od}', flush=True)


if __name__ == '__main__':
    main()
