"""Phase A2 (claude/stage1_freeze_and_v3_plan_2026-12-01.md): apply a frozen stage-1 version to any step-4g output. No refit, and
no expert label is used for the decision (label columns, when present, are only carried for evaluation).
Input: a step-4g csv (graph_v3/<tag>.csv, with --wa for SA) and its candidate features (decision_s1/<augdir>/real.csv, and
real_tf.csv where present), read through s1_clf_quick.build (tumour-free reference from the cohort file).
Output: per candidate p; per fragment group S, S_elig and the decision in detection and screening mode, for one version (S0 / SA)
and one threshold set (ID / OOD). Routing for deployment (2 Dec 2026, user; v3 paired check, claude/stage1_v3_paired_results_2026-12-02.md):
route(site) -> (S0-2, ID) for a stated cancer type among the nine training sites, else (S0-2, OOD). S0-2 = S0+ in the paper (trained on
v1 + v2 + v4). SA-2 (SA+) is the comparison model, applied only on request (--version SA-2). load() checks the frozen files against
their manifest md5.
Usage: python s1_apply_frozen.py --graph v3_wa.csv --aug augment_v3 --version S0 --thr ID --out <dir>
       python s1_apply_frozen.py --selftest   (wiring check on 5 design scans; in-sample, not an evaluation)"""
import os, sys, json, argparse, warnings
warnings.filterwarnings('ignore')
import hashlib
import numpy as np, pandas as pd, joblib
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import s1_clf_quick as Q, s1_clf_decide as CD   # noqa: E402
FZ = os.path.join(Q.L, 'decision_s1', 'frozen')
TRAIN_SITES = ('breast', 'cervix', 'colon', 'kidney', 'liver', 'lung', 'pancreas', 'prostate', 'urinary_bladder')
FINAL, COMPARISON = 'S0-2', 'SA-2'


def route(site):
    return (FINAL, 'ID') if site in TRAIN_SITES else (FINAL, 'OOD')


def _md5(p):
    h = hashlib.md5()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''): h.update(b)
    return h.hexdigest()


def load(version):
    D = os.path.join(FZ, version)
    for f, h in json.load(open(os.path.join(D, 'manifest.json')))['files_md5'].items():
        assert _md5(os.path.join(D, f)) == h, f'{version}/{f} differs from its manifest'
    return joblib.load(os.path.join(D, 'model.joblib')), json.load(open(os.path.join(D, 'features.json'))), \
        json.load(open(os.path.join(D, 'thresholds.json')))


def apply(d, X, version, thr_set):
    """d, X from s1_clf_quick.build (rows of one or more scans). Returns (candidates with p, decided groups)."""
    m, feats, thr = load(version)
    miss = [c for c in feats if c not in X.columns]
    assert not miss, f'features missing from the input: {miss}'
    d = d.copy()
    for c, v in (('lab', ''), ('in_scope', False)):
        if c not in d: d[c] = v
    d['expl'] = d.member == 'explained'; d['group'] = d.group.astype(str)
    p = pd.Series(m.predict_proba(X[feats])[:, 1], index=d.index)
    t = thr[thr_set]; g = CD.decide(CD.group_table(d, p), t['t_det'], t['t_scr']); g['group'] = g.group.astype(str)
    g['version'], g['thr_set'], g['t_det'], g['t_scr'] = version, thr_set, t['t_det'], t['t_scr']
    return d.assign(p=p.values, version=version), g


def selftest():
    d, X = Q.build(graph='design_wa.csv')
    keep = d[~d.tumour_free][['ds', 'case']].drop_duplicates().head(5)
    ks = set(map(tuple, keep.values)); sel = d.index[[k in ks for k in zip(d.ds, d.case)]]
    for ver in ('S0', 'SA'):
        m, feats, thr = load(ver)
        c, g = apply(d.loc[sel], X.loc[sel], ver, 'ID')
        ref = m.predict_proba(X.loc[sel, feats])[:, 1]
        assert np.allclose(c.p.values, ref), 'p differs from the model'
        g2 = CD.decide(CD.group_table(c.assign(expl=c.member == 'explained'), c.p), thr['ID']['t_det'], thr['ID']['t_scr'])
        assert (g.dec_det.values == g2.dec_det.values).all() and (g.dec_scr.values == g2.dec_scr.values).all()
        print(f'selftest {ver}: {len(c)} candidates, {len(g)} groups in {len(keep)} design scans; decisions detection '
              f'{g.dec_det.value_counts().to_dict()}, screening {g.dec_scr.value_counts().to_dict()} (in-sample wiring check only)')
    print('routing:', {s: route(s) for s in ('pancreas', 'stomach')})
    for ver in (FINAL, COMPARISON):
        m, feats, thr = load(ver); print(f'{ver}: {len(feats)} features, ID {thr["ID"]["t_det"]:.4f} / {thr["ID"]["t_scr"]:.4f}, '
                                         f'OOD {thr["OOD"]["t_det"]:.4f} / {thr["OOD"]["t_scr"]:.4f}, manifest md5 verified')


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--selftest', action='store_true'); ap.add_argument('--graph'); ap.add_argument('--aug')
    ap.add_argument('--version', choices=['S0', 'SA', 'S0-2', 'SA-2']); ap.add_argument('--thr', choices=['ID', 'OOD']); ap.add_argument('--out')
    a = ap.parse_args()
    if a.selftest: return selftest()
    d, X = Q.build(graph=a.graph, aug=a.aug); c, g = apply(d, X, a.version, a.thr); os.makedirs(a.out, exist_ok=True)
    c[['ds', 'case', 'site', 'mode', 'cid', 'group', 'member', 'p']].to_csv(os.path.join(a.out, f'cands_{a.version}_{a.thr}.csv'), index=False)
    g.to_csv(os.path.join(a.out, f'groups_{a.version}_{a.thr}.csv'), index=False); print('saved', a.out)


if __name__ == '__main__':
    main()
