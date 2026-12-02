"""v4 extension (claude/stage1_training_size_decision_2026-12-01.md): does training on v1 + v2 + v4 (~840 scans) change the classifier,
judged on the ORIGINAL 340 design tumour scans (+ the 135 tumour-free scans)? DESIGN + v4 only; v3 is never read (a v3 evaluation of
an extended version needs the user's decision after the learning curve, and a new freeze).
Inputs: nested decisions of S0 / SA x leave-one-site-out / 5-fold, original (clf_decide_lesion_<set>[_cvscan]__design_wa) and extended
(..._design4_wa, run with S1_GRAPH=design4_wa.csv S1_AUG=augment_d4 S1_LESIONS=lesions_d4 S1_GROUP_PATIENT=1).
Per version x scheme x setting, on the original scans: within-site AUC (original vs extended) and the paired scan-bootstrap gain (300),
decidable-lesion miss (detection, screening), false groups accepted, tumour-free scans flagged (135), fold thresholds (median, SD);
and the extended run on all its scans (descriptive).
Output: decision_s1/extension_v4/compare.txt. Usage: python s1_extend_compare.py"""
import os, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import s1_clf_quick as Q, s1_indomain_summary as S1I   # noqa: E402
LD = os.path.join(Q.L, 'decision_s1'); OD = os.path.join(LD, 'extension_v4'); K = ['ds', 'case', 'mode', 'cid']; MODES = ['BP', 'BP+VT', 'VT']


def load(name, cv, tag):
    D = os.path.join(LD, f'clf_decide_lesion_{name}{cv}__{tag}')
    g = pd.read_csv(os.path.join(D, 'groups.csv'), low_memory=False); l = pd.read_csv(os.path.join(D, 'lesions.csv'), low_memory=False)
    c = pd.read_csv(os.path.join(D, 'cands.csv'), low_memory=False)
    for x in (g, l, c): x['case'] = x.case.astype(str)
    for col in ('decidable', 'det_acc', 'scr_acc'): l[col] = l[col].astype(str) == 'True'
    neg = Q.tf_negative(); g = g[(g.truth != 'F_tf') | pd.Series([(a, b) in neg for a, b in zip(g.ds, g.case)], index=g.index)]
    return g, l, c


def metrics(d, g, l, c, keep):
    """keep: set of (ds, case) tumour scans to evaluate (tumour-free rows always kept)"""
    kk = lambda x: pd.Series([(a, b) in keep for a, b in zip(x.ds, x.case)], index=x.index)
    x = d[(~d.tumour_free) & d.in_scope & d.lab.isin(['T', 'F'])][K + ['site', 'lab']].merge(c[K + ['p']], on=K, how='inner')
    x = x[kk(x)]; l = l[kk(l)]; g = g[kk(g) | (g.truth == 'F_tf')]; out = {}
    for m in MODES:
        xm = x[x['mode'] == m]; dec = l[(l['mode'] == m) & l.decidable]; gm = g[g['mode'] == m]; F = gm[gm.truth == 'F']; TF = gm[gm.truth == 'F_tf']
        out[m] = dict(auc_within=round(float(np.nanmean([Q.auc(h.lab == 'T', h.p) for _, h in xm.groupby('site')])), 3),
                      miss_det=round(100 * (~dec.det_acc).mean(), 1), miss_scr=round(100 * (~dec.scr_acc).mean(), 1),
                      F_acc_det=round(100 * (F.dec_det == 'accepted').mean(), 1), F_acc_scr=round(100 * (F.dec_scr == 'accepted').mean(), 1),
                      TF_scr=int(TF[TF.dec_scr == 'accepted'][['ds', 'case']].drop_duplicates().shape[0]), n_decidable=len(dec))
    t = g[['t_det', 't_scr']].drop_duplicates()
    return pd.DataFrame(out).T, dict(t_det=f'{t.t_det.median():.3f} (SD {t.t_det.std():.3f})', t_scr=f'{t.t_scr.median():.3f} (SD {t.t_scr.std():.3f})')


def main():
    os.makedirs(OD, exist_ok=True)
    d, _ = Q.build(graph='design_wa.csv', aug='augment_e2j')
    les0 = pd.read_csv(os.path.join(LD, 'lesions', 'lesions.csv')); orig = set(zip(les0.ds, les0.case.astype(str)))
    d4, _ = Q.build(graph='design4_wa.csv', aug='augment_d4')
    les4 = pd.read_csv(os.path.join(LD, 'lesions_d4', 'lesions.csv')); allk = set(zip(les4.ds, les4.case.astype(str)))
    lines = [f'v4 extension: original design scans {len(orig)}, extended {len(allk)}; evaluated on the original scans unless stated', '']
    for sv, name in (('S0', 'noproto_nohost_noloc'), ('SA', 'noloc_a')):
        for sc, cv in (('5-fold', '_cvscan'), ('LOSO', '')):
            try:
                a, b = load(name, cv, 'design_wa'), load(name, cv, 'design4_wa')
            except FileNotFoundError as e:
                lines.append(f'== {sv} {sc}: missing ({e})'); continue
            ma, ta = metrics(d, *a, orig); mb, tb = metrics(d, *b, orig); me, te_ = metrics(d4, *b, allk)
            pa = d[K].merge(a[2][K + ['p']], on=K, how='left').p; pb = d[K].merge(b[2][K + ['p']], on=K, how='left').p
            bt = S1I.boot(d, pd.Series(pb.to_numpy(), index=d.index), pd.Series(pa.to_numpy(), index=d.index))
            lines += [f'== {sv}, {sc} ==', f'thresholds original {ta}; extended {tb}', 'original training (340 scans):', ma.to_string(),
                      'extended training (v1 + v2 + v4), same 340 scans:', mb.to_string(), 'change:', (mb.drop(columns='n_decidable') - ma.drop(columns='n_decidable')).round(3).to_string(),
                      f'paired within-site AUC gain extended - original (median, 95% CI, scan bootstrap 300): {bt}',
                      f'extended run on all {len(allk)} scans (descriptive; thresholds {te_}):', me.to_string(), '']
    open(os.path.join(OD, 'compare.txt'), 'w').write('\n'.join(lines)); print('\n'.join(lines))


if __name__ == '__main__':
    main()
