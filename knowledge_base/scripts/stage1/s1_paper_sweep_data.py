"""Threshold sweep between the detection and the screening threshold (paper figure fig:s1_sweep).
Reads the nested out-of-fold decisions of s1_clf_decide_lesion.py (groups.csv, lesions.csv); no model is refit.
Within each fold the acceptance threshold is t(lam) = t_det + lam * (max(t_det, t_scr) - t_det), lam in [0, 1], so every
held-out fold keeps its own thresholds (nesting intact). Groups with S < t_det or all members explained stay rejected.
Writes <ledger>/decision_s1/paper_figdata/threshold_sweep.csv and checks that lam = 0 / 1 reproduce dec_det / dec_scr.
2 Dec 2026: S1_SWEEP_TAG=design4_wa reads the runs of the final models (S0+ / SA+, trained on v1 + v2 + v4) and writes
paper_figdata_plus/threshold_sweep.csv; the default (design_wa) is unchanged."""
import os, sys, numpy as np, pandas as pd
L = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser('~/mnt/PanCIA_outputs/ledger/decision_s1')
TAG = os.environ.get('S1_SWEEP_TAG', 'design_wa'); FD = 'paper_figdata' if TAG == 'design_wa' else 'paper_figdata_plus'
RUNS = [('S0', 'loso', f'clf_decide_lesion_noproto_nohost_noloc__{TAG}'),
        ('S0', 'scan', f'clf_decide_lesion_noproto_nohost_noloc_cvscan__{TAG}'),
        ('SA', 'loso', f'clf_decide_lesion_noloc_a__{TAG}'),
        ('SA', 'scan', f'clf_decide_lesion_noloc_a_cvscan__{TAG}')]
LAM = np.round(np.linspace(0, 1, 41), 3)
out = []
for ver, sch, d in RUNS:
    g = pd.read_csv(f'{L}/{d}/groups.csv'); l = pd.read_csv(f'{L}/{d}/lesions.csv')
    for c in ['tumour_free', 'rej']: g[c] = g[c].astype(str) == 'True'
    for c in ['decidable', 'det_acc', 'scr_acc']: l[c] = l[c].astype(str) == 'True'
    g['t_hi'] = np.maximum(g.t_det, g.t_scr)
    thr = g.groupby(['ds', 'case', 'mode'])[['t_det', 't_hi']].first().reset_index()
    l = l.merge(thr, on=['ds', 'case', 'mode'], how='left')
    dl = l[l.decidable]
    assert dl.t_det.notna().all(), 'decidable lesion without fold thresholds'
    for lam in LAM:
        tg = g.t_det + lam * (g.t_hi - g.t_det); acc = (~g.rej) & (g.S_elig >= tg)
        tl = dl.t_det + lam * (dl.t_hi - dl.t_det); lacc = dl.acc_score >= tl
        if lam in (0.0, 1.0):  # reproduction check against the stored decisions
            ref = g.dec_det if lam == 0 else g.dec_scr; refl = dl.det_acc if lam == 0 else dl.scr_acc
            ng = int(((ref == 'accepted') != acc).sum()); nl = int((refl != lacc).sum())
            print(f'{ver} {sch} lam={lam}: group mismatches {ng}, lesion mismatches {nl}')
        for m in ['BP', 'BP+VT', 'VT']:
            gm = g['mode'] == m; F = gm & (g.truth == 'F') & ~g.tumour_free; TF = gm & g.tumour_free
            lm = dl['mode'] == m
            miss = 100 * (~lacc[lm]).mean()
            ms = (~lacc[lm]).groupby(dl.loc[lm, 'site']).mean() * 100
            tfs = g[TF & acc].case.nunique()
            out.append(dict(version=ver, scheme=sch, mode=m, lam=lam, miss=miss, worst_site=ms.max(),
                            worst_site_name=ms.idxmax(), n_decidable=int(lm.sum()),
                            false_acc=100 * acc[F].mean(), tf_scans=tfs))
o = pd.DataFrame(out); os.makedirs(f'{L}/{FD}', exist_ok=True)
o.to_csv(f'{L}/{FD}/threshold_sweep.csv', index=False)
print(o[o.lam.isin([0, 1])].round(1).to_string(index=False))
