"""Pick example scans for the stage-1 paper figures (30 Nov 2026, user request). DESIGN SET ONLY; reads only step-4g output
(graph_v3/design_r.csv) and the nested leave-one-site-out decisions of the adopted classifier
(decision_s1/clf_decide_lesion_noproto_nohost_noloc/groups.csv). Nothing is fitted.
Main example (abdominal CT): one scan x agent setting showing every outcome: an accepted true group, a false candidate explained
by a normal structure (V / W / R), a group rejected by its score, an uncertain (non-measurable or outside) candidate, and a
contested region; few candidates (legible). Supplementary example (pelvic MR): candidates hosted by the unresolved pelvic node
next to a usable urinary bladder, with an accepted true group.
Output: ledger/decision_s1/paper_examples/{main_candidates.csv, pelvic_candidates.csv}. Usage: python s1_paper_example_select.py"""
import os, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..', '..')))
from pancia_kb.stage2 import paths   # noqa: E402
L = paths.ledger_dir(); OD = os.path.join(L, 'decision_s1', 'paper_examples'); NODE = 'pelvic_reproductive_unresolved'
K = ['ds', 'case', 'mode']


def main():
    os.makedirs(OD, exist_ok=True)
    d = pd.read_csv(os.path.join(L, 'graph_v3', 'design_r.csv'), low_memory=False); d = d[d.note.isna() | (d.note == '')].copy()
    g = pd.read_csv(os.path.join(L, 'decision_s1', 'clf_decide_lesion_noproto_nohost_noloc', 'groups.csv'), low_memory=False)
    for x in (d, g): x['case'] = x.case.astype(str)
    for c in ('V', 'W', 'R', 'tumour_free', 'measurable', 'all_expl'):
        for x in (d, g):
            if c in x: x[c] = x[c].astype(str) == 'True'
    d = d[~d.tumour_free]; g = g[~g.tumour_free]
    rows = []
    for k, x in d.groupby(K):
        h = g[(g.ds == k[0]) & (g.case == k[1]) & (g['mode'] == k[2])]
        if h.empty: continue
        r = dict(zip(K, k), site=x.site.iloc[0], mod=x['mod'].iloc[0], n_cand=len(x), n_groups=len(h),
                 acc_T=int(((h.truth == 'T') & (h.dec_det == 'accepted')).sum()),
                 expl_F=int(((x.member == 'explained') & (x.lab == 'F')).sum()),
                 expl_types=int(sum(bool((x[c] & (x.lab == 'F')).any()) for c in ('V', 'W', 'R'))),
                 rej_score=int(((h.dec_det == 'rejected') & ~h.all_expl & (h.truth == 'F')).sum()),
                 uncertain=int(x.member.isin(['U-size', 'U-region']).sum()),
                 contested=int(x.dom.astype(str).str.startswith('c_').sum()),
                 acc_F=int(((h.truth == 'F') & (h.dec_det == 'accepted')).sum()),
                 node=int((x.host == NODE).sum()), bladder=int((x.host == 'urinary_bladder').sum()))
        r['outcomes'] = int(r['acc_T'] > 0) + int(r['expl_F'] > 0) + int(r['rej_score'] > 0) + int(r['uncertain'] > 0) + int(r['contested'] > 0)
        rows.append(r)
    R = pd.DataFrame(rows)
    m = R[(R['mod'] == 'CT') & R.site.isin(['kidney', 'liver', 'pancreas', 'colon']) & (R.n_cand <= 15) & (R.acc_T > 0)]
    m = m.assign(score=m.outcomes + 0.5 * m.expl_types - 0.5 * (m.acc_F > 0)).sort_values(['score', 'n_cand'], ascending=[False, True])
    m.to_csv(os.path.join(OD, 'main_candidates.csv'), index=False)
    p = R[(R['mod'] == 'MR') & (R.node > 0) & (R.bladder > 0) & (R.acc_T > 0) & (R.n_cand <= 15)].sort_values(['outcomes', 'n_cand'], ascending=[False, True])
    p.to_csv(os.path.join(OD, 'pelvic_candidates.csv'), index=False)
    pd.set_option('display.width', 250)
    print('MAIN (top 12):\n' + m.head(12).to_string(index=False)); print('\nPELVIC (top 8):\n' + p.head(8).to_string(index=False))


if __name__ == '__main__':
    main()
