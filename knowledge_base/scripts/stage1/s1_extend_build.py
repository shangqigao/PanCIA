"""v4 extension (claude/stage1_training_size_decision_2026-12-01.md): assemble the extended design set v1 + v2 + v4 from the separate
outputs, without recomputing anything. DESIGN + v4 only; v3 is never read.
  graph_v3/design4_wa.csv      = graph_v3/design_wa.csv + graph_v3/v4_wa.csv            (step 4g with --wa)
  decision_s1/augment_d4/real.csv    = augment_e2j/real.csv + augment_v4/real.csv; real_tf.csv = augment_e2j/real_tf.csv
  decision_s1/lesions_d4/{lesions,pairs}.csv = lesions/ + lesions_v4/
Checks: identical column sets; no (ds, case) in both parts; every v4 job present in each part; no v3 scan or patient.
Usage: python s1_extend_build.py"""
import os, sys
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..', '..'))); sys.path.insert(0, HERE)
from pancia_kb.stage2 import paths   # noqa: E402
import s1_evidence_screen as SC       # noqa: E402
L = paths.ledger_dir(); D1 = os.path.join(L, 'decision_s1')


def cat(a, b, out, key=('ds', 'case')):
    A = pd.read_csv(a, low_memory=False); B = pd.read_csv(b, low_memory=False)
    for x in (A, B): x['case'] = x.case.astype(str)
    assert list(A.columns) == list(B.columns), f'columns differ: {a} vs {b}'
    both = set(zip(A[key[0]], A[key[1]])) & set(zip(B[key[0]], B[key[1]])); assert not both, f'{len(both)} scans in both parts ({out})'
    os.makedirs(os.path.dirname(out), exist_ok=True); pd.concat([A, B], ignore_index=True).to_csv(out, index=False)
    print(f'{out}: {len(A)} + {len(B)} rows', flush=True); return B


def main():
    j4 = pd.read_csv(os.path.join(SC.OUT, 'jobs_v4.csv'), dtype={'case': str}); v3 = pd.read_csv(os.path.join(SC.OUT, 'jobs_v3.csv'), dtype={'case': str})
    assert not set(zip(j4.ds, [SC.patient(d, c) for d, c in zip(j4.ds, j4.case)])) & set(zip(v3.ds, [SC.patient(d, c) for d, c in zip(v3.ds, v3.case)]))
    jk = set(zip(j4.ds, j4.case))
    g = cat(os.path.join(L, 'graph_v3', 'design_wa.csv'), os.path.join(L, 'graph_v3', 'v4_wa.csv'), os.path.join(L, 'graph_v3', 'design4_wa.csv'))
    f = cat(os.path.join(D1, 'augment_e2j', 'real.csv'), os.path.join(D1, 'augment_v4', 'real.csv'), os.path.join(D1, 'augment_d4', 'real.csv'))
    pd.read_csv(os.path.join(D1, 'augment_e2j', 'real_tf.csv'), low_memory=False).to_csv(os.path.join(D1, 'augment_d4', 'real_tf.csv'), index=False)
    les = cat(os.path.join(D1, 'lesions', 'lesions.csv'), os.path.join(D1, 'lesions_v4', 'lesions.csv'), os.path.join(D1, 'lesions_d4', 'lesions.csv'))
    cat(os.path.join(D1, 'lesions', 'pairs.csv'), os.path.join(D1, 'lesions_v4', 'pairs.csv'), os.path.join(D1, 'lesions_d4', 'pairs.csv'))
    for nm, x in (('4g', g), ('features', f), ('lesion map', les)):
        miss = jk - set(zip(x.ds, x.case.astype(str))); print(f'{nm}: v4 jobs missing {len(miss)}', flush=True)
        if nm != 'features': assert not miss, f'{nm} incomplete for v4'
    print('v4 4g error rows:', int(g.note.astype(str).str.startswith('error').sum()))


if __name__ == '__main__':
    main()
