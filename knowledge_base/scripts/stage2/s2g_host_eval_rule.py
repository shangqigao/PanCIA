"""Re-evaluation of the host model on the testbed (ledger/v8/testbed_host8) with the decisions of 5 Dec (user):
  A  alternatives = origins (whole entity; side / kidney_<i> dropped), each represented by its best-scoring single key;
  B  composites only between the best single origin's key and the best key of each other origin, if that composite row exists (the
     builder wrote one for every KB-adjacent pair within 3 mm).
Compared with the S2 rule (all composites, keys as alternatives). beta_loco of fit_host8.json (held out by collection); no refit.
Output: ledger/v8/testbed/fit_host8_eval_AB.txt. Usage: python s2g_host_eval_rule.py"""
import os, sys, json, glob
import numpy as np, pandas as pd
KBD = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, KBD)
from pancia_kb.stage2 import paths as PTH          # noqa: E402
from pancia_kb.grounding_g2 import credible_set     # noqa: E402
B = PTH.ledger_dir(); TB = os.environ.get('TB8_OUT', os.path.join(B, 'v8', 'testbed_host8')); O = os.path.join(B, 'v8', 'testbed')
FIT = json.load(open(os.path.join(O, 'fit_host8.json'))); FE = FIT['feats']
ENT = lambda k: 'kidney' if k.startswith('kidney') else ('adrenal' if k.startswith('adrenal') else k)


def ev(d, b, rule):
    hs = d.host.iloc[0]; bv = np.array([b[k] for k in FE]); d = d.assign(z=d[FE].to_numpy(float) @ bv)
    s1 = d[d.comp == 0]; c = d[d.comp == 1]
    if rule == 'S2':
        keys = list(d.cand); z = d.z.to_numpy()
    else:
        s1 = s1.assign(o=s1.cand.map(ENT)); bst = s1.sort_values('z', ascending=False).drop_duplicates('o')
        k1 = bst.cand.iloc[0]; others = set(bst.cand.iloc[1:])
        cc = c.loc[np.array([(k1 in x.split('+')) and (set(x.split('+')) - {k1}) <= others for x in c.cand], dtype=bool)]
        keys = list(bst.cand) + list(cc.cand); z = np.r_[bst.z.to_numpy(), cc.z.to_numpy()]
    p = np.exp(z - z.max()); p /= p.sum(); P = dict(zip(keys, p)); mp = max(P, key=P.get); S = credible_set(P, 0.05)
    hit = lambda k: ENT(hs) in {ENT(x) for x in k.split('+')}
    return dict(scen=d.scen.iloc[0], ds=d.ds.iloc[0], top1=float(hit(mp)), cov=float(any(hit(k) for k in S)),
                size=len({ENT(o) for k in S for o in k.split('+')}), n_alt=len(keys))


def main():
    D = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(TB, 'host_rows*.csv'))], ignore_index=True)
    D['grp'] = D.ds + '|' + D.case + '|' + D.core + '|' + D.scen
    out = []
    for rule in ('S2', 'AB'):
        R = pd.DataFrame([ev(d, FIT['beta_loco'][d.ds.iloc[0]], rule) for _, d in D.groupby('grp')])
        out.append(f'\n== rule {rule} (held out by collection; truth by entity) ==')
        out.append(R.groupby('scen')[['top1', 'cov', 'size', 'n_alt']].mean().round(3).to_string())
        out.append('without missing, by collection:\n' + R[R.scen != 'missing'].groupby('ds')[['top1', 'cov', 'size', 'n_alt']].mean().round(3).to_string())
    open(os.path.join(O, 'fit_host8_eval_AB.txt'), 'w').write('\n'.join(out)); print('\n'.join(out))


if __name__ == '__main__':
    main()
