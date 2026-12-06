"""S2 (fit) of claude/stage2_interface_g_plan_2026-12-05.md: host model beta for interface g on the testbed of real agent outlines
(s2g_tb_build8.py -> ledger/v8/testbed_host8). Expert truth and anatomy; agent outlines give the feature values (option D).
Model: conditional logit over the candidate organs of a lesion unit, P(h | L) = softmax(beta . phi_h); features = host_v81 UD without kb
(o_core, o_theta, s_band, inside, straddle, exophytic, mu, ldist); L2 0.5 (as tb_fit6); groups = case x setting x scenario, weighted so
that collections count equally (each collection's groups share its weight). Fitted on single-organ rows (comp = 0) of the scenarios excl,
incl, leak, partial; 'missing' (true host absent: no KB regions), 'swallow' and 'invade' are evaluation only; composites (comp = 1,
symmetric '<a>+<b>' from KB adjacency) are added at evaluation with the same beta, as extra alternatives.
Evaluation held out by collection (beta refitted without it): top-1 (MAP alternative contains the true host), strict top-1 (MAP = the
true host alone), credible-set coverage and size (distinct organs) at alpha 0.01 / 0.05 / 0.10; per scenario, per setting.
Agent-invariance check (user 5 Dec): leave one agent setting out (as stage-1 LOSO+LOMO): beta fitted on BP rows only, evaluated on
VT rows, and the reverse (BP+VT, the union of both, is neither a training nor a test set here); both also held out by collection;
compared with the all-settings beta on the same rows. Weights: collections equal (settings are not reweighted; user 5 Dec).
Outputs: ledger/v8/testbed/fit_host8.json (beta on all collections; beta_loco = beta without each collection) and fit_host8_report.txt.
Usage: python s2g_host_fit.py"""
import os, sys, json, glob, time
import numpy as np, pandas as pd
from scipy.optimize import minimize
KBD = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, KBD)
from pancia_kb.stage2 import paths as PTH          # noqa: E402
from pancia_kb.grounding_g2 import credible_set     # noqa: E402
B = PTH.ledger_dir(); TB = os.environ.get('TB8_OUT', os.path.join(B, 'v8', 'testbed_host8')); O = os.environ.get('S2G_FIT_OUT', os.path.join(B, 'v8', 'testbed'))
FE = ['o_core', 'o_theta', 's_band', 'inside', 'straddle', 'exophytic', 'mu', 'ldist']
FIT_SCEN = ['excl', 'incl', 'leak', 'partial']; ALPHAS = (0.01, 0.05, 0.10)
lines = []
P = lambda *a: (lines.append(' '.join(str(x) for x in a)), print(*a, flush=True))


def load():
    D = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(TB, 'host_rows*.csv'))], ignore_index=True)
    assert not D.cand.astype(str).str.startswith('kb:').any(), 'kb candidates present'
    D['grp'] = D.ds + '|' + D.case + '|' + D.core + '|' + D.scen
    return D


def fit(df, l2=0.5):
    X = df[FE].to_numpy(float); y = df.y.to_numpy(float); g = pd.factorize(df.grp)[0]; ng = g.max() + 1
    gds = df.groupby('grp', sort=False).ds.first().reindex(pd.unique(df.grp)).to_numpy()
    cnt = pd.Series(gds).map(pd.Series(gds).value_counts()).to_numpy(); w = 1.0 / (len(set(gds)) * cnt); w = w * ng / w.sum()
    def f(b):
        z = X @ b; m = np.full(ng, -np.inf); np.maximum.at(m, g, z)
        lse = m + np.log(np.bincount(g, weights=np.exp(z - m[g]), minlength=ng)); p = np.exp(z - lse[g])
        zy = np.bincount(g, weights=z * y, minlength=ng)
        grad = -(X.T @ (w[g] * (y - p))) + 2 * l2 * b
        return -(w * (zy - lse)).sum() + l2 * (b ** 2).sum(), grad
    return dict(zip(FE, map(float, minimize(f, np.zeros(len(FE)), jac=True, method='L-BFGS-B').x)))


def ev(df, b):
    out = []; bv = np.array([b[k] for k in FE])
    for gname, d in df.groupby('grp'):
        hs = d.host.iloc[0]; z = d[FE].to_numpy(float) @ bv; p = np.exp(z - z.max()); p /= p.sum()
        Pp = dict(zip(d.cand, p)); mp = max(Pp, key=Pp.get)
        r = dict(grp=gname, ds=d.ds.iloc[0], scen=d.scen.iloc[0], setting=d.core.iloc[0], n_alt=len(d), n_comp=int(d.comp.sum()),
                 top1=float(hs in mp.split('+')), strict=float(mp == hs), map_comp=float('+' in mp))
        for a in ALPHAS:
            S = credible_set(Pp, a)
            r[f'cov{a}'] = float(any(hs in c.split('+') for c in S)); r[f'size{a}'] = len({o for c in S for o in c.split('+')})
        out.append(r)
    return pd.DataFrame(out)


def main():
    D = load(); S = D[D.comp == 0]
    S = S[S.groupby('grp').cand.transform('size') >= 2]; S = S[S.groupby('grp').y.transform('sum') == 1]
    P(f'S2g host fit {time.strftime("%Y-%m-%d %H:%M")}; testbed {TB}')
    P('cases', D.case.nunique(), '| groups', D.grp.nunique(), '| rows', len(D), '| composite rows', int(D.comp.sum()))
    P('groups by collection x scenario:\n' + D.groupby(['ds', 'scen']).grp.nunique().unstack(fill_value=0).to_string())
    P('fit groups (single organs, >= 2 candidates, true host present):', S[S.scen.isin(FIT_SCEN)].grp.nunique())
    Rs, loco = [], {}
    for ds in sorted(D.ds.unique()):
        b = fit(S[(S.ds != ds) & S.scen.isin(FIT_SCEN)]); loco[ds] = b
        for comp in (False, True):
            dd = D[D.ds == ds]; dd = dd if comp else dd[dd.comp == 0]
            r = ev(dd, b); r['comp'] = comp; Rs.append(r)
    R = pd.concat(Rs, ignore_index=True)
    cols = ['top1', 'strict', 'map_comp'] + [f'cov{a}' for a in ALPHAS] + [f'size{a}' for a in ALPHAS]
    for comp in (False, True):
        x = R[R.comp == comp]
        P(f'\n== held out by collection, {"single organs + composites" if comp else "single organs only"} ==')
        P('by scenario (groups equally):\n' + x.groupby('scen')[cols].mean().round(3).to_string())
        xm = x[x.scen != 'missing']                                # 'missing' cannot be covered (true host not a candidate)
        P('by collection (without missing):\n' + xm.groupby('ds')[cols].mean().round(3).to_string())
        P('by setting (without missing):\n' + xm.groupby('setting')[cols].mean().round(3).to_string())
        P('swallow, by collection:\n' + x[x.scen == 'swallow'].groupby('ds')[['top1', 'cov0.05', 'size0.05', 'n_comp']].mean().round(3).to_string())
    # leave one agent setting out (held out by collection as well)
    P('\n== agent-invariance: leave one setting out (single organs + composites; held out by collection) ==')
    rows = []
    for tr_set, te_set in (('BP', 'VT'), ('VT', 'BP')):
        for ds in sorted(D.ds.unique()):
            b = fit(S[(S.ds != ds) & S.scen.isin(FIT_SCEN) & (S.core == tr_set)])
            r = ev(D[(D.ds == ds) & (D.core == te_set)], b); r['train'] = tr_set; r['test'] = te_set; rows.append(r)
            r2 = ev(D[(D.ds == ds) & (D.core == te_set)], loco[ds]); r2['train'] = 'all'; r2['test'] = te_set; rows.append(r2)
    A = pd.concat(rows, ignore_index=True); A = A[A.scen != 'missing']
    P(A.groupby(['test', 'train'])[cols].mean().round(3).to_string())
    P('by test setting x scenario (top-1 / cov0.05):\n' + A.groupby(['test', 'train', 'scen'])[['top1', 'cov0.05']].mean().round(3).unstack('scen').to_string())
    beta = fit(S[S.scen.isin(FIT_SCEN)])
    P('\nbeta (all collections):', {k: round(v, 3) for k, v in beta.items()})
    for ds, b in loco.items(): P(f'beta without {ds}:', {k: round(v, 3) for k, v in b.items()})
    os.makedirs(O, exist_ok=True)
    json.dump(dict(model='UD-g (no kb)', feats=FE, beta=beta, beta_loco=loco, composites='symmetric KB adjacent_to, evaluation alternatives',
                   date=time.strftime('%Y-%m-%d'), source=TB, fit_scenarios=FIT_SCEN, l2=0.5, weights='collections equal'),
              open(os.path.join(O, 'fit_host8.json'), 'w'), indent=1)
    open(os.path.join(O, 'fit_host8_report.txt'), 'w').write('\n'.join(lines))


if __name__ == '__main__':
    main()
