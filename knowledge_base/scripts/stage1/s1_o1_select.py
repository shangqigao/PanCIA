"""O1 selection on the DESIGN SET (29 Nov 2026; pre-stated, user-approved criterion in claude/o1_bordering_plan_2026-11-29.md).
Inputs: ledger/graph_v3/<design>.csv (4g with RECIST measurability and O1 features) and decision_s1/<lrdir>/candidates.csv (e2 LOSO
elongation logLR; it depends only on elongation, size band, spacing and truth, none of which the RECIST / O1 change touches).
Rule (user decisions 29 Nov): R0 (roles not used), A1 (accept when an eligible member has logLR >= -log(prior odds of the mode's
eligible in-scope design candidates)), one common reject threshold t_r (largest t at which every lower t meets the G1 limits in every
mode), S0 (non-measurable = uncertain small lesion), explained-all groups rejected.
Eligible: member 'unexplained' (measurable, in a usable organ / node core, not explained), plus, per option, measurable
outside-dominant candidates that border an organ: none (O0) | C1 any territory overlap | C2 enclosure >= 0.5 | C3 contact >= 0.5 | C4 C2 or C3.
Selection (every mode): kidney and lung scans with an accepted true group rise; no other site falls by > 2 points; tumour-free
accepted per scan rises by <= 0.05. Also reports the RECIST change (member transitions vs --old).
Output: ledger/decision_s1/o1_select/{select.txt, sites.csv}. Usage: python s1_o1_select.py --design design_r --old design_g3j --lrdir elong_lr_e2j"""
import os, sys, argparse
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..', '..')))
from pancia_kb.stage2 import paths   # noqa: E402

L = paths.ledger_dir(); GK = ['ds', 'case', 'mode', 'group']; TS = np.round(np.arange(-4, 4.01, 0.25), 2)


def load(design, lrdir):
    d = pd.read_csv(os.path.join(L, 'graph_v3', design + '.csv'), low_memory=False); d = d[d.note.isna() | (d.note == '')].copy()
    c = pd.read_csv(os.path.join(L, 'decision_s1', lrdir, 'candidates.csv'), low_memory=False)
    for x in (d, c): x['case'] = x.case.astype(str)
    d['cid'] = d.cid.astype(int); c['cid'] = c.cid.astype(int)
    d = d.merge(c[['ds', 'case', 'mode', 'cid', 'llr']], on=['ds', 'case', 'mode', 'cid'], how='left')
    for k in ('in_scope', 'tumour_free', 'measurable'): d[k] = d[k].astype(str) == 'True'
    d['llr'] = d.llr.fillna(0.0); d['expl'] = d.member == 'explained'
    d['g_all_expl'] = d.groupby(GK).expl.transform('all')
    d['g_score'] = d.llr.where(~d.expl, -np.inf).groupby([d[k] for k in GK]).transform('max')
    return d.reset_index(drop=True)


def g1_tr(d):
    out = {}
    for mode, g in d.groupby('mode'):
        x = g[~g.tumour_free & g.in_scope & (g.lab == 'T')]; ok = []
        for t in TS:
            rej = x.g_all_expl | (x.g_score < t)
            site = rej.groupby(x.site).mean().max() * 100; lost = rej.groupby([x.ds, x.case]).all().mean() * 100
            ok.append(rej.mean() * 100 <= 5 and site <= 10 and lost <= 2)
        k = int(np.argmin(ok)) if not all(ok) else len(ok); out[mode] = float(TS[k - 1]) if k > 0 else -np.inf
    return out


def evaluate(d, elig, tr):
    rows, sites = [], {}
    d = d.assign(el=elig)
    d['gs'] = d.llr.where(d.el, -np.inf).groupby([d[k] for k in GK]).transform('max')
    for mode, g in d.groupby('mode'):
        e = g[~g.tumour_free & g.in_scope & g.lab.isin(['T', 'F']) & g.el]
        ta = -np.log(max((e.lab == 'T').sum(), 1) / max((e.lab == 'F').sum(), 1))
        rej = g.g_all_expl | (g.g_score < tr); acc = ~rej & (g.gs >= ta)
        x = g[~g.tumour_free & g.in_scope & g.lab.isin(['T', 'F'])]; T = x[x.lab == 'T']; F = x[x.lab == 'F']
        sc = T.assign(a=acc[T.index]).groupby(['site', 'ds', 'case']).a.any(); tf = g[g.tumour_free]
        ntf = d[d.tumour_free][['ds', 'case']].drop_duplicates().shape[0]     # all tumour-free scans with any candidate in any mode (29 Nov fix: was per mode)
        rows.append(dict(mode=mode, t_a=round(ta, 2), T_acc=round(acc[T.index].mean() * 100, 1), T_rej=round(rej[T.index].mean() * 100, 1),
                         F_acc=round(acc[F.index].mean() * 100, 1), F_rej=round(rej[F.index].mean() * 100, 1),
                         precision=round(acc[T.index].sum() / max(acc[x.index].sum(), 1), 2), scans_T_acc=round(sc.mean() * 100, 1),
                         tf_acc_per_scan=round(acc[tf.index].sum() / max(ntf, 1), 3),
                         tf_scans_any=int(tf.assign(a=acc[tf.index]).groupby(['ds', 'case']).a.any().sum())))
        sites[mode] = (sc.groupby('site').mean() * 100).round(1)
    return pd.DataFrame(rows), sites


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--design', default='design_r'); ap.add_argument('--old', default='design_g3j')
    ap.add_argument('--lrdir', default='elong_lr_e2j'); a = ap.parse_args()
    od = os.path.join(L, 'decision_s1', 'o1_select'); os.makedirs(od, exist_ok=True)
    d = load(a.design, a.lrdir); out = []
    # RECIST change
    o = pd.read_csv(os.path.join(L, 'graph_v3', a.old + '.csv'), low_memory=False, usecols=['ds', 'case', 'mode', 'cid', 'member', 'note'])
    o = o[o.note.isna() | (o.note == '')]; o['case'] = o.case.astype(str); o['cid'] = o.cid.astype(int)
    m = d.merge(o[['ds', 'case', 'mode', 'cid', 'member']], on=['ds', 'case', 'mode', 'cid'], suffixes=('', '_old'))
    xs = m[~m.tumour_free & m.in_scope & m.lab.isin(['T', 'F'])]
    out += ['RECIST measurability (longest in-plane diameter >= max(10 mm, 2 x slice thickness)) vs the 1 ml floor; member transitions, in scope:',
            pd.crosstab([xs['mode'], xs.lab, xs.member_old], xs.member).to_string(),
            f"non-measurable share of in-scope true candidates by site (BP): {(xs[(xs['mode'] == 'BP') & (xs.lab == 'T')].groupby('site').member.apply(lambda s: round((s == 'U-size').mean() * 100)).to_dict())}"]
    tr_m = g1_tr(d); tr = min(tr_m.values())
    out.append(f'\nG1 reject thresholds per mode {tr_m}; common t_r = {tr}')
    border_base = (d.member == 'U-region') & (d.dom == 'outside') & d.measurable
    opts = {'O0 none': d.member == 'unexplained',
            'C1 any overlap': (d.member == 'unexplained') | (border_base & d.host.fillna('').ne('')),
            'C2 enclosure>=0.5': (d.member == 'unexplained') | (border_base & (d.bord_encl.fillna(0) >= 0.5)),
            'C3 contact>=0.5': (d.member == 'unexplained') | (border_base & (d.bord_cont.fillna(0) >= 0.5)),
            'C4 C2 or C3': (d.member == 'unexplained') | (border_base & ((d.bord_encl.fillna(0) >= 0.5) | (d.bord_cont.fillna(0) >= 0.5)))}
    xb = d[border_base & ~d.tumour_free & d.in_scope & d.lab.isin(['T', 'F'])]
    out.append('\nmeasurable outside-dominant candidates (in scope): ' + str(pd.crosstab([xb['mode'], xb.lab], [xb.bord_encl.fillna(0) >= 0.5, xb.bord_cont.fillna(0) >= 0.5]).rename_axis(columns=['encl>=0.5', 'cont>=0.5']).to_string()))
    res, srows = {}, []
    for name, el in opts.items():
        R, S = evaluate(d, el, tr); res[name] = (R, S)
        out += [f'\n[{name}]', R.to_string(index=False)]
        for mode, s in S.items(): srows.append(s.rename(f'{name}|{mode}'))
    base_R, base_S = res['O0 none']; verdict = {}
    for name in list(opts)[1:]:
        R, S = res[name]; ok = True; why = []
        for mode in base_S:
            b, s = base_S[mode], S[mode]
            up = all(s.get(k, np.nan) > b.get(k, np.nan) for k in ('kidney', 'lung'))
            drop = (b - s).drop(['kidney', 'lung'], errors='ignore').max()
            dtf = R[R['mode'] == mode].tf_acc_per_scan.iloc[0] - base_R[base_R['mode'] == mode].tf_acc_per_scan.iloc[0]
            m_ok = up and drop <= 2 and dtf <= 0.05; ok &= m_ok
            why.append(f'{mode}: kidney/lung up {up}, worst other drop {drop:.1f}, tumour-free +{dtf:.3f}')
        verdict[name] = ok; out.append(f'{name}: {"QUALIFIES" if ok else "fails"} ({"; ".join(why)})')
    q = [k for k, v in verdict.items() if v]
    out.append(f'\nQualifying options: {q if q else "none -> O0 stays (outside -> uncertain)"}')
    import json
    json.dump(dict(qualifying=q, t_r=tr, t_r_per_mode=tr_m, design=a.design, lrdir=a.lrdir), open(os.path.join(od, 'qualifying.json'), 'w'), indent=1)
    pd.concat(srows, axis=1).to_csv(os.path.join(od, 'sites.csv'))
    out.append('\nTumour scans with an accepted true group, by site (columns option|mode):\n' + pd.concat(srows, axis=1).to_string())
    txt = '\n'.join(out); print(txt); open(os.path.join(od, 'select.txt'), 'w').write(txt)


if __name__ == '__main__':
    main()
