"""Stage-1 decision (graph reasoning, step 6g) on the DESIGN SET: final accepted / uncertain / rejected per fragment group and per
candidate (29 Nov 2026). Rule as decided by the user (claude/stage1_decision_rule_plan_2026-11-29.md, claude/o1_bordering_plan_2026-11-29.md):
  - R0: roles and primary-in-view are annotations only (never reject, never rescue);
  - groups whose members are all explained (V / W / R) -> rejected ('explained');
  - S = max e2 elongation logLR over non-explained members; S < t_r -> rejected ('low_evidence'); t_r = one common threshold, the
    largest t at which every lower t meets the G1 limits in every mode (design tumour scans);
  - A1: accepted if an ELIGIBLE member has logLR >= t_a(mode) = -log(prior odds of eligible in-scope design candidates of that mode);
  - eligible = measurable (RECIST 1.1: longest in-plane diameter >= max(10 mm, 2 x slice spacing)), inside a usable whole organ or the
    g3 node core, not explained ('unexplained'); O1 option: plus measurable outside-dominant candidates that border an organ
    (C1 any overlap / C2 enclosure >= 0.5 / C3 contact >= 0.5 / C4 C2 or C3; host = that organ);
  - S0: non-measurable members are uncertain small lesions (never accepted);
  - otherwise uncertain, with its reason: 'between' (eligible member below t_a), 'small' (only non-measurable), 'region' (only
    outside / excluded / contested members), 'small+region'.
Enlargement is not used. Cancer type only names the primary organ (role annotation). Truth is used only to choose t_r / t_a priors
on the design set and to report; the tumour-free scans are reported, never used for a parameter. jobs_v3.csv is never read.
Options: '--options auto' = O0 plus every option that qualified in s1_o1_select.py (decision_s1/o1_select/qualifying.json).
Output per option: ledger/decision_s1/decide/<option>/{candidates.csv, groups.csv, params.json, summary.txt}.
Usage: python s1_decide.py --design design_r --lrdir elong_lr_e2j --augdir augment_e2j --options auto"""
import os, sys, json, argparse, warnings
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..', '..'))); sys.path.insert(0, HERE)
from pancia_kb.stage2 import paths          # noqa: E402
from pancia_kb import KnowledgeBase          # noqa: E402
from pancia_kb.anatomy_check_g import _class_of   # noqa: E402
import s1_o1_select as SEL                   # noqa: E402  (load, g1_tr, GK)
import s1_decision_design as DD              # noqa: E402  (organ_info, role_of, NODE)

L = paths.ledger_dir(); GK = SEL.GK
OPTS = ('O0', 'C1', 'C2', 'C3', 'C4')


def bordering(d, opt):
    base = (d.member == 'U-region') & (d.dom == 'outside') & d.measurable
    e, c = d.bord_encl.fillna(0) >= 0.5, d.bord_cont.fillna(0) >= 0.5
    if opt == 'O0': return base & False, d.host
    if opt == 'C1': return base & d.host.fillna('').ne(''), d.host
    if opt == 'C2': return base & e, d.bord_encl_org
    if opt == 'C3': return base & c, d.bord_cont_org
    m = base & (e | c); return m, d.bord_encl_org.where(e, d.bord_cont_org)


def decide(d, opt, tr):
    d = d.copy()
    bmask, borg = bordering(d, opt)
    d['bordering'] = bmask
    d['host_used'] = np.where(bmask, borg, d.host)
    d['eligible'] = (d.member == 'unexplained') | bmask
    d['g_elig_score'] = d.llr.where(d.eligible, -np.inf).groupby([d[k] for k in GK]).transform('max')
    ta = {}
    for mode, g in d.groupby('mode'):
        e = g[~g.tumour_free & g.in_scope & g.lab.isin(['T', 'F']) & g.eligible]
        nt, nf = int((e.lab == 'T').sum()), int((e.lab == 'F').sum())
        ta[mode] = dict(t_a=float(-np.log(max(nt, 1) / max(nf, 1))), n_T=nt, n_F=nf)
    d['t_a'] = d['mode'].map({k: v['t_a'] for k, v in ta.items()})
    rej_e = d.g_all_expl; rej_l = ~rej_e & (d.g_score < tr)
    acc = ~rej_e & ~rej_l & (d.g_elig_score >= d.t_a)
    ne = ~d.expl
    g_small = (ne & (d.member != 'U-size')).groupby([d[k] for k in GK]).transform('sum') == 0
    g_region = (ne & ~((d.member == 'U-region') & ~d.bordering)).groupby([d[k] for k in GK]).transform('sum') == 0
    g_has_el = d.eligible.groupby([d[k] for k in GK]).transform('any')
    unc_reason = np.where(g_has_el, 'between', np.where(g_small, 'small', np.where(g_region, 'region', 'small+region')))
    d['decision'] = np.where(rej_e | rej_l, 'rejected', np.where(acc, 'accepted', 'uncertain'))
    d['reason'] = np.where(rej_e, 'explained', np.where(rej_l, 'low_evidence', np.where(acc, 'evidence', unc_reason)))
    return d, ta


def summarise(d, ntf):
    out, rows = [], []
    for mode, g in d.groupby('mode'):
        x = g[~g.tumour_free & g.in_scope & g.lab.isin(['T', 'F'])]; T = x[x.lab == 'T']; F = x[x.lab == 'F']
        sc = T.assign(a=T.decision == 'accepted', u=T.decision != 'rejected').groupby(['site', 'ds', 'case'])
        tf = g[g.tumour_free]; tfa = tf[tf.decision == 'accepted']
        rows.append(dict(mode=mode, T_acc=round((T.decision == 'accepted').mean() * 100, 1), T_unc=round((T.decision == 'uncertain').mean() * 100, 1),
                         T_rej=round((T.decision == 'rejected').mean() * 100, 1), F_acc=round((F.decision == 'accepted').mean() * 100, 1),
                         F_rej=round((F.decision == 'rejected').mean() * 100, 1),
                         precision=round((T.decision == 'accepted').sum() / max((x.decision == 'accepted').sum(), 1), 2),
                         scans_T_acc=round(sc.a.any().mean() * 100, 1), scans_lost_all_T=round((~sc.u.any()).mean() * 100, 1),
                         tf_acc_per_scan=round(len(tfa) / max(ntf, 1), 3), tf_scans_any_acc=int(tfa[['ds', 'case']].drop_duplicates().shape[0]),
                         tf_unc_per_scan=round((tf.decision == 'uncertain').sum() / max(ntf, 1), 2)))
    out += ['Per mode (in-scope candidates of tumour scans; tumour-free scans reported only):', pd.DataFrame(rows).to_string(index=False)]
    x = d[~d.tumour_free & d.in_scope & (d.lab == 'T')]
    st = x.groupby(['mode', 'site']).decision.value_counts(normalize=True).mul(100).round(1).unstack(fill_value=0)
    out += ['\nTrue candidates by site (% accepted / uncertain / rejected):', st.to_string()]
    sc = x.assign(a=x.decision == 'accepted').groupby(['mode', 'site', 'ds', 'case']).a.any().groupby(['mode', 'site']).mean().mul(100).round(0).unstack(0)
    out += ['\nTumour scans with >= 1 accepted true group, by site (%):', sc.to_string()]
    sm = x[~x.measurable].groupby(['mode', 'site']).decision.value_counts(normalize=True).mul(100).round(0).unstack(fill_value=0)
    out += ['\nNon-measurable (RECIST) true candidates, by site (% accepted / uncertain / rejected):', sm.to_string()]
    y = d[~d.tumour_free & d.in_scope & d.lab.isin(['T', 'F'])]
    out += ['\nReasons (in scope, tumour scans):', y.groupby(['mode', 'lab']).reason.value_counts().unstack(fill_value=0).to_string()]
    ua = y[y.decision != 'rejected']; out += ['\nAccepted + uncertain (B11): precision ' + str({m: round((g.lab == 'T').mean(), 2) for m, g in ua.groupby('mode')}),
                                              'Roles of accepted groups (annotation): ' + str(d[d.decision == 'accepted'].groupby('mode').role.value_counts().unstack(fill_value=0).to_dict('index'))]
    return '\n'.join(out)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--design', default='design_r'); ap.add_argument('--lrdir', default='elong_lr_e2j')
    ap.add_argument('--augdir', default='augment_e2j'); ap.add_argument('--options', default='auto'); ap.add_argument('--outdir', default='decide')
    a = ap.parse_args()
    if a.options == 'auto':
        q = json.load(open(os.path.join(L, 'decision_s1', 'o1_select', 'qualifying.json')))['qualifying']
        opts = ['O0'] + [k.split()[0] for k in q]
    else:
        opts = a.options.split(',')
    d = SEL.load(a.design, a.lrdir)
    trm = SEL.g1_tr(d); tr = min(trm.values())
    raw = pd.read_csv(os.path.join(L, 'graph_v3', a.design + '.csv'), usecols=['ds', 'case', 'tumour_free'], low_memory=False)
    raw['case'] = raw.case.astype(str); raw = raw[raw.tumour_free.astype(str) == 'True'][['ds', 'case']].drop_duplicates()
    tfs = pd.read_csv(os.path.join(L, 'decision_s1', a.augdir, 'real_tf.csv'), usecols=['ds', 'case']); tfs = set(zip(tfs.ds, tfs.case.astype(str)))
    ntf = sum((u, v) in tfs for u, v in raw.itertuples(index=False))
    kb = KnowledgeBase.load(f'{DD.KBD}/knowledge_base'); cls = _class_of(kb)
    info = {(u, v): DD.organ_info(kb, u, v) for u, v in d[['ds', 'case']].drop_duplicates().itertuples(index=False)}
    piv = {}
    for (u, v), (W, roles, node) in info.items():
        prim = {(e_, s_) for e_, s_, c_ in roles if c_ == 'primary'}
        if any(w['we'] == e_ and (s_ is None or w['side'] is None or s_ == w['side']) for w in W.values() for e_, s_ in prim): piv[(u, v)] = 'yes'
        elif node and any(e_ in cls for e_, _ in prim): piv[(u, v)] = 'unknown'
        else: piv[(u, v)] = 'no'
    for opt in opts:
        od = os.path.join(L, 'decision_s1', a.outdir, opt); os.makedirs(od, exist_ok=True)
        r, ta = decide(d, opt, tr)
        r['role'] = [DD.role_of(h, *info[(u, v)]) for h, u, v in zip(r.host_used, r.ds, r.case)]
        r['primary_in_view'] = [piv[(u, v)] for u, v in zip(r.ds, r.case)]
        cols = ['ds', 'case', 'site', 'tumour_free', 'mode', 'cid', 'group', 'group_n', 'ml', 'ld_mm', 'measurable', 'member', 'dom', 'host',
                'host_used', 'bordering', 'V', 'W', 'R', 'llr', 'g_score', 'g_elig_score', 't_a', 'decision', 'reason', 'role', 'primary_in_view',
                'lab', 'in_scope']
        r[cols].to_csv(os.path.join(od, 'candidates.csv'), index=False)
        r.groupby(GK).agg(n=('cid', 'size'), ml=('ml', 'sum'), decision=('decision', 'first'), reason=('reason', 'first'),
                          S=('g_score', 'first'), S_eligible=('g_elig_score', 'first'), role=('role', 'first'),
                          has_T=('lab', lambda s: bool((s == 'T').any()))).reset_index().to_csv(os.path.join(od, 'groups.csv'), index=False)
        params = dict(option=opt, design=a.design, lrdir=a.lrdir, t_r=tr, t_r_per_mode=trm, t_a=ta, tumour_free_scans=ntf,
                      rule='R0, A1, common t_r (G1), S0 RECIST, O1 option ' + opt)
        json.dump(params, open(os.path.join(od, 'params.json'), 'w'), indent=1)
        txt = f'Stage-1 decision, design set, option {opt}; t_r = {tr} (per mode {trm}); t_a = ' + \
              str({k: round(v['t_a'], 2) for k, v in ta.items()}) + '\n' + summarise(r, ntf)
        open(os.path.join(od, 'summary.txt'), 'w').write(txt); print(txt, '\n', '=' * 100)


if __name__ == '__main__':
    main()
