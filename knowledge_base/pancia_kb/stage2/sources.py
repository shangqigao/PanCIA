"""Stage 2: where the stage-1 results of a set of scans are read from (1 Jan 2027). Not part of the frozen core: it only locates
files and calls the core (interface_g.Stage1G, cred.group_features, ...), so that scans other than the training scans can be run
with a frozen version.

  training   the 838 training scans: out-of-fold stage-1 scores (bwin.RUNS), calibration curve without the scan's site. This is the
             path used during development; it calls the core functions directly.
  trainchk   the same files read through the generic code below: must reproduce 'training' exactly (test of this module).
  v3         the 160 held-back tumour scans: frozen S0-2 as stored by the stage-1 gate (decision_s1/v3_gate_ext), final curve.
  v3tf       the 135 tumour-free scans in the same tables (an evaluation reference; never used in a stage-2 fit).
Route: ID or OOD (the stage-1 threshold set and calibration curve)."""
import os, json, glob
import numpy as np
import pandas as pd
from . import paths, cred as CR, bwin as BW, interface_g as IG, host_g as HG, expert as EX

_V3 = dict(design='graph_v3/v3_wa.csv', augment='decision_s1/augment_v3/real.csv', run='decision_s1/v3_gate_ext', cands='cands_S0-2_{route}.csv', groups='groups_S0-2_{route}.csv', curve='final')
SRC = {'training': None,
       'trainchk': dict(design='graph_v3/design4_wa.csv', augment='decision_s1/augment_d4/real.csv', run=None, cands='cands.csv', groups='groups.csv', curve='loso', tumour_free=False, hostgeo='hostgeo_{route}'),
       'v3': dict(_V3, tumour_free=False, hostgeo='hostgeo_v3_{route}'),
       # the tumour-free scans are the same in every sample: their candidates and features are in the design tables, their frozen S0-2 scores in the gate tables
       'v3tf': dict(_V3, design='graph_v3/design4_wa.csv', augment='decision_s1/augment_d4/real_tf.csv', tumour_free=True, hostgeo='hostgeo_v3tf_{route}')}


def _run_dir(source, route):
    s = SRC[source]; return os.path.join(BW.LED(), BW.RUNS[route]) if s is None or s['run'] is None else os.path.join(paths.ledger_dir(), s['run'])


def tables(source, route):
    """stage-1 decision tables (candidates with their probability; groups with their decisions)"""
    s = SRC[source] or dict(cands='cands.csv', groups='groups.csv'); R_ = _run_dir(source, route)
    c = pd.read_csv(os.path.join(R_, s['cands'].format(route=route)), low_memory=False); g = pd.read_csv(os.path.join(R_, s['groups'].format(route=route)), low_memory=False)
    for x in (c, g): x['case'] = x.case.astype(str); x['group'] = x.group.astype(str)
    return c, g


def tumour_free(source):
    return bool(SRC[source] and SRC[source]['tumour_free'])


def groups_of(source, g, ds, case):
    tf = g.tumour_free.astype(str) == 'True'
    return g[(g.ds == ds) & (g.case == case) & (tf if tumour_free(source) else ~tf)]


def scans(source, route, g=None):
    """all scans of the source in the decision table (with or without an accepted group), sorted"""
    assert SRC[source] is not None and SRC[source]['run'] is not None, 'the training scans are listed by the caller (manifest / cache lists)'
    if g is None: g = tables(source, route)[1]
    tf = g.tumour_free.astype(str) == 'True'; x = g[tf if tumour_free(source) else ~tf]
    return sorted({(d, k) for d, k in zip(x.ds, x.case)})


def candidates(source, route):
    """candidate table with the stage-1 features of every candidate (as cred.stage1_candidates, from the source's files)"""
    if SRC[source] is None: return CR.stage1_candidates()
    s = SRC[source]; L = paths.ledger_dir(); d = pd.read_csv(os.path.join(L, s['design']), low_memory=False); r = pd.read_csv(os.path.join(L, s['augment']), low_memory=False)
    if 'real' in set(r.source.astype(str)): r = r[r.source == 'real']
    c = pd.read_csv(os.path.join(_run_dir(source, 'ID' if s['run'] is None else route), s['cands'].format(route=route)), low_memory=False)
    for x in (d, r, c): x['case'] = x.case.astype(str)
    k = ['ds', 'case', 'mode', 'cid']
    d = d.merge(r[k + ['elong', 'nsl', 'sph']].drop_duplicates(k), on=k, how='left').merge(c[k + ['p']].drop_duplicates(k), on=k, how='left')
    p = np.clip(pd.to_numeric(d.p, errors='coerce'), 1e-4, 1 - 1e-4); d['lp'] = np.log(p / (1 - p))
    d['lml'] = np.log(np.clip(d.ml, 1e-3, None)); d['lel'] = np.log(np.clip(d.elong, 1, 1e4)); d['lld'] = np.log(np.clip(d.ld_mm, 0.5, None))
    d['lnsl'] = np.log(np.clip(d.nsl, 1, None)); d['lthick'] = np.log(np.clip(d.thick_mm, 0.5, None)); d['lgn'] = np.log(np.clip(d.group_n, 1, None))
    d['group'] = d.group.astype(str)
    for c_ in CR.GEO + CR.CON:
        if c_ in d: d[c_] = pd.to_numeric(d[c_], errors='coerce')
    d['abs_dloc'] = d.a_dloc_I.abs(); d['abs_shell'] = d.a_dloc_shell_I.abs()
    return d


def hostgeo_tag(source, route):
    return f'hostgeo_{route}' if SRC[source] is None else SRC[source]['hostgeo'].format(route=route)


def host_rows(source, route):
    """geometry relative to the credible host set, one row per (scan, setting, group): output of s2q_hostgeo.py for the source"""
    if SRC[source] is None: return CR.host_rows(route) or CR.host_rows('ID')
    H = {}
    for f in sorted(glob.glob(os.path.join(paths.out_dir('credibility'), hostgeo_tag(source, route) + '.part*.jsonl'))):
        for l in open(f):
            r = json.loads(l)
            for x in r.get('rows', []): H[(r['scan'], x['setting'], str(x['group']))] = x
    return H


def stage1g(source, kb, ds, case, setting, route, cands, groups):
    """interface_g.Stage1G of one scan: the calibration curve without the scan's site for the training scans, the final curve otherwise;
    the host model without the scan's dataset where that dataset was used to fit it (as bwin.load_stage1)"""
    s = SRC[source]; site = EX.SITE_OF[ds]
    curve = IG.load_curve(route, site) if s is None or s['curve'] == 'loso' else IG.load_curve(route)
    beta = HG.load_beta(held_out=ds) if ds in BW.TESTBED else HG.load_beta()
    return IG.Stage1G(kb, cands, groups, curve, beta, setting, 'det')


def load_stage1(source, kb, ds, case, setting, route, cands, groups):
    if SRC[source] is None: return BW.load_stage1(kb, ds, case, setting, route, cands, groups)
    S1 = stage1g(source, kb, ds, case, setting, route, cands, groups)
    if S1.c.empty: return None
    s1 = S1.series(ds, case, load_image=True)
    return s1 if s1['lesions'] else None
