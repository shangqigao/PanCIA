"""Host credible set for stage-2 interface g (S3 of claude/stage2_interface_g_plan_2026-12-05.md; definitions H1-H7 in
claude/stage2_model_review_for_new_stage1_2026-12-03.md). Anatomy only: no cancer type, no KB regions, no agent identity.

  A        the accepted group's outline (union of its members), bool on a window
  organs   whole organs of the scan from step 2g (as step 4g builds them) and the g3 neutral node:
           key -> dict(core=mask object, theta=mask object, mu=float, ents=[KB entity ids]) (mask objects have .sl and .crop / .m)
  H1  candidates: organs whose territory lies within D_CAP = 60 mm of A (the ldist cap); none -> host unknown ({})
  H2  features on A: host_v81 UD without kb (grounding_g1.compat_features + ldist = log(1 + d), d = min distance A -> territory, mm)
  A   (user 5 Dec) alternatives = ORIGINS (whole KB entity, side dropped; the node its own origin), each represented by its best-scoring
      key (v8.6 fix 11): several 2g keys can name one organ (TS 'liver' and VT lobes with a side -> 'liver_right')
  H3+B composites: only between the best single origin and each other origin within TOUCH = 3 mm whose entities are KB adjacent_to
      (either direction; for the node any member entity) -> '<a>+<b>' (keys sorted): core / territory = union, mu = min, d = the smaller
      distance; same beta
  H6  P(h | L) = softmax(beta . phi) over single organs and composites; credible set at ALPHA = 0.05 (grounding_g2.credible_set)
beta: ledger/v8/testbed/fit_host8.json (s2g_host_fit.py; real agent outlines, expert anatomy); beta_loco[collection] for held-out use."""
import os, json
import numpy as np
from .. import grounding_g1 as G1
from ..grounding_g2 import credible_set
from . import paths

FE = ['o_core', 'o_theta', 's_band', 'inside', 'straddle', 'exophytic', 'mu', 'ldist']
D_CAP = 60.0; TOUCH = 3.0; ALPHA = 0.05
FIT = os.path.join(paths.ledger_dir(), 'v8', 'testbed', 'fit_host8.json')
_ADJ = None


def load_beta(held_out=None, path=FIT):
    f = json.load(open(path))
    assert f['feats'] == FE, 'feature list differs from the fit'
    return f['beta_loco'][held_out] if held_out else f['beta']


def adjacency():
    """unordered KB entity pairs related by adjacent_to (either direction)"""
    global _ADJ
    if _ADJ is None:
        import yaml
        rel = yaml.safe_load(open(os.path.join(paths.kb_dir(), 'knowledge_base', 'relations.yaml')))['relations']
        _ADJ = {frozenset((r['src'], r['dst'])) for r in rel if r.get('type') == 'adjacent_to' and r['src'] != r['dst']}
    return _ADJ


def _win(obj, W):
    """mask object (.sl + .crop or .m) on window W (tuple of slices); zeros where disjoint"""
    out = np.zeros(tuple(s.stop - s.start for s in W), bool)
    if obj is None: return out
    data = obj.crop if hasattr(obj, 'crop') else obj.m
    lo = [max(a.start, b.start) for a, b in zip(obj.sl, W)]; hi = [min(a.stop, b.stop) for a, b in zip(obj.sl, W)]
    if all(l < h for l, h in zip(lo, hi)):
        out[tuple(slice(l - b.start, h - b.start) for l, h, b in zip(lo, hi, W))] = \
            data[tuple(slice(l - a.start, h - a.start) for l, h, a in zip(lo, hi, obj.sl))]
    return out


def window(A_sl, sp, shape, margin=D_CAP + 2.0):
    return tuple(slice(max(0, s.start - int(np.ceil(margin / q))), min(n, s.stop + int(np.ceil(margin / q)))) for s, q, n in zip(A_sl, sp, shape))


def _features(a, na, band, nb, core, th, mu):
    """grounding_g1.compat_features (others=None) with the lesion's 3 mm two-sided band precomputed once per lesion (speed; identical
    values, checked in the selftest)"""
    oc = float((a & core).sum() / na) if core is not None else 0.0
    ot = float((a & th).sum() / na)
    sb = float((band & th).sum() / nb)
    pos = 'inside' if ot >= 0.9 else ('straddle' if ot >= 0.1 else 'exophytic')
    return dict(o_core=oc, o_theta=ot, s_band=sb, inside=float(pos == 'inside'), straddle=float(pos == 'straddle'),
                exophytic=float(pos == 'exophytic'), mu=float(mu), kb=0.0)


def _band(a, sp):
    bm = G1.GP1['band_mm']
    return (G1.dil(a, sp, bm) & ~a) | (a & ~(G1.edt(a, sp) > bm))


def score(phi, beta):
    return float(sum(beta[k] * phi[k] for k in FE))


def host_set(A_obj, organs, sp, shape, beta, alpha=ALPHA):
    """A_obj: the outline as a mask object. Returns dict(P={key: prob over all alternatives}, S=[keys of the credible set],
    PS={key: prob renormalised over S}, map=key or None, phi={key: features}, comp={composite key: (a, b)})"""
    sp = np.asarray(sp, float)
    W = window(A_obj.sl, sp, shape); a = _win(A_obj, W)
    if not a.any(): return dict(P={}, S=[], PS={}, map=None, phi={}, comp={}, origin={})
    da = G1.edt(~a, sp); band = _band(a, sp); na = max(int(a.sum()), 1); nb = max(int(band.sum()), 1)
    zone, phi = {}, {}
    for k, o in organs.items():
        th = _win(o['theta'], W)
        if not th.any(): continue
        d = float(da[th].min())
        if d > D_CAP: continue                                         # H1: beyond 60 mm (the ldist cap)
        core = _win(o['core'], W) if o.get('core') is not None else None
        f = _features(a, na, band, nb, core, th, float(o.get('mu', 1.0)))
        f['dist_mm'] = d; f['ldist'] = float(np.log1p(d)); phi[k] = f; zone[k] = (core, th, float(o.get('mu', 1.0)))
    if not phi: return dict(P={}, S=[], PS={}, map=None, phi={}, comp={}, origin={})
    # A (user 5 Dec): alternatives are ORIGINS = whole KB entities (side dropped; the node is its own origin), each scored by its best
    # explanation among its keys (v8.6 fix 11). Several 2g keys can name one organ (TS 'liver' and VT lobes -> 'liver_right').
    sc = {k: score(f, beta) for k, f in phi.items()}
    orig = {k: origin_of(k, organs) for k in phi}
    best = {}
    for k in phi:
        o_ = orig[k]
        if o_ not in best or sc[k] > sc[best[o_]]: best[o_] = k
    # B (user 5 Dec): composites only between the best single origin and its KB-adjacent neighbours within TOUCH (anatomy only)
    comp = {}; ADJ = adjacency()
    ob = max(best, key=lambda o_: sc[best[o_]]); k1 = best[ob]
    if phi[k1]['dist_mm'] <= TOUCH:
        for o_, k2 in best.items():
            if o_ == ob or phi[k2]['dist_mm'] > TOUCH: continue
            e1, e2 = organs[k1].get('ents') or [], organs[k2].get('ents') or []
            if not any(frozenset((x, y)) in ADJ for x in e1 for y in e2): continue
            (c1, t1, m1), (c2, t2, m2) = zone[k1], zone[k2]
            cu = (c1 if c1 is not None else np.zeros_like(a)) | (c2 if c2 is not None else np.zeros_like(a))
            f = _features(a, na, band, nb, cu, t1 | t2, min(m1, m2))
            f['dist_mm'] = min(phi[k1]['dist_mm'], phi[k2]['dist_mm']); f['ldist'] = float(np.log1p(f['dist_mm']))
            ck = '+'.join(sorted((k1, k2))); phi[ck] = f; sc[ck] = score(f, beta); comp[ck] = tuple(sorted((k1, k2)))
    keys = [best[o_] for o_ in best] + list(comp)
    z = np.array([sc[k] for k in keys]); p = np.exp(z - z.max()); p /= p.sum()
    P = dict(zip(keys, map(float, p))); S = list(credible_set(P, alpha)); tot = sum(P[k] for k in S) or 1.0
    origin = {k: orig[k] for k in best.values()}; origin.update({ck: '+'.join(sorted((orig[a_], orig[b_]))) for ck, (a_, b_) in comp.items()})
    return dict(P=P, S=S, PS={k: P[k] / tot for k in S}, map=max(P, key=P.get), phi=phi, comp=comp, origin=origin)


def origin_of(k, organs):
    """origin of an organ key = its whole KB entity (side dropped); the node (several member entities) is its own origin"""
    e = organs[k].get('ents') or []
    return e[0] if len(e) == 1 else k


def organs_of_set(res):
    """single organs named by the credible set (composites expanded)"""
    out = []
    for k in res['S']:
        for o in (res['comp'][k] if k in res['comp'] else (k,)):
            if o not in out: out.append(o)
    return out
