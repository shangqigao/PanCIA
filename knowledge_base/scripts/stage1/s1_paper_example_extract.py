"""Extract everything the stage-1 paper figures need for a few example scans (30 Nov 2026, user request). DESIGN SET ONLY.
Graph building is NOT re-implemented: the step-4g function s1_graph_v3.one is executed unchanged except for two inserted lines
that copy its internal state (crop, organ cores / territories, contested regions by KB relation, g3 node, candidate masks per
mode); the candidate rows it returns are checked against graph_v3/design_r.csv (same cid, member, V / W / R, group).
Held-out scores: the adopted classifier (noproto_nohost_noloc) fitted exactly as in s1_clf_decide_lesion.py's outer fold that
holds out the example's site (same rows, weights, model, seed); the group scores are checked against that run's groups.csv.
Output per example: ledger/decision_s1/paper_examples/<ds>__<case>__<mode>.{npz,json} (region of interest = candidates of the mode
+ 25 mm). Usage: python s1_paper_example_extract.py --ex Pancreas_Tumor_00/FLARE23_1256/BP,... [--scores_only]"""
import os, sys, json, inspect, argparse, warnings
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, nibabel as nib
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import s1_graph_v3 as G           # noqa: E402
from pancia_kb import KnowledgeBase   # noqa: E402
OD = os.path.join(G.paths.ledger_dir(), 'decision_s1', 'paper_examples')
GRP = os.path.join(G.paths.ledger_dir(), 'decision_s1', 'clf_decide_lesion_noproto_nohost_noloc', 'groups.csv')
FSET = 'noproto_nohost_noloc'

_src = inspect.getsource(G.one)
_a = "        groups = {}\n"; _b = "    return rows or [dict(base"
assert _src.count(_a) == 1 and _src.count(_b) == 1
_src = _src.replace(_a, "        _DUMP.setdefault('cands', {})[mode] = [(c[0]['cid'], c[1], c[2]) for c in cands]\n" + _a)
_src = _src.replace(_b, "    _DUMP.update({k_: v_ for k_, v_ in locals().items() if k_ != 'cands'})\n" + _b)
NS = dict(G.__dict__); NS['_DUMP'] = {}; exec(compile(_src, 'one_dump', 'exec'), NS); ONE = NS['one']


def scores(exs):
    """held-out candidate probabilities for the example scans (outer fold of their site), as in s1_clf_decide_lesion.run"""
    import s1_clf_quick as Q, s1_clf_validate as V, s1_clf_decide as CD
    d, X = Q.build(); d['expl'] = d.member == 'explained'; d['group'] = d.group.astype(str); d['unit'] = d.site
    cols = V.sets(list(X.columns))[FSET]
    les = pd.read_csv(os.path.join(Q.L, 'decision_s1', 'lesions', 'lesions.csv')); les = les[les.note.isna() | (les.note == '')]
    scans = set(zip(les.ds, les.case.astype(str)))
    tr_all = (~d.tumour_free) & d.in_scope & d.lab.isin(['T', 'F']) & pd.Series([(u, v) in scans for u, v in zip(d.ds, d.case)], index=d.index)
    out = {}
    for ds, case, mode in exs:
        s = d[(d.ds == ds) & (d.case == case)].site.iloc[0]
        te = (d.ds == ds) & (d.case == case) & (d['mode'] == mode)
        p = CD.fitpred(d, X, cols, tr_all & (d.unit != s), te)
        out[(ds, case, mode)] = dict(zip(d[te].cid.astype(int), map(float, p)))
        gt = CD.group_table(d[te], pd.Series(p, index=d[te].index)); gt['group'] = gt.group.astype(str)
        ref = pd.read_csv(GRP, low_memory=False); ref['case'] = ref.case.astype(str); ref['group'] = ref.group.astype(str)
        ref = ref[(ref.ds == ds) & (ref.case == case) & (ref['mode'] == mode)]
        m = gt.merge(ref[['group', 'S']], on='group', suffixes=('', '_ref'))
        print(f'{ds}/{case}/{mode}: site {s}; group S max |diff| vs groups.csv = {np.nanmax(np.abs(m.S - m.S_ref)):.2e}', flush=True)
    return out


def pack(m):
    return np.packbits(m.ravel()), np.array(m.shape)


def extract(kb, ds, case, mode, p):
    NS['_DUMP'].clear(); rows = ONE(kb, ds, case, False); D = NS['_DUMP']
    ref = pd.read_csv(os.path.join(G.OUTD, 'design_r.csv'), low_memory=False); ref['case'] = ref.case.astype(str)
    ref = ref[(ref.ds == ds) & (ref.case == case) & (ref['mode'] == mode)].set_index('cid')
    R = pd.DataFrame([r for r in rows if r.get('mode') == mode]).set_index('cid')
    for c in ('member', 'V', 'W', 'R', 'group'):
        assert (R.loc[ref.index, c].astype(str) == ref[c].astype(str)).all(), c
    cands = D['cands'][mode]; shp = D['shp']; sp = D['sp']
    lab = np.zeros(shp, np.int16)
    for cid, pad, cb in cands: lab[pad][cb] = cid
    nz = np.argwhere(lab > 0); mg = [int(np.ceil(25 / s)) for s in sp]
    roi = tuple(slice(max(0, a - k), min(n, b + 1 + k)) for a, b, k, n in zip(nz.min(0), nz.max(0), mg, shp))
    img = nib.load(D['ip']); X = np.asanyarray(img.dataobj); X = X[..., 0] if X.ndim == 4 else X
    full_roi = tuple(slice(c.start + r.start, c.start + r.stop) for c, r in zip(D['crop'], roi))
    arr = dict(img=np.asarray(X[full_roi], np.float32), cand=lab[roi], sp=np.array(sp), sax=np.array(D['sax']))
    arr['expert'], arr['expert_shape'] = pack(D['T'][roi])
    organs = []
    for w in sorted(set(D['W_core']) | set(D['W_terr'])):
        c = D['W_core'].get(w); t = D['W_terr'].get(w)
        cm = c.win(roi) if c is not None else np.zeros(lab[roi].shape, bool); tm = t.win(roi) if t is not None else np.zeros_like(cm)
        if not (cm.any() or tm.any()): continue
        k = len(organs); arr[f'core{k}'], _ = pack(cm); arr[f'terr{k}'], _ = pack(tm)
        organs.append(dict(k=k, name=w, category=D['W_cat'].get(w), core_ml=float(cm.sum() * np.prod(sp) / 1000)))
    for cat, m in D['C'].items():
        if m[roi].any(): arr[f'cont_{cat}'], _ = pack(m[roi])
    if D['EXc'][roi].any(): arr['excluded'], _ = pack(D['EXc'][roi])
    meta = json.load(open(os.path.join(G.ANAT, f'{ds}/{case}.json')))
    checks = [dict(entity=o['entity'], side=o['side'], mu=o['mu'], flags=o['flags'], agents=o['agents'],
                   usable=bool(o['mu'] > 0 and not any(f.split(':')[0].split(' ')[0] in G.EXCL_FLAGS for f in o['flags'])))
              for o in meta['organs']]
    pairs = []
    for q in meta['pairs']:
        if q['a'] in D['hk'] and q['b'] in D['hk']:
            pairs.append(dict(a=D['hk'][q['a']][1], b=D['hk'][q['b']][1], ml=q['ml'],
                              cat=G.category(kb, D['hk'][q['a']][0]['entity'], D['hk'][q['b']][0]['entity'])))
    grp = pd.read_csv(GRP, low_memory=False); grp['case'] = grp.case.astype(str)
    grp = grp[(grp.ds == ds) & (grp.case == case) & (grp['mode'] == mode)]
    J = dict(ds=ds, case=case, mode=mode, mod=meta.get('modality'), site=str(ref.site.iloc[0]), organs=organs, checks=checks,
             pairs=pairs, consistency=meta.get('consistency'), roi=[[r.start, r.stop] for r in roi],
             cands=[dict(cid=int(i), p=p.get(int(i)), **{k: (v.item() if hasattr(v, 'item') else v) for k, v in R.loc[i].items()
                                                         if k in ('ml', 'lab', 'in_scope', 'dom', 'dom_share', 'host', 'host_cat', 'thick_mm', 'member', 'V', 'W', 'R',
                                                                  'group', 'group_n', 'ld_mm', 'measurable', 'bord_encl', 'bord_encl_org', 'bord_cont', 'bord_cont_org')})
                    for i in ref.index],
             groups=grp[['group', 'S', 'S_elig', 'all_expl', 'truth', 'dec_det', 'dec_scr', 't_det', 't_scr']].to_dict('records'))
    stem = os.path.join(OD, f'{ds}__{case}__{mode}'.replace('+', 'p'))
    np.savez_compressed(stem + '.npz', **arr); json.dump(J, open(stem + '.json', 'w'), indent=1, default=str)
    print('saved', stem, {k: v.shape for k, v in arr.items() if k in ('img', 'cand')}, flush=True)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--ex', required=True); ap.add_argument('--scores_only', action='store_true'); a = ap.parse_args()
    exs = [tuple(e.split('/')) for e in a.ex.split(',')]; os.makedirs(OD, exist_ok=True)
    P = scores(exs)
    if a.scores_only: return
    kb = KnowledgeBase.load(f'{G.KBD}/knowledge_base')
    for ds, case, mode in exs: extract(kb, ds, case, mode, P[(ds, case, mode)])


if __name__ == '__main__':
    main()
