"""Regression test: the inference core (pancia_kb/stage2/infer.py) against the evaluation code (s2c_eval.eval_window) on the same windows.
For each scan the scores of the segmentation map ('pi_g') and of the tumour probability ('full') are recomputed from infer.maps with the
evaluation's choice of groups and region, and compared with what eval_window returns.   python s2_infer_check.py --route ID [--n 6]"""
import os, sys, json, argparse
K0 = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, K0); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--route', default='ID'); ap.add_argument('--setting', default='BP+VT'); ap.add_argument('--n', type=int, default=6); ap.add_argument('--budget', type=float, default=1e9); a = ap.parse_args()
    import pandas as pd, time
    from pancia_kb import KnowledgeBase
    from pancia_kb.stage2 import paths, bwin as BW, expert as EX, cred as CR, infer as INF
    import s2g_build as SB, s2c_eval as EV
    man = json.load(open(os.path.join(paths.out_dir('bfield'), f'v8fit_{a.route}.manifest.json'))); picks = man['picks']['eval'][::max(1, len(man['picks']['eval']) // a.n)][:a.n]
    kb = KnowledgeBase.load(os.path.join(paths.kb_dir(), 'knowledge_base')); R_ = os.path.join(BW.LED(), BW.RUNS[a.route]); M = CR.Model(); t00 = time.time()
    c = pd.read_csv(os.path.join(R_, 'cands.csv'), low_memory=False); g = pd.read_csv(os.path.join(R_, 'groups.csv'), low_memory=False)
    for x_ in (c, g): x_['case'] = x_.case.astype(str); x_['group'] = x_.group.astype(str)
    d = CR.stage1_candidates(); d = d[d['mode'] == a.setting]; H = CR.host_rows(a.route) or CR.host_rows('ID'); worst = 0.0; nw = 0
    for ds, case in picks:
        if time.time() - t00 > a.budget: break
        key = f'{ds}/{case}'; site = EX.SITE_OF[ds]; fit = json.load(open(os.path.join(paths.out_dir('validation_g2', 'folds'), f'fit_{site}.json'))); gg = g[(g.ds == ds) & (g.case == case) & (g.tumour_free.astype(str) != 'True')]
        s1 = BW.load_stage1(kb, ds, case, a.setting, a.route, c[(c.ds == ds) & (c.case == case)], gg)
        if s1 is None: continue
        E = SB.expert(ds, case, tuple(s1['shape'])); acc = gg[(gg['mode'] == a.setting) & (gg.dec_det == 'accepted')]; truth = {str(r_.group): str(r_.truth) for r_ in acc.itertuples()}
        pc = {str(L['group']): CR.rho_group(L['p_cal']) for L in s1['lesions']}; dd = d[(d.ds == ds) & (d.case == case)]
        for w in BW.windows(s1, fit, E, SB, truth=truth):
            les = []
            for gid in w['meta']['groups']:
                m = dd[dd.group == str(gid)]; X = pd.DataFrame([CR.group_features(m, H.get((key, a.setting, str(gid)), {})) if len(m) else {k: np.nan for k in CR.FEAT}])[CR.FEAT]; pr = M.params(X, a.route, site, scan=key)
                les.append(dict(rho=pc[str(gid)], g_in=(float(pr['g_in'][0][0]), pr['g_in'][1], pr['g_in'][2]), g_out=(float(pr['g_out'][0][0]), pr['g_out'][1], pr['g_out'][2])))
            r = EV.eval_window(w, les, 0, np.random.default_rng(7), 10 ** 9, print)
            if r is None: continue
            tr = list(w['meta']['truth']); keep = [v in ('T', 'F') for v in tr]; hidden = np.zeros(len(w['t']), bool)
            for i, v in enumerate(tr):
                if not keep[i]: hidden |= np.asarray(w['piL'][i]) >= EV.PI_MIN
            mp = INF.maps(w['piL'], w['qL'], les, keep); reg = (mp['pi'] >= EV.PI_MIN) & ~hidden; t = np.asarray(w['t'], bool)[reg]; dif = []
            for nm, arr in (('pi_g', mp['cond']), ('full', mp['marg']), ('pi', mp['pi'])):
                p = np.clip(arr[reg], 1e-6, 1 - 1e-6); dif += [abs(EV.nll(p, t) - r['scores'][nm]['ll']), abs(float(p.sum() * r['vox_ml']) - r['scores'][nm]['ml']), abs((EV.dice(p >= 0.5, t) or 0) - (r['scores'][nm]['dice'] or 0))]
            worst = max(worst, max(dif)); nw += 1; print(f"{key}: region {int(reg.sum())} voxels (evaluation {r['n']}), groups kept {sum(keep)} of {len(keep)}; largest difference of a score {max(dif):.2e}", flush=True)
    print(f'windows compared {nw}; largest difference over all scores {worst:.2e}  ->  ' + ('IDENTICAL' if worst < 1e-9 else 'DIFFERENT'))


if __name__ == '__main__': main()
