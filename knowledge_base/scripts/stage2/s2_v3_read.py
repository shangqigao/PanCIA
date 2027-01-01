"""Stage 2 (frozen v20) on the held-back scans v3: the label-free sanity report and the pre-registered read
(claude/stage2_v3_reading_rule_preregistration_2027-01-01.md).

  python s2_v3_read.py --sanity     no expert label is read: scans, accepted groups, missing features and the distribution of the predicted
                                    quantities on v3 against the training scans  ->  PanCIA_outputs/stage2/v3_read/sanity.txt
  python s2_v3_read.py --report     the read: endpoints P1-P4 with their criteria from the evaluation records written by
                                    s2c_eval.py --source v3 (run_s2_v3_read.sh)  ->  v3_read/report.txt; refuses when the report exists
  python s2_v3_read.py --check-on-training    the same endpoint code on the development evaluation of the training scans (no v3 file is
                                    opened): must give the development values"""
import os, sys, json, glob, time, argparse
K0 = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, K0); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
SETTINGS = ('BP+VT', 'BP', 'VT'); NB = 2000


def records(O, route, tag):
    R = list({r['scan']: r for r in (json.loads(l) for p in sorted(glob.glob(os.path.join(O, f'eval_{route}{tag}.part*.jsonl'))) for l in open(p))}.values())
    return R, [r for r in R if r['windows']]


def pooled(r, v, key='ll', cnt='n'):
    ws = [(w[cnt], w['scores'][v][key]) for w in r['windows'] if w['scores'][v][key] is not None and w[cnt] > 0]; return sum(a * b for a, b in ws) / sum(a for a, _ in ws) if ws else None


def site_mean(R, f):
    per = {}
    for r in R:
        v = f(r)
        if v is not None: per.setdefault(r['site'], []).append(v)
    return float(np.mean([np.mean(v) for v in per.values()])) if per else float('nan')


def rel_change(R):          # P1, P2: expert-label log loss, full model against pi alone (windows pooled by voxels within a scan, scans equal within a site, sites equal)
    a = site_mean(R, lambda r: pooled(r, 'pi')); b = site_mean(R, lambda r: pooled(r, 'full')); return (b - a) / a


def coverage(R):          # P3: share of windows whose expert volume lies in the 80 % interval of the window volume
    x = [w['vol']['full'][0] <= w['expert_ml'] <= w['vol']['full'][2] for r in R for w in r['windows']]; return float(np.mean(x)) if x else float('nan')


def boot(R, stat, rng):
    by = {}
    for r in R: by.setdefault(r['site'], []).append(r)
    out = []
    for _ in range(NB):
        S = [by[s][i] for s in by for i in rng.integers(0, len(by[s]), len(by[s]))]; out.append(stat(S))
    return float(np.nanpercentile(out, 2.5)), float(np.nanpercentile(out, 97.5))


def groups_true(RS, phi):
    """true accepted groups of the three outline versions: (site, scan, predicted mean, actual g_in, 80 % interval of the Beta part)"""
    from pancia_kb.stage2 import cred as CR
    G = [dict(site=r['site'], scan=r['scan'], mu=l['mu_in'], g=l['g_in']) for R in RS for r in R for w in r['windows'] for l in w['lesions'] if l['truth'] == 'T' and l['g_in'] is not None and l['n_in'] >= 20]
    if G:
        q = CR.quantile([0.1, 0.9], np.array([x['mu'] for x in G]), phi, 0.0)
        for x, qq in zip(G, q): x['lo'], x['hi'] = float(qq[0]), float(qq[1])
    return G


def cred_stats(G):
    """(a) coverage of the 80 % interval of g_in (sites equal, scans equal within a site, groups equal within a scan); (b) AUC of the predicted mean for over-drawn groups"""
    per = {}
    for x in G: per.setdefault(x['site'], {}).setdefault(x['scan'], []).append(x['lo'] <= x['g'] <= x['hi'])
    cov = float(np.mean([np.mean([np.mean(v) for v in sc.values()]) for sc in per.values()])) if per else float('nan')
    y = np.array([x['g'] < 0.6 for x in G]); s = -np.array([x['mu'] for x in G])
    if y.sum() == 0 or (~y).sum() == 0: return cov, float('nan')
    from scipy.stats import rankdata
    rk = rankdata(s); auc = float((rk[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum())); return cov, auc


def boot_groups(G, rng):
    by = {}
    for x in G: by.setdefault(x['site'], {}).setdefault(x['scan'], []).append(x)
    c, a = [], []
    for _ in range(NB):
        S = [x for s in by for k in (lambda ks: [ks[i] for i in rng.integers(0, len(ks), len(ks))])(sorted(by[s])) for x in by[s][k]]
        # a scan drawn twice counts twice in the AUC; for the coverage its groups are pooled under one key per draw
        per = {}
        for j, x in enumerate(S): per.setdefault(x['site'], {}).setdefault(x['scan'], []).append(x['lo'] <= x['g'] <= x['hi'])
        c.append(float(np.mean([np.mean([np.mean(v) for v in sc.values()]) for sc in per.values()]))); a.append(cred_stats(S)[1])
    return (float(np.nanpercentile(c, 2.5)), float(np.nanpercentile(c, 97.5))), (float(np.nanpercentile(a, 2.5)), float(np.nanpercentile(a, 97.5)))


def endpoints(O, tags, log, phi):
    """tags: {setting: tag of the evaluation records, route ID}. Returns the verdicts."""
    rng = np.random.default_rng(20270101); RS = {}; ok = {}
    for st in SETTINGS:
        allr, R = records(O, 'ID', tags[st]); RS[st] = R
        log(f"{st}: scans in the records {len(allr)}, with a scored window {len(R)}, errors {sum('error' in r for r in allr)} ({sum('no accepted group' in str(r.get('error')) for r in allr)} without an accepted group), windows {sum(len(r['windows']) for r in R)}")
    log('')
    for nm, st in (('P1', 'BP+VT'), ('P2', 'BP')):
        v = rel_change(RS[st]); lo, hi = boot(RS[st], rel_change, rng); ok[nm] = hi < 0
        log(f"{nm} expert-label log loss, full model against pi alone, {st}: {100 * v:+.1f} % (95 % interval {100 * lo:+.1f} to {100 * hi:+.1f}); pi {site_mean(RS[st], lambda r: pooled(r, 'pi')):.4f} -> full {site_mean(RS[st], lambda r: pooled(r, 'full')):.4f}.  Criterion (upper bound < 0): {'MET' if ok[nm] else 'NOT MET'}")
    v = rel_change(RS['VT']); lo, hi = boot(RS['VT'], rel_change, rng)
    log(f"   VT (expectation stated in advance: no decrease; not a criterion): {100 * v:+.1f} % ({100 * lo:+.1f} to {100 * hi:+.1f})" + ('  -> a decrease with the interval below 0: NOT as expected' if hi < 0 else '  -> as expected'))
    v = coverage(RS['BP+VT']); lo, hi = boot(RS['BP+VT'], coverage, rng); ok['P3'] = hi >= 0.80
    log(f"P3 coverage of the 80 % interval of the window volume, BP+VT: {v:.3f} (95 % interval {lo:.3f} to {hi:.3f}).  Criterion (interval contains 0.80 or lies above): {'MET' if ok['P3'] else 'NOT MET'}")
    for st in ('BP', 'VT'): log(f"   {st}: {coverage(RS[st]):.3f}")
    G = groups_true(list(RS.values()), phi); cov, auc = cred_stats(G); (cl, ch), (al, ah) = boot_groups(G, rng); ok['P4a'] = ch >= 0.80; ok['P4b'] = al > 0.5
    log(f"P4 credibility of the true accepted groups, three outlines pooled: {len(G)} groups in {len({x['scan'] for x in G})} scans; over-drawn (actual g_in < 0.6) {sum(x['g'] < 0.6 for x in G)}")
    log(f"   (a) coverage of the 80 % interval of g_in: {cov:.3f} (95 % interval {cl:.3f} to {ch:.3f}).  Criterion (contains 0.80 or lies above): {'MET' if ok['P4a'] else 'NOT MET'}")
    log(f"   (b) AUC of the predicted mean for over-drawn groups: {auc:.3f} (95 % interval {al:.3f} to {ah:.3f}).  Criterion (lower bound > 0.5): {'MET' if ok['P4b'] else 'NOT MET'}")
    return ok


def sanity(a):
    import pandas as pd
    from pancia_kb.stage2 import paths, cred as CR, sources as SO
    O = paths.out_dir('credibility'); OUT = paths.out_dir('v3_read'); fh = open(os.path.join(OUT, 'sanity.txt'), 'w')
    def log(s): print(s); fh.write(s + '\n')
    log(f"Sanity report of the label-free preparation on v3 ({time.strftime('%Y-%m-%d %H:%M:%S')}). No expert label and no truth column is read.")
    prob = []          # automatic gate (1 Jan 2027): conditions under which the read may follow without a person looking at this report
    qs = lambda v: ' / '.join(f'{x:.2f}' for x in np.quantile(v, [0.1, 0.25, 0.5, 0.75, 0.9])) if len(v) else 'none'
    T = pd.read_csv(os.path.join(O, 'group_table.csv'), dtype={'case': str, 'group': str})
    for src in ('v3', 'v3tf'):
        c, g = SO.tables(src, 'ID'); sc = SO.scans(src, 'ID', g); d = SO.candidates(src, 'ID'); H = SO.host_rows(src, 'ID'); log(f'\n===== {src}: {len(sc)} scans in the stage-1 table; host-relative rows {len(H)}')
        he = [json.loads(l) for f in glob.glob(os.path.join(O, SO.hostgeo_tag(src, 'ID') + '.part*.jsonl')) for l in open(f)]; log(f"host-relative geometry: scans {len(he)}, errors {sum('error' in r for r in he)}")
        tfm_ = g.tumour_free.astype(str) == 'True'; need = {f'{x}/{y}' for x, y in zip(g.ds[(g.dec_det == 'accepted') & (tfm_ if SO.tumour_free(src) else ~tfm_)], g.case[(g.dec_det == 'accepted') & (tfm_ if SO.tumour_free(src) else ~tfm_)])}
        if len(need - {r['scan'] for r in he}) > 2 or sum('error' in r for r in he) > 2: prob.append(f"{src}: host-relative geometry missing for {len(need - {r['scan'] for r in he})} scans, errors {sum('error' in r for r in he)}")
        for st in SETTINGS:
            tfm = g.tumour_free.astype(str) == 'True'; acc = g[(g['mode'] == st) & (g.dec_det == 'accepted') & (tfm if SO.tumour_free(src) else ~tfm)]; per = acc.groupby(['ds', 'case']).size()
            reps = [json.load(open(f)) for f in glob.glob(os.path.join(paths.root('outputs'), 'stage2', f'v20_{src}', 'ID', st, '*', '*__report.json'))]; gr = [x for r in reps for w in r['windows'] for x in w['groups']]
            log(f"-- {st}: scans with an accepted group {len(per)} of {len(sc)}; accepted groups {len(acc)} (per scan median {np.median(per) if len(per) else 0:.0f}, largest {per.max() if len(per) else 0}); inference reports {len(reps)} (without an accepted group {sum('note' in r for r in reps)}); groups in the reports {len(gr)}; wrong fit or version {sum(r.get('fit') != 'final' or not r.get('frozen') for r in reps)}")
            if len(sc) - len(reps) > 2: prob.append(f'{src} {st}: {len(sc) - len(reps)} scans without an inference report')
            if sum(r.get('fit') != 'final' or not r.get('frozen') for r in reps): prob.append(f'{src} {st}: reports not made with the final models of a frozen version')
            dd = d[d['mode'] == st]; idx = {k: x for k, x in dd.groupby(['ds', 'case', 'group'])}; rows = []; nohost = 0
            for r_ in acc.itertuples():
                m = idx.get((r_.ds, str(r_.case), str(r_.group))); h = H.get((f'{r_.ds}/{r_.case}', st, str(r_.group)), {}); nohost += not h
                if m is not None: rows.append(CR.group_features(m, h))
            X = pd.DataFrame(rows)[CR.FEAT] if rows else pd.DataFrame(columns=CR.FEAT); Tt = T[T.setting == st][CR.FEAT]
            mis = {k: (float(X[k].isna().mean()), float(Tt[k].isna().mean())) for k in CR.FEAT}; big = {k: v for k, v in mis.items() if abs(v[0] - v[1]) > 0.10}
            log(f"   accepted groups without stage-1 candidate rows {len(acc) - len(rows)}, without a host-relative row {nohost}; features whose missing share differs by more than 0.10 from the TRUE accepted groups of the training scans (here: all accepted groups / training: true groups): " + (', '.join(f'{k} {v[0]:.2f} / {v[1]:.2f}' for k, v in big.items()) or 'none'))
            if len(acc) - len(rows) > 0: prob.append(f'{src} {st}: {len(acc) - len(rows)} accepted groups without stage-1 candidate rows')
            if len(acc) and nohost / len(acc) > 0.05: prob.append(f'{src} {st}: {nohost} of {len(acc)} accepted groups without a host-relative row')
            tr = [l for f in glob.glob(os.path.join(O, f'eval_ID_training_{st}.part*.jsonl')) for l_ in open(f) for w in json.loads(l_)['windows'] for l in w['lesions']]
            if gr:
                log(f"   probability of a tumour (quantiles 0.1 / 0.25 / 0.5 / 0.75 / 0.9): here {qs([x['p_tumour'] for x in gr])}; training (all judged accepted groups) {qs([l['rho'] for l in tr])}")
                log(f"   predicted mean of g_in: here {qs([x['g_in']['mean'] for x in gr])}; training {qs([l['mu_in'] for l in tr])}")
                log(f"   predicted mean of g_out: here {qs([x['g_out']['mean'] for x in gr])}; training {qs([l['mu_out'] for l in tr])}")
                if src == 'v3' and tr:
                    for nm, a_, b_ in (('g_in', [x['g_in']['mean'] for x in gr], [l['mu_in'] for l in tr]), ('g_out', [x['g_out']['mean'] for x in gr], [l['mu_out'] for l in tr])):
                        if abs(np.median(a_) - np.median(b_)) > 0.10: prob.append(f'v3 {st}: median predicted {nm} {np.median(a_):.2f} against {np.median(b_):.2f} on the training scans')
                vm = [w['volume_ml'][1] for r in reps for w in r['windows']]; vc = [w['volume_ml_if_tumours'][1] for r in reps for w in r['windows']]
                log(f"   window volume, median of the distribution (ml): with the probability of a tumour {qs(vm)}; if the groups are tumours {qs(vc)}; mean probability of no tumour in a window {np.mean([w['p_no_tumour'] for r in reps for w in r['windows']]):.2f}")
    log('\nAutomatic gate (no more than 2 scans per outline without geometry or report; final models of a frozen version; every accepted group with stage-1 rows; at most 5 % of the groups without a host-relative row; median predicted g_in and g_out within 0.10 of the training scans):')
    log('GATE: PASSED' if not prob else 'GATE: NOT PASSED\n   ' + '\n   '.join(prob)); fh.close()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--sanity', action='store_true'); ap.add_argument('--report', action='store_true'); ap.add_argument('--check-on-training', dest='chk', action='store_true'); a = ap.parse_args()
    from pancia_kb.stage2 import paths
    O = paths.out_dir('credibility'); phi = float(json.load(open(paths.param_path('stage2_cred_fit.json')))['targets']['g_in']['phi_id'])
    if a.sanity: return sanity(a)
    if a.chk:
        print('endpoint code on the development evaluation of the training scans (fold models; no v3 file is opened):'); endpoints(O, {st: f'_training_{st}' for st in SETTINGS}, print, phi); return
    assert a.report, 'choose --sanity, --report or --check-on-training'
    import s2c_eval as EV
    OUT = paths.out_dir('v3_read'); rp = os.path.join(OUT, 'report.txt')
    if os.path.exists(rp): sys.exit(f'{rp} exists: v3 has been read; it is read once')
    tags = {st: f'_v3_{st}' for st in SETTINGS}; n = {st: len(records(O, 'ID', tags[st])[0]) for st in SETTINGS}
    if min(n.values()) < 160: sys.exit(f'the evaluation records are incomplete ({n}; 160 scans per outline expected): finish run_s2_v3_read.sh first')
    lines = []
    def log(s): print(s); lines.append(s)
    man = json.load(open(os.path.join(paths.frozen_dir(), 'manifest.json'))) if paths.frozen_dir() else None
    log(f"Stage 2 on v3: the pre-registered read ({time.strftime('%Y-%m-%d %H:%M:%S')}). Frozen version {man['version'] + ' of ' + man['frozen'] if man else 'NONE (not valid)'}; final models, route ID; rule: claude/stage2_v3_reading_rule_preregistration_2027-01-01.md")
    log(f'95 % intervals: {NB} bootstrap resamples of scans within site.\n'); ok = endpoints(O, tags, log, phi)
    log('\nREADING: ' + ('P1-P4 all hold: stage 2 REPLICATES on the held-back scans.' if all(ok.values()) else 'NOT all endpoints hold; failing: ' + ', '.join(k for k, v in ok.items() if not v) + '. Reported as failures; nothing is changed.'))
    log('\n================ reported without a criterion ================')
    for route in ('ID', 'OOD'):
        for st in SETTINGS:
            if not records(O, route, tags[st])[1]: log(f'\n--- route {route}, {st}: no records'); continue
            log(f"\n--- route {route}, {st}" + (' (the model of all sites with the OOD precision and the organ-level offset integrated: as if the type were unseen)' if route == 'OOD' else '')); EV.report(route, log, tags[st])
    reps = {st: [json.load(open(f)) for f in glob.glob(os.path.join(paths.root('outputs'), 'stage2', 'v20_v3tf', 'ID', st, '*', '*__report.json'))] for st in SETTINGS}
    log('\n--- tumour-free scans (135; never used in a stage-2 fit): volume per scan from the inference outputs, median of the distribution summed over the windows (ml)')
    for st in SETTINGS:
        a1 = [sum(w['volume_ml_if_tumours'][1] for w in r['windows']) for r in reps[st]]; a2 = [sum(w['volume_ml'][1] for w in r['windows']) for r in reps[st]]; a3 = [sum(w['volume_ml'][2] for w in r['windows']) for r in reps[st]]
        if a1: log(f"   {st}: scans {len(a1)} ({sum(1 for r in reps[st] if r['windows'])} with an accepted group); mean over scans: if the groups are tumours {np.mean(a1):.2f}; with the probability of a tumour {np.mean(a2):.2f} (0.9 quantile {np.mean(a3):.2f}); scans whose median volume is 0: {np.mean([v == 0 for v in a2]):.2f}")
    open(rp, 'w').write('\n'.join(lines) + '\n'); print('\nwritten', rp)


if __name__ == '__main__': main()
