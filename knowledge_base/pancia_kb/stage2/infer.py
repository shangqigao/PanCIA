"""Stage 2, graph v20: the inference model (b) on one window (31 Dec 2026). The model was fixed on 31 Dec (claude/stage2_v20_full_evaluation_2026-12-30.md).

Per accepted group L of the window:   s_L = P(g_in > 0) (calibrated stage-1 probability), q(g_in | g_in > 0), q(g_out) (cred.py).
Per voxel:   pi_L,v  geometric posterior given the outline and the hosts (probability that an expert labels v as tumour, group present);
             pi~_L,v pi_L shifted inside the outline to the mean g_in; E[pi~] integrates g_in over its Beta (and the organ-level offset on route OOD).
Outputs:     cond_v = 1 - prod_L (1 - E[pi~_L,v])            the segmentation map: tumour extent if the groups are tumours
             marg_v = 1 - prod_L (1 - s_L E[pi~_L,v])        the tumour probability (probability 0 for a group with g_in = 0)
             samples of the extent: z_L ~ Bernoulli(s_L), g_in,L ~ q, a_v = kappa Phi^-1(p_v) + sigma_zeta zeta_v, S_v = 1[a_v > 0]
             (1 Jan 2027, user: no voxel-wise noise in a. The expert label is t_v = 1[a_v + m_v > 0] with voxel-wise label noise m_v of variance
             kappa^2 - sigma_zeta^2; the distribution of the expert labels, and with it every fitted value and score, is unchanged. The voxel-wise
             variation belongs to the labelling, so a sample is a coherent outline. With one expert per scan the smooth part of the expert's
             variation cannot be told from zeta: a sample is an outline an expert could draw, without the voxel-level jitter.)
             volume of group L: z_L g_in,L n_L / g_out,L (n_L = volume of the outline in the region); g_out acts on the volume only.
Region: {1 - prod_L (1 - pi_L) >= 0.02}. Groups of one window are combined by noisy-or. The scores of s2c_eval.py are reproduced exactly by `maps`
(scripts/stage2/s2_infer_check.py)."""
import numpy as np
from scipy.special import ndtri
from . import cred as CR

PI_MIN = 0.02; NS_VOL = 400; Q = (0.1, 0.5, 0.9); MIN_FIELD = 30


def maps(piL, qL, les, keep=None):
    """piL, qL: per accepted group, values on the window's voxels (bwin.windows); les: per group dict(rho, g_in=(mu, phi, tau), g_out=(mu, phi, tau));
    keep: groups to use (evaluation hides the groups that cannot be judged); default all."""
    J = [i for i in range(len(piL)) if keep is None or keep[i]]
    PL = [np.clip(np.asarray(piL[i], np.float64), 1e-6, 1 - 1e-6) for i in J]; IN = [np.asarray(qL[i]) > 0 for i in J]; L = [les[i] for i in J]
    EX = [CR.expect_shift(PL[k], IN[k], *CR.nodes(*L[k]['g_in'])) for k in range(len(J))]
    return dict(J=J, PL=PL, IN=IN, L=L, EX=EX, pi=CR.noisy_or(PL), cond=CR.noisy_or(EX), marg=CR.noisy_or([L[k]['rho'] * EX[k] for k in range(len(J))]))


def volumes(m, reg, vox_ml, rng, ns=NS_VOL):
    """per group and for the window: quantiles (0.1, 0.5, 0.9) of the volume in ml, given the group is a tumour and marginally"""
    n_in = np.array([(m['IN'][k] & reg).sum() for k in range(len(m['J']))], float); s = np.array([l['rho'] for l in m['L']])
    gi = np.stack([CR.draw_g(*l['g_in'], rng, ns) for l in m['L']]); go = np.stack([CR.draw_g(*l['g_out'], rng, ns, lo=0.05, hi=0.99) for l in m['L']]); z = rng.random((len(s), ns)) < s[:, None]
    v = gi * n_in[:, None] / go * vox_ml; qf = lambda x: [float(a) for a in np.quantile(x, Q)]
    return dict(groups=[dict(outline_ml=float(n_in[k] * vox_ml), present=qf(v[k]), marginal=qf(z[k] * v[k])) for k in range(len(s))], window=qf((z * v).sum(0)), window_present=qf(v.sum(0)), p_zero=float((~z).all(0).mean()))


def samples(m, reg, coords, sp, k, rng, seed=11, n_var=40):
    """k samples of the tumour extent on the region (bool, shape (k, reg.sum())), drawn jointly over the groups of the window, with their draws"""
    from . import fieldV as FV
    sigma, ell = CR.field_fit(); F = FV.VoxField(np.asarray(coords)[reg], np.asarray(sp, float), seed=seed, n_var=n_var, ell=ell); Z = F.draw(k)
    n = len(m['pi']); one = np.ones(n); zero = np.zeros(n); out = np.zeros((k, int(reg.sum())), bool); draws = []
    for i in range(k):
        z = rng.random(len(m['J'])) < np.array([l['rho'] for l in m['L']]); g = [float(CR.draw_g(*l['g_in'], rng, 1)[0]) for l in m['L']]
        p = np.clip(CR.noisy_or([CR.shift_inside(m['PL'][j], m['IN'][j], one, g[j]) if z[j] else zero for j in range(len(m['J']))])[reg], 1e-6, 1 - 1e-6)
        out[i] = CR.KT * ndtri(p) + sigma * Z[i] > 0; draws.append(dict(present=[bool(v) for v in z], g_in=[round(v, 3) for v in g]))
    return out, draws


def report(m, groups, vol):
    """one entry per accepted group: what stage 2 says about its outline"""
    out = []
    for k, i in enumerate(m['J']):
        l = m['L'][k]; qi = CR.quantile([0.1, 0.9], l['g_in'][0], l['g_in'][1], l['g_in'][2])[0]; qo = CR.quantile([0.1, 0.9], l['g_out'][0], l['g_out'][1], l['g_out'][2])[0]
        out.append(dict(group=str(groups[i]), p_tumour=round(float(l['rho']), 4),
                        g_in=dict(mean=round(float(l['g_in'][0]), 4), interval80=[round(float(qi[0]), 3), round(float(qi[1]), 3)]),
                        g_out=dict(mean=round(float(l['g_out'][0]), 4), interval80=[round(float(qo[0]), 3), round(float(qo[1]), 3)]),
                        outline_ml=round(vol['groups'][k]['outline_ml'], 3), volume_ml_if_tumour=[round(v, 3) for v in vol['groups'][k]['present']], volume_ml=[round(v, 3) for v in vol['groups'][k]['marginal']]))
    return out


def run_window(w, les, n_samples, rng):
    """the whole window: maps on its voxels, region, volumes, samples, per-group report"""
    m = maps(w['piL'], w['qL'], les); reg = m['pi'] >= PI_MIN; sp = np.asarray(w['meta']['sp'], float); vox = float(np.prod(sp) / 1000.0); vol = volumes(m, reg, vox, rng)
    S, draws = samples(m, reg, w['coords'], sp, n_samples, rng) if n_samples and reg.sum() >= MIN_FIELD else (np.zeros((0, int(reg.sum())), bool), [])          # no field on a region of a few voxels
    return dict(reg=reg, cond=m['cond'], marg=m['marg'], samples=S, draws=draws, volume=vol, groups=report(m, w['meta']['groups'], vol), vox_ml=vox)
