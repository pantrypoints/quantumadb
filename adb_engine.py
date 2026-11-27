"""ADB benchmark engine (Kyrgyz Republic + Tajikistan) with year-varying hazard multipliers."""
import numpy as np
from scipy.linalg import expm

TAILS = {"KGZ": [.03883, .02331, .01790, .01184], "TJK": [.03925, .01743, .01332, .01043]}
T_USD = 80.0
SCENARIOS = {  # name: (m, precip_share, precip_mult, eq_sublimit, precip_sublimit)
    "adb-base": (1, 1, 1, 70, 10), "adb-independent": (0, 0, 1, 70, 10),
    "adb-common-shock": (2, 1, 1, 70, 10), "adb-rain-stress": (1, 1, 2, 70, 10),
    "adb-rain-cover": (1, 1, 1, 60, 20)}
TABLE5 = {  # E[L] $m, P(both pay), P(L>80), stop-loss $m, P(both exhausted)
    "adb-base": (10.06, .04414, .01205, 282355, .000032),
    "adb-independent": (10.06, .02716, .00719, 171266, .000004),
    "adb-common-shock": (10.06, .05053, .01607, 385043, .000044),
    "adb-rain-stress": (11.17, .07046, .01322, 306286, .000069),
    "adb-rain-cover": (9.97, .04414, .00700, 170927, .000032)}
TARGETS = ["E[loss] $m", "P(both pay)", "P(L>80m)", "Stop-loss USD", "P(both exhausted)"]


def cp_rates(t):
    t1, t2, t3, t4 = t
    p0, p1, p2, p3 = 1 - t1, t1 - t2, t2 - t3, t3 - t4
    Lam = -np.log(p0); l1 = p1 / p0
    l2 = p2 / p0 - l1**2 / 2
    l3 = p3 / p0 - l1 * l2 - l1**3 / 6
    return np.array([l1, l2, l3, Lam - l1 - l2 - l3])


BASE_R = {k: cp_rates(v) for k, v in TAILS.items()}


def eq_annual(r1, r2, c):
    L1, L2 = r1.sum(), r2.sum(); w1, w2 = r1 / L1, r2 / L2
    c = min(c, L1, L2); G = np.zeros((25, 25))
    for a in range(5):
        for b in range(5):
            i = a * 5 + b
            for k in range(1, 5):
                G[i, min(a + k, 4) * 5 + b] += (L1 - c) * w1[k - 1]
                G[i, a * 5 + min(b + k, 4)] += (L2 - c) * w2[k - 1]
                for m in range(1, 5):
                    G[i, min(a + k, 4) * 5 + min(b + m, 4)] += c * w1[k - 1] * w2[m - 1]
    G -= np.diag(G.sum(1))
    return expm(G)[0]


def pr_rates(g1=1.0, g2=1.0, mult=1.0, share=1.0, q=.02):
    mu = -np.log(1 - q) * mult
    m1, m2 = mu * g1, mu * g2
    return m1, m2, share * .25 * min(m1, m2)


def pr_annual(m1, m2, cr):
    p00 = np.exp(-(m1 + m2 - cr)); p01 = np.exp(-m1) - p00; p10 = np.exp(-m2) - p00
    return np.array([p00, p01, p10, 1 - p00 - p01 - p10])  # index r1*2+r2


def annual_dist(g1, g2, m=1, share=1, pmult=1, pg1=None, pg2=None):
    r1, r2 = BASE_R["KGZ"] * g1, BASE_R["TJK"] * g2
    c = m * .5 * (.075 * r1.sum() + .074 * r2.sum())
    pm1, pm2, cr = pr_rates(pg1 or g1, pg2 or g2, pmult, share)
    return np.kron(eq_annual(r1, r2, c), pr_annual(pm1, pm2, cr)), (r1, r2, c, pm1, pm2, cr)


_S = np.array([(a, b, r1, r2) for a in range(5) for b in range(5) for r1 in (0, 1) for r2 in (0, 1)])
_M = np.zeros((100, 100), int)
for _i, s in enumerate(_S):
    for _j, t in enumerate(_S):
        u = np.minimum(s + t, (4, 4, 1, 1)); _M[_i, _j] = (u[0] * 5 + u[1]) * 4 + u[2] * 2 + u[3]


def term_dist(annuals):
    cur = np.zeros(100); cur[0] = 1
    for ann in annuals:
        new = np.zeros(100); np.add.at(new, _M, np.outer(cur, ann)); cur = new
    return cur


def targets(dist, E, P):
    a, b, r1, r2 = _S.T
    L1, L2 = E * a / 4 + P * r1, E * b / 4 + P * r2; L = L1 + L2
    return np.array([dist @ L, dist @ ((L1 > 0) & (L2 > 0)), dist @ (L > T_USD),
                     1e6 * (dist @ np.maximum(L - T_USD, 0)), dist @ ((L1 == 80) & (L2 == 80))])


def run_exact(scn, g=((1, 1),) * 3):
    m, share, pm, E, P = SCENARIOS[scn]
    return targets(term_dist([annual_dist(g1, g2, m, share, pm)[0] for g1, g2 in g]), E, P)


def mc_inversion(scn, g, N, seed=0):
    """Classical baseline: three uniforms per path, inverted through each year's annual CDF."""
    m, share, pm, E, P = SCENARIOS[scn]; rng = np.random.default_rng(seed)
    S = np.zeros((N, 4), int)
    for g1, g2 in g:
        cdf = np.cumsum(annual_dist(g1, g2, m, share, pm)[0]); cdf[-1] = 1
        S = np.minimum(S + _S[np.searchsorted(cdf, rng.random(N))], (4, 4, 1, 1))
    idx = (S[:, 0] * 5 + S[:, 1]) * 4 + S[:, 2] * 2 + S[:, 3]
    return targets(np.bincount(idx, minlength=100) / N, E, P)


def mc_daily(scn, g, N, seed=0):
    """Daily 'quake / no quake', 'flood / no flood' flips. p = sin^2(theta/2) is the Ry-gate
    measurement probability, so this classically simulates the one-qubit-per-event circuit."""
    m, share, pm, E, P = SCENARIOS[scn]; rng = np.random.default_rng(seed)
    st = np.zeros((N, 4), int)
    for g1, g2 in g:
        _, (r1, r2, c, m1, m2, cr) = annual_dist(g1, g2, m, share, pm)
        c = min(c, r1.sum(), r2.sum()); cdf1, cdf2 = np.cumsum(r1 / r1.sum()), np.cumsum(r2 / r2.sum())
        for _ in range(365):
            for col, rb, ro1, ro2, cd1, cd2 in ((0, c, r1.sum() - c, r2.sum() - c, cdf1, cdf2),
                                                 (2, cr, m1 - cr, m2 - cr, None, None)):
                p = np.array([rb, ro1, ro2]) / 365
                th = 2 * np.arcsin(np.sqrt(p)); p = np.sin(th / 2) ** 2  # Ry(theta) -> measure |1>
                u = rng.random(N); b = u < p[0]; o1 = (u >= p[0]) & (u < p[0] + p[1])
                o2 = (u >= p[0] + p[1]) & (u < p.sum())
                if col == 0:
                    h1, h2 = b | o1, b | o2
                    k1 = np.searchsorted(cd1, rng.random(h1.sum())) + 1
                    k2 = np.searchsorted(cd2, rng.random(h2.sum())) + 1
                    st[h1, 0] = np.minimum(st[h1, 0] + k1, 4); st[h2, 1] = np.minimum(st[h2, 1] + k2, 4)
                else:
                    st[b | o1, 2] = 1; st[b | o2, 3] = 1
    idx = (st[:, 0] * 5 + st[:, 1]) * 4 + st[:, 2] * 2 + st[:, 3]
    return targets(np.bincount(idx, minlength=100) / N, E, P)


# ---------- social-cycle layer ----------
PHASES = ["worker", "warrior", "thinker", "trader"]


def phase_of(year, anchor_year, anchor_phase, L):
    return ((anchor_phase * L + (np.asarray(year) - anchor_year)) % (4 * L)) // L


def cycle_stat(ev_years, y0, y1, anchor, ap, L, prior=2.0):
    yrs = np.arange(y0, y1 + 1); ph = phase_of(yrs, anchor, ap, L)
    cnt = np.array([np.isin(ev_years, yrs[ph == s]).sum() for s in range(4)], float)
    expo = np.array([(ph == s).sum() for s in range(4)], float); N = cnt.sum()
    rbar = N / len(yrs); theta = (cnt + prior) / (expo * rbar + prior)
    mle = np.where(cnt > 0, cnt / np.maximum(expo * rbar, 1e-9), 1e-12)
    gain = float((cnt * np.log(np.maximum(mle, 1e-12))).sum())  # LL gain over constant rate
    return theta, gain, cnt, expo


def null_test(ev_years, y0, y1, anchor, ap, L):
    """Phase-randomised null: same L, every possible start shift."""
    _, obs, *_ = cycle_stat(ev_years, y0, y1, anchor, ap, L)
    null = np.array([cycle_stat(ev_years, y0, y1, anchor + s, ap, L)[1] for s in range(4 * L)])
    return obs, null, float((null >= obs - 1e-12).mean())


def oos_gain(ev_years, y0, split, y1, anchor, ap, L):
    """Fit on years < split, score years >= split (Poisson LL gain per year vs constant rate)."""
    tr = ev_years[ev_years < split]; te = ev_years[ev_years >= split]
    th, *_ = cycle_stat(tr, y0, split - 1, anchor, ap, L)
    rbar = max(len(tr), 0.5) / (split - y0); yrs = np.arange(split, y1 + 1)
    lam_c = np.full(len(yrs), rbar); lam_m = rbar * th[phase_of(yrs, anchor, ap, L)]
    k = np.array([(te == y).sum() for y in yrs])
    ll = lambda lam: float((k * np.log(lam) - lam).sum())
    return (ll(lam_m) - ll(lam_c)) / len(yrs)


def force_group(counts):
    """counts: (n_years, 4) phase-evidence matrix. Returns phase index per year (-1 = dropped) with
    exactly n//4 years per phase (optimal assignment); the n%4 weakest years are left out."""
    from scipy.optimize import linear_sum_assignment
    counts = np.asarray(counts, float); n = len(counts); k = n // 4
    keep = np.sort(np.argsort(-counts.max(1), kind="stable")[:4 * k]); out = -np.ones(n, int)
    cost = -counts[keep][:, np.repeat(np.arange(4), k)]
    r, c = linear_sum_assignment(cost); out[keep[r]] = c // k
    return out
