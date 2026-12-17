"""How many buildings must be surveyed before QuakeTwin's building ranking beats distance to the fault?

Replica experiment for the Marousi study box (QuakeTwin v4.0 preprint, Sections 10-11).
All physics follows Sections 5-7 of the paper; the building stock is a replica built from Table 2,
NOT the real OSM footprints. Rerun with the real package and footprints before publication.

Outputs (in ./out): results.csv (recall@K by scenario, strategy, n), nstar.csv, stock_summary.csv, figures.
"""
import numpy as np, pandas as pd, json, sys, time
from scipy import stats
from pathlib import Path

OUT = Path(__file__).parent / "out"; OUT.mkdir(exist_ok=True)
SEED = 20261213
R_REAL = int(sys.argv[1]) if len(sys.argv) > 1 else 300     # earthquake realisations per stock
N_STOCK = int(sys.argv[2]) if len(sys.argv) > 2 else 5       # replica building stocks
KS = (250, 500, 1000)
NS = (0, 25, 50, 100, 200, 400, 800, 1600, 3200, 6400, 12800, 24199)

# ---------------- geometry (km, origin at SW corner of box 38.035-38.080N, 23.770-23.830E) ----------------
LAT0, LON0 = 38.035, 23.770
KX, KY = 111.32 * np.cos(np.radians(38.0575)), 110.95
def xy(lat, lon): return np.array([(lon - LON0) * KX, (lat - LAT0) * KY])
BOX = xy(38.080, 23.830)                                     # (5.26, 4.99)
# municipal centroids (approximate town centres; the paper assigns buildings to the nearest centroid)
MUNI = {  # name: (lat, lon, ESRM20 mean V, RC share, masonry share, share 6+ storeys)  -- Table 2
    "Lykovrysi-Pefki": (38.064, 23.787, 0.421, .972, .027, .060),
    "Marousi":         (38.050, 23.806, 0.427, .941, .058, .123),
    "Irakleio":        (38.055, 23.768, 0.431, .971, .028, .053),
    "Kifisia":         (38.076, 23.811, 0.397, .957, .042, .008),
    "Vrilissia":       (38.034, 23.832, 0.384, .975, .025, .021),
    "Metamorfosi":     (38.063, 23.757, 0.431, .965, .034, .035),
}
NAMES = list(MUNI)
CENT = np.array([xy(v[0], v[1]) for v in MUNI.values()])

# Afidnai fault, Mw 6.4, 14 km, dipping north 60 deg, depth 1-15 km, epicentre 13 km NNE of box centre (Table 3, Sec 8.7)
MW, H = 6.4, 8.0
centre = BOX / 2
epi = centre + 13.0 * np.array([np.sin(np.radians(22.5)), np.cos(np.radians(22.5))])
DIP, ZTOP, ZBOT, LEN = np.radians(60), 1.0, 15.0, 14.0
trace_y = epi[1]                                               # epicentre assumed at the middle of the fault trace (Sec 5)
x0, x1 = epi[0] - LEN / 2, epi[0] + LEN / 2
# rupture plane sampled at 0.2 km
us = np.linspace(x0, x1, 71); ds = np.linspace(0, (ZBOT - ZTOP) / np.sin(DIP), 71)
U, D = np.meshgrid(us, ds)
PLANE = np.c_[U.ravel(), (trace_y + D * np.cos(DIP)).ravel(), (ZTOP + D * np.sin(DIP)).ravel()]

def distances(p):
    """Rjb (to surface projection) and Rrup (to plane) for sites p (n,2)."""
    ylo, yhi = trace_y, trace_y + (ZBOT - ZTOP) / np.tan(DIP)
    dx = np.maximum(0, np.maximum(x0 - p[:, 0], p[:, 0] - x1)); dy = np.maximum(0, np.maximum(ylo - p[:, 1], p[:, 1] - yhi))
    rjb = np.hypot(dx, dy)
    rrup = np.empty(len(p))
    for a in range(0, len(p), 2000):
        q = p[a:a + 2000]
        d2 = (q[:, None, 0] - PLANE[None, :, 0])**2 + (q[:, None, 1] - PLANE[None, :, 1])**2 + PLANE[None, :, 2]**2
        rrup[a:a + 2000] = np.sqrt(d2.min(1))
    return rjb, rrup

def ipe_papazachos(rjb):   # Eq. 1, R = sqrt(Rjb^2 + h^2) (Sec 8.7)
    R = np.sqrt(rjb**2 + H**2); return 1.43 * MW - 0.93 - 3.227 * np.log10(R / H) - 0.0033 * (R - H)
def ipe_allen(rrup):       # Eq. 2
    return 3.950 + 0.913 * MW - 1.107 * np.log(np.sqrt(rrup**2 + (1 + 0.813 * np.exp(MW - 5))**2))

# ---------------- damage model (Sec 7): P(D>=3) as a function of z = I + 6.25 V, beta t = 8 ----------------
def p_ge3_z(z):
    mu = 2.5 * (1 + np.tanh((z - 13.1) / 2.3)); t = 8.0
    r = t * (0.007 * mu**3 - 0.0525 * mu**2 + 0.2875 * mu)
    return 1 - stats.beta.cdf(3 / 6, np.clip(r, 1e-9, None), np.clip(t - r, 1e-9, None))
ZG = np.linspace(4, 16, 12001); PZ = p_ge3_z(ZG)
def lut(z): return np.interp(z, ZG, PZ)

# ---------------- replica building stock ----------------
CODE_V = np.array([0.644, 0.484, 0.404, 0.324])              # RC no/low/moderate/high code (Sec 6)
MAS_V, MAS_W = np.array([0.80, 0.74, 0.62]), np.array([0.4, 0.3, 0.3])   # stone/brick/block; weights my pick
P_SOFT, P_DUAL = 0.30, 0.30                                  # pilotis and dual-system shares: my picks, varied by theta fit
def code_w(theta): w = np.exp(-theta * np.arange(4)); return w / w.sum()
def rc_v(code, high, soft, dual):
    hm = np.where(high, np.where(code == 0, 0.08, 0.04), -0.02)
    return CODE_V[code] + hm + 0.04 * soft - 0.06 * dual
def mean_v(theta, m):
    _, _, _, rc, mas, hi = MUNI[m]
    w = code_w(theta)
    e_rc = (w * CODE_V).sum() + hi * (w[0] * 0.08 + (1 - w[0]) * 0.04) - (1 - hi) * 0.02 + 0.04 * P_SOFT - 0.06 * P_DUAL
    return (rc * e_rc + mas * (MAS_W * MAS_V).sum()) / (rc + mas)
THETA = {}
for m in NAMES:   # solve code-mix parameter so the replica's mean V equals Table 2
    lo, hi = -5, 5
    for _ in range(60):
        mid = (lo + hi) / 2
        if mean_v(mid, m) > MUNI[m][2]: hi = mid      # larger theta = older stock = higher V
        else: lo = mid
    THETA[m] = (lo + hi) / 2

def make_stock(rng, n=24199, block_rho=0.0):
    pts = rng.uniform([0, 0], BOX, size=(n, 2))
    muni = np.argmin(((pts[:, None] - CENT[None])**2).sum(-1), 1)
    blk = (np.floor(pts[:, 0] / 0.1) * 1000 + np.floor(pts[:, 1] / 0.1)).astype(int)
    V = np.empty(n); code = np.full(n, -1); is_rc = np.zeros(n, bool)
    for j, m in enumerate(NAMES):
        idx = np.where(muni == j)[0]; _, _, _, rc, mas, hi = MUNI[m]
        rcmask = rng.random(len(idx)) < rc / (rc + mas)
        w = code_w(THETA[m])
        c = rng.choice(4, size=len(idx), p=w)
        if block_rho > 0:   # buildings in a 100 m block share their construction era with probability block_rho
            ub = np.unique(blk[idx]); bc = dict(zip(ub, rng.choice(4, size=len(ub), p=w)))
            share = rng.random(len(idx)) < block_rho
            c = np.where(share, np.array([bc[b] for b in blk[idx]]), c)
        high = rng.random(len(idx)) < hi
        v_rc = rc_v(c, high, rng.random(len(idx)) < P_SOFT, rng.random(len(idx)) < P_DUAL)
        v_mas = rng.choice(MAS_V, size=len(idx), p=MAS_W)
        V[idx] = np.where(rcmask, v_rc, v_mas); code[idx] = np.where(rcmask, c, -1); is_rc[idx] = rcmask
    return dict(pts=pts, muni=muni, blk=blk, V=V, code=code, is_rc=is_rc)

# Expected P(D>=3) over a municipality's mix, tabulated against intensity: G[m](I), and conditional on era G_e[m][e](I)
IG = np.linspace(4.0, 10.0, 601)
def tabulate(rng, ndraw=20000):
    G, Ge, Gmas = {}, {}, {}
    for j, m in enumerate(NAMES):
        _, _, _, rc, mas, hi = MUNI[m]; w = code_w(THETA[m])
        high = rng.random(ndraw) < hi; soft = rng.random(ndraw) < P_SOFT; dual = rng.random(ndraw) < P_DUAL
        ge = []
        for e in range(4):
            v = rc_v(np.full(ndraw, e), high, soft, dual)
            ge.append(lut(IG[:, None] + 6.25 * v[None]).mean(1))
        Ge[j] = np.array(ge)
        Gmas[j] = (lut(IG[:, None] + 6.25 * MAS_V[None]) * MAS_W[None]).sum(1)
        frc = rc / (rc + mas)
        G[j] = frc * (w[:, None] * Ge[j]).sum(0) + (1 - frc) * Gmas[j]
    return G, Ge, Gmas

# ---------------- experiment ----------------
def run():
    t0 = time.time(); rng = np.random.default_rng(SEED)
    G, Ge, Gmas = tabulate(rng)
    # shaking field grid (250 m) and Cholesky, as Sec 5
    gx = np.arange(0.125, BOX[0], 0.25); gy = np.arange(0.125, BOX[1], 0.25)
    GX, GY = np.meshgrid(gx, gy); grid = np.c_[GX.ravel(), GY.ravel()]
    C = np.exp(-3 * np.sqrt(((grid[:, None] - grid[None])**2).sum(-1)) / 8.5)
    L = np.linalg.cholesky(C + 1e-9 * np.eye(len(grid)))
    rows, summ = [], []
    scen = {"S1 independent, prior right": dict(block_rho=0.0, bias=0.0),
            "S2 block eras, prior right": dict(block_rho=0.6, bias=0.0),
            "S3 independent, prior biased": dict(block_rho=0.0, bias=0.04)}
    for sname, sp in scen.items():
        for s in range(N_STOCK):
            st = make_stock(rng, block_rho=sp["block_rho"]); n = len(st["V"])
            delta = rng.normal(0, sp["bias"], len(NAMES)) if sp["bias"] > 0 else np.zeros(len(NAMES))
            Vtrue = st["V"] + delta[st["muni"]]
            rjb, rrup = distances(st["pts"])
            Ipz, Ial = ipe_papazachos(rjb), ipe_allen(rrup); Imed = 0.5 * (Ipz + Ial)
            cell = np.argmin(((st["pts"][:, None] - grid[None])**2).sum(-1), 1)
            # truth: per-realisation P(D>=3) of every building with its true V
            PT = np.empty((R_REAL, n), np.float32)
            for r in range(R_REAL):
                Ib = Ipz if rng.random() < 0.5 else Ial
                eps = 0.65 * (L @ rng.standard_normal(len(grid)))
                PT[r] = lut(Ib + 0.30 * rng.standard_normal() + eps[cell] + 6.25 * Vtrue)
            tot = PT.sum(1)
            summ.append(dict(scenario=sname, stock=s, n_buildings=n, mean_I=float(Imed.mean()),
                             I_range=f"{Imed.min():.2f}-{Imed.max():.2f}", V_sd=float(st["V"].std()),
                             expected_D3=float(tot.mean()), median_D3_expected=float(np.median(tot))))
            def recall(order, K):
                top = order[:K]; return PT[:, top].sum(1) / tot
            prior = np.array([np.interp(Imed[i], IG, G[st["muni"][i]]) for i in range(n)]) if False else np.empty(n)
            for j in range(len(NAMES)):
                ii = st["muni"] == j; prior[ii] = np.interp(Imed[ii], IG, G[j])
            dist_order = np.argsort(rjb, kind="stable")
            oracle = lut(Imed + 6.25 * Vtrue)
            for K in KS:
                base = recall(dist_order, K)
                rows.append(dict(scenario=sname, stock=s, K=K, strategy="distance", n=0, recall=base.mean(), diff=0, diff_lo=0, diff_hi=0))
                o = recall(np.argsort(-oracle), K)
                d = o - base
                rows.append(dict(scenario=sname, stock=s, K=K, strategy="oracle (all surveyed)", n=n, recall=o.mean(),
                                 diff=d.mean(), diff_lo=d.mean() - 1.96 * d.std(ddof=1) / np.sqrt(R_REAL), diff_hi=d.mean() + 1.96 * d.std(ddof=1) / np.sqrt(R_REAL)))
            for strat in ("random", "targeted"):
                sorder = rng.permutation(n) if strat == "random" else np.argsort(-prior)
                for nsv in NS:
                    if nsv > n: continue
                    sv = sorder[:nsv]; post = prior.copy()
                    if nsv:
                        # municipal shift estimated from surveyed buildings, shrunk toward 0 (S3 only; k = (0.08/0.04)^2 = 4)
                        if sp["bias"] > 0:
                            for j in range(len(NAMES)):
                                ii = sv[st["muni"][sv] == j]
                                if len(ii):
                                    gm = Vtrue[ii] - np.array([MUNI[NAMES[j]][2]] * len(ii))
                                    dhat = len(ii) / (len(ii) + 4) * gm.mean()
                                    jj = st["muni"] == j; post[jj] = np.interp(Imed[jj] + 6.25 * dhat, IG, G[j])
                        # block-era update (S2 only): observed RC eras inform unsurveyed RC-unknown buildings in the block
                        if sp["block_rho"] > 0:
                            rho = sp["block_rho"]; seen = {}
                            for i in sv:
                                if st["is_rc"][i]: seen.setdefault(st["blk"][i], []).append(st["code"][i])
                            for b, eras in seen.items():
                                ii = np.where(st["blk"] == b)[0]; j = st["muni"][ii[0]]; w = code_w(THETA[NAMES[j]])
                                like = np.ones(4)
                                for e in eras: like *= rho * (np.arange(4) == e) + (1 - rho) * w[e]
                                pb = w * like; pb /= pb.sum()
                                pi_e = rho * pb + (1 - rho) * w
                                frc = MUNI[NAMES[j]][3] / (MUNI[NAMES[j]][3] + MUNI[NAMES[j]][4])
                                ge = np.array([np.interp(Imed[ii], IG, Ge[j][e]) for e in range(4)])
                                post[ii] = frc * (pi_e[:, None] * ge).sum(0) + (1 - frc) * np.interp(Imed[ii], IG, Gmas[j])
                        post[sv] = lut(Imed[sv] + 6.25 * Vtrue[sv])   # surveyed: true V known
                    order = np.argsort(-post, kind="stable")
                    for K in KS:
                        q = recall(order, K); d = q - recall(dist_order, K)
                        rows.append(dict(scenario=sname, stock=s, K=K, strategy=strat, n=nsv, recall=q.mean(), diff=d.mean(),
                                         diff_lo=d.mean() - 1.96 * d.std(ddof=1) / np.sqrt(R_REAL), diff_hi=d.mean() + 1.96 * d.std(ddof=1) / np.sqrt(R_REAL)))
            print(f"{sname} stock {s} done, {time.time()-t0:.0f}s", flush=True)
    res = pd.DataFrame(rows); res.to_csv(OUT / "results.csv", index=False)
    pd.DataFrame(summ).to_csv(OUT / "stock_summary.csv", index=False)
    json.dump(dict(R=R_REAL, stocks=N_STOCK, seed=SEED, theta=THETA, epicentre=epi.tolist(), trace_y=trace_y), open(OUT / "run.json", "w"), indent=1)

if __name__ == "__main__":
    run()
