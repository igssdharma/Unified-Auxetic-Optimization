# =============================================================================
#  AUXETIC STRUCTURE GENERATOR  —  Full Pipeline v23
#  Upload your Excel file → run all cells → HTML dashboard auto-downloads
#
#  What changed from v22 → v23:
#    - Added hv2d() : 2-D hypervolume (ref = origin) — pure numpy, no deps
#    - Added igd2d() : IGD with range-normalisation against unified P*
#    - JSON payload now includes slices[tv].hv:
#        hv.dah      — final HV of DAH-only Pareto front
#        hv.rh       — final HV of RH-only Pareto front
#        hv.unified  — final HV of Unified Pareto front
#        hv.conv     — [{gen, hv}, …] convergence curve (unified run only)
#        hv.igd_dah  — IGD(DAH front, unified P*) — for paper Table 3
#        hv.igd_rh   — IGD(RH  front, unified P*) — for paper Table 3
#    - Output filename bumped to auxetic_generator_v47_query.html
#
#  What changed from v21 → v22:
#    - Three NSGA-II run types per thickness: DAH-only, RH-only, Unified
#    - BOUNDS_UNIFIED: h34 continuous from 0 to h34_max (covers both families)
#    - repair_unified / pred_unified: full 4D [L12, h34, h5, h6] space
#    - JSON payload: pareto_dah / pareto_rh / pareto_unified per thickness slice
#    - HTML: Run-type toggles (DAH-only | RH-only | Unified) — each togglable
#    - Output: auxetic_generator_v46_query.html
#
#  Unchanged from v21:
#    - GPR trained on all N FE samples (LOO-CV validation)
#    - T_SLICES = [0.8, 1.0, 1.2]
#    - 3-category morphology colouring (DAH / Hybrid / RH)
#    - h5 clipped at dense zone per family
#    - 2t vertical clearance constraint
#    - Dark/light mode toggle
#
#  Workflow:
#    1. Place ML_Data_Agg_3.0.2.xlsx in the repository root
#    2. Run All Cells  (Runtime → Run all)
#    3. Dashboard HTML auto-downloads
#
#  Requirements: numpy, pandas, scipy, scikit-learn, openpyxl
# =============================================================================

import numpy as np
import pandas as pd
import json, os, warnings
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel
from sklearn.model_selection import LeaveOneOut
from sklearn.metrics import r2_score
warnings.filterwarnings('ignore')

# ── CONFIG ────────────────────────────────────────────────────────────────────
FILE_PATH          = "ML_Data_Agg_3.0.2.xlsx"
SHEET              = "SEA"
FEATURE_COLS       = ["L12", "h34", "h5", "h6", "t"]
T_SLICES           = [0.8, 1.0, 1.2]
T_MIN_FILTER       = 0.8
Z_THRESH           = 3.0
NSGA_POP           = 150
NSGA_GENS_DAH      = 100   # equalised — all three runs at same budget
NSGA_GENS_RH       = 100   # equalised — all three runs at same budget
NSGA_GENS_UNIFIED  = 100
SNAP_GENS          = [0, 10, 20, 40, 80, 100]   # shared snap schedule (terminal = 100)
SNAP_GENS_UNIFIED  = [0, 10, 20, 40, 80, 100]   # identical to SNAP_GENS
CLEARANCE_K        = 2
OUTPUT_HTML        = "auxetic_generator_v47_query.html"

# h5 upper bound clipped at last dense point before sparse zone
H5_MAX_DAH_CLIP = 23.423
H5_MAX_RH_CLIP  = 20.114

print("Config loaded — v22")
print(f"  T_SLICES          : {T_SLICES}")
print(f"  NSGA_GENS_DAH     : {NSGA_GENS_DAH}")
print(f"  NSGA_GENS_RH      : {NSGA_GENS_RH}")
print(f"  NSGA_GENS_UNIFIED : {NSGA_GENS_UNIFIED}")


# ── CELL 2 — Load & Filter ────────────────────────────────────────────────────
def classify(h34):
    return "DAH" if h34 < 1 else "Re-entrant Hexagonal"

df_raw = pd.read_excel(FILE_PATH, sheet_name=SHEET)
df_raw.columns = df_raw.columns.str.strip()
df = df_raw.dropna(subset=FEATURE_COLS + ["SEA", "Epsilon"]).copy()
df = df[df["t"] >= T_MIN_FILTER].reset_index(drop=True)

mask = (np.abs(stats.zscore(np.column_stack([np.log(df["SEA"].values),
                                              df["Epsilon"].values]))) < Z_THRESH).all(axis=1)
df = df[mask].reset_index(drop=True)
df["struct"] = df["h34"].apply(classify)

X_all = df[FEATURE_COLS].values
y_sea = np.log(df["SEA"].values)
y_eps = df["Epsilon"].values
h34_max = float(df["h34"].max())

dah_mask = df["struct"] == "DAH"
rh_mask  = df["struct"] == "Re-entrant Hexagonal"
H34_RH_MIN = float(df.loc[rh_mask, "h34"].min())
df_dah = df[dah_mask]
df_rh  = df[rh_mask]

# ── Per-family bounds (clipped h5) ───────────────────────────────────────────
BOUNDS_DAH = np.array([
    [df_dah["L12"].min(), df_dah["L12"].max()],
    [df_dah["h5"].min(),  H5_MAX_DAH_CLIP],
    [df_dah["h6"].min(),  df_dah["h6"].max()],
])
BOUNDS_RH = np.array([
    [df_rh["L12"].min(),  df_rh["L12"].max()],
    [H34_RH_MIN,          df_rh["h34"].max()],
    [df_rh["h5"].min(),   H5_MAX_RH_CLIP],
    [df_rh["h6"].min(),   df_rh["h6"].max()],
])

# ── Unified bounds: h34 continuous from 0 → h34_max ─────────────────────────
# h34=0 → DAH region;  h34>0 → RH region (0..H34_RH_MIN has no training data)
# h5 ceiling is adaptive in repair_unified based on h34 value
BOUNDS_UNIFIED = np.array([
    [min(BOUNDS_DAH[0, 0], BOUNDS_RH[0, 0]),
     max(BOUNDS_DAH[0, 1], BOUNDS_RH[0, 1])],          # L12
    [0.0, h34_max],                                      # h34: 0 to max
    [min(BOUNDS_DAH[1, 0], BOUNDS_RH[2, 0]),
     max(H5_MAX_DAH_CLIP, H5_MAX_RH_CLIP)],             # h5
    [min(BOUNDS_DAH[2, 0], BOUNDS_RH[3, 0]),
     max(BOUNDS_DAH[2, 1], BOUNDS_RH[3, 1])],           # h6
])

print(f"\nData: n={len(df)}  DAH={dah_mask.sum()}  RH={rh_mask.sum()}")
print(f"H34_RH_MIN = {H34_RH_MIN:.4f}  h34_max = {h34_max:.4f}")
print(f"\nBOUNDS_UNIFIED:")
for lab, row in zip(["L12","h34","h5","h6"], BOUNDS_UNIFIED):
    print(f"  {lab}: [{row[0]:.3f}, {row[1]:.3f}]")


# ── CELL 3 — Train GPR ───────────────────────────────────────────────────────
scaler = StandardScaler()
Xs     = scaler.fit_transform(X_all)
kernel = ConstantKernel(1.0) * RBF(1.0) + WhiteKernel(1e-3)

print("\nTraining GPR SEA (log)...")
gpr_sea = GaussianProcessRegressor(kernel=kernel, normalize_y=True, n_restarts_optimizer=3)
gpr_sea.fit(Xs, y_sea)

y_eps_log = np.log(y_eps)
print("Training GPR eps (log)...")
gpr_eps = GaussianProcessRegressor(kernel=kernel, normalize_y=True, n_restarts_optimizer=3)
gpr_eps.fit(Xs, y_eps_log)

print("LOO-CV...")
loo = LeaveOneOut()
pred_sea, pred_eps = [], []
for tr, te in loo.split(Xs):
    g1 = GaussianProcessRegressor(kernel=kernel, normalize_y=True, n_restarts_optimizer=0)
    g1.fit(Xs[tr], y_sea[tr])
    pred_sea.append(float(np.exp(g1.predict(Xs[te]))))
    g2 = GaussianProcessRegressor(kernel=kernel, normalize_y=True, n_restarts_optimizer=0)
    g2.fit(Xs[tr], y_eps_log[tr])
    pred_eps.append(float(np.exp(g2.predict(Xs[te]))))

r2_sea = r2_score(df["SEA"].values, pred_sea)
r2_eps = r2_score(y_eps, pred_eps)
print(f"  SEA LOO R² = {r2_sea:.4f}")
print(f"  ε   LOO R² = {r2_eps:.4f}")


# ── HV / IGD helpers (pure numpy, no extra deps) ─────────────────────────────

def hv2d(pts, ref=(0.0, 0.0)):
    """2-D hypervolume indicator for a maximisation problem.

    Computes the area of objective space dominated by `pts` and bounded
    below by `ref`.  Reference point r = (0, 0) as used in the paper.

    Algorithm: sort by SEA descending; since the front is non-dominated,
    εM is then strictly ascending.  Sweep in εM direction, accumulating
    rectangular slices.

    Args:
        pts  : list of dicts with keys 'sea' and 'eps', or list of (sea, eps)
        ref  : (ref_sea, ref_eps) lower-left reference corner

    Returns:
        float  hypervolume value (same units as SEA × εM)
    """
    if not pts:
        return 0.0

    # Accept both dict-style and tuple-style points
    pairs = [(p["sea"], p["eps"]) if isinstance(p, dict) else p for p in pts]

    # Keep only non-dominated points (fast O(n²) for typical front sizes ≤200)
    nd = []
    for a in pairs:
        if not any(b[0] >= a[0] and b[1] >= a[1] and b != a for b in pairs):
            nd.append(a)

    if not nd:
        return 0.0

    # Sort by SEA descending → εM is ascending on the non-dominated front
    nd.sort(key=lambda p: -p[0])

    ref_sea, ref_eps = ref
    hv = 0.0
    prev_eps = ref_eps
    for sea, eps in nd:
        if eps > prev_eps:          # skip any point that doesn't lift the front
            hv += sea * (eps - prev_eps)
            prev_eps = eps
    return hv


def igd2d(A, Pstar):
    """Inverted Generational Distance (IGD) between front A and reference P*.

    Coordinates are range-normalised to [0,1] using the bounding box of P*
    before computing Euclidean distances, so IGD is scale-independent.

    IGD(A, P*) = (1/|P*|) * Σ_{p* ∈ P*} min_{a ∈ A} ||ã - p̃||₂

    Args:
        A     : list of dicts with 'sea'/'eps'  (front being evaluated)
        Pstar : list of dicts with 'sea'/'eps'  (reference set = unified front)

    Returns:
        float  IGD value ∈ [0, 1] (lower is better)
    """
    if not A or not Pstar:
        return float("nan")

    a_arr  = np.array([[p["sea"], p["eps"]] for p in A],     dtype=float)
    ps_arr = np.array([[p["sea"], p["eps"]] for p in Pstar], dtype=float)

    # Normalise using the range of P* (reference set defines the scale)
    lo  = ps_arr.min(axis=0)
    hi  = ps_arr.max(axis=0)
    rng = hi - lo
    rng[rng == 0] = 1.0          # avoid division by zero for degenerate axes

    a_n  = (a_arr  - lo) / rng
    ps_n = (ps_arr - lo) / rng

    # For each p* find the nearest point in A
    total = 0.0
    for p_star in ps_n:
        dists = np.linalg.norm(a_n - p_star, axis=1)
        total += dists.min()

    return float(total / len(ps_n))


# ── CELL 4 — NSGA-II ─────────────────────────────────────────────────────────
def repair_dah(ind, t):
    c = CLEARANCE_K * t
    L12, h5, h6 = np.clip(ind, BOUNDS_DAH[:, 0], BOUNDS_DAH[:, 1])
    h5 = max(h5, BOUNDS_DAH[1, 0] + c)
    h6 = min(h6, h5 - c)
    h6 = max(h6, BOUNDS_DAH[2, 0])
    return np.array([L12, h5, h6])

def repair_rh(ind, t):
    """RH-only repair: enforces canonical SYMMETRIC RH geometry.

    Canonical RH definition (from node diagram):
      - Both inner triangles point inward and are mirror images of each other
      - Symmetry condition: h5 + h6 = h34  →  h6 = h34 - h5
        (top vertex at h5 from bottom, bottom vertex at h6 from bottom,
         both equidistant from their respective cell walls)
      - Clearance between the two inner vertices: h5 - h6 ≥ 2t
        → substituting h6 = h34 - h5:  2*h5 - h34 ≥ 2t  →  h5 ≥ h34/2 + t
      - Since CLEARANCE_K = 2: c = 2t, so h5 ≥ h34/2 + c/2

    h6 is NOT a free variable in the RH run — it is fully determined by h34 and h5.
    The search space is effectively 3D: [L12, h34, h5].
    """
    c = CLEARANCE_K * t                       # = 2t
    L12, h34, h5, _ = np.clip(ind, BOUNDS_RH[:, 0], BOUNDS_RH[:, 1])

    # h5 bounds for canonical symmetric RH:
    #   lower: h34/2 + c/2  (ensures clearance h5-h6 = 2h5-h34 ≥ c = 2t)
    #   upper: h34 - BOUNDS_RH[3,0]  (ensures h6 = h34-h5 ≥ min training h6)
    h5_lo = h34 / 2.0 + c / 2.0
    h5_hi = h34 - BOUNDS_RH[3, 0]
    # Safety: if h34 is too small to fit two symmetric triangles with 2t clearance,
    # raise h34 until feasible (capped at BOUNDS_RH h34 max)
    if h5_lo > h5_hi:
        h34 = min(2.0 * (BOUNDS_RH[3, 0] + c / 2.0 + 1e-6) * 2.0, BOUNDS_RH[1, 1])
        h5_lo = h34 / 2.0 + c / 2.0
        h5_hi = h34 - BOUNDS_RH[3, 0]

    h5 = float(np.clip(h5, h5_lo, h5_hi))
    h6 = h34 - h5                            # enforce symmetry: h6 = h34 - h5

    return np.array([L12, h34, h5, h6])

def repair_unified(ind, t):
    """Full 4D space: [L12, h34, h5, h6]. h34=0 → DAH; h34>=H34_RH_MIN & h5∈[h34/2,h34] → RH; else → Hybrid."""
    c = CLEARANCE_K * t
    L12, h34, h5, h6 = np.clip(ind, BOUNDS_UNIFIED[:, 0], BOUNDS_UNIFIED[:, 1])
    # Adaptive h5 ceiling: respect each family's sparse zone
    h5_ceil = H5_MAX_DAH_CLIP if h34 < 1 else H5_MAX_RH_CLIP
    h5 = min(h5, h5_ceil)
    h5 = max(h5, BOUNDS_UNIFIED[2, 0] + c)
    h6 = min(h6, h5 - c)
    h6 = max(h6, BOUNDS_UNIFIED[3, 0])
    return np.array([L12, h34, h5, h6])

def pred_dah(pop, t):
    n = len(pop)
    Xe = np.column_stack([pop[:, 0], np.zeros(n), pop[:, 1], pop[:, 2], np.full(n, t)])
    Xs_e = scaler.transform(Xe)
    return np.column_stack([-np.exp(gpr_sea.predict(Xs_e)),
                             -np.exp(gpr_eps.predict(Xs_e))])

def pred_rh(pop, t):
    Xe = np.column_stack([pop, np.full(len(pop), t)])
    Xs_e = scaler.transform(Xe)
    return np.column_stack([-np.exp(gpr_sea.predict(Xs_e)),
                             -np.exp(gpr_eps.predict(Xs_e))])

def pred_unified(pop, t):
    """pop: [L12, h34, h5, h6]"""
    Xe = np.column_stack([pop, np.full(len(pop), t)])
    Xs_e = scaler.transform(Xe)
    return np.column_stack([-np.exp(gpr_sea.predict(Xs_e)),
                             -np.exp(gpr_eps.predict(Xs_e))])

def fast_nds(F):
    n = len(F); S = [[] for _ in range(n)]
    nd = np.zeros(n, int); rank = np.zeros(n, int); fronts = [[]]
    for p in range(n):
        for q in range(n):
            if p == q: continue
            d = F[p] - F[q]
            if np.all(d <= 0) and np.any(d < 0): S[p].append(q)
            elif np.all(d >= 0) and np.any(d > 0): nd[p] += 1
        if nd[p] == 0: fronts[0].append(p)
    i = 0
    while fronts[i]:
        nf = []
        for p in fronts[i]:
            for q in S[p]:
                nd[q] -= 1
                if nd[q] == 0: rank[q] = i + 1; nf.append(q)
        i += 1; fronts.append(nf)
    return fronts[:-1], rank

def crowding(F, front):
    l = len(front)
    if l <= 2: return np.full(l, np.inf)
    dist = np.zeros(l); Ff = F[front]
    for m in range(2):
        idx = np.argsort(Ff[:, m])
        dist[idx[0]] = dist[idx[-1]] = np.inf
        fr = Ff[idx[-1], m] - Ff[idx[0], m]
        if fr == 0: continue
        for ii in range(1, l - 1):
            dist[idx[ii]] += (Ff[idx[ii+1], m] - Ff[idx[ii-1], m]) / fr
    return dist

def tourn(pop, rank, cd):
    a, b = np.random.choice(len(pop), 2, replace=False)
    if rank[a] < rank[b]: return pop[a]
    if rank[b] < rank[a]: return pop[b]
    return pop[a] if cd[a] >= cd[b] else pop[b]

def xmut(p1, p2, t, bounds, rep, eta_c=15, eta_m=20):
    n = len(p1); pm = 1 / n; c = np.empty(n)
    for i in range(n):
        if np.random.rand() < 0.5:
            u = np.random.rand()
            beta = (2*u)**(1/(eta_c+1)) if u <= 0.5 else (1/(2*(1-u)))**(1/(eta_c+1))
            c[i] = 0.5 * ((1+beta)*p1[i] + (1-beta)*p2[i])
        else:
            c[i] = p1[i] if np.random.rand() < 0.5 else p2[i]
    for i in range(n):
        if np.random.rand() < pm:
            u = np.random.rand()
            delta = (2*u)**(1/(eta_m+1))-1 if u < 0.5 else 1-(2*(1-u))**(1/(eta_m+1))
            c[i] += delta * (bounds[i, 1] - bounds[i, 0])
    return rep(c, t)

def run_mode(t, mode, n_gen, seed, snap_gens=None):
    """
    mode: "DAH"     → 3D [L12, h5, h6],     h34 fixed at 0
          "RH"      → 4D [L12, h34, h5, h6], h34 >= H34_RH_MIN
          "UNIFIED" → 4D [L12, h34, h5, h6], h34 from 0 to h34_max
    """
    if snap_gens is None:
        snap_gens = SNAP_GENS
    if mode == "DAH":
        bounds, rep, pfn = BOUNDS_DAH, repair_dah, pred_dah
    elif mode == "RH":
        bounds, rep, pfn = BOUNDS_RH, repair_rh, pred_rh
    else:  # UNIFIED
        bounds, rep, pfn = BOUNDS_UNIFIED, repair_unified, pred_unified

    np.random.seed(seed)
    dim = bounds.shape[0]
    pop = np.array([rep(np.random.uniform(bounds[:, 0], bounds[:, 1], dim), t)
                    for _ in range(NSGA_POP)])
    history = {}

    for gen in range(n_gen):
        F = pfn(pop, t)
        fronts, rank = fast_nds(F)
        cd = np.zeros(len(pop))
        for fr in fronts:
            c = crowding(F, fr)
            for ii, idx in enumerate(fr): cd[idx] = c[ii]
        if gen in snap_gens:
            history[gen] = [{"sea": float(-F[i, 0]), "eps": float(-F[i, 1]),
                              "rank": int(rank[i])} for i in range(len(pop))]
        off = np.array([xmut(tourn(pop, rank, cd), tourn(pop, rank, cd),
                             t, bounds, rep) for _ in range(NSGA_POP)])
        comb = np.vstack([pop, off]); Fc = pfn(comb, t)
        fc, rc = fast_nds(Fc); cdc = np.zeros(len(comb))
        for fr in fc:
            c = crowding(Fc, fr)
            for ii, idx in enumerate(fr): cdc[idx] = c[ii]
        new = []
        for fr in fc:
            if len(new) + len(fr) <= NSGA_POP: new.extend(fr)
            else:
                rem = NSGA_POP - len(new); c = crowding(Fc, fr)
                new.extend([fr[i] for i in np.argsort(-c)][:rem]); break
        pop = comb[new]
        if gen % 40 == 0:
            print(f"      [{mode}] gen {gen}/{n_gen}", flush=True)

    Ff = pfn(pop, t); ff, rf = fast_nds(Ff)
    history[n_gen] = [{"sea": float(-Ff[i, 0]), "eps": float(-Ff[i, 1]),
                        "rank": int(rf[i])} for i in range(len(pop))]
    pidx = ff[0]; pp = pop[pidx]; pF = Ff[pidx]
    pts = []
    for i in range(len(pp)):
        if mode == "DAH":
            L12, h5, h6 = pp[i]; h34 = 0.0
        else:  # RH or UNIFIED: [L12, h34, h5, h6]
            L12, h34, h5, h6 = pp[i]
        pts.append({"sea": float(-pF[i, 0]), "eps": float(-pF[i, 1]),
                    "struct": classify(h34),
                    "params": {"L12": float(L12), "h34": float(h34),
                               "h5": float(h5), "h6": float(h6)}})
    return pts, {str(k): v for k, v in history.items()}

def combine_pareto(a, b):
    all_ = a + b; n = len(all_); dom = [False] * n
    for i in range(n):
        for j in range(n):
            if i == j: continue
            if (all_[j]["sea"] >= all_[i]["sea"] and all_[j]["eps"] >= all_[i]["eps"] and
                (all_[j]["sea"] > all_[i]["sea"] or all_[j]["eps"] > all_[i]["eps"])):
                dom[i] = True; break
    p = [x for x, d in zip(all_, dom) if not d]
    p.sort(key=lambda x: -x["sea"]); return p

# ── Run all three modes per thickness ────────────────────────────────────────
print(f"\nRunning NSGA-II v22 — three run types per t-slice")
all_pareto_dah, all_pareto_rh, all_pareto_unified = {}, {}, {}
all_history_unified = {}

for t_val in T_SLICES:
    tv = str(t_val)
    print(f"\n  t={t_val}mm:")

    print(f"    [DAH-only] {NSGA_GENS_DAH} gens:")
    p_dah, _ = run_mode(t_val, "DAH", NSGA_GENS_DAH, seed=42)

    print(f"    [RH-only]  {NSGA_GENS_RH} gens:")
    p_rh, _  = run_mode(t_val, "RH",  NSGA_GENS_RH,  seed=43)

    print(f"    [Unified]  {NSGA_GENS_UNIFIED} gens:")
    p_uni, h_uni = run_mode(t_val, "UNIFIED", NSGA_GENS_UNIFIED,
                            seed=44, snap_gens=SNAP_GENS_UNIFIED)

    all_pareto_dah[tv]      = p_dah
    all_pareto_rh[tv]       = p_rh
    all_pareto_unified[tv]  = p_uni
    all_history_unified[tv] = h_uni

    def count_structs(pts):
        c = {}
        for p in pts: c[p["struct"]] = c.get(p["struct"], 0) + 1
        return c

    print(f"    DAH-only  : {len(p_dah)} pts — {count_structs(p_dah)}")
    print(f"    RH-only   : {len(p_rh)} pts  — {count_structs(p_rh)}")
    print(f"    Unified   : {len(p_uni)} pts — {count_structs(p_uni)}")
    sea_uni = [p["sea"] for p in p_uni]
    print(f"    Unified SEA range: {min(sea_uni):.0f} → {max(sea_uni):.0f} J/kg")


# ── CELL 5 — JSON payload ─────────────────────────────────────────────────────
T_VAL_STRS  = [str(t) for t in T_SLICES]
SNAP_STRS   = list(dict.fromkeys(str(g) for g in SNAP_GENS_UNIFIED))  # deduplicated; terminal gen already in SNAP_GENS_UNIFIED

slices = {}
for tv in T_VAL_STRS:
    tol = 0.25
    actual_rows = df[abs(df["t"] - float(tv)) <= tol]
    actual_pts  = [{"sea": float(r["SEA"]), "eps": float(r["Epsilon"]),
                    "struct": classify(r["h34"]),
                    "params": {f: float(r[f]) for f in FEATURE_COLS}}
                   for _, r in actual_rows.iterrows()]

    # ── HV final values (ref = origin, per paper §2.3.2) ─────────────────────
    p_dah = all_pareto_dah[tv]
    p_rh  = all_pareto_rh[tv]
    p_uni = all_pareto_unified[tv]

    hv_dah     = hv2d(p_dah)
    hv_rh      = hv2d(p_rh)
    hv_unified = hv2d(p_uni)

    # ── IGD: DAH and RH fronts evaluated against unified P* ──────────────────
    igd_dah = igd2d(p_dah, p_uni)
    igd_rh  = igd2d(p_rh,  p_uni)

    # ── HV convergence curve: recompute from history snapshots ───────────────
    # history_unified[gen] contains all 150 population members with rank field.
    # Extract rank-0 (Pareto front) members at each snapshot and compute HV.
    hv_conv = []
    hist = all_history_unified[tv]
    for gen_str in SNAP_STRS:
        snap = hist.get(gen_str, [])
        front_pts = [p for p in snap if p["rank"] == 0]
        hv_conv.append({
            "gen": int(gen_str),
            "hv":  round(hv2d(front_pts), 2)
        })

    print(f"  t={tv}: HV dah={hv_dah:.0f}  rh={hv_rh:.0f}  uni={hv_unified:.0f} "
          f"| IGD dah={igd_dah:.4f}  rh={igd_rh:.4f}")

    slices[tv] = {
        "pareto_dah":      p_dah,
        "pareto_rh":       p_rh,
        "pareto_unified":  p_uni,
        "actual":          actual_pts,
        "history_unified": hist,
        "hv": {
            "dah":     round(hv_dah,     2),
            "rh":      round(hv_rh,      2),
            "unified": round(hv_unified, 2),
            "conv":    hv_conv,
            "igd_dah": round(igd_dah, 6),
            "igd_rh":  round(igd_rh,  6),
        },
    }

all_actual = [{"sea": float(r["SEA"]), "eps": float(r["Epsilon"]),
               "struct": classify(r["h34"]), "t": float(r["t"])}
              for _, r in df.iterrows()]

DATA = {
    "slices":     slices,
    "t_values":   T_VAL_STRS,
    "all_actual": all_actual,
    "snap_gens":  SNAP_STRS,
    "metrics": {
        "sea_r2":     round(r2_sea, 4),
        "eps_r2":     round(r2_eps, 4),
        "n":          len(df),
        "clearance":  f"{CLEARANCE_K}t",
        "h34_max":    h34_max,
        "h34_rh_min": H34_RH_MIN
    }
}
DATA_JS = json.dumps(DATA)
print(f"\nJSON payload: {len(DATA_JS):,} chars")


# ── CELL 6 — Build HTML & Download ────────────────────────────────────────────
HTML_TEMPLATE = r"""
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1.0">
<title>Auxetic Generator v46 — DAH-only | RH-only | Unified  t=0.8/1.0/1.2</title>
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=IBM+Plex+Sans:wght@300;400;500;600&display=swap');
:root{--bg:#07080b;--s1:#0d0f16;--s2:#12151f;--b1:#1a1f2e;--b2:#232840;--dah:#ff6b35;--rht:#c084fc;--rh:#38bdf8;--c08:#4fc4a0;--c10:#f5c842;--c12:#a78bfa;--text:#dde3f0;--muted:#4a5270;--muted2:#6b7590;--ok:#22d3a0;--unified:#a78bfa;}
body.light{--bg:#f4f5f8;--s1:#ffffff;--s2:#eef0f5;--b1:#d8dbe8;--b2:#c8ccd8;--text:#1a1f2e;--muted:#6b7590;--muted2:#4a5270;--ok:#0ea87a;--unified:#7c3aed;}
.theme-btn{margin-left:auto;font-family:'IBM Plex Mono',monospace;font-size:9px;padding:3px 10px;border-radius:2px;border:1px solid var(--b2);background:transparent;color:var(--muted2);cursor:pointer;letter-spacing:.08em;transition:all .15s;}
.theme-btn:hover{border-color:var(--c10);color:var(--c10);}
*{box-sizing:border-box;margin:0;padding:0;}
body{background:var(--bg);color:var(--text);font-family:'IBM Plex Sans',sans-serif;height:100vh;display:flex;flex-direction:column;overflow:hidden;}
header{padding:10px 20px;background:var(--s1);border-bottom:1px solid var(--b1);display:flex;align-items:center;gap:10px;flex-shrink:0;}
header h1{font-family:'IBM Plex Mono',monospace;font-size:11px;letter-spacing:.2em;text-transform:uppercase;color:var(--c10);}
.tag{font-family:'IBM Plex Mono',monospace;font-size:9px;padding:2px 8px;border-radius:2px;border:1px solid;text-transform:uppercase;letter-spacing:.08em;}
.tag.sea{color:var(--dah);border-color:var(--dah);background:rgba(255,107,53,.07);}
.tag.eps{color:var(--rh);border-color:var(--rh);background:rgba(124,106,247,.07);}
.tag.gpr{color:var(--ok);border-color:var(--ok);background:rgba(34,211,160,.07);}
.tag.evo{color:var(--c10);border-color:var(--c10);background:rgba(245,200,66,.07);}
.hdiv{width:1px;height:14px;background:var(--b2);}
.wrap{display:grid;grid-template-columns:1fr 330px;flex:1;overflow:hidden;}
.chart-col{display:flex;flex-direction:column;padding:16px;gap:8px;border-right:1px solid var(--b1);overflow:hidden;}
.col-label{font-family:'IBM Plex Mono',monospace;font-size:9px;letter-spacing:.15em;text-transform:uppercase;color:var(--muted);}
#sc{display:block;background:var(--s1);border:1px solid var(--b1);border-radius:3px;cursor:crosshair;width:100%;}
/* ── Run-type toggles ── */
.run-toggles{display:flex;gap:6px;align-items:center;}
.run-label{font-family:'IBM Plex Mono',monospace;font-size:8px;color:var(--muted);letter-spacing:.12em;text-transform:uppercase;margin-right:2px;}
.rtog{font-family:'IBM Plex Mono',monospace;font-size:9px;padding:4px 10px;border-radius:2px;border:1px solid;cursor:pointer;letter-spacing:.08em;font-weight:600;transition:opacity .15s;}
.rtog.off{opacity:.3;}
.rtog.dah-tog{color:#ff6b35;border-color:#ff6b35;background:#ff6b3518;}
.rtog.rh-tog{color:#38bdf8;border-color:#38bdf8;background:#38bdf818;}
.rtog.uni-tog{color:var(--unified);border-color:var(--unified);background:color-mix(in srgb,var(--unified) 10%,transparent);}
/* ── Thickness + gen toggles ── */
.legrow{display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:6px;}
.leg{display:flex;gap:12px;flex-wrap:wrap;align-items:center;}
.li{display:flex;align-items:center;gap:5px;font-size:10px;color:var(--muted2);font-family:'IBM Plex Mono',monospace;}
.ld{width:8px;height:8px;border-radius:50%;}
.t-toggles{display:flex;gap:6px;}
.ttog{font-family:'IBM Plex Mono',monospace;font-size:9px;padding:4px 12px;border-radius:2px;border:1px solid;cursor:pointer;letter-spacing:.1em;font-weight:600;transition:opacity .15s;}
.ttog.off{opacity:.3;}
.gen-wrap{display:flex;flex-direction:column;gap:4px;}
.gen-wrap label{font-family:'IBM Plex Mono',monospace;font-size:9px;color:var(--muted);letter-spacing:.1em;}
.gen-row{display:flex;gap:4px;flex-wrap:wrap;}
.gbtn{font-family:'IBM Plex Mono',monospace;font-size:9px;padding:4px 8px;border-radius:2px;border:1px solid var(--b2);background:transparent;color:var(--muted2);cursor:pointer;transition:all .15s;}
.gbtn.active{background:var(--c10);color:#07080b;border-color:var(--c10);font-weight:600;}
.sidebar{display:flex;flex-direction:column;overflow-y:auto;}
.sp{padding:14px 16px;border-bottom:1px solid var(--b1);}
.sp-title{font-family:'IBM Plex Mono',monospace;font-size:9px;letter-spacing:.18em;text-transform:uppercase;color:var(--muted);margin-bottom:10px;}
.tgrid{display:grid;grid-template-columns:1fr 1fr;gap:8px;margin-bottom:10px;}
.tlabel{font-family:'IBM Plex Mono',monospace;font-size:8px;color:var(--muted);letter-spacing:.1em;text-transform:uppercase;margin-bottom:4px;}
.tinput{width:100%;background:var(--s2);border:1px solid var(--b2);color:var(--text);font-family:'IBM Plex Mono',monospace;font-size:13px;padding:7px 10px;border-radius:3px;outline:none;transition:border-color .2s;}
.tinput:focus{border-color:var(--c10);}
.tinput::placeholder{color:var(--muted);}
.find-btn{width:100%;background:var(--c10);color:#07080b;font-family:'IBM Plex Mono',monospace;font-size:10px;letter-spacing:.15em;text-transform:uppercase;padding:9px;border:none;border-radius:3px;cursor:pointer;font-weight:600;transition:opacity .2s;}
.find-btn:hover{opacity:.85;}
.match-info{font-family:'IBM Plex Mono',monospace;font-size:9px;color:var(--muted2);margin-top:7px;line-height:1.7;display:none;}
.match-info span{color:var(--ok);}
#shWrap{background:var(--s1);border:1px solid var(--b1);border-radius:3px;}
#sh{display:block;width:100%;}
#structLabel{font-family:'IBM Plex Mono',monospace;font-size:10px;letter-spacing:.1em;text-align:center;margin-top:7px;}
.spec{margin-top:10px;}
.spec-labs{display:flex;justify-content:space-between;font-family:'IBM Plex Mono',monospace;font-size:8px;margin-bottom:5px;}
.spec-track{height:3px;border-radius:2px;background:linear-gradient(to right,var(--dah),var(--rht),var(--rh));position:relative;}
.spec-cur{position:absolute;top:-5px;width:13px;height:13px;border-radius:50%;background:white;border:2px solid var(--bg);transform:translateX(-50%);box-shadow:0 0 0 2px var(--c10);transition:left .3s cubic-bezier(.4,0,.2,1);}
.perf-row{display:grid;grid-template-columns:1fr 1fr;gap:7px;}
.pc{background:var(--s2);border:1px solid var(--b1);border-radius:3px;padding:9px 11px;}
.pc-l{font-family:'IBM Plex Mono',monospace;font-size:8px;letter-spacing:.1em;text-transform:uppercase;color:var(--muted);margin-bottom:3px;}
.pc-v{font-family:'IBM Plex Mono',monospace;font-size:15px;font-weight:600;line-height:1;}
.pc-u{font-size:8px;color:var(--muted2);font-weight:400;margin-left:2px;}
.pg4{display:grid;grid-template-columns:repeat(2,1fr);gap:5px;}
.pm{background:var(--s2);border:1px solid var(--b1);border-radius:2px;padding:6px 8px;}
.pm-n{font-family:'IBM Plex Mono',monospace;font-size:8px;color:var(--muted);text-transform:uppercase;letter-spacing:.08em;}
.pm-v{font-family:'IBM Plex Mono',monospace;font-size:12px;margin-top:2px;}
.pm.tval{border-color:var(--c10);background:rgba(245,200,66,.06);}
.pm.tval .pm-n{color:var(--c10);}.pm.tval .pm-v{color:var(--c10);}
.t-sel-wrap{margin-bottom:10px;}
.t-sel-wrap label{font-family:'IBM Plex Mono',monospace;font-size:9px;color:var(--muted);letter-spacing:.1em;display:block;margin-bottom:7px;}
.t-btns{display:flex;gap:5px;}
.tbtn{flex:1;font-family:'IBM Plex Mono',monospace;font-size:10px;padding:6px 4px;border-radius:2px;border:1px solid;cursor:pointer;text-align:center;transition:all .15s;letter-spacing:.08em;font-weight:600;}
.tbtn.active{color:#07080b!important;}
input[type=range]{width:100%;-webkit-appearance:none;height:2px;background:var(--b2);border-radius:1px;outline:none;}
input[type=range]::-webkit-slider-thumb{-webkit-appearance:none;width:15px;height:15px;border-radius:50%;background:var(--c10);cursor:pointer;border:2px solid var(--bg);box-shadow:0 0 8px rgba(245,200,66,.4);}
.sl-hint{display:flex;justify-content:space-between;font-size:10px;color:var(--muted);margin-top:6px;}
.evo-stats{font-family:'IBM Plex Mono',monospace;font-size:9px;color:var(--muted2);margin-top:8px;line-height:1.8;}
.evo-stats span{color:var(--c10);}
.run-badge{font-family:'IBM Plex Mono',monospace;font-size:8px;padding:1px 6px;border-radius:2px;border:1px solid;margin-left:5px;vertical-align:middle;}
</style>
</head>
<body>
<header>
  <h1>Auxetic Generator v46</h1>
  <div class="hdiv"></div>
  <div class="tag sea" id="tagSEA">SEA R²=—</div>
  <div class="tag eps">ɛ<sub>M</sub> R²=<span id="epsVal">—</span></div>
  <div class="tag gpr">Log-GPR · LOO-CV</div>
  <div class="tag evo" id="tagEVO">NSGA-II · 3-Run · t≥0.8</div>
  <button class="theme-btn" id="themeBtn">☀ Light</button>
</header>
<div class="wrap">
  <div class="chart-col">
    <div class="col-label" id="colLabel">DAH-only | RH-only | Unified — morphology-coloured Pareto fronts</div>
    <canvas id="sc"></canvas>
    <!-- Run-type toggles -->
    <div class="run-toggles">
      <span class="run-label">Run type:</span>
      <button class="rtog dah-tog" id="togDAH">DAH-only</button>
      <button class="rtog rh-tog"  id="togRH">RH-only</button>
      <button class="rtog uni-tog" id="togUNI">Unified</button>
    </div>
    <div class="legrow">
      <div style="display:flex;flex-direction:column;gap:6px;">
        <div class="t-toggles" id="tToggles"></div>
        <div class="gen-wrap">
          <label>UNIFIED GENERATION SNAPSHOT</label>
          <div class="gen-row" id="genBtns"></div>
        </div>
      </div>
      <div style="display:flex;flex-direction:column;gap:5px;align-self:flex-end;margin-left:8px;">
        <span style="font-family:'IBM Plex Mono',monospace;font-size:8px;color:var(--muted);letter-spacing:.12em;text-transform:uppercase;">Query axis</span>
        <div style="display:flex;gap:4px;">
          <button class="gbtn active" id="qModeSEA">SEA</button>
          <button class="gbtn" id="qModeEps">ε<sub>M</sub></button>
        </div>
      </div>
      <div class="leg">
        <div class="li"><div class="ld" style="background:#ff6b35"></div>DAH</div>
        <div class="li"><div class="ld" style="background:#c084fc"></div>Hybrid</div>
        <div class="li"><div class="ld" style="background:#38bdf8"></div>RH</div>
        <div class="li" style="gap:3px;"><div style="width:8px;height:8px;border-radius:50%;border:1px solid #555;background:transparent;"></div>Dominated</div>
      </div>
    </div>
  </div>
  <div class="sidebar">
    <div class="sp">
      <div class="sp-title">Target-Based Generator</div>
      <div class="tgrid">
        <div><div class="tlabel">Target SEA (J/kg)</div><input class="tinput" id="tSEA" type="number" placeholder="e.g. 5000"></div>
        <div><div class="tlabel">Target <span style="font-family:math,serif;font-style:italic">ε</span><sub>M</sub></div><input class="tinput" id="tEps" type="number" placeholder="e.g. 40"></div>
      </div>
      <button class="find-btn" id="findBtn">Generate Design →</button>
      <div class="match-info" id="matchInfo"></div>
    </div>
    <div class="sp">
      <div class="sp-title">Unit Cell Preview</div>
      <div id="shWrap"><canvas id="sh" height="185"></canvas></div>
      <div id="structLabel" style="color:var(--muted2)">— hover a Pareto point —</div>
      <div class="spec">
        <div class="spec-labs"><span style="color:#ff6b35">DAH</span><span style="color:#c084fc">Hybrid</span><span style="color:#38bdf8">RH</span></div>
        <div class="spec-track"><div class="spec-cur" id="specCur" style="left:0%"></div></div>
      </div>
    </div>
    <div class="sp">
      <div class="sp-title">Performance</div>
      <div class="perf-row">
        <div class="pc"><div class="pc-l">SEA</div><div class="pc-v" id="vSEA" style="color:#ff6b35">—<span class="pc-u">J/kg</span></div></div>
        <div class="pc"><div class="pc-l">ε<sub>M</sub></div><div class="pc-v" id="vEps" style="color:#38bdf8">—</div></div>
      </div>
    </div>
    <div class="sp">
      <div class="sp-title">Design Variables</div>
      <div class="pg4">
        <div class="pm"><div class="pm-n">L12</div><div class="pm-v" id="pL12">—</div></div>
        <div class="pm"><div class="pm-n">h34</div><div class="pm-v" id="ph34">—</div></div>
        <div class="pm"><div class="pm-n">h5</div><div class="pm-v" id="ph5">—</div></div>
        <div class="pm"><div class="pm-n">h6</div><div class="pm-v" id="ph6">—</div></div>
        <div class="pm tval" style="grid-column:span 2"><div class="pm-n">t (mm)</div><div class="pm-v" id="pT">—</div></div>
      </div>
    </div>
    <div class="sp">
      <div class="sp-title">Navigate Pareto Front</div>
      <div class="t-sel-wrap">
        <label>SELECT THICKNESS</label>
        <div class="t-btns" id="tBtns"></div>
      </div>
      <label style="font-family:'IBM Plex Mono',monospace;font-size:9px;color:var(--muted);letter-spacing:.1em;display:block;margin-bottom:7px;">SLIDE ALONG UNIFIED FRONT</label>
      <input type="range" id="pSlider" min="0" max="17" step="1" value="0">
      <div class="sl-hint"><span style="color:#38bdf8">← Max ε</span><span style="color:#ff6b35">Max SEA →</span></div>
      <div class="evo-stats" id="evoStats">Select a generation to see evolution stats</div>
    </div>
  </div>
</div>
<script>
const DATA=%%DATA_PLACEHOLDER%%;
const H34_MAX=DATA.metrics.h34_max,H34_RH_MIN=DATA.metrics.h34_rh_min;
const T_VALS=DATA.t_values,SLICES=DATA.slices,SNAPS=DATA.snap_gens;

// ── Palette ──────────────────────────────────────────────────────────────────
const MPAL={
  dark:{ DAH:"#ff6b35", TRN:"#c084fc", RH:"#38bdf8" },
  light:{ DAH:"#c2410c", TRN:"#6d28d9", RH:"#0369a1" }
};
const TPAL={
  dark:["#4fc4a0","#f5c842","#a78bfa"],
  light:["#0f766e","#92400e","#5b21b6"]
};
// Per run-type Pareto line colors (fixed, not thickness-based)
const RUN_COL={
  dah:{ dark:"#ff6b35", light:"#c2410c" },
  rh: { dark:"#38bdf8", light:"#0369a1" }
};
// Single fixed color for ALL unified runs across all thicknesses
// Dark: soft purple blending orange-DAH + cyan-RH concepts; Light: deep violet same logic
const UNIFIED_COL={ dark:"#a78bfa", light:"#7c3aed" };
function theme(){return document.body.classList.contains('light')?'light':'dark';}
function MC(){return MPAL[theme()];}
function TC(i){return TPAL[theme()][i]||'#888';}
function RC(run){return RUN_COL[run]?RUN_COL[run][theme()]:null;}
function UC(){return UNIFIED_COL[theme()];} // unified fixed color
function rhColor(p){
  if(!p.params)return MC().RH;
  const h5=p.params.h5,h34=p.params.h34;
  // RH: h5 ∈ [h34/2, h34] (apex within bounds); Hybrid: h5 outside that range
  return(h5>=h34/2&&h5<=h34)?MC().RH:MC().TRN;
}
function ptColor(p){return p.struct==="DAH"?MC().DAH:rhColor(p);}
// ── Canonical symmetric RH filter ────────────────────────────────────────────
// Symmetry: h5+h6=h34 (both vertices equidistant from their cell walls)
function isCanonicalRH(p){
  if(!p.params)return false;
  const h5=p.params.h5,h6=p.params.h6,h34=p.params.h34;
  if(h34<=0)return false;
  if(h5<h34/2||h5>h34)return false;
  const symErr=Math.abs((h5+h6)-h34);
  const tol=Math.max(0.5,0.05*h34);
  return symErr<=tol;
}
function runArr(runKey,tv){
  if(runKey==='rh') return SLICES[tv].pareto_rh.filter(isCanonicalRH);
  if(runKey==='dah') return SLICES[tv].pareto_dah;
  return SLICES[tv].pareto_unified;
}
// ── Per-run dot shapes: DAH=hollow triangle, RH=hollow square, Unified=filled circle ──
function drawDot(ctx,runKey,x,y,r,color,lw){
  ctx.beginPath();
  if(runKey==='dah'){
    const h=r*1.5,w=r*1.3;
    ctx.moveTo(x,y-h);ctx.lineTo(x+w,y+r*0.6);ctx.lineTo(x-w,y+r*0.6);ctx.closePath();
    ctx.strokeStyle=color;ctx.lineWidth=lw||Math.max(1,r*0.3);ctx.stroke();
  } else if(runKey==='rh'){
    const s=r*1.1;
    ctx.rect(x-s,y-s,s*2,s*2);
    ctx.strokeStyle=color;ctx.lineWidth=lw||Math.max(1,r*0.3);ctx.stroke();
  } else {
    ctx.arc(x,y,r,0,Math.PI*2);
    ctx.fillStyle=color;ctx.fill();
  }
}

const TCOLS={},TDASH={};
T_VALS.forEach((tv,i)=>{TCOLS[tv]=TC(i);});
// TDASH left empty → unified fronts always solid (dashes only on DAH/RH via drawRun)

const sc=document.getElementById('sc'),sh=document.getElementById('sh');
document.getElementById('tagSEA').innerHTML='SEA R&sup2;='+DATA.metrics.sea_r2.toFixed(2);
document.getElementById('epsVal').textContent=DATA.metrics.eps_r2.toFixed(2);
document.getElementById('tagEVO').textContent='NSGA-II v22 · DAH/RH/UNI-100g · 2t · N='+DATA.metrics.n;

// ── State ─────────────────────────────────────────────────────────────────────
const visible={};T_VALS.forEach(tv=>visible[tv]=true);
const visibleRun={dah:true,rh:true,unified:true};
let activeT=T_VALS[1]||T_VALS[0],activeGen=null; // null = no generation snapshot shown by default
let hov=null,hovT=null,hovRun=null;
let sel=null,selT=null,selRun=null;
let targetMark=null,qx=null,qy=null,queryMode='sea';

// ── Run-type toggle buttons ───────────────────────────────────────────────────
document.getElementById('togDAH').addEventListener('click',()=>{
  visibleRun.dah=!visibleRun.dah;
  document.getElementById('togDAH').classList.toggle('off',!visibleRun.dah);
  drawScatter();
});
document.getElementById('togRH').addEventListener('click',()=>{
  visibleRun.rh=!visibleRun.rh;
  document.getElementById('togRH').classList.toggle('off',!visibleRun.rh);
  drawScatter();
});
document.getElementById('togUNI').addEventListener('click',()=>{
  visibleRun.unified=!visibleRun.unified;
  document.getElementById('togUNI').classList.toggle('off',!visibleRun.unified);
  drawScatter();
});

// ── Thickness toggle buttons ─────────────────────────────────────────────────
const togWrap=document.getElementById('tToggles');
T_VALS.forEach(tv=>{
  const col=TCOLS[tv],btn=document.createElement('button');
  btn.className='ttog';btn.textContent='t = '+tv+' mm';
  btn.style.color=col;btn.style.borderColor=col;btn.style.background=col+'22';
  btn.addEventListener('click',()=>{visible[tv]=!visible[tv];btn.classList.toggle('off',!visible[tv]);drawScatter();});
  togWrap.appendChild(btn);
});

// ── Generation snapshot buttons (unified only) ───────────────────────────────
const genWrap=document.getElementById('genBtns');
SNAPS.forEach(g=>{
  const btn=document.createElement('button');
  btn.className='gbtn'; // none active by default
  btn.textContent=g===SNAPS[SNAPS.length-1]?'Gen '+g+' (final)':'Gen '+g;
  btn.addEventListener('click',()=>{
    activeGen=(activeGen===g)?null:g;
    document.querySelectorAll('#genBtns .gbtn').forEach((b,i)=>b.classList.toggle('active',SNAPS[i]===activeGen));
    updateEvoStats();drawScatter();
  });
  genWrap.appendChild(btn);
});

// ── Thickness selector in sidebar ─────────────────────────────────────────────
const tBtnWrap=document.getElementById('tBtns');
T_VALS.forEach(tv=>{
  const col=TCOLS[tv],btn=document.createElement('button');
  btn.className='tbtn'+(tv===activeT?' active':'');
  btn.textContent=tv+'mm';btn.style.borderColor=col;
  btn.style.color=tv===activeT?'#07080b':col;
  btn.style.background=tv===activeT?col:'transparent';
  btn.addEventListener('click',()=>{
    activeT=tv;
    document.querySelectorAll('.tbtn').forEach((b,j)=>{const tk=T_VALS[j],tc=TCOLS[tk];b.classList.toggle('active',tk===activeT);b.style.color=tk===activeT?'#07080b':tc;b.style.background=tk===activeT?tc:'transparent';});
    const uniPareto=SLICES[activeT].pareto_unified;
    document.getElementById('pSlider').max=uniPareto.length-1;
    document.getElementById('pSlider').value=0;
    selectPoint(0,activeT,'unified');
  });
  tBtnWrap.appendChild(btn);
});

// ── Axis scaling (all runs + actual) ─────────────────────────────────────────
const allPts=T_VALS.flatMap(tv=>{
  const pts=[...SLICES[tv].pareto_dah,...SLICES[tv].pareto_rh,...SLICES[tv].pareto_unified,...SLICES[tv].actual];
  Object.values(SLICES[tv].history_unified).forEach(s=>pts.push(...s));
  return pts;
});
const sMin=Math.min(...allPts.map(p=>p.sea))*0.90,sMax=Math.max(...allPts.map(p=>p.sea))*1.04;
const eMin=Math.min(...allPts.map(p=>p.eps))*0.90,eMax=Math.max(...allPts.map(p=>p.eps))*1.06;
const PAD={l:58,r:16,t:14,b:46};
function cx(s){return PAD.l+(s-sMin)/(sMax-sMin)*(sc.width-PAD.l-PAD.r);}
function cy(e){return PAD.t+(1-(e-eMin)/(eMax-eMin))*(sc.height-PAD.t-PAD.b);}

function resize(){
  sc.width=sc.parentElement.clientWidth-32;
  sc.height=Math.min(window.innerHeight-220,420);
  sh.width=sh.parentElement.clientWidth-2;
  drawScatter();
}

function updateEvoStats(){
  const el=document.getElementById('evoStats');
  if(activeGen===null){
    el.innerHTML='Unified snapshot: <span>none selected</span><br><span style="color:var(--muted)">Click a Gen button to overlay</span>';
    return;
  }
  let onF=0,dom=0;
  T_VALS.forEach(tv=>{
    if(!visible[tv])return;
    (SLICES[tv].history_unified[activeGen]||[]).forEach(p=>{p.rank===0?onF++:dom++;});
  });
  el.innerHTML='Unified · Gen <span>'+activeGen+(activeGen===SNAPS[SNAPS.length-1]?' (final)':'')+'</span><br>On front: <span>'+onF+'</span>  Dominated: <span>'+dom+'</span>';
}

// ── Draw scatter ──────────────────────────────────────────────────────────────
function drawScatter(){
  const ctx=sc.getContext('2d'),W=sc.width,H=sc.height;
  ctx.clearRect(0,0,W,H);
  const isLight=document.body.classList.contains('light');

  // Grid
  ctx.strokeStyle=isLight?'#dde3f0':'#0f1219';ctx.lineWidth=1;
  for(let i=0;i<=5;i++){
    const x=PAD.l+(i/5)*(W-PAD.l-PAD.r),y=PAD.t+(i/5)*(H-PAD.t-PAD.b);
    ctx.beginPath();ctx.moveTo(x,PAD.t);ctx.lineTo(x,H-PAD.b);ctx.stroke();
    ctx.beginPath();ctx.moveTo(PAD.l,y);ctx.lineTo(W-PAD.r,y);ctx.stroke();
  }
  ctx.strokeStyle=isLight?'#9aa0b8':'#232840';ctx.lineWidth=1.5;
  ctx.beginPath();ctx.moveTo(PAD.l,PAD.t);ctx.lineTo(PAD.l,H-PAD.b);ctx.lineTo(W-PAD.r,H-PAD.b);ctx.stroke();

  // Axis labels
  ctx.fillStyle=isLight?'#4a5270':'#2e3450';ctx.font='9px IBM Plex Mono,monospace';
  ctx.textAlign='center';
  for(let i=0;i<=5;i++)ctx.fillText((sMin+(i/5)*(sMax-sMin)).toFixed(0),PAD.l+(i/5)*(W-PAD.l-PAD.r),H-PAD.b+13);
  ctx.textAlign='right';
  for(let i=0;i<=5;i++)ctx.fillText((eMin+(1-i/5)*(eMax-eMin)).toFixed(1),PAD.l-5,PAD.t+(i/5)*(H-PAD.t-PAD.b)+3);
  ctx.fillStyle=isLight?'#4a5270':'#3a4258';ctx.textAlign='center';
  ctx.fillText('SEA — Specific Energy Absorption (J/kg)',PAD.l+(W-PAD.l-PAD.r)/2,H-PAD.b+27);
  ctx.save();ctx.translate(11,PAD.t+(H-PAD.t-PAD.b)/2);ctx.rotate(-Math.PI/2);
  ctx.textAlign='left';ctx.font='9px IBM Plex Mono,monospace';
  ctx.fillText('εM — Mass-Specific Heat Transfer Conductance (W/kg·K)',-(ctx.measureText('εM — Mass-Specific Heat Transfer Conductance (W/kg·K)').width/2),0);
  ctx.restore();

  // Draw order: active thickness on top
  const drawOrder=[...T_VALS].sort((a,b)=>a===activeT?1:b===activeT?-1:0);

  drawOrder.forEach(tv=>{
    if(!visible[tv])return;
    const isActive=tv===activeT;

    // ── Unified generation snapshot (dominated) — only when a gen is selected ──
    if(visibleRun.unified&&activeGen!==null){
      const snap=SLICES[tv].history_unified[activeGen]||[];
      snap.filter(p=>p.rank>0).forEach(p=>{
        ctx.beginPath();ctx.arc(cx(p.sea),cy(p.eps),2.5,0,Math.PI*2);
        ctx.strokeStyle=UC()+'30';ctx.lineWidth=0.8;ctx.stroke();
      });
    }

    // ── Actual FE data points (equal opacity for all thicknesses) ─────────
    SLICES[tv].actual.forEach(p=>{
      ctx.beginPath();ctx.arc(cx(p.sea),cy(p.eps),2.5,0,Math.PI*2);
      ctx.fillStyle=ptColor(p)+'28';ctx.fill();
    });

    // ── Helper: draw a Pareto front line ─────────────────────────────────
    function drawFront(pts, lineCol, dash, lineW, dotAlpha){
      if(pts.length===0)return;
      const coords=pts.map(p=>({x:cx(p.sea),y:cy(p.eps)}));
      if(coords.length>1){
        ctx.beginPath();ctx.moveTo(coords[0].x,coords[0].y);
        for(let i=1;i<coords.length-1;i++){
          const mx=(coords[i].x+coords[i+1].x)/2,my=(coords[i].y+coords[i+1].y)/2;
          ctx.quadraticCurveTo(coords[i].x,coords[i].y,mx,my);
        }
        ctx.lineTo(coords[coords.length-1].x,coords[coords.length-1].y);
        ctx.strokeStyle=lineCol;ctx.lineWidth=lineW;
        ctx.setLineDash(dash);ctx.stroke();ctx.setLineDash([]);
      }
      pts.forEach((p,pi)=>{
        const x=cx(p.sea),y=cy(p.eps);
        const isH=(tv===hovT&&pi===hov&&hovRun===runKey);
        const isS=(tv===selT&&pi===sel&&selRun===runKey);
        const r=isH||isS?8:isActive?5:3.5;
        const dc=ptColor(p);
        ctx.beginPath();ctx.arc(x,y,r,0,Math.PI*2);
        ctx.fillStyle=isS?'#f5c842':isH?'#ffffff':dc+dotAlpha;
        ctx.fill();
        if(isH||isS){ctx.strokeStyle='white';ctx.lineWidth=1.5;ctx.stroke();}
      });
    }

    function drawRun(runKey, pts){
      const wasRunKey=runKey;
      if(pts.length===0)return;
      const coords=pts.map(p=>({x:cx(p.sea),y:cy(p.eps)}));
      const lineCoords=[...coords].sort((a,b)=>a.x-b.x); // sort by SEA for smooth line
      const dimmed=!visibleRun[runKey]; // toggled "off" = dimmed, not hidden
      // Equal opacity/weight for all thicknesses — no isActive distinction
      let lineCol, dash, lineW, dotAlpha;
      if(runKey==='unified'){
        lineCol=UC()+(dimmed?'18':'dd');
        dash=TDASH[tv]||[];lineW=dimmed?0.5:2.2;
        dotAlpha=dimmed?'14':'cc';
      } else if(runKey==='dah'){
        lineCol=RC('dah')+(dimmed?'18':'bb');
        dash=[4,4];lineW=dimmed?0.5:1.5;
        dotAlpha=dimmed?'14':'99';
      } else { // rh
        lineCol=RC('rh')+(dimmed?'18':'bb');
        dash=[4,4];lineW=dimmed?0.5:1.5;
        dotAlpha=dimmed?'14':'99';
      }
      if(lineCoords.length>1){
        // Gap-aware line: lift pen when SEA jump > 8% of axis range (data discontinuity)
        const gapThresh=(sMax-sMin)*0.08;
        ctx.beginPath();ctx.moveTo(lineCoords[0].x,lineCoords[0].y);
        let penDown=true;
        for(let i=1;i<lineCoords.length;i++){
          const gapX=Math.abs(lineCoords[i].x-lineCoords[i-1].x);
          const axisRange=sc.width-PAD.l-PAD.r;
          const seaGap=gapX/axisRange*(sMax-sMin);
          if(seaGap>gapThresh){
            ctx.strokeStyle=lineCol;ctx.lineWidth=lineW;
            ctx.setLineDash(dash);ctx.stroke();ctx.setLineDash([]);
            ctx.beginPath();ctx.moveTo(lineCoords[i].x,lineCoords[i].y);
          } else if(i<lineCoords.length-1){
            const mx=(lineCoords[i].x+lineCoords[i+1].x)/2,my=(lineCoords[i].y+lineCoords[i+1].y)/2;
            ctx.quadraticCurveTo(lineCoords[i].x,lineCoords[i].y,mx,my);
          } else {
            ctx.lineTo(lineCoords[i].x,lineCoords[i].y);
          }
        }
        ctx.strokeStyle=lineCol;ctx.lineWidth=lineW;
        ctx.setLineDash(dash);ctx.stroke();ctx.setLineDash([]);
        // Front-end labels removed — toggle buttons serve as reference
      }
      // Run-type color for dots: DAH=orange triangle, RH=cyan square, Unified=purple circle
      const runDotCol=wasRunKey==='unified'?UC():RC(wasRunKey);
      const isUni=wasRunKey==='unified';
      pts.forEach((p,pi)=>{
        const x=cx(p.sea),y=cy(p.eps);
        const isH=(tv===hovT&&pi===hov&&hovRun===wasRunKey);
        const isS=(tv===selT&&pi===sel&&selRun===wasRunKey);
        const r=isH||isS?8:(isUni?5:3.5);
        const lw=isH||isS?2.5:1.2;
        const alpha=dotAlpha;
        drawDot(ctx,wasRunKey,x,y,r,isS?'#f5c842':isH?'#ffffff':runDotCol+alpha,lw);
      });
    }

    // Draw runs in order: dah, rh, unified (unified on top)
    // visibleRun controls opacity (dimmed vs full), not visibility — always draw all
    drawRun('dah',    runArr('dah',tv));
    drawRun('rh',     runArr('rh',tv));
    drawRun('unified', runArr('unified',tv));
  });

  // Target mark
  if(targetMark){
    const x=cx(targetMark.sea),y=cy(targetMark.eps);
    ctx.beginPath();ctx.arc(x,y,13,0,Math.PI*2);
    ctx.strokeStyle='rgba(245,200,66,.6)';ctx.lineWidth=1.5;ctx.stroke();
    ctx.beginPath();ctx.arc(x,y,7,0,Math.PI*2);ctx.fillStyle='white';ctx.fill();
    ctx.beginPath();ctx.arc(x,y,4,0,Math.PI*2);ctx.fillStyle=ptColor(targetMark);ctx.fill();
  }

  // ── Query crosshair ───────────────────────────────────────────────────────
  if(qx!==null&&hov===null){
    const isLight2=document.body.classList.contains('light');
    const qSEA=sMin+(qx-PAD.l)/(sc.width-PAD.l-PAD.r)*(sMax-sMin);
    const qEps=eMin+(1-(qy-PAD.t)/(sc.height-PAD.t-PAD.b))*(eMax-eMin);
    ctx.save();ctx.setLineDash([5,4]);
    ctx.strokeStyle=isLight2?'rgba(80,90,130,0.38)':'rgba(180,195,240,0.25)';ctx.lineWidth=1;
    if(queryMode==='sea'){ctx.beginPath();ctx.moveTo(qx,PAD.t);ctx.lineTo(qx,sc.height-PAD.b);ctx.stroke();}
    else{ctx.beginPath();ctx.moveTo(PAD.l,qy);ctx.lineTo(sc.width-PAD.r,qy);ctx.stroke();}
    ctx.setLineDash([]);
    ctx.font='8px IBM Plex Mono,monospace';
    ctx.fillStyle=isLight2?'rgba(60,70,110,0.85)':'rgba(220,230,255,0.75)';
    if(queryMode==='sea'){ctx.textAlign='center';ctx.fillText(qSEA.toFixed(0),qx,sc.height-PAD.b+11);}
    else{ctx.textAlign='right';ctx.fillText(qEps.toFixed(1),PAD.l-4,qy+3);}
    // Match nearest point per visible run per thickness
    const qMatches=[];
    T_VALS.forEach(tv=>{
      if(!visible[tv])return;
      const runs=[];
      if(visibleRun.unified)runs.push({key:'unified',arr:runArr('unified',tv)});
      if(visibleRun.dah)    runs.push({key:'dah',    arr:runArr('dah',tv)});
      if(visibleRun.rh)     runs.push({key:'rh',     arr:runArr('rh',tv)});
      runs.forEach(({key,arr})=>{
        let best=null,bestD=Infinity;
        arr.forEach((p,pi)=>{
          const d=queryMode==='sea'?Math.abs(p.sea-qSEA):Math.abs(p.eps-qEps);
          if(d<bestD){bestD=d;best={p,pi,tv,run:key};}
        });
        if(best)qMatches.push(best);
      });
    });
    // One tooltip row per visible thickness — best match across visible runs
    const tMatches=[];
    T_VALS.forEach(tv=>{
      if(!visible[tv])return;
      let best=null,bestD=Infinity;
      const runs=[];
      if(visibleRun.unified)runs.push({key:'unified',arr:runArr('unified',tv)});
      if(visibleRun.dah)    runs.push({key:'dah',    arr:runArr('dah',tv)});
      if(visibleRun.rh)     runs.push({key:'rh',     arr:runArr('rh',tv)});
      runs.forEach(({key,arr})=>{
        arr.forEach((p,pi)=>{
          const d=queryMode==='sea'?Math.abs(p.sea-qSEA):Math.abs(p.eps-qEps);
          if(d<bestD){bestD=d;best={p,tv,run:key};}
        });
      });
      if(best)tMatches.push(best);
    });
    // Draw highlight rings
    tMatches.forEach(({p,tv,run})=>{
      const mx2=cx(p.sea),my2=cy(p.eps);
      const col=run==='unified'?UC():RC(run);
      ctx.beginPath();ctx.arc(mx2,my2,10,0,Math.PI*2);
      ctx.strokeStyle=col+'cc';ctx.lineWidth=2;ctx.stroke();
      ctx.beginPath();ctx.arc(mx2,my2,5,0,Math.PI*2);
      ctx.fillStyle=col+'99';ctx.fill();
    });
    // Floating tooltip panel with shape previews
    if(tMatches.length>0){
      const SH=68,SW=68,PAD2=8,TXTW=128;
      const TW=SW+PAD2*3+TXTW,ROWH=SH+PAD2,HDR=20,TH=HDR+tMatches.length*ROWH+PAD2,TR=5;
      let ttx=qx+16,tty=qy-TH/2;
      if(ttx+TW>sc.width-PAD.r-4)ttx=qx-TW-16;
      if(tty<PAD.t+4)tty=PAD.t+4;
      if(tty+TH>sc.height-PAD.b-4)tty=sc.height-PAD.b-TH-4;
      ctx.fillStyle=isLight2?'rgba(248,249,252,0.97)':'rgba(11,13,20,0.96)';
      ctx.strokeStyle=isLight2?'rgba(100,110,150,0.25)':'rgba(50,60,100,0.9)';
      ctx.lineWidth=1;
      ctx.beginPath();ctx.roundRect(ttx,tty,TW,TH,TR);ctx.fill();ctx.stroke();
      ctx.font='bold 8px IBM Plex Mono,monospace';
      ctx.fillStyle=isLight2?'#4a5270':'#6b7899';ctx.textAlign='left';
      const qLabel=queryMode==='sea'?'SEA \u2248 '+qSEA.toFixed(0)+' J/kg':'\u03b5M \u2248 '+qEps.toFixed(1)+' W/kg\u00b7K';
      ctx.fillText(qLabel,ttx+PAD2+2,tty+13);
      ctx.beginPath();ctx.moveTo(ttx+PAD2,tty+HDR-1);ctx.lineTo(ttx+TW-PAD2,tty+HDR-1);
      ctx.strokeStyle=isLight2?'rgba(100,110,150,0.15)':'rgba(60,70,120,0.5)';ctx.stroke();
      tMatches.forEach(({p,tv,run},i)=>{
        const col=run==='unified'?UC():RC(run);
        const ry=tty+HDR+i*ROWH;
        ctx.fillStyle=col+'1a';
        ctx.beginPath();ctx.roundRect(ttx+PAD2/2,ry+3,TW-PAD2,ROWH-4,3);ctx.fill();
        const ofc=document.createElement('canvas');ofc.width=SW;ofc.height=SH;
        const ofCtx=ofc.getContext('2d');ofCtx.clearRect(0,0,SW,SH);
        drawShapeOnCtx(ofCtx,SW,SH,p.params,p.struct,'rgba(0,0,0,0)');
        ctx.save();
        ctx.beginPath();ctx.roundRect(ttx+PAD2,ry+PAD2/2,SW,SH,3);ctx.clip();
        ctx.fillStyle=col+'12';ctx.fill();
        ctx.drawImage(ofc,ttx+PAD2,ry+PAD2/2);
        ctx.restore();
        ctx.strokeStyle=col+'44';ctx.lineWidth=1;
        ctx.beginPath();ctx.roundRect(ttx+PAD2,ry+PAD2/2,SW,SH,3);ctx.stroke();
        const tx2=ttx+PAD2*2+SW;
        ctx.font='bold 9px IBM Plex Mono,monospace';ctx.fillStyle=col;ctx.textAlign='left';
        ctx.fillText('t='+parseFloat(tv).toFixed(1)+'mm \u00b7 '+(run==='unified'?'Uni':run==='dah'?'DAH':'RH'),tx2,ry+14);
        const h34=p.params?p.params.h34:0,h5=p.params?p.params.h5:0;
        const mShort=p.struct==='DAH'?'DAH':(h34>=H34_RH_MIN&&h5>=h34/2&&h5<=h34)?'RH':'Hyb';
        const bw=ctx.measureText(mShort).width+10;
        ctx.fillStyle=col+'28';ctx.beginPath();ctx.roundRect(tx2,ry+18,bw,13,2);ctx.fill();
        ctx.strokeStyle=col+'55';ctx.lineWidth=0.8;ctx.beginPath();ctx.roundRect(tx2,ry+18,bw,13,2);ctx.stroke();
        ctx.font='7px IBM Plex Mono,monospace';ctx.fillStyle=col;ctx.textAlign='left';
        ctx.fillText(mShort,tx2+5,ry+27);
        ctx.font='bold 11px IBM Plex Mono,monospace';
        ctx.fillStyle=isLight2?'#1a1f2e':'#dde3f0';ctx.textAlign='left';
        ctx.fillText(p.sea.toFixed(0),tx2,ry+44);
        ctx.font='7px IBM Plex Mono,monospace';ctx.fillStyle=isLight2?'#6b7590':'#6b7899';
        ctx.fillText('J/kg',tx2+ctx.measureText(p.sea.toFixed(0)).width+3,ry+44);
        ctx.font='9px IBM Plex Mono,monospace';
        ctx.fillStyle=isLight2?'#4a5270':'#8890b0';ctx.textAlign='left';
        ctx.fillText('\u03b5M '+p.eps.toFixed(2),tx2,ry+57);
      });
    }
    ctx.restore();
  }
}

// ── Shape drawing ─────────────────────────────────────────────────────────────
function drawShapeOnCtx(ctx,W,H,params,struct,bg){
  ctx.clearRect(0,0,W,H);
  ctx.fillStyle=bg||(document.body.classList.contains('light')?'#eef0f5':'#0d0f16');
  ctx.fillRect(0,0,W,H);
  if(!params){ctx.fillStyle=document.body.classList.contains('light')?'#9aa0b8':'#2a3050';ctx.font='10px IBM Plex Mono,monospace';ctx.textAlign='center';ctx.fillText('SELECT A POINT',W/2,H/2);return;}
  const{L12,h34}=params,cy_n=h34/2;
  // Shape display: canonical RH enforces symmetric display (h6_d = h34 - h5_d)
  // Hybrid uses actual params; DAH ignores h34
  let h5_d=params.h5,h6_d=params.h6;
  if(h34>0){
    const isRH=(params.h5>=h34/2&&params.h5<=h34&&Math.abs((params.h5+params.h6)-h34)<=Math.max(0.5,0.05*h34));
    if(isRH){
      h5_d=Math.max(h34*0.1,Math.min(params.h5,h34*0.9));
      h6_d=h34-h5_d;
      if(h6_d>=h5_d){h5_d=h34*0.62;h6_d=h34*0.38;}
    }
  }
  if(h5_d<=h6_d){const mid=(h5_d+h6_d)/2;h5_d=mid+0.01;h6_d=mid-0.01;}
  const nodes={1:[-L12,0],2:[L12,0],3:[-L12,h34],4:[L12,h34],5:[0,h5_d],6:[0,h6_d],7:[-L12,cy_n],8:[L12,cy_n]};
  const nv=Object.values(nodes),xs=nv.map(n=>n[0]),ys=nv.map(n=>n[1]);
  const xMn=Math.min(...xs),xMx=Math.max(...xs),yMn=Math.min(...ys),yMx=Math.max(...ys);
  const mg=Math.min(W,H)*0.18,s2=Math.min((W-2*mg)/(xMx-xMn||1),(H-2*mg)/(yMx-yMn||1));
  const ox=mg+(W-2*mg-(xMx-xMn)*s2)/2,oy=mg+(H-2*mg-(yMx-yMn)*s2)/2;
  const tx=x=>ox+(x-xMn)*s2,ty=y=>H-(oy+(y-yMn)*s2);
  let col;
  if(!params||struct==='DAH'){col=MC().DAH;}
  else{col=(params.h34>=H34_RH_MIN&&params.h5>=params.h34/2&&params.h5<=params.h34)?MC().RH:MC().TRN;}
  const dotR=Math.max(2.5,Math.min(4.5,W/22));
  ctx.beginPath();
  [1,6,2,8,4,5,3,7].forEach((n,i)=>i===0?ctx.moveTo(tx(nodes[n][0]),ty(nodes[n][1])):ctx.lineTo(tx(nodes[n][0]),ty(nodes[n][1])));
  ctx.closePath();ctx.fillStyle=col+'18';ctx.fill();
  [[1,6],[6,2],[2,8],[8,4],[4,5],[5,3],[3,7],[7,1]].forEach(([a,b])=>{
    ctx.beginPath();ctx.moveTo(tx(nodes[a][0]),ty(nodes[a][1]));ctx.lineTo(tx(nodes[b][0]),ty(nodes[b][1]));
    ctx.strokeStyle=col;ctx.lineWidth=Math.max(1,W/55);ctx.stroke();
  });
  Object.values(nodes).forEach(([x,y])=>{
    ctx.beginPath();ctx.arc(tx(x),ty(y),dotR,0,Math.PI*2);
    ctx.fillStyle=col;ctx.fill();ctx.strokeStyle='rgba(0,0,0,0.5)';ctx.lineWidth=1;ctx.stroke();
  });
}
function drawShape(params,struct){drawShapeOnCtx(sh.getContext('2d'),sh.width,sh.height,params,struct);}

// ── Sidebar update ────────────────────────────────────────────────────────────
function updateSidebar(p,tKey,runKey){
  const col=TCOLS[tKey]||'#888',sc2=ptColor(p);
  const runLabel=runKey==='unified'?'Unified':runKey==='dah'?'DAH-only':'RH-only';
  const runCol=runKey==='unified'?UC():RC(runKey);
  document.getElementById('structLabel').innerHTML=
    p.struct+
    '<span class="run-badge" style="color:'+col+';border-color:'+col+';background:'+col+'18">t='+parseFloat(tKey).toFixed(1)+'mm</span>'+
    '<span class="run-badge" style="color:'+runCol+';border-color:'+runCol+';background:'+runCol+'18">'+runLabel+'</span>';
  document.getElementById('vSEA').innerHTML=p.sea.toFixed(0)+'<span class="pc-u">J/kg</span>';
  document.getElementById('vSEA').style.color=sc2;
  document.getElementById('vEps').innerHTML=p.eps.toFixed(2);
  document.getElementById('vEps').style.color=sc2;
  document.getElementById('pL12').textContent=p.params.L12.toFixed(2);
  document.getElementById('ph34').textContent=p.params.h34.toFixed(2);
  document.getElementById('ph5').textContent=p.params.h5.toFixed(2);
  document.getElementById('ph6').textContent=p.params.h6.toFixed(2);
  document.getElementById('pT').textContent=parseFloat(tKey).toFixed(1);
  document.getElementById('specCur').style.left=(Math.min(Math.max(p.params.h34/H34_MAX,0),1)*100)+'%';
  drawShape(p.params,p.struct);
}

function selectPoint(ptIdx,tKey,runKey){
  sel=ptIdx;selT=tKey;selRun=runKey;
  hov=ptIdx;hovT=tKey;hovRun=runKey;
  const parr=runArr(runKey,tKey);
  updateSidebar(parr[ptIdx],tKey,runKey);
  if(runKey==='unified'){document.getElementById('pSlider').value=ptIdx;}
  drawScatter();
}

// ── findNearest: searches all visible runs × thicknesses ─────────────────────
function findNearest(mx,my){
  let bestD=Infinity,bestPt=null,bestT=null,bestRun=null;
  T_VALS.forEach(tv=>{
    if(!visible[tv])return;
    const runs=[];
    if(visibleRun.unified)runs.push({key:'unified',arr:runArr('unified',tv)});
    if(visibleRun.dah)    runs.push({key:'dah',    arr:runArr('dah',tv)});
    if(visibleRun.rh)     runs.push({key:'rh',     arr:runArr('rh',tv)});
    runs.forEach(({key,arr})=>{
      arr.forEach((p,pi)=>{
        const d=Math.hypot(mx-cx(p.sea),my-cy(p.eps));
        if(d<bestD){bestD=d;bestPt=pi;bestT=tv;bestRun=key;}
      });
    });
  });
  return bestD<22?{pt:bestPt,t:bestT,run:bestRun}:null;
}

// ── Mouse events ─────────────────────────────────────────────────────────────
sc.addEventListener('mousemove',e=>{
  const r=sc.getBoundingClientRect(),mx=e.clientX-r.left,my=e.clientY-r.top;
  const ph=hov,pT=hovT,pR=hovRun,pqx=qx,pqy=qy;
  const found=findNearest(mx,my);
  hov=found?found.pt:null;hovT=found?found.t:null;hovRun=found?found.run:null;
  if(mx>=PAD.l&&mx<=sc.width-PAD.r&&my>=PAD.t&&my<=sc.height-PAD.b){qx=mx;qy=my;}else{qx=null;qy=null;}
  if(hov!==ph||hovT!==pT||hovRun!==pR||qx!==pqx||qy!==pqy){
    drawScatter();
    if(hov!==null){
      const parr=runArr(hovRun,hovT);
      updateSidebar(parr[hov],hovT,hovRun);
    }
  }
});
sc.addEventListener('mouseleave',()=>{qx=null;qy=null;drawScatter();});
sc.addEventListener('click',e=>{
  if(hov===null)return;
  targetMark=null;document.getElementById('matchInfo').style.display='none';
  activeT=hovT;
  document.querySelectorAll('.tbtn').forEach((b,j)=>{const tk=T_VALS[j],tc=TCOLS[tk];b.classList.toggle('active',tk===activeT);b.style.color=tk===activeT?'#07080b':tc;b.style.background=tk===activeT?tc:'transparent';});
  selectPoint(hov,hovT,hovRun);
});

// ── Find button ───────────────────────────────────────────────────────────────
document.getElementById('findBtn').addEventListener('click',()=>{
  const tS=parseFloat(document.getElementById('tSEA').value),tE=parseFloat(document.getElementById('tEps').value);
  const hasS=!isNaN(tS),hasE=!isNaN(tE);
  if(!hasS&&!hasE)return;
  const sR=sMax-sMin,eR=eMax-eMin;
  let bestD=Infinity,bestPt=null,bestT=null,bestRun=null;
  // Search unified front first (priority), then others
  ['unified','dah','rh'].forEach(rk=>{
    if(!visibleRun[rk])return;
    T_VALS.forEach(tv=>{
      const arr=runArr(rk,tv);
      arr.forEach((p,pi)=>{
        let d=0;if(hasS)d+=Math.pow((p.sea-tS)/sR,2);if(hasE)d+=Math.pow((p.eps-tE)/eR,2);
        if(d<bestD){bestD=d;bestPt=pi;bestT=tv;bestRun=rk;}
      });
    });
  });
  sel=bestPt;selT=bestT;selRun=bestRun;hov=bestPt;hovT=bestT;hovRun=bestRun;activeT=bestT;
  document.querySelectorAll('.tbtn').forEach((b,j)=>{const tk=T_VALS[j],tc=TCOLS[tk];b.classList.toggle('active',tk===activeT);b.style.color=tk===activeT?'#07080b':tc;b.style.background=tk===activeT?tc:'transparent';});
  const arr=runArr(bestRun,bestT);
  const bp=arr[bestPt];
  targetMark={sea:bp.sea,eps:bp.eps,struct:bp.struct};
  const lc=TCOLS[bestT],rc2=bestRun==='unified'?UC():RC(bestRun);
  const errS=hasS?(Math.abs(bp.sea-tS)/tS*100).toFixed(1):'—',errE=hasE?(Math.abs(bp.eps-tE)/tE*100).toFixed(1):'—';
  const mi=document.getElementById('matchInfo');mi.style.display='block';
  mi.innerHTML='Found: <span style="color:'+lc+'">t='+parseFloat(bestT).toFixed(1)+'mm</span> · <span style="color:'+rc2+'">'+bestRun+'</span><br>SEA=<span>'+bp.sea.toFixed(0)+'</span> J/kg '+(hasS?'('+errS+'% off)':'')+'<br>ε=<span>'+bp.eps.toFixed(2)+'</span> '+(hasE?'('+errE+'% off)':'');
  if(bestRun==='unified'){document.getElementById('pSlider').max=SLICES[bestT].pareto_unified.length-1;document.getElementById('pSlider').value=bestPt;}
  updateSidebar(bp,bestT,bestRun);drawScatter();
});

// ── Slider (navigates unified front only) ────────────────────────────────────
document.getElementById('pSlider').addEventListener('input',e=>{
  targetMark=null;document.getElementById('matchInfo').style.display='none';
  selectPoint(parseInt(e.target.value),activeT,'unified');
});

// ── Enter key on inputs ───────────────────────────────────────────────────────
['tSEA','tEps'].forEach(id=>document.getElementById(id).addEventListener('keydown',e=>{if(e.key==='Enter')document.getElementById('findBtn').click();}));

// ── Query mode buttons ────────────────────────────────────────────────────────
['qModeSEA','qModeEps'].forEach(id=>{
  document.getElementById(id).addEventListener('click',()=>{
    queryMode=id==='qModeSEA'?'sea':'eps';
    document.getElementById('qModeSEA').classList.toggle('active',queryMode==='sea');
    document.getElementById('qModeEps').classList.toggle('active',queryMode==='eps');
    if(qx!==null)drawScatter();
  });
});

// ── Theme toggle ──────────────────────────────────────────────────────────────
document.getElementById('themeBtn').addEventListener('click',()=>{
  const isLight=document.body.classList.toggle('light');
  document.getElementById('themeBtn').textContent=isLight?'☾ Dark':'☀ Light';
  T_VALS.forEach((tv,i)=>{TCOLS[tv]=TC(i);});
  document.querySelectorAll('.ttog').forEach((btn,i)=>{const col=TC(i);btn.style.color=col;btn.style.borderColor=col;btn.style.background=col+'22';});
  document.querySelectorAll('.tbtn').forEach((btn,j)=>{const tk=T_VALS[j],tc=TC(j);btn.style.borderColor=tc;btn.style.color=tk===activeT?'#07080b':tc;btn.style.background=tk===activeT?tc:'transparent';});
  drawScatter();
  const p=sel!==null?runArr(selRun,selT)[sel]:null;
  drawShape(p?p.params:null,p?p.struct:null);
});

// ── Init ──────────────────────────────────────────────────────────────────────
document.getElementById('pSlider').max=SLICES[activeT].pareto_unified.length-1;
window.addEventListener('resize',resize);
updateEvoStats();resize();drawShape(null,null);
</script>
</body>
</html>
"""

html_out = HTML_TEMPLATE.replace("%%DATA_PLACEHOLDER%%", DATA_JS)
with open(OUTPUT_HTML, "w") as f:
    f.write(html_out)
print(f"\nSaved: {OUTPUT_HTML}")
try:
    from google.colab import files
    files.download(OUTPUT_HTML)
    print("Download started.")
except ImportError:
    print("(Not Colab — saved locally.)")
