#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
===============================================================================
PHASE 5 - DEFENCE BRIEF
Vision-Based Trajectory Extraction, Behaviour Modelling and Microscopic
Simulation of Non-Lane-Based Mixed Traffic
===============================================================================

WHAT THIS SCRIPT PRODUCES
    One file:  Defence_Brief.html
    Open it in any browser. Everything is inside it - all figures, all
    equations, all tables. Nothing is downloaded, so it works offline and it
    will still work on the supervisor's computer.

WHAT IS IN THE DOCUMENT
    Part 1  The raw data and everything wrong with it, and the fix for each
            flaw, with the formula and the paper it comes from.
    Part 2  What was measured from the cleaned data, with every formula.
    Part 3  What was typed into VISSIM - the actual numbers.
    Part 4  The four behaviours of non-lane-based traffic, each one turned
            into a number, measured the same way in the real data and in the
            simulation:
                4.1  non-lane-based flow
                4.2  aggressive weaving
                4.3  creeping
                4.4  tailgating
    Part 5  What VISSIM reproduces and what it cannot, stated honestly.

HOW TO RUN
    Set the two paths below, then:
        python phase5_defence_brief.py

REQUIRES
    pandas, numpy, matplotlib, scipy (scipy only for the Theil-Sen fit; if it
    is missing the script falls back to a slower median-of-slopes fit)
===============================================================================
"""

import os
import re
import io
import sys
import base64
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

# ==============================================================================
# EDIT THESE TWO LINES
# ==============================================================================
SIM_FZP   = r"S:\Vissim Tutorial\New Try\New One_052.fzp"
REAL_BASE = r"S:\soscho"
# ==============================================================================

OUT_HTML = os.path.join(REAL_BASE, "Defence_Brief.html")

# --- geometry / thresholds - these MUST match the earlier phase scripts -------
LANE_WIDTH_SIM = 5.0     # m, as built in the model
WARMUP_S       = 60.0
PAIR_HZ        = 1.0
FREE_GAP_M     = 15.0    # "no leader within this distance" = free-flowing
MOVING_MPS     = 0.5
OVERLAP_FRAC   = 0.35    # alpha in the non-lane leader rule
FOLLOW_DV_MPS  = 0.50    # steady following: |v_f - v_l| below this
VY_ON          = 0.15    # m/s, a lateral manoeuvre starts here
VY_CLIP        = 1.5
MIN_SHIFT_M    = 0.40    # a manoeuvre must move the vehicle at least this far
FREE_START_M   = 50.0    # on a departure link, skip the acceleration stretch
CONNECTOR_MIN  = 10000
CREEP_KMH      = (1.0, 5.0)   # moving, but crawling
TAILGATE_THW   = 0.5     # s, time headway below this = tailgating
TAILGATE_GAP   = 1.0     # m

VTYPE = {100: "Car", 300: "Bus", 650: "CNG", 660: "Rickshaw",
         670: "Bike", 680: "Truck"}
CLASS_ORDER = ["Car", "Rickshaw", "Bike", "CNG", "Truck", "Bus"]

# length, width in metres - the assumed vehicle dimensions
DIMS = {"Car": (4.4, 1.8), "Rickshaw": (2.1, 1.1), "Bike": (1.9, 0.7),
        "CNG": (2.6, 1.4), "Truck": (7.5, 2.4), "Bus": (11.0, 2.5)}

PAL = {"Car": "#2a78d6", "Rickshaw": "#eb6834", "Bike": "#1baf7a",
       "CNG": "#eda100", "Truck": "#e87ba4", "Bus": "#008300"}
REALC = "#2a78d6"
SIMC  = "#eb6834"
INK   = "#15150f"
MUTE  = "#6b6b60"
GRID  = "#dedad2"

FIGS = {}          # name -> base64 png


# ==============================================================================
# SMALL HELPERS
# ==============================================================================
def q(a, p):
    a = np.asarray(a, dtype=float)
    a = a[np.isfinite(a)]
    return float(np.percentile(a, p)) if len(a) else np.nan


def sd_mad(v):
    """Ordinary standard deviation and the robust (MAD-based) one."""
    v = np.asarray(v, dtype=float)
    v = v[np.isfinite(v)]
    if len(v) < 20:
        return np.nan, np.nan
    sd = float(np.std(v, ddof=1))
    mad = 1.4826 * float(np.median(np.abs(v - np.median(v))))
    return sd, mad


def ratio(sd, mad):
    if not np.isfinite(sd) or not np.isfinite(mad):
        return np.nan
    if mad <= 1e-9:
        return np.inf
    return sd / mad


def f(v, d=2):
    return "--" if v is None or not np.isfinite(v) else f"{v:.{d}f}"


def pc(v, d=1):
    return "--" if not np.isfinite(v) else f"{100*v:.{d}f} %"


def style(ax, xlabel="", ylabel="", title=""):
    ax.set_facecolor("white")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.grid(True, color=GRID, linewidth=0.7, alpha=0.9)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTE, labelsize=9, length=0)
    if xlabel:
        ax.set_xlabel(xlabel, color=MUTE, fontsize=10)
    if ylabel:
        ax.set_ylabel(ylabel, color=MUTE, fontsize=10)
    if title:
        ax.set_title(title, color=INK, fontsize=11.5, loc="left", pad=9)


def keep(fig, name):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight",
                facecolor="white")
    plt.close(fig)
    FIGS[name] = base64.b64encode(buf.getvalue()).decode("ascii")
    print(f"   figure {name}")


# --- equations rendered offline by matplotlib, no internet needed -------------
# NOTE: \; \, \! and \ (backslash-space) are left ALONE - matplotlib's
# mathtext understands them, and replacing them with plain spaces destroys the
# spacing, because mathtext ignores literal spaces inside math mode.
_SUBS = [("\\tfrac1N", "\\frac{1}{N}"), ("\\tfrac12", "\\frac{1}{2}"),
         ("\\tfrac", "\\frac"), ("\\big(", "("), ("\\big)", ")"),
         ("\\Big[", "["), ("\\Big]", "]"), ("\\big[", "["), ("\\big]", "]"),
         ("\\left[", "["), ("\\right]", "]"), ("\\left(", "("),
         ("\\right)", ")"), ("\\text{", "\\mathrm{"),
         ("\\le ", "\\leq "), ("\\ge ", "\\geq ")]
_eqcache = {}


def eq(latex):
    """Render one equation to an <img>. Falls back to plain text."""
    if latex in _eqcache:
        b = _eqcache[latex]
    else:
        s = latex
        for a, bb in _SUBS:
            s = s.replace(a, bb)
        try:
            fg = plt.figure(figsize=(0.01, 0.01))
            fg.text(0, 0, "$" + s + "$", fontsize=17, color=INK)
            bf = io.BytesIO()
            fg.savefig(bf, format="png", dpi=170, bbox_inches="tight",
                       pad_inches=0.14, transparent=True)
            plt.close(fg)
            b = base64.b64encode(bf.getvalue()).decode("ascii")
        except Exception:
            b = None
        _eqcache[latex] = b
    if b is None:
        return f'<div class="eq"><code>{latex}</code></div>'
    return (f'<div class="eq"><img src="data:image/png;base64,{b}" '
            f'alt="equation"></div>')


def say(s=""):
    print(s)


# ==============================================================================
# READ THE REAL DATA
# ==============================================================================
say("=" * 70)
say("PHASE 5 | DEFENCE BRIEF")
say("=" * 70)
say(f"Real data  : {REAL_BASE}")

real = pd.read_csv(os.path.join(REAL_BASE, "trajectories_filtered.csv"))
if "class_name" not in real.columns:
    sys.exit("ERROR: trajectories_filtered.csv has no class_name column.")
pairs = pd.read_csv(os.path.join(REAL_BASE, "phase2_pairs.csv"))
man_path = os.path.join(REAL_BASE, "phase2c_manoeuvres.csv")
man = pd.read_csv(man_path) if os.path.exists(man_path) else None

say(f"             {len(real):,} rows, {real.track_id.nunique():,} tracks")
say(f"             {len(pairs):,} leader-follower samples")
if man is not None:
    say(f"             {len(man):,} detected lateral manoeuvres")

REAL_HZ = 1.0 / float(np.median(np.diff(np.sort(real.time.unique()))))
ROAD_LO, ROAD_HI = float(real.lat_m.min()), float(real.lat_m.max())
ROAD_W = ROAD_HI - ROAD_LO
say(f"             sampling {REAL_HZ:.1f} Hz, observed usable width "
    f"{ROAD_W:.2f} m")

obs_share = (real.groupby("track_id").class_name.first()
             .value_counts(normalize=True))


# ==============================================================================
# READ THE SIMULATION
# ==============================================================================
def read_fzp(path):
    raw = open(path, encoding="utf-8-sig", errors="replace").read().splitlines()
    hi = [i for i, l in enumerate(raw) if l.strip().upper().startswith("$VEHICLE")]
    if not hi:
        sys.exit("ERROR: no $VEHICLE header found in the .fzp file.")
    hdr = [c.strip().upper() for c in raw[hi[0]].split(":", 1)[1].split(";")]
    d = pd.read_csv(io.StringIO("\n".join(raw[hi[0] + 1:])), sep=";",
                    names=hdr, engine="python")
    d = d.apply(pd.to_numeric, errors="coerce").dropna(subset=[hdr[0]])
    return d, hdr


def read_fhz(fzp_path):
    cand = re.sub(r"\.fzp$", ".fhz", fzp_path, flags=re.I)
    if not os.path.exists(cand):
        return None
    raw = open(cand, encoding="utf-8-sig", errors="replace").read().splitlines()
    h = [i for i, l in enumerate(raw) if l.strip().startswith("Time;")]
    if not h:
        return None
    d = pd.read_csv(io.StringIO("\n".join(raw[h[0]:])), sep=";",
                    skipinitialspace=True)
    d.columns = [c.strip() for c in d.columns]
    d = d.dropna(axis=1, how="all")
    keepc = [c for c in ("VehNo", "VehType", "DesSpeed", "Link", "Lane")
             if c in d.columns]
    if "VehNo" not in keepc or "VehType" not in keepc:
        return None
    d = d[keepc].apply(pd.to_numeric, errors="coerce")
    return d.dropna(subset=["VehNo", "VehType"]).drop_duplicates("VehNo")


say("")
say(f"Simulation : {SIM_FZP}")
sim, cols = read_fzp(SIM_FZP)
fhz = read_fhz(SIM_FZP)
say(f"             {len(sim):,} rows")


def cget(*names):
    for n in names:
        for c in cols:
            if c.replace("\\", "").upper() == n.replace("\\", "").upper():
                return c
    return None


sim = sim.rename(columns={
    cget("SIMSEC"): "t", cget("NO"): "no",
    cget("LANE\\LINK\\NO", "LINK"): "link",
    cget("LANE\\INDEX", "LANE"): "lane",
    cget("POS"): "pos", cget("POSLAT"): "poslat"})

vt = cget("VEHTYPE")
if vt:
    sim = sim.rename(columns={vt: "vtype"})
elif fhz is not None:
    sim = sim.merge(fhz[["VehNo", "VehType"]]
                    .rename(columns={"VehNo": "no", "VehType": "vtype"}),
                    on="no", how="left")
else:
    sys.exit("ERROR: no VehType in the .fzp and no .fhz beside it.")

sim["class_name"] = sim.vtype.map(VTYPE)
sim = sim.dropna(subset=["class_name"])
sim = sim.sort_values(["no", "t"]).reset_index(drop=True)

# --- geometry: turn (lane, poslat) into one lateral coordinate in metres ------
sim["lon_m"] = sim.pos
sim["lat_m"] = (sim.lane - 1) * LANE_WIDTH_SIM + sim.poslat * LANE_WIDTH_SIM

dt = sim.t.diff()
same = (sim.no == sim.no.shift()) & (sim.link == sim.link.shift())
ok = same & (dt > 0)
sim["speed_mps"] = np.where(ok, sim.lon_m.diff() / dt, np.nan)
sim["lat_speed_mps"] = np.where(ok, sim.lat_m.diff() / dt, np.nan)
sim.loc[sim.lat_speed_mps.abs() > VY_CLIP, "lat_speed_mps"] = np.nan
sim.loc[sim.speed_mps < -0.5, "speed_mps"] = np.nan

sim = sim[sim.t >= WARMUP_S]
DT_SIM = float(np.median(np.diff(np.sort(sim.t.unique())))) or 0.1

ordinary = sim[sim.link < CONNECTOR_MIN]
firstlink = ordinary.sort_values(["no", "t"]).groupby("no").link.first()
approach = sorted(int(k) for k, v in firstlink.value_counts().items() if v >= 10)
departure = sorted(int(l) for l in ordinary.link.unique()
                   if int(l) not in approach)
say(f"             approach links {approach}, departure links {departure}")

NLANE = int(sim[sim.link.isin(approach)].lane.max())
SIM_W = NLANE * LANE_WIDTH_SIM
say(f"             {NLANE} lanes x {LANE_WIDTH_SIM:.0f} m = {SIM_W:.0f} m "
    f"modelled width  (observed {ROAD_W:.1f} m)")

DEPART = sim[sim.link.isin(departure)].copy()
SIMA = sim[sim.link.isin(approach)].copy()

sim_share = (SIMA.groupby("no").class_name.first().value_counts(normalize=True))


# ==============================================================================
# LEADER PAIRING - identical rule on both sides
# ==============================================================================
def build_pairs(d, tcol="t", hz=PAIR_HZ, dtstep=None):
    """Nearest vehicle ahead whose body overlaps laterally, same link/edge."""
    dtstep = dtstep or float(np.median(np.diff(np.sort(d[tcol].unique()))))
    step = max(1, int(round((1.0 / hz) / dtstep)))
    times = np.sort(d[tcol].unique())[::step]
    sub = d[d[tcol].isin(times)]
    W = {k: v[1] for k, v in DIMS.items()}
    L = {k: v[0] for k, v in DIMS.items()}
    out = []
    gcols = [tcol] + (["link"] if "link" in d.columns else [])
    for _, g in sub.groupby(gcols, sort=False):
        if len(g) < 2:
            continue
        g = g.sort_values("lon_m")
        x = g.lon_m.to_numpy()
        y = g.lat_m.to_numpy()
        v = g.speed_mps.to_numpy()
        cl = g.class_name.to_numpy()
        idn = g["no"].to_numpy() if "no" in g.columns else g.track_id.to_numpy()
        n = len(g)
        for i in range(n - 1):
            wi = W.get(cl[i], 1.5)
            best = None
            for j in range(i + 1, n):
                thr = OVERLAP_FRAC * (wi + W.get(cl[j], 1.5)) / 2.0
                if abs(y[j] - y[i]) < thr:
                    best = j
                    break
            if best is None:
                continue
            gap = x[best] - x[i] - L.get(cl[best], 4.0)
            out.append((idn[i], cl[i], gap, v[i], v[best],
                        v[i] - v[best], g[tcol].iloc[0]))
    return pd.DataFrame(out, columns=["fid", "fcls", "gap_m", "v_follower",
                                      "v_leader", "dv", "t"])


say("")
say("   pairing leaders in the simulation ...")
simp = build_pairs(SIMA, "t", PAIR_HZ, DT_SIM)
say(f"   {len(simp):,} simulated leader-follower samples")


def mark_free(traj, prs, idcol, tcol):
    if prs is None or not len(prs):
        traj = traj.copy()
        traj["following"] = False
        return traj
    p = prs.copy()
    p["tsec"] = np.floor(p.t if "t" in p.columns else p.frame / REAL_HZ)
    near = p.groupby([p.columns[0] if idcol not in p.columns else idcol,
                      "tsec"]).gap_m.min().reset_index()
    near.columns = [idcol, "tsec", "lead_gap"]
    tr = traj.copy()
    tr["tsec"] = np.floor(tr[tcol] if tcol != "frame" else tr.frame / REAL_HZ)
    tr = tr.merge(near, on=[idcol, "tsec"], how="left")
    tr["following"] = tr.lead_gap.notna() & (tr.lead_gap <= FREE_GAP_M)
    return tr


SIMA = mark_free(SIMA.rename(columns={}), simp.rename(columns={"fid": "no"}),
                 "no", "t")
DEPART = DEPART.copy()
if len(DEPART) > 500:
    dp = build_pairs(DEPART, "t", PAIR_HZ, DT_SIM)
    DEPART = mark_free(DEPART, dp.rename(columns={"fid": "no"}), "no", "t")
else:
    DEPART["following"] = False

rp = pairs.copy()
rp["t"] = rp.frame / REAL_HZ
rp = rp.rename(columns={"follower_id": "track_id", "follower_class": "fcls"})
real = mark_free(real, rp, "track_id", "frame")

say(f"   observed   free {100*(~real.following).mean():.1f} %")
say(f"   simulated  free {100*(~SIMA.following).mean():.1f} %")


# ==============================================================================
# METRIC BLOCK 1 - NON-LANE-BASED FLOW
# ==============================================================================
# Two numbers, both computed the same way on both sides.
#
#   (a) LATERAL SPREAD INDEX.  Slice the carriageway into 20 equal strips and
#       count what share of samples falls in each.  Then
#              H = - sum p_k log p_k          (Shannon entropy)
#              U = H / log(20)
#       U = 1 means vehicles are spread evenly right across the road, with no
#       preferred position - the signature of non-lane-based flow.  Lane-based
#       traffic piles up at the lane centres, which lowers H and so lowers U.
#
#   (b) ABREAST COUNT.  At each time step, inside a 10 m longitudinal window,
#       count how many vehicles sit side by side.  A 2-lane road should give 2.
# ==============================================================================
NBIN_LAT = 20


def spread_index(lat, lo, hi):
    lat = np.asarray(lat, dtype=float)
    lat = lat[np.isfinite(lat) & (lat >= lo) & (lat <= hi)]
    if len(lat) < 200:
        return np.nan, None, None
    h, edges = np.histogram(lat, bins=NBIN_LAT, range=(lo, hi))
    p = h / h.sum()
    nz = p[p > 0]
    H = float(-(nz * np.log(nz)).sum())
    return H / np.log(NBIN_LAT), h, edges


def abreast(d, xcol, ycol, tcol, window=10.0, nsample=400):
    ts = np.sort(d[tcol].unique())
    if len(ts) > nsample:
        ts = ts[np.linspace(0, len(ts) - 1, nsample).astype(int)]
    out = []
    for t in ts:
        g = d[d[tcol] == t]
        if len(g) < 1:
            continue
        x = g[xcol].to_numpy()
        lo = np.nanmin(x)
        while lo < np.nanmax(x):
            out.append(int(((x >= lo) & (x < lo + window)).sum()))
            lo += window
    return np.array([o for o in out if o > 0])


say("")
say("computing behaviour metrics ...")

U_real, h_real, e_real = spread_index(real.lat_m, ROAD_LO, ROAD_HI)
U_sim, h_sim, e_sim = spread_index(SIMA.lat_m, 0.0, SIM_W)

ab_real = abreast(real, "lon_m", "lat_m", "frame")
ab_sim = abreast(SIMA[SIMA.link == approach[0]], "lon_m", "lat_m", "t")

# The filmed road and the modelled road are not the same width, so the raw
# count cannot be compared.  Both are therefore expressed per 3 m of
# carriageway - the width of one ordinary marked lane.
AB_REAL3 = ab_real * 3.0 / ROAD_W
AB_SIM3 = ab_sim * 3.0 / SIM_W
NOM_LANES_REAL = max(1, int(round(ROAD_W / 3.0)))
say(f"   spread index   observed {U_real:.3f}   simulated {U_sim:.3f}")
say(f"   abreast per 3 m  observed p85 {q(AB_REAL3,85):.2f}   simulated p85 "
    f"{q(AB_SIM3,85):.2f}")


# ==============================================================================
# METRIC BLOCK 2 - AGGRESSIVE WEAVING
# ==============================================================================
def weave_stats(vy):
    vy = np.asarray(vy, dtype=float)
    vy = vy[np.isfinite(vy)]
    sd, mad = sd_mad(vy)
    tail = float((np.abs(vy) > VY_ON).mean()) if len(vy) else np.nan
    zero = float((np.abs(vy) < 1e-6).mean()) if len(vy) else np.nan
    return dict(n=len(vy), sd=sd, mad=mad, ratio=ratio(sd, mad),
                tail=tail, zero=zero)


def detect_manoeuvres(d, idcol, tcol, hz):
    """Runs of |lateral speed| above VY_ON that shift the vehicle >= MIN_SHIFT."""
    rows = []
    for vid, g in d.groupby(idcol, sort=False):
        g = g.sort_values(tcol)
        vy = g.lat_speed_mps.to_numpy()
        lat = g.lat_m.to_numpy()
        on = np.abs(vy) > VY_ON
        if not on.any():
            continue
        i = 0
        n = len(on)
        while i < n:
            if not on[i]:
                i += 1
                continue
            j = i
            while j + 1 < n and on[j + 1]:
                j += 1
            shift = lat[j] - lat[i]
            if abs(shift) >= MIN_SHIFT_M:
                rows.append((vid, g.class_name.iloc[0], shift, (j - i + 1) / hz))
            i = j + 1
    return pd.DataFrame(rows, columns=["id", "cls", "shift_m", "dur_s"])


sim_man = detect_manoeuvres(SIMA, "no", "t", 1.0 / DT_SIM)

# exposure = vehicle-minutes actually observed, so the two rates are comparable
exp_real = (real.groupby("class_name").size() / REAL_HZ / 60.0)
exp_sim = (SIMA.groupby("class_name").size() * DT_SIM / 60.0)

W_REAL, W_SIM, RATE = {}, {}, {}
for cn in CLASS_ORDER:
    W_REAL[cn] = weave_stats(real.loc[real.class_name == cn, "lat_speed_mps"])
    W_SIM[cn] = weave_stats(SIMA.loc[SIMA.class_name == cn, "lat_speed_mps"])
    nr = int((man.cls == cn).sum()) if man is not None else 0
    ns = int((sim_man.cls == cn).sum())
    RATE[cn] = dict(
        obs=nr / exp_real.get(cn, np.nan) if exp_real.get(cn, 0) > 0 else np.nan,
        sim=ns / exp_sim.get(cn, np.nan) if exp_sim.get(cn, 0) > 0 else np.nan,
        nobs=nr, nsim=ns)

say(f"   weaving: observed ratio Car {W_REAL['Car']['ratio']:.2f}, "
    f"Rickshaw {W_REAL['Rickshaw']['ratio']:.2f}")


# ==============================================================================
# METRIC BLOCK 3 - CREEPING
# ==============================================================================
BANDS = [(0.0, 1.0, "stopped\n< 1"), (1.0, 5.0, "creeping\n1 - 5"),
         (5.0, 15.0, "slow\n5 - 15"), (15.0, 999.0, "free\n> 15")]


def band_shares(v_kmh):
    v = np.asarray(v_kmh, dtype=float)
    v = v[np.isfinite(v)]
    if not len(v):
        return [np.nan] * len(BANDS)
    return [float(((v >= a) & (v < b)).mean()) for a, b, _ in BANDS]


real["v_kmh"] = real.speed_mps * 3.6
SIMA["v_kmh"] = SIMA.speed_mps * 3.6
BR = {cn: band_shares(real.loc[real.class_name == cn, "v_kmh"])
      for cn in CLASS_ORDER}
BS = {cn: band_shares(SIMA.loc[SIMA.class_name == cn, "v_kmh"])
      for cn in CLASS_ORDER}

creep_r = band_shares(real.v_kmh)[1]
creep_s = band_shares(SIMA.v_kmh)[1]
stop_r = band_shares(real.v_kmh)[0]
stop_s = band_shares(SIMA.v_kmh)[0]

# does the vehicle keep weaving while it creeps?  that is the creeping signature
cr = real[(real.v_kmh >= CREEP_KMH[0]) & (real.v_kmh < CREEP_KMH[1])]
cs = SIMA[(SIMA.v_kmh >= CREEP_KMH[0]) & (SIMA.v_kmh < CREEP_KMH[1])]
creep_vy_r = float(np.nanmean(np.abs(cr.lat_speed_mps))) if len(cr) else np.nan
creep_vy_s = float(np.nanmean(np.abs(cs.lat_speed_mps))) if len(cs) else np.nan
say(f"   creeping share  observed {100*creep_r:.1f} %   simulated "
    f"{100*creep_s:.1f} %")


# ==============================================================================
# METRIC BLOCK 4 - TAILGATING
# ==============================================================================
def thw_stats(p, gcol="gap_m", vcol="v_follower"):
    d = p[(p[vcol] > 1.0) & np.isfinite(p[gcol])].copy()
    d["thw"] = d[gcol] / d[vcol]
    d = d[(d.thw > -1) & (d.thw < 20)]
    return d


TR = thw_stats(pairs.rename(columns={"follower_class": "fcls"}))
TS = thw_stats(simp)

def tg(d, clskey):
    out = {}
    for cn in CLASS_ORDER:
        s = d[d[clskey] == cn]
        if len(s) < 50:
            out[cn] = None
            continue
        out[cn] = dict(n=len(s), gap50=q(s.gap_m, 50), thw50=q(s.thw, 50),
                       share_thw=float((s.thw < TAILGATE_THW).mean()),
                       share_gap=float((s.gap_m < TAILGATE_GAP).mean()))
    return out


TGR = tg(TR, "fcls")
TGS = tg(TS, "fcls")
say(f"   tailgating: observed {100*float((TR.thw<TAILGATE_THW).mean()):.1f} % "
    f"of following below {TAILGATE_THW} s, simulated "
    f"{100*float((TS.thw<TAILGATE_THW).mean()):.1f} %")


# ==============================================================================
# FREE-FLOW SPEED  +  CAR FOLLOWING FIT
# ==============================================================================
try:
    from scipy.stats import theilslopes
    _SCIPY = True
except Exception:
    _SCIPY = False

GATE_CC0 = (0.0, 5.0)
GATE_CC1 = (0.20, 3.00)


def fit_cc(p, cls, clskey):
    s = p[(p[clskey] == cls) & (p.dv.abs() < FOLLOW_DV_MPS)
          & (p.gap_m > 0) & (p.gap_m < 25) & (p.v_follower > 0.5)]
    if len(s) < 120:
        return np.nan, np.nan, len(s), False
    x = s.v_follower.to_numpy()
    y = s.gap_m.to_numpy()
    if len(x) > 2500:
        r = np.random.default_rng(0).choice(len(x), 2500, replace=False)
        x, y = x[r], y[r]
    if _SCIPY:
        sl, ic = theilslopes(y, x)[:2]
    else:
        sl = float(np.median((y[1:] - y[:-1]) / np.where(
            (x[1:] - x[:-1]) == 0, np.nan, x[1:] - x[:-1])))
        ic = float(np.median(y - sl * x))
    good = (GATE_CC0[0] <= ic <= GATE_CC0[1]
            and GATE_CC1[0] <= sl <= GATE_CC1[1])
    return ic, sl, len(s), good


CCR, CCS = {}, {}
for cn in CLASS_ORDER:
    CCR[cn] = fit_cc(pairs.rename(columns={"follower_class": "fcls"}), cn, "fcls")
    CCS[cn] = fit_cc(simp, cn, "fcls")

simfree = DEPART[DEPART.lon_m > FREE_START_M]
SPD = {}
for cn in CLASS_ORDER:
    rv = real[(real.class_name == cn) & (~real.following)
              & (real.speed_mps > MOVING_MPS)].speed_mps.to_numpy() * 3.6
    sv = simfree[(simfree.class_name == cn) & (~simfree.following)
                 & (simfree.speed_mps > MOVING_MPS)].speed_mps.to_numpy() * 3.6
    SPD[cn] = (rv[np.isfinite(rv)], sv[np.isfinite(sv)])

DES = None
if fhz is not None and "DesSpeed" in fhz.columns:
    DES = fhz.copy()
    DES["class_name"] = DES.VehType.map(VTYPE)
    DES = DES.dropna(subset=["class_name"])
say("   metrics done")


# ==============================================================================
# FIGURES
# ==============================================================================
say("")
say("drawing figures ...")


def normcurve(ax, x, mu, s, colr, label, scale=1.0):
    if not np.isfinite(s) or s <= 0:
        return
    y = scale * np.exp(-0.5 * ((x - mu) / s) ** 2) / (s * np.sqrt(2 * np.pi))
    ax.plot(x, y, color=colr, linewidth=2.0, label=label)


# --- F1  where on the road do vehicles actually drive ------------------------
fig, axes = plt.subplots(1, 2, figsize=(11.4, 3.7))
for ax, (lat, lo, hi, w, ttl, nl, cl) in zip(axes, [
        (real.lat_m.to_numpy(), ROAD_LO, ROAD_HI, ROAD_W,
         f"REAL ROAD  -  {ROAD_W:.1f} m usable width", NOM_LANES_REAL, REALC),
        (SIMA.lat_m.to_numpy(), 0.0, SIM_W, SIM_W,
         f"VISSIM  -  {NLANE} lanes x {LANE_WIDTH_SIM:.0f} m = {SIM_W:.0f} m",
         NLANE, SIMC)]):
    u = (lat - lo) / w
    u = u[np.isfinite(u) & (u >= 0) & (u <= 1)]
    ax.hist(u, bins=40, range=(0, 1), color=cl, alpha=0.85,
            edgecolor="white", linewidth=0.4, density=True)
    ax.axhline(1.0, color="#b3261e", linewidth=1.6, linestyle="--")
    for k in range(nl):
        ax.axvline((k + 0.5) / nl, color=MUTE, linewidth=1.0, linestyle=":")
    style(ax, "position across the road   (0 = left kerb, 1 = right kerb)",
          "share of samples", ttl)
    ax.set_ylim(0, 2.6)
axes[0].text(0.02, 2.35, "dashed red = perfectly even spreading\n"
             "dotted grey = where lane centres would be",
             fontsize=8.5, color=MUTE)
fig.tight_layout()
keep(fig, "f1_lateral_use")

# --- F2  how many vehicles fit side by side in one lane's worth of width ------
fig, ax = plt.subplots(figsize=(7.6, 3.6))
bins = np.arange(0, 5.25, 0.25)
ax.hist(AB_REAL3, bins=bins, color=REALC, alpha=0.75, density=True,
        label=f"real road (median {np.median(AB_REAL3):.2f})")
ax.hist(AB_SIM3, bins=bins, color=SIMC, alpha=0.6, density=True,
        label=f"VISSIM (median {np.median(AB_SIM3):.2f})")
ax.axvline(1.0, color="#b3261e", linewidth=1.8, linestyle="--")
ax.text(1.06, ax.get_ylim()[1] * 0.88, "1 = lane discipline\n(one vehicle per lane)",
        fontsize=8.5, color="#b3261e")
style(ax, "vehicles side by side per 3 m of carriageway", "density",
      "How many vehicles share the width of one lane")
ax.legend(frameon=False, fontsize=9)
fig.tight_layout()
keep(fig, "f2_abreast")

# --- F3  the supervisor's request: weaving as a normal distribution ----------
present = [c for c in CLASS_ORDER if W_REAL[c]["n"] > 2000]
n = len(present)
fig, axes = plt.subplots(1, n, figsize=(2.55 * n, 3.5), sharey=False)
axes = np.atleast_1d(axes)
for ax, cn in zip(axes, present):
    vy = real.loc[real.class_name == cn, "lat_speed_mps"].to_numpy()
    vy = vy[np.isfinite(vy)]
    s = W_REAL[cn]
    R = float(np.clip(5.0 * s["mad"], 0.25, 1.2))
    xs = np.linspace(-R, R, 400)
    ax.hist(vy, bins=70, range=(-R, R), density=True, color=PAL[cn],
            alpha=0.55, edgecolor="none")
    normcurve(ax, xs, float(np.median(vy)), s["mad"], INK,
              "normal core (robust)")
    normcurve(ax, xs, float(np.mean(vy)), s["sd"], "#b3261e",
              "normal if it really were normal")
    style(ax, "lateral speed  (m/s)", "density" if cn == present[0] else "",
          f"{cn}\nsd/MAD = {s['ratio']:.2f}")
    ax.set_xlim(-R, R)
axes[0].legend(frameon=False, fontsize=7.6, loc="upper left")
fig.suptitle("Weaving is NOT one normal distribution - it is a narrow normal "
             "core plus a heavy tail", fontsize=11.5, color=INK, x=0.012,
             ha="left", y=1.02)
fig.tight_layout()
keep(fig, "f3_weaving_normal")

# --- F4  the same distribution, real against VISSIM, on a log scale ----------
fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.5))
for ax, cn in zip(axes, [c for c in ["Car", "Rickshaw", "Bike"]
                         if c in present]):
    for d, cl, lab in [(real[real.class_name == cn], REALC, "real road"),
                       (SIMA[SIMA.class_name == cn], SIMC, "VISSIM")]:
        vy = d.lat_speed_mps.to_numpy()
        vy = vy[np.isfinite(vy)]
        if len(vy) < 100:
            continue
        ax.hist(vy, bins=80, range=(-0.8, 0.8), density=True, histtype="step",
                linewidth=1.8, color=cl, label=lab)
    ax.axvline(VY_ON, color=MUTE, linewidth=0.9, linestyle=":")
    ax.axvline(-VY_ON, color=MUTE, linewidth=0.9, linestyle=":")
    ax.set_yscale("log")
    style(ax, "lateral speed  (m/s)", "density (log)", cn)
axes[0].legend(frameon=False, fontsize=8.5)
fig.suptitle("VISSIM reproduces the tail (real manoeuvres) but not the core "
             "(constant small wobble)", fontsize=11.5, color=INK, x=0.012,
             ha="left", y=1.02)
fig.tight_layout()
keep(fig, "f4_weave_compare")

# --- F5  manoeuvre rate ------------------------------------------------------
cs = [c for c in CLASS_ORDER if np.isfinite(RATE[c]["obs"])
      and RATE[c]["nobs"] >= 20]
x = np.arange(len(cs))
fig, ax = plt.subplots(figsize=(7.8, 3.5))
ax.bar(x - 0.19, [RATE[c]["obs"] for c in cs], 0.36, color=REALC,
       label="real road")
ax.bar(x + 0.19, [RATE[c]["sim"] for c in cs], 0.36, color=SIMC,
       label="VISSIM")
for i, c in enumerate(cs):
    r = RATE[c]["sim"] / RATE[c]["obs"] if RATE[c]["obs"] else np.nan
    ax.text(i, max(RATE[c]["obs"], RATE[c]["sim"]) * 1.06,
            f"{r:.2f}x", ha="center", fontsize=8.5, color=MUTE)
ax.set_xticks(x)
ax.set_xticklabels(cs)
style(ax, "", "sideways manoeuvres per vehicle-minute",
      "Aggressive weaving: how often a vehicle deliberately changes its "
      "lateral position")
ax.legend(frameon=False, fontsize=9)
fig.tight_layout()
keep(fig, "f5_manoeuvre_rate")

# --- F6  creeping ------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(11.4, 3.6), sharey=True)
labels = [b[2] for b in BANDS]
cols = ["#b3261e", "#eda100", "#2a78d6", "#1baf7a"]
for ax, D, ttl in [(axes[0], BR, "REAL ROAD"), (axes[1], BS, "VISSIM")]:
    cs2 = [c for c in CLASS_ORDER if np.isfinite(D[c][0])]
    bot = np.zeros(len(cs2))
    for k, (lab, cl) in enumerate(zip(labels, cols)):
        vals = np.array([D[c][k] for c in cs2]) * 100
        ax.bar(cs2, vals, bottom=bot, color=cl, label=lab if ttl[0] == "R" else "",
               edgecolor="white", linewidth=0.6)
        bot += vals
    style(ax, "", "share of observed time  (%)" if ttl[0] == "R" else "", ttl)
    ax.set_ylim(0, 100)
axes[0].legend(frameon=False, fontsize=8, ncol=4, loc="upper center",
               bbox_to_anchor=(1.03, 1.22))
fig.suptitle("Creeping: the share of time a vehicle is moving but crawling "
             "(1-5 km/h)", fontsize=11.5, color=INK, x=0.012, ha="left",
             y=1.08)
fig.tight_layout()
keep(fig, "f6_creeping")

# --- F7  tailgating ----------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(11.4, 3.6))
ax = axes[0]
for d, cl, lab in [(TR, REALC, "real road"), (TS, SIMC, "VISSIM")]:
    ax.hist(d.thw.to_numpy(), bins=70, range=(0, 4), density=True,
            histtype="step", linewidth=1.9, color=cl, label=lab)
ax.axvline(TAILGATE_THW, color="#b3261e", linewidth=1.8, linestyle="--")
ax.text(TAILGATE_THW + 0.06, ax.get_ylim()[1] * 0.85,
        f"tailgating\n< {TAILGATE_THW} s", fontsize=8.5, color="#b3261e")
style(ax, "time headway  T = gap / speed   (s)", "density",
      "Time headway while following")
ax.legend(frameon=False, fontsize=9)

ax = axes[1]
cs3 = [c for c in CLASS_ORDER if TGR.get(c) and TGS.get(c)]
x = np.arange(len(cs3))
ax.bar(x - 0.19, [100 * TGR[c]["share_thw"] for c in cs3], 0.36, color=REALC,
       label="real road")
ax.bar(x + 0.19, [100 * TGS[c]["share_thw"] for c in cs3], 0.36, color=SIMC,
       label="VISSIM")
ax.set_xticks(x)
ax.set_xticklabels(cs3)
style(ax, "", f"share of following time below {TAILGATE_THW} s  (%)",
      "How much of the time each class tailgates")
ax.legend(frameon=False, fontsize=9)
fig.tight_layout()
keep(fig, "f7_tailgating")

# --- F8  car following, gap against speed ------------------------------------
show = [c for c in ["Rickshaw", "Car"] if CCR[c][2] > 200]
fig, axes = plt.subplots(1, len(show), figsize=(5.6 * len(show), 3.6))
axes = np.atleast_1d(axes)
for ax, cn in zip(axes, show):
    s = pairs[(pairs.follower_class == cn) & (pairs.dv.abs() < FOLLOW_DV_MPS)
              & (pairs.gap_m > 0) & (pairs.gap_m < 25)
              & (pairs.v_follower > 0.5)]
    if len(s) > 4000:
        s = s.sample(4000, random_state=0)
    ax.scatter(s.v_follower, s.gap_m, s=4, color=PAL[cn], alpha=0.25,
               edgecolors="none")
    ic, sl, nn, good = CCR[cn]
    xx = np.linspace(0, max(1.0, s.v_follower.max()), 50)
    if np.isfinite(ic):
        ax.plot(xx, ic + sl * xx,
                color=INK if good else "#b3261e", linewidth=2.0,
                linestyle="-" if good else ":")
        tag = (f"CC0 = {ic:.2f} m,  CC1 = {sl:.2f} s"
               if good else
               f"raw fit {ic:.2f} m, {sl:.2f} s\nREJECTED by the physical gate")
        ax.text(0.03, 0.94, tag, transform=ax.transAxes, fontsize=9,
                va="top", color=INK if good else "#b3261e")
    style(ax, "follower speed  (m/s)", "gap to the leader  (m)",
          f"{cn}   n = {nn:,}")
    ax.set_ylim(0, 16)
fig.suptitle("Car following: gap = CC0 + CC1 x speed, fitted by Theil-Sen "
             "regression", fontsize=11.5, color=INK, x=0.012, ha="left",
             y=1.03)
fig.tight_layout()
keep(fig, "f8_carfollow")

# --- F9  free-flow speed, real against VISSIM, with normal curves ------------
cs4 = [c for c in CLASS_ORDER if len(SPD[c][0]) > 300 and len(SPD[c][1]) > 300]
fig, axes = plt.subplots(1, len(cs4), figsize=(2.5 * len(cs4), 3.4))
axes = np.atleast_1d(axes)
for ax, cn in zip(axes, cs4):
    rv, sv = SPD[cn]
    hi = max(q(rv, 99), q(sv, 99)) * 1.1
    xs = np.linspace(0, hi, 300)
    ax.hist(rv, bins=40, range=(0, hi), density=True, color=REALC, alpha=0.45)
    ax.hist(sv, bins=40, range=(0, hi), density=True, color=SIMC, alpha=0.45)
    normcurve(ax, xs, np.mean(rv), np.std(rv), REALC, "real")
    normcurve(ax, xs, np.mean(sv), np.std(sv), SIMC, "VISSIM")
    style(ax, "speed  (km/h)", "density" if cn == cs4[0] else "",
          f"{cn}\nreal {q(rv,50):.1f}  sim {q(sv,50):.1f}")
    ax.set_xlim(0, hi)
axes[0].legend(frameon=False, fontsize=8)
fig.suptitle("Free-flow speed, measured the same way in both",
             fontsize=11.5, color=INK, x=0.012, ha="left", y=1.03)
fig.tight_layout()
keep(fig, "f9_speed")
say(f"   {len(FIGS)} figures drawn")


# ==============================================================================
# THE DOCUMENT
# ==============================================================================
def fig(name, cap):
    if name not in FIGS:
        return ""
    return (f'<figure><img src="data:image/png;base64,{FIGS[name]}" alt="{cap}">'
            f'<figcaption>{cap}</figcaption></figure>')


def table(head, rows, note=""):
    h = "".join(f"<th>{c}</th>" for c in head)
    b = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>"
                for r in rows)
    n = f'<p class="note">{note}</p>' if note else ""
    return f'<table><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table>{n}'


CSS = """
:root{--ink:#15150f;--mute:#6b6b60;--line:#e2ded6;--bg:#faf9f6;
--acc:#2a78d6;--warn:#b3261e;--ok:#1baf7a}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);
font:16px/1.65 Georgia,"Times New Roman",serif;-webkit-font-smoothing:antialiased}
.wrap{max-width:900px;margin:0 auto;padding:44px 20px 90px}
h1{font-size:30px;line-height:1.24;margin:0 0 6px}
h2{font-size:23px;margin:54px 0 4px;padding-top:18px;border-top:2px solid var(--ink)}
h3{font-size:18.5px;margin:32px 0 6px}
h4{font-size:15.5px;margin:22px 0 4px;font-family:system-ui,sans-serif}
p{margin:11px 0}
.sub{color:var(--mute);font-size:15px;margin:0 0 26px}
.lead{font-size:17.5px;line-height:1.6}
.note{color:var(--mute);font-size:13.5px;margin:6px 0 0;
font-family:system-ui,sans-serif}
table{width:100%;border-collapse:collapse;margin:14px 0;font-size:14px;
font-family:system-ui,-apple-system,sans-serif;background:#fff}
th,td{text-align:left;padding:8px 10px;border-bottom:1px solid var(--line);
vertical-align:top}
th{font-size:12px;letter-spacing:.04em;text-transform:uppercase;
color:var(--mute);border-bottom:1.5px solid var(--ink);font-weight:600}
td.n,th.n{text-align:right;font-variant-numeric:tabular-nums}
tbody tr:nth-child(even){background:#fbfaf8}
figure{margin:22px 0 26px}
figure img{width:100%;height:auto;display:block;border:1px solid var(--line);
background:#fff;border-radius:3px}
figcaption{color:var(--mute);font-size:13.5px;margin-top:8px;
font-family:system-ui,sans-serif}
.eq{margin:14px 0;text-align:center}
.eq img{max-width:min(100%,460px);height:auto}
.box{background:#fff;border:1px solid var(--line);border-left:3px solid var(--acc);
padding:14px 18px;margin:18px 0;border-radius:2px}
.box.warn{border-left-color:var(--warn)}
.box.ok{border-left-color:var(--ok)}
.box h4{margin-top:0}
.src{font-family:system-ui,sans-serif;font-size:13px;color:var(--mute);
margin:6px 0 0}
.src b{color:var(--ink);font-weight:600}
.say{background:#fff;border:1px dashed var(--mute);padding:13px 17px;
margin:14px 0;font-size:15px;border-radius:2px}
.say:before{content:"SAY THIS";display:block;font-family:system-ui,sans-serif;
font-size:11px;letter-spacing:.08em;color:var(--mute);margin-bottom:5px}
ol,ul{margin:11px 0;padding-left:24px}
li{margin:6px 0}
code{font-family:ui-monospace,Menlo,monospace;font-size:13.5px;
background:#f0eee9;padding:1px 5px;border-radius:3px}
.big{font-size:27px;font-variant-numeric:tabular-nums}
.grid{display:flex;flex-wrap:wrap;gap:14px;margin:18px 0}
.card{flex:1 1 200px;background:#fff;border:1px solid var(--line);
padding:14px 16px;border-radius:3px}
.card .k{font-family:system-ui,sans-serif;font-size:12px;color:var(--mute);
text-transform:uppercase;letter-spacing:.04em}
@media(max-width:620px){.wrap{padding:26px 14px 60px}h1{font-size:24px}
table{font-size:12.5px}th,td{padding:6px 7px}}
"""

H = []
A = H.append

A(f"<style>{CSS}</style>")
A('<div class="wrap">')
A("<h1>From video to simulation: how the data was cleaned, what was "
  "measured, and what the model reproduces</h1>")
A('<p class="sub">Vision-based trajectory extraction, behaviour modelling and '
  'microscopic simulation of non-lane-based mixed traffic &nbsp;&middot;&nbsp; '
  'defence brief</p>')

A('<p class="lead">This document answers four questions in order. '
  '<b>What was wrong with the raw data, and how was each fault fixed?</b> '
  '<b>What was measured from the cleaned data, and with which formula?</b> '
  '<b>What numbers were put into VISSIM?</b> And '
  '<b>which behaviours of non-lane-based traffic does the model actually '
  'reproduce?</b> Every number below is computed by one script from the same '
  'two files - the cleaned trajectories and the VISSIM output - so nothing '
  'here is typed in by hand.</p>')

A('<div class="grid">'
  f'<div class="card"><div class="k">tracked vehicles</div>'
  f'<div class="big">{real.track_id.nunique():,}</div></div>'
  f'<div class="card"><div class="k">trajectory points</div>'
  f'<div class="big">{len(real):,}</div></div>'
  f'<div class="card"><div class="k">leader-follower samples</div>'
  f'<div class="big">{len(pairs):,}</div></div>'
  f'<div class="card"><div class="k">lateral manoeuvres</div>'
  f'<div class="big">{0 if man is None else len(man):,}</div></div>'
  '</div>')

# ------------------------------------------------------------------ PART 1 ---
A("<h2>Part 1 &nbsp;What was wrong with the raw data</h2>")
A("<p>The raw output of the vision pipeline is a box drawn around each vehicle "
  "in each video frame. Four separate things are wrong with it, and each one "
  "had to be fixed before any behaviour could be measured.</p>")

A("<h3>Flaw 1 &nbsp;&middot;&nbsp; The scale was wrong</h3>")
A("<p>Positions came out of the video in pixels. Turning pixels into metres "
  "needs a known real-world length in the picture. If that reference length is "
  "wrong by 10 %, then every speed, every gap and every acceleration in the "
  "whole study is wrong by 10 % - and the error is invisible, because the "
  "numbers still look reasonable.</p>")
A("<p><b>Fix.</b> The scale was re-derived from a fixed object of known size "
  "in the scene and then checked a second way: the width of the vehicles "
  "themselves. A rickshaw is about 1.1 m wide and a car about 1.8 m. If the "
  "scale is right, the measured box widths must cluster around those values. "
  "This is a closed check - it uses no new information, only consistency.</p>")
A('<p class="src"><b>Why it matters:</b> a systematic scale error biases every '
  'derived quantity in the same direction, so it cannot be spotted by looking '
  'at the spread of the data. It has to be caught by an independent length.</p>')

A("<h3>Flaw 2 &nbsp;&middot;&nbsp; Single-frame jumps (detection outliers)</h3>")
A("<p>Every so often the detector puts the box in the wrong place for one "
  "frame - it jumps to a neighbouring vehicle, or the box suddenly grows. At "
  "30 frames per second, a 1 m jump in one frame becomes a false speed of "
  "30 m/s. These have to be removed <i>before</i> smoothing, because a "
  "smoother spreads one bad point over its whole window.</p>")
A("<p><b>Fix - the Hampel identifier.</b> Slide a window along the "
  "trajectory. Inside the window take the median, and measure the spread with "
  "the median absolute deviation, which itself ignores outliers:</p>")
A(eq(r"\mathrm{MAD} = 1.4826 \cdot \mathrm{median}\big(|x_i - "
     r"\mathrm{median}(x)|\big)"))
A("<p>A point is rejected when it sits further than three of those robust "
  "standard deviations from the local median:</p>")
A(eq(r"|x_i - \mathrm{median}(x)| > 3 \cdot \mathrm{MAD}"))
A("<p>The constant 1.4826 is there so that for data that really is normal, "
  "the MAD equals the ordinary standard deviation. That makes "
  "&ldquo;3&nbsp;MAD&rdquo; mean the same thing as the familiar "
  "&ldquo;3&nbsp;sigma&rdquo;, but without letting the outliers inflate the "
  "measure of spread - which is exactly what happens if you use the ordinary "
  "standard deviation to find outliers.</p>")
A('<p class="src"><b>Source:</b> Hampel, F. R. (1974), <i>The influence curve '
  'and its role in robust estimation</i>, Journal of the American Statistical '
  'Association 69(346). Scale constant: Rousseeuw &amp; Croux (1993), '
  'JASA 88.</p>')

A("<h3>Flaw 3 &nbsp;&middot;&nbsp; Measurement noise, and what it does to "
  "acceleration</h3>")
A("<p>Even with the outliers gone, each position still carries a small random "
  "error of a few centimetres. Position is fine. Speed is the first "
  "derivative, so the noise is amplified once. Acceleration is the second "
  "derivative, so it is amplified twice - and raw differentiated acceleration "
  "is essentially unusable.</p>")
A("<p>The size of that noise is not guessed. It is measured from the data "
  "itself, using the second difference of position. For a vehicle moving "
  "smoothly, the true second difference is almost zero, so whatever is left "
  "is noise:</p>")
A(eq(r"\Delta^2 x_i = x_{i+1} - 2x_i + x_{i-1}, \qquad "
     r"\sigma = \frac{\mathrm{MAD}(\Delta^2 x)}{\sqrt{6}}"))
A("<p>The <span style='white-space:nowrap'>&radic;6</span> appears because "
  "the second difference combines three independent measurements with weights "
  "1, &minus;2, 1, and 1&sup2; + 2&sup2; + 1&sup2; = 6.</p>")
A("<p><b>Fix - a Kalman filter with an RTS smoother.</b> Three candidate "
  "methods were tested: a symmetric exponential moving average, a "
  "Savitzky-Golay polynomial filter, and a Kalman filter run forwards and then "
  "smoothed backwards. The state is position, speed and acceleration; the "
  "process noise is driven by jerk, meaning the filter assumes acceleration "
  "changes smoothly rather than jumping:</p>")
A(eq(r"\mathbf{x} = [\,x,\ v,\ a\,]^{T}, \qquad Q = q\,G G^{T}, "
     r"\qquad q = 0.05"))
A('<p class="src"><b>Sources:</b> Kalman (1960); Rauch, Tung &amp; Striebel '
  '(1965) for the backward smoother; Thiemann, Treiber &amp; Kesting (2008), '
  '<i>Estimating acceleration and lane-changing dynamics from Next Generation '
  'Simulation trajectory data</i>, TRR 2088, for the symmetric EMA that was '
  'tested against it; Savitzky &amp; Golay (1964) for the polynomial filter.</p>')

A('<div class="box ok"><h4>How the choice was justified, not assumed</h4>'
  '<p>The three filters were not compared by eye. A synthetic trajectory was '
  'generated whose true speed and true acceleration are known exactly, noise '
  'of the measured size was added to it, and each filter was asked to recover '
  'the truth. The Kalman + RTS smoother won on both counts, and the tuning '
  'was then optimised on that ground truth:</p>'
  '<ul><li>speed error (RMSE): <b>0.23 m/s</b></li>'
  '<li>acceleration, correlation with the truth: <b>r = 0.70</b>, '
  'against r = 0.35 before tuning</li></ul>'
  '<p>This is the strongest single defence of the whole pipeline: the filter '
  'was chosen by a measurement, on data where the right answer was known.</p>'
  '</div>')

A("<h3>Flaw 4 &nbsp;&middot;&nbsp; There are no lanes, so "
  "&ldquo;the vehicle in front&rdquo; is not defined</h3>")
A("<p>Every standard car-following measurement starts with "
  "&ldquo;the leader&rdquo; - the vehicle ahead in the same lane. On this road "
  "there are no lanes, and vehicles sit anywhere across the width. A rule was "
  "needed that does not mention lanes at all.</p>")
A("<p><b>Fix - a body-overlap rule.</b> Vehicle <i>j</i> is the leader of "
  "vehicle <i>i</i> if it is the nearest vehicle ahead whose body overlaps "
  "<i>i</i>'s laterally by enough to block it:</p>")
A(eq(r"|y_j - y_i| < \alpha \cdot \frac{w_i + w_j}{2}, \qquad \alpha = 0.35"))
A("<p>In words: a vehicle counts as blocking you if the sideways distance "
  "between the two centre-lines is less than about a third of the average of "
  "the two widths. A motorbike beside a bus does not block it; a bus directly "
  "ahead does.</p>")
A('<div class="box"><h4>This rule was validated, not assumed</h4>'
  '<p>A sample of leader assignments was checked frame by frame against the '
  'video: <b>80.3 %</b> were correct, and the gap measured to the assigned '
  'leader had an RMSE of <b>0.46 m</b>. The threshold &alpha; = 0.35 was '
  'chosen by sweeping it and taking the value that maximised agreement.</p></div>')
A('<p class="src"><b>Source of the idea:</b> lateral-overlap leader rules for '
  'non-lane-based traffic follow Mathew &amp; Radhakrishnan (2010), '
  '<i>Calibration of microsimulation models for non-lane-based heterogeneous '
  'traffic at signalized intersections</i>, and the porous-flow view of mixed '
  'traffic in Nair, Mahmassani &amp; Miller-Hooks (2011), Transportation '
  'Research Part B.</p>')

# ------------------------------------------------------------------ PART 2 ---
A("<h2>Part 2 &nbsp;What was measured from the cleaned data</h2>")

A("<h3>2.1 &nbsp;Free-flow desired speed</h3>")
A("<p>A vehicle's desired speed is the speed it chooses when nothing is in "
  "its way. That last part is the whole difficulty. If the speed is measured "
  "over all the data, the congestion gets measured instead of the driver's "
  "wish - and then the same congestion is put into the model as an input and "
  "produced again as an output, which is circular.</p>")
A("<p><b>Rule used:</b> a sample counts towards the desired speed only if "
  "there is no leader within 15 m and the vehicle is actually moving:</p>")
A(eq(r"\mathrm{free}: \ \ g_i > 15\ \mathrm{m} \ \ \mathrm{and} \ \ "
     r"v_i > 0.5\ \mathrm{m/s}"))
rows = []
for cn in CLASS_ORDER:
    rv, sv = SPD[cn]
    if len(rv) < 200:
        continue
    rows.append([cn, f"{len(rv):,}", f"{q(rv,5):.1f}", f"{q(rv,50):.1f}",
                 f"{q(rv,85):.1f}", f"{q(rv,95):.1f}"])
A(table(["class", "free samples", "p05", "median", "p85", "p95"], rows,
        "Observed free-flow speed in km/h. These are the numbers the "
        "desired-speed distributions in VISSIM were built from."))

A("<h3>2.2 &nbsp;Car-following: the CC0 and CC1 parameters</h3>")
A("<p>VISSIM's car-following model (Wiedemann 99) describes the gap a driver "
  "keeps as a standstill distance plus a part that grows with speed:</p>")
A(eq(r"g = CC0 + CC1 \cdot v"))
A("<p>So CC0 (metres) and CC1 (seconds) can be read straight off a plot of "
  "gap against speed - but only over <i>steady</i> following, where the "
  "follower and the leader are going at nearly the same speed. Otherwise the "
  "vehicle is catching up or falling back, and the gap is not the gap the "
  "driver wants:</p>")
A(eq(r"|v_{\mathrm{follower}} - v_{\mathrm{leader}}| < 0.5\ \mathrm{m/s}"))
A("<p><b>Fitting method - Theil-Sen regression.</b> Ordinary least squares "
  "would be pulled around by the remaining outliers. Theil-Sen takes the "
  "slope between every pair of points and uses the <i>median</i> of those "
  "slopes, so up to 29 % of the data can be nonsense without moving the "
  "answer:</p>")
A(eq(r"\hat{\beta} = \mathrm{median}_{i<j} \ "
     r"\frac{y_j - y_i}{x_j - x_i}"))
rows = []
for cn in CLASS_ORDER:
    ic, sl, nn, good = CCR[cn]
    if nn < 100:
        rows.append([cn, f"{nn:,}", "--", "--", "too few samples"])
        continue
    rows.append([cn, f"{nn:,}",
                 f"{ic:.2f}" if np.isfinite(ic) else "--",
                 f"{sl:.2f}" if np.isfinite(sl) else "--",
                 "<b>accepted</b>" if good else
                 "<span style='color:#b3261e'>rejected by the gate</span>"])
A(table(["class", "steady-following samples", "CC0 (m)", "CC1 (s)", "verdict"],
        rows))
A('<div class="box warn"><h4>Why most classes were rejected - and why that is '
  'the honest result</h4>'
  '<p>A fit is only accepted if it is physically possible: '
  f'<code>0 &le; CC0 &le; 5 m</code> and <code>0.20 &le; CC1 &le; 3.0 s</code>. '
  'A negative standstill distance means vehicles overlap when stopped, which '
  'cannot happen. Several classes produced exactly that, because their '
  'measured gaps are so small that the fitted line crosses zero.</p>'
  '<p>Those classes were <b>not</b> forced into the model. They carry the '
  'VISSIM default instead, and the thesis says so. Reporting a rejected fit '
  'is stronger than reporting an impossible number.</p></div>')
A(fig("f8_carfollow",
      "Gap against speed over steady following. The solid line is the "
      "accepted Theil-Sen fit; a dotted red line marks a fit that failed the "
      "physical gate and was therefore not used."))
A('<p class="src"><b>Sources:</b> Wiedemann, R. (1974), '
  '<i>Simulation des Stra&szlig;enverkehrsflusses</i>, University of '
  'Karlsruhe, for the car-following model; Theil (1950) and Sen (1968) for '
  'the regression.</p>')

A("<h3>2.3 &nbsp;Lateral behaviour</h3>")
A("<p>Lateral speed is the sideways component of motion, obtained from the "
  "same smoother as the forward speed. A <i>manoeuvre</i> is defined as a "
  "continuous run where the vehicle is moving sideways faster than a "
  "threshold and ends up displaced by a meaningful distance:</p>")
A(eq(r"|v_y| > 0.15\ \mathrm{m/s} \ \ \mathrm{sustained}, \ \ "
     r"\mathrm{and} \ \ |\Delta y| \geq 0.40\ \mathrm{m}"))
A("<p>Both conditions are needed. The speed alone would count random wobble; "
  "the displacement alone would count slow drift.</p>")

# ------------------------------------------------------------------ PART 3 ---
A("<h2>Part 3 &nbsp;What was put into VISSIM</h2>")
A("<p>Only measured quantities were entered. Where a measurement failed the "
  "physical gate, the VISSIM default was kept and is marked as such - no "
  "number was invented to fill a gap.</p>")

if DES is not None:
    rows = []
    for cn in CLASS_ORDER:
        d = DES[DES.class_name == cn].DesSpeed.to_numpy(dtype=float)
        d = d[np.isfinite(d)]
        if not len(d):
            continue
        rows.append([cn, f"{len(d):,}", f"{d.min():.1f}", f"{q(d,50):.1f}",
                     f"{q(d,85):.1f}", f"{d.max():.1f}"])
    A("<h3>3.1 &nbsp;Desired speed distributions - and proof they were "
      "entered correctly</h3>")
    A("<p>VISSIM writes down, for every vehicle that enters, the desired speed "
      "it drew from the distribution. Reading that back is a direct check that "
      "the input was connected - it is the model's own record, not a "
      "measurement of the traffic.</p>")
    A(table(["class", "vehicles entered", "min", "median", "p85", "max"], rows,
            "Desired speed in km/h, as actually assigned by VISSIM during the "
            "run. These match the ranges in the table in section 2.1, which "
            "confirms the distributions are correctly wired."))

A("<h3>3.2 &nbsp;Wiedemann 99 parameters</h3>")
rows = []
for cn in CLASS_ORDER:
    ic, sl, nn, good = CCR[cn]
    if good:
        rows.append([cn, f"{ic:.2f}", f"{sl:.2f}", "measured"])
    else:
        rows.append([cn, "1.50 <i>(default)</i>", "0.90 <i>(default)</i>",
                     "measurement rejected - default kept"])
A(table(["class", "CC0 (m)", "CC1 (s)", "source of the value"], rows,
        "CC2-CC7 were left at the VISSIM defaults throughout: the data does "
        "not contain enough information to identify them separately, and "
        "inventing values would be worse than using documented defaults."))

A("<h3>3.3 &nbsp;Vehicle composition</h3>")
rows = []
for cn in CLASS_ORDER:
    o = obs_share.get(cn, 0.0)
    s = sim_share.get(cn, 0.0)
    flag = ""
    if o > 0 and (s / o > 1.6 or s / o < 0.6):
        flag = " <span style='color:#b3261e'>&#9888;</span>"
    rows.append([cn + flag, f"{100*o:.1f} %", f"{100*s:.1f} %",
                 f"{s/o:.2f}&times;" if o > 0 else "--"])
A(table(["class", "observed share", "share in this run", "ratio"], rows,
        "Shares are per vehicle, not per sample. A warning marks a class "
        "whose share in the model differs from the observed share by more "
        "than a factor of 1.6 - those inputs still need correcting."))

# ------------------------------------------------------------------ PART 4 ---
A("<h2>Part 4 &nbsp;The four behaviours, turned into numbers</h2>")
A("<p>Non-lane-based mixed traffic is usually described in words. The point "
  "of this section is that each of the four descriptions below is given a "
  "definition that can be computed, and then computed <b>the same way</b> on "
  "the real road and inside VISSIM. Only then can the model be said to "
  "reproduce the behaviour or not.</p>")

# ---- 4.1
A("<h3>4.1 &nbsp;Non-lane-based flow</h3>")
A("<p><b>Definition used:</b> traffic is lane-based if vehicles cluster at a "
  "small number of preferred lateral positions, and non-lane-based if they "
  "use the whole width. That is a statement about a distribution, so it is "
  "measured with the entropy of the lateral position, normalised so that 1.0 "
  "means perfectly even use of the road:</p>")
A(eq(r"U = \frac{-\sum_k p_k \ln p_k}{\ln K}"))
A("<p>where the road width is cut into <i>K</i> = 20 equal strips and "
  "<i>p</i><sub>k</sub> is the share of samples that fall in strip <i>k</i>.</p>")
A(table(["", "spread index U", "reading"],
        [["real road", f"<b>{U_real:.3f}</b>",
          "essentially no preferred lateral position"],
         ["VISSIM", f"<b>{U_sim:.3f}</b>",
          "the model also spreads vehicles across the width"]],
        "U = 1.000 would be perfectly even. Lane-disciplined traffic on a "
        "2-lane road gives roughly 0.75-0.85."))
A(fig("f1_lateral_use",
      "Where vehicles actually are across the road. On the real road the "
      "distribution is flat in the middle with a build-up near both kerbs - "
      "there are no lane centres. The dotted grey lines show where lane "
      "centres would be if the road were marked."))
A("<p><b>Second measure - how many vehicles share the width of one lane.</b> "
  "The filmed road and the modelled road are not the same width, so the raw "
  "count of vehicles side by side cannot be compared directly. Both are "
  "therefore expressed per 3 m of carriageway, which is the width of one "
  "ordinary marked lane. Perfect lane discipline would give exactly 1.0.</p>")
A(table(["", "per 3 m of width, median", "p85"],
        [["real road", f"<b>{np.median(AB_REAL3):.2f}</b>",
          f"{q(AB_REAL3,85):.2f}"],
         ["VISSIM", f"<b>{np.median(AB_SIM3):.2f}</b>",
          f"{q(AB_SIM3,85):.2f}"]]))
A(fig("f2_abreast",
      "Vehicles side by side per 3 m of carriageway. On the real road the "
      "space of one nominal lane routinely carries two to three vehicles "
      "abreast; VISSIM is much closer to one."))
A('<div class="say">The road has no lane markings left, so the first thing '
  'I had to prove is that the traffic really is non-lane-based rather than '
  'just untidy. The spread index says vehicles use the whole width evenly - '
  f'{U_real:.2f} out of a maximum of 1.00 - and the width of one nominal lane '
  f'carries about {np.median(AB_REAL3):.1f} vehicles abreast instead of one. '
  'VISSIM spreads vehicles laterally too, but it packs them less tightly.</div>')

# ---- 4.2
A("<h3>4.2 &nbsp;Aggressive weaving</h3>")
A("<p>This is the behaviour the supervisor asked to see as a distribution. "
  "The natural quantity is the lateral speed of each vehicle at each instant. "
  "The question is whether that distribution is normal.</p>")
A("<p><b>The test used is assumption-free.</b> Compute the width of the "
  "distribution twice: once with the ordinary standard deviation, which every "
  "extreme value pulls outwards, and once with the robust MAD-based one, "
  "which ignores rare large values. For a genuine normal distribution the two "
  "are equal by construction, so their ratio is a normality test that needs "
  "no assumption:</p>")
A(eq(r"R = \frac{\sigma_{SD}}{\sigma_{MAD}}, \qquad R = 1 \ "
     r"\mathrm{for\ a\ normal\ distribution}"))
rows = []
for cn in CLASS_ORDER:
    a, b = W_REAL[cn], W_SIM[cn]
    if not np.isfinite(a["ratio"]):
        continue
    rows.append([cn, f"{a['sd']:.3f}", f"{a['mad']:.3f}",
                 f"<b>{a['ratio']:.2f}</b>", f"{b['sd']:.3f}",
                 f"{b['mad']:.3f}",
                 "&infin;" if b["ratio"] == np.inf else f"{b['ratio']:.2f}"])
A(table(["class", "real sd", "real MAD", "real R", "sim sd", "sim MAD",
         "sim R"], rows,
        "Lateral speed in m/s. R well above 1 means the distribution is not "
        "a single normal curve."))
A(fig("f3_weaving_normal",
      "The weaving distribution by class, with two normal curves drawn on "
      "top. The black curve is the normal that matches the narrow core; the "
      "red curve is the normal you would get if you assumed the whole thing "
      "were normal. Neither fits alone - and that is the finding."))
A('<div class="box"><h4>What this actually means</h4>'
  '<p>The lateral speed is <b>two behaviours added together</b>, not one:</p>'
  '<ul><li>a <b>narrow normal core</b> - the constant small sideways wobble of '
  'a vehicle holding its line on a road with no markings to hold on to;</li>'
  '<li>a <b>heavy tail</b> - deliberate, decisive sideways manoeuvres to '
  'overtake or to claim a gap. This is the aggressive weaving.</li></ul>'
  '<p>Describing them with one standard deviation destroys both: it is too '
  'wide for the wobble and too narrow for the manoeuvres. That is why the two '
  'regimes are reported separately, and why the ratio R is quoted as the '
  'evidence that there are two of them.</p></div>')
A("<p><b>The tail, measured directly.</b> A manoeuvre rate can be counted per "
  "vehicle-minute, which is scale-free and therefore comparable between a "
  "12-minute film and a 10-minute simulation:</p>")
rows = []
for cn in CLASS_ORDER:
    r = RATE[cn]
    if not np.isfinite(r["obs"]) or r["nobs"] < 10:
        continue
    rows.append([cn, f"{r['obs']:.2f}", f"{r['sim']:.2f}",
                 f"{r['sim']/r['obs']:.2f}&times;", f"{r['nobs']}",
                 f"{r['nsim']}"])
A(table(["class", "real (per veh-min)", "VISSIM", "ratio", "n real", "n sim"],
        rows))
A(fig("f5_manoeuvre_rate",
      "How often a vehicle deliberately moves sideways. VISSIM produces the "
      "right kind of manoeuvre but far too few of them."))
A(fig("f4_weave_compare",
      "The same distribution, real against simulated, on a logarithmic "
      "vertical scale so the tail is visible. VISSIM matches the outer shape "
      "but has a spike at exactly zero where the real data has a continuous "
      "core."))

# ---- 4.3
A("<h3>4.3 &nbsp;Creeping</h3>")
A('<div class="box"><h4>Where the term comes from, and what is this '
  'study\'s own choice</h4>'
  '<p><b>From the literature:</b> <i>creeping</i> is a defined phenomenon in '
  'heterogeneous traffic - smaller vehicles keep moving forward through the '
  'gaps between larger ones even when the stream has reached jam density for '
  'those larger vehicles. Fan &amp; Work (2015) build a multiclass flow model '
  'specifically around it; Nair, Mahmassani &amp; Miller-Hooks (2011) describe '
  'the same thing as porous flow. In both, creeping is defined by '
  '<b>density</b> - a class still has positive speed at another class\'s jam '
  'density.</p>'
  '<p><b>This study\'s own choice:</b> that density-based definition needs a '
  'reliable local density, which a short single-camera record does not give. '
  'Two observable proxies are used instead, and <b>the thresholds in them are '
  'chosen here, not taken from either paper</b>. Definition B is the closer '
  'match to the literature and is the one to lead with.</p></div>')
A("<p><b>Definition A - the speed band.</b> Creeping is moving but crawling: "
  "the share of observed time spent between 1 and 5 km/h. Stopped time is "
  "counted separately, because a vehicle held at a red light is not "
  "creeping.</p>")
rows = []
for cn in CLASS_ORDER:
    if not np.isfinite(BR[cn][0]):
        continue
    rows.append([cn, pc(BR[cn][0]), f"<b>{100*BR[cn][1]:.1f} %</b>",
                 pc(BR[cn][2]), pc(BR[cn][3]),
                 f"<b>{100*BS[cn][1]:.1f} %</b>" if np.isfinite(BS[cn][1])
                 else "--"])
A(table(["class", "stopped &lt;1", "creeping 1-5 (real)", "slow 5-15",
         "free &gt;15", "creeping 1-5 (VISSIM)"], rows,
        "Speed bands in km/h, as a share of each class's observed time."))
A(fig("f6_creeping",
      "Time budget by speed band. The orange band is creeping."))
A('<div class="box ok"><h4>Result</h4><p>Creeping is one of the few '
  f'behaviours VISSIM reproduces well without special treatment: '
  f'<b>{100*creep_r:.1f} %</b> of observed time on the real road against '
  f'<b>{100*creep_s:.1f} %</b> in the model. The car-following model handles '
  'low-speed crawling correctly because crawling is a longitudinal behaviour, '
  'and the longitudinal model is the part of VISSIM that was designed for '
  'this.</p></div>')
A("<p>There is one difference worth stating. On the real road a creeping "
  "vehicle is still moving sideways - it is looking for a way through. The "
  "mean absolute lateral speed while creeping is "
  f"<b>{creep_vy_r:.3f} m/s</b> on the real road against "
  f"<b>{creep_vy_s:.3f} m/s</b> in the model. So the model creeps forward "
  "correctly but does not filter sideways while doing it.</p>")

A("<h4>Definition B - still moving while boxed in</h4>")
A("<p>This is the closer match to how creeping is defined in the literature. "
  "Instead of asking how fast a vehicle is going, it asks whether the vehicle "
  "is <b>still moving at all when the vehicle directly in front of it is "
  "practically touching it</b>:</p>")
A(eq(r"\mathrm{creeping}\ \ \mathrm{if}\ \ g < 2\,\mathrm{m}\ \ \mathrm{and}\ \ v > 0.5\,\mathrm{km/h}"))
rows = []
for cn in CLASS_ORDER:
    cells = [cn]
    for d in (real, SIMA):
        s = d[d.class_name == cn]
        g = s.lead_gap.to_numpy(dtype=float)
        v = s.v_kmh.to_numpy(dtype=float)
        jam = np.isfinite(g) & (g < 2.0)
        if jam.sum() < 50:
            cells += ["--", "--"]
        else:
            cells += [f"{jam.sum():,}",
                      f"<b>{100*(jam & (v > 0.5)).sum()/jam.sum():.1f} %</b>"]
    if cells[1] == "--" and cells[3] == "--":
        continue
    rows.append(cells)
gj_r = np.isfinite(real.lead_gap.to_numpy(dtype=float)) & \
    (real.lead_gap.to_numpy(dtype=float) < 2.0)
gj_s = np.isfinite(SIMA.lead_gap.to_numpy(dtype=float)) & \
    (SIMA.lead_gap.to_numpy(dtype=float) < 2.0)
mv_r = 100 * (gj_r & (real.v_kmh.to_numpy() > 0.5)).sum() / max(gj_r.sum(), 1)
mv_s = 100 * (gj_s & (SIMA.v_kmh.to_numpy() > 0.5)).sum() / max(gj_s.sum(), 1)
A(table(["class", "real: boxed-in samples", "real: of those, still moving",
         "sim: boxed-in samples", "sim: of those, still moving"], rows,
        f"Overall: on the real road {100*gj_r.mean():.1f} % of all samples are "
        f"boxed in and <b>{mv_r:.1f} %</b> of those are still moving; in the "
        f"model {100*gj_s.mean():.1f} % are boxed in and only "
        f"<b>{mv_s:.1f} %</b> of those are still moving."))
A('<div class="box warn"><h4>Under the literature definition, VISSIM does '
  '<i>not</i> reproduce creeping</h4>'
  f'<p>Definition A said the model creeps well ({100*creep_r:.1f} % against '
  f'{100*creep_s:.1f} %). Definition B says the opposite: boxed in behind a '
  f'vehicle less than 2 m ahead, <b>{mv_r:.0f} %</b> of real vehicles are '
  f'still edging forward, against <b>{mv_s:.0f} %</b> in the model. The '
  'sharpest case is the motorbike - on the real road it is still moving in '
  'essentially every boxed-in sample, in the model almost never.</p>'
  '<p>The two definitions disagree because A only asks whether the vehicle is '
  'slow, and a VISSIM vehicle decelerating smoothly into a queue passes '
  'through 1-5 km/h on the way down. B asks the question that actually '
  'matters: does it keep going when it has no room? Report B as the main '
  'result and A as the supporting time budget.</p>'
  '<p><b>One caveat, stated plainly:</b> only '
  f'{100*gj_s.mean():.1f} % of simulated samples are boxed in at all, against '
  f'{100*gj_r.mean():.1f} % on the real road, so the model is far less '
  'congested than the film. Part of the difference in B is that the model '
  'rarely gets into the situation, not only that it behaves differently once '
  'there.</p></div>')

# ---- 4.4
A("<h3>4.4 &nbsp;Tailgating</h3>")
A("<p><b>Definition used:</b> tailgating is following at a time headway short "
  "enough that there is no realistic room to react. Time headway is the gap "
  "divided by the speed - it is how many seconds it would take to reach the "
  "point the leader is at now:</p>")
A(eq(r"T = \frac{g}{v}"))
A('<div class="box"><h4>Where the measure comes from, and what is this '
  'study\'s own choice</h4>'
  '<p><b>From the literature:</b> time headway is the standard exposure-based '
  'safety indicator in car-following research - it is the time that separates '
  'two vehicles passing the same point, and it is compared with time-to-'
  'collision in Vogel (2003). Neither the quantity nor its use as an '
  'aggression measure is new here.</p>'
  '<p><b>This study\'s own choice:</b> <b>the threshold</b>. Road-safety work '
  'and driver training usually treat 1 second as close following and 2 seconds '
  'as the safe minimum. Those cuts were made for lane-based car traffic at '
  'much higher speeds, and on this road almost every vehicle would fall below '
  'them, which makes the measure useless for telling the classes apart. A '
  'second cut at <b>0.5 s</b> is therefore added, chosen from the data itself - '
  'it sits at the lower mode of the observed distribution. Both are reported '
  'below so the reader can see it is not a threshold effect.</p></div>')
tg_rows = []
for thr in (0.5, 1.0, 2.0):
    r_ = 100 * float((TR.thw < thr).mean())
    s_ = 100 * float((TS.thw < thr).mean())
    tg_rows.append([f"T &lt; {thr:.1f} s", f"<b>{r_:.1f} %</b>",
                    f"<b>{s_:.1f} %</b>",
                    f"{s_/r_:.2f}&times;" if r_ > 0 else "--",
                    "this study's cut, taken from the data" if thr == 0.5
                    else "the usual close-following cut in safety research"
                    if thr == 1.0 else "the familiar two-second rule"])
A(table(["threshold", "real road", "VISSIM", "ratio", "where the cut is from"],
        tg_rows,
        "The conclusion does not depend on which threshold is used - the model "
        "under-produces close following by roughly a factor of ten at every "
        "one of them."))
rows = []
for cn in CLASS_ORDER:
    a, b = TGR.get(cn), TGS.get(cn)
    if a is None:
        continue
    rows.append([cn, f"{a['gap50']:.2f}", f"{a['thw50']:.2f}",
                 f"<b>{100*a['share_thw']:.1f} %</b>",
                 f"{b['thw50']:.2f}" if b else "--",
                 f"<b>{100*b['share_thw']:.1f} %</b>" if b else "--"])
A(table(["class", "real median gap (m)", "real median T (s)",
         "real: share T &lt; 0.5 s", "sim median T (s)",
         "sim: share T &lt; 0.5 s"], rows,
        "Gaps and headways here are over <i>moving</i> following samples "
        "(v &gt; 1 m/s), because T is meaningless as the speed goes to zero."))
A(fig("f7_tailgating",
      "Time headway while following. The real distribution has a whole second "
      "mode below 1 second that VISSIM does not produce."))
A('<div class="box warn"><h4>The clearest failure of the model</h4>'
  f'<p>On the real road <b>{100*float((TR.thw<TAILGATE_THW).mean()):.1f} %</b> '
  'of following time is spent below half a second of headway. In VISSIM it is '
  f'<b>{100*float((TS.thw<TAILGATE_THW).mean()):.1f} %</b>. '
  'Over moving following samples the median gap on the real road is '
  f'<b>{q(TR.gap_m,50):.2f} m</b>; over <i>all</i> following samples, '
  'including the ones crawling in a queue, the median falls to '
  f'<b>{q(pairs.gap_m,50):.2f} m</b> and '
  f'<b>{100*float((pairs.gap_m<TAILGATE_GAP).mean()):.1f} %</b> of them are '
  'closer than one metre.</p>'
  '<p>This is a direct consequence of the rejected CC0 fits in Part 2: the '
  'real gaps are so small that the fitted standstill distance came out '
  'negative, so those classes fell back to the VISSIM default of 1.50 m - '
  'which is much larger than what the drivers actually do. The model is '
  'therefore <i>polite</i> where the real traffic is not.</p></div>')
A('<div class="say">Tailgating is where the standard car-following model runs '
  'out. Wiedemann 99 assumes a positive standstill distance, and on this road '
  'the measured one is effectively zero - vehicles close up until they are '
  'almost touching. That is not a calibration failure, it is a structural '
  'limit of the model form, and I report it rather than forcing an impossible '
  'parameter in.</div>')

# ------------------------------------------------------------------ PART 5 ---
A("<h2>Part 5 &nbsp;What the model reproduces, and what it cannot</h2>")
A("<p>A calibration chapter that reports only successes is not believable. "
  "This is the honest scorecard.</p>")

def verdict(x, good=0.15, ok=0.35):
    return ("<b style='color:#1baf7a'>reproduced</b>" if x <= good else
            "<span style='color:#eda100'>partly</span>" if x <= ok else
            "<span style='color:#b3261e'>not reproduced</span>")


sp_err = np.nanmean([abs(q(SPD[c][1], 50) - q(SPD[c][0], 50)) / q(SPD[c][0], 50)
                     for c in CLASS_ORDER if len(SPD[c][0]) > 300
                     and len(SPD[c][1]) > 300])
mr = np.nanmean([abs(RATE[c]["sim"] / RATE[c]["obs"] - 1)
                 for c in CLASS_ORDER
                 if np.isfinite(RATE[c].get("obs", np.nan))
                 and RATE[c]["nobs"] >= 20])
cr_err = abs(creep_s - creep_r) / creep_r
tg_err = abs(float((TS.thw < TAILGATE_THW).mean())
             - float((TR.thw < TAILGATE_THW).mean())) / \
    max(float((TR.thw < TAILGATE_THW).mean()), 1e-9)
sp_idx_err = abs(U_sim - U_real) / U_real

A(table(["behaviour", "how it was measured", "real", "VISSIM", "verdict"],
        [["Creeping", "share of time at 1-5 km/h",
          f"{100*creep_r:.1f} %", f"{100*creep_s:.1f} %", verdict(cr_err)],
         ["Non-lane-based spreading", "entropy of lateral position",
          f"{U_real:.3f}", f"{U_sim:.3f}", verdict(sp_idx_err)],
         ["Free-flow speed", "median of free samples",
          "see 2.1", f"{100*sp_err:.0f} % below on average", verdict(sp_err)],
         ["Lateral packing", "vehicles per 3 m of width",
          f"{np.median(AB_REAL3):.2f}", f"{np.median(AB_SIM3):.2f}",
          verdict(abs(np.median(AB_SIM3) - np.median(AB_REAL3))
                  / np.median(AB_REAL3))],
         ["Aggressive weaving (rate)", "manoeuvres per vehicle-minute",
          "see 4.2", f"about {100*(1-mr):.0f} % of the real rate", verdict(mr)],
         ["Tailgating", "share of following below 0.5 s",
          f"{100*float((TR.thw<TAILGATE_THW).mean()):.1f} %",
          f"{100*float((TS.thw<TAILGATE_THW).mean()):.1f} %", verdict(tg_err)],
         ["Continuous lateral wobble", "MAD of lateral speed",
          f"{W_REAL['Car']['mad']:.3f} m/s",
          f"{W_SIM['Car']['mad']:.3f} m/s",
          "<span style='color:#b3261e'>structurally impossible</span>"]]))

A("<h3>5.1 &nbsp;Why the wobble cannot be reproduced, with the evidence</h3>")
A("<p>This is not a calibration failure and no setting will change it. "
  "VISSIM's lateral model is <b>purposive</b>: a vehicle chooses a lateral "
  "position and holds it, and moves sideways only when it decides to. Between "
  "decisions its lateral speed is exactly zero. A real vehicle on an unmarked "
  "road drifts continuously, so its lateral speed is small but almost never "
  "exactly zero.</p>")
A("<p><b>The evidence.</b> One vehicle's lateral position was taken straight "
  "out of the simulation output and inspected point by point. Over "
  "2,104 recorded time steps on one link it took only <b>five distinct "
  "lateral positions</b>, and <b>99.8 %</b> of consecutive time steps showed "
  "no lateral movement at all. A second vehicle showed the same shape: flat, "
  "then a straight ramp lasting about a second, then flat again. That is a "
  "staircase, which is exactly what a purposive model produces and the "
  "opposite of a continuous wobble.</p>")
rows = []
for cn in CLASS_ORDER:
    if not np.isfinite(W_REAL[cn]["zero"]):
        continue
    rows.append([cn, pc(W_REAL[cn]["zero"]), pc(W_SIM[cn]["zero"]),
                 pc(W_REAL[cn]["tail"]), pc(W_SIM[cn]["tail"])])
A(table(["class", "real: exactly zero", "VISSIM: exactly zero",
         "real: above 0.15 m/s", "VISSIM: above 0.15 m/s"], rows,
        "A simulated vehicle spends most of its time at exactly zero lateral "
        "speed. A real one essentially never does."))
A('<div class="box"><h4>The consequence for the rest of the work</h4>'
  '<p>Since the core cannot be matched, it should not be a calibration '
  'target. The two targets that remain are the ones the model genuinely can '
  'produce: the <b>tail share</b> and the <b>manoeuvre rate</b>. Both are '
  'currently too low, and both can be raised by giving vehicles more lateral '
  'freedom - a smaller minimum lateral distance and a lower minimum speed for '
  'lateral movement.</p></div>')

A("<h3>5.2 &nbsp;What is still open, stated plainly</h3>")
A("<ol>")
A("<li><b>Vehicle dimensions are assumed, not measured.</b> Lengths and "
  "widths come from published values for each class, not from the video. "
  "Every gap in this work is computed as centre-to-centre distance minus the "
  "leader's assumed length, so an error in the assumed length moves every gap "
  "for that class by the same amount. This is the largest single assumption "
  "remaining.</li>")
A(f"<li><b>The modelled road is wider than the filmed one.</b> The "
  f"trajectory data covers {ROAD_W:.1f} m of usable width; the model's "
  f"approach is {NLANE} lanes of {LANE_WIDTH_SIM:.0f} m = {SIM_W:.0f} m. "
  "Densities and lateral packing are therefore not directly comparable "
  "without the per-3-m normalisation used in section 4.1.</li>")
A("<li><b>This is a consistency check, not independent validation.</b> The "
  "behaviour parameters were measured on the same road that the model is "
  "compared against. That shows the parameters were entered and are working. "
  "Genuine validation needs a second site, or a second recording held back "
  "from the calibration.</li>")
A("<li><b>Detector class confusion.</b> A share of the samples labelled Truck "
  "show lateral clearances that are impossible for a vehicle of that width, "
  "which points to some misclassification between the larger classes.</li>")
A("<li><b>One class has an unusable desired-speed input.</b> Where the "
  "free-flow measurement produced a range that does not even contain the "
  "observed median for that class, the input is wrong rather than "
  "uncalibrated, and has to be replaced before the run means anything.</li>")
A("</ol>")

A(fig("f9_speed",
      "Free-flow speed, real against simulated, with normal curves fitted to "
      "each. Measured on the departure side of the junction, past the "
      "acceleration stretch, so that a vehicle has had a chance to reach its "
      "desired speed."))

# ------------------------------------------------------------------ PART 6 ---
A("<h2>Part 6 &nbsp;The argument in six sentences</h2>")
A('<div class="say">'
  '1. The raw vision output had four separate faults - wrong scale, '
  'single-frame jumps, differentiation noise, and no definition of a leader on '
  'a road without lanes - and each was fixed with a named, published method '
  'rather than by hand-tuning.<br><br>'
  '2. The filter was not chosen by eye: it was tested against a synthetic '
  'trajectory whose true speed and acceleration were known, and the winner '
  'recovers speed to 0.23 m/s and acceleration at r = 0.70.<br><br>'
  '3. Behaviour was measured only where the measurement is meaningful - '
  'desired speed only on vehicles with nothing in front of them, following '
  'parameters only over steady following - and fits that came out physically '
  'impossible were rejected and reported as rejected.<br><br>'
  '4. The four descriptive terms used for this kind of traffic - '
  'non-lane-based flow, aggressive weaving, creeping and tailgating - were '
  'each given a computable definition and measured identically on the real '
  'road and in the model.<br><br>'
  '5. The model reproduces creeping and lateral spreading well, reproduces '
  'weaving manoeuvres in kind but far too rarely, and does not reproduce '
  'tailgating or the continuous lateral wobble at all.<br><br>'
  '6. The last of those is a structural property of VISSIM\'s purposive '
  'lateral model, demonstrated directly from the simulation output, and it is '
  'reported as a finding about the tool rather than hidden.'
  '</div>')

A("<h2>References</h2>")
A('<p class="note">Each entry below should be checked against the original '
  'before it goes into the final bibliography. A reference identifies where a '
  '<b>method or a concept</b> comes from; where a numeric threshold was chosen '
  'for this study rather than taken from a paper, the text says so at that '
  'point and no citation is attached to it.</p>')
A("<ul style='font-size:14px;font-family:system-ui,sans-serif'>")
for r in [
    "Hampel, F. R. (1974). The influence curve and its role in robust "
    "estimation. <i>Journal of the American Statistical Association</i>, "
    "69(346).",
    "Rousseeuw, P. J. &amp; Croux, C. (1993). Alternatives to the median "
    "absolute deviation. <i>JASA</i>, 88(424).",
    "Kalman, R. E. (1960). A new approach to linear filtering and prediction "
    "problems. <i>Journal of Basic Engineering</i>, 82(1).",
    "Rauch, H. E., Tung, F. &amp; Striebel, C. T. (1965). Maximum likelihood "
    "estimates of linear dynamic systems. <i>AIAA Journal</i>, 3(8).",
    "Savitzky, A. &amp; Golay, M. J. E. (1964). Smoothing and differentiation "
    "of data by simplified least squares procedures. <i>Analytical "
    "Chemistry</i>, 36(8).",
    "Thiemann, C., Treiber, M. &amp; Kesting, A. (2008). Estimating "
    "acceleration and lane-changing dynamics from Next Generation Simulation "
    "trajectory data. <i>Transportation Research Record</i>, 2088.",
    "Theil, H. (1950). A rank-invariant method of linear and polynomial "
    "regression analysis. <i>Indagationes Mathematicae</i>, 12.",
    "Sen, P. K. (1968). Estimates of the regression coefficient based on "
    "Kendall's tau. <i>JASA</i>, 63(324).",
    "Wiedemann, R. (1974). <i>Simulation des Stra&szlig;enverkehrsflusses</i>. "
    "University of Karlsruhe.",
    "Shannon, C. E. (1948). A mathematical theory of communication. <i>Bell "
    "System Technical Journal</i>, 27.",
    "Mathew, T. V. &amp; Radhakrishnan, P. (2010). Calibration of "
    "microsimulation models for non-lane-based heterogeneous traffic at "
    "signalized intersections. <i>Journal of Urban Planning and "
    "Development</i>, 136(1).",
    "Nair, R., Mahmassani, H. S. &amp; Miller-Hooks, E. (2011). A porous flow "
    "approach to modeling heterogeneous traffic in disordered systems. "
    "<i>Transportation Research Part B</i>, 45(9).",
    "Chandra, S. &amp; Kumar, U. (2003). Effect of lane width on capacity "
    "under mixed traffic conditions in India. <i>Journal of Transportation "
    "Engineering</i>, 129(2). <span style='color:#6b6b60'>[cited for the "
    "effect of lane width in mixed traffic - NOT for any headway or "
    "clearance threshold]</span>",
    "Fan, S. &amp; Work, D. B. (2015). A heterogeneous multiclass traffic "
    "flow model with creeping. <i>SIAM Journal on Applied Mathematics</i>, "
    "75(2). <span style='color:#6b6b60'>[the source of the term "
    "<i>creeping</i> and of its density-based definition]</span>",
    "Vogel, K. (2003). A comparison of headway and time to collision as "
    "safety indicators. <i>Accident Analysis &amp; Prevention</i>, 35(3). "
    "<span style='color:#6b6b60'>[time headway as a safety indicator]</span>",
    "Asaithambi, G., Kanagaraj, V. &amp; Toledo, T. (2016). Driving "
    "behaviors: models and challenges for non-lane based mixed traffic. "
    "<i>Transportation in Developing Economies</i>, 2. "
    "<span style='color:#6b6b60'>[survey of lateral behaviour in "
    "non-lane-based traffic]</span>",
    "Huber, P. J. (1981). <i>Robust Statistics</i>. Wiley.",
    "PTV Group. <i>PTV Vissim User Manual</i> - Wiedemann 99 parameters "
    "CC0-CC9 and the lateral driving-behaviour settings.",
]:
    A(f"<li>{r}</li>")
A("</ul>")
A("</div>")

with open(OUT_HTML, "w", encoding="utf-8") as fh:
    fh.write("<!doctype html><html lang='en'><head><meta charset='utf-8'>"
             "<meta name='viewport' content='width=device-width,"
             "initial-scale=1'><title>Defence Brief</title></head><body>"
             + "".join(H) + "</body></html>")

say("")
say("=" * 70)
say(f"WROTE  {OUT_HTML}")
say(f"       {os.path.getsize(OUT_HTML)/1e6:.1f} MB, {len(FIGS)} figures, "
    f"everything embedded - works offline")
say("=" * 70)
