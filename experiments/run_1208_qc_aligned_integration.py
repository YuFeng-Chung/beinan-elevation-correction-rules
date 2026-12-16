# -*- coding: utf-8 -*-
"""Unified-QC rerun of student Experiments 1–5 + Elevation-Support Guarded summary.

Aligns the student's 12/06 experiments (11 stations: 9 WRA sources + 2 low-elevation
independent controls: 82S580 in-basin & 72S200 out-of-basin 2.3 km) with the canonical
11/24 QC protocol:
  1. Source stations: 2015–2024 WRA 9 gauges with 168 QC-flagged days excluded
     (from experiments/runs/20261123-exploratory-v2/rain_analysis_mm.csv).
  2. Low-elevation independent stations (82S580, 72S200): 2015–2024 daily records
     with post-missing-day exclusion (first valid day after a missing day excluded to
     avoid multi-day accumulation artifacts, matching 11/24 protocol).
  3. Reports 82S580 (in-basin) and 72S200 (out-of-basin 2.3 km) BOTH individually and
     as station-equal mean.
  4. Computes full multi-metrics (RMSE, MAE, RB_pct, KGE, KGE_r, KGE_alpha, KGE_beta,
     POD, FAR, CSI, Coverage), fixed/retuned ablation, lambda sensitivity (0.5–12.0),
     R0–R3 amplitude correction, and rainfall-intensity / seasonal stratification.
  5. Extracts canonical 2008–2014 Elevation-Support Guarded Local Multiplier summaries
     from existing verified 11/24 runs for RQ3 integration.
"""
from __future__ import annotations

import json
import os
import re
import zipfile
import xml.etree.ElementTree as ET
from collections import defaultdict
from itertools import combinations, product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.spatial.distance import cdist

ROOT = Path(__file__).resolve().parent.parent
V2_DIR = ROOT / "experiments" / "runs" / "20261123-exploratory-v2"
XLSX_PATH = ROOT / "RawData" / "Dataset.xlsx"
OUT_DIR = ROOT / "experiments" / "runs" / "20261208-qc-aligned-integration-v1"
OUT_DIR.mkdir(parents=True, exist_ok=True)

EPS = 1e-12
MIN_SOURCE_DAYS_OK = 3
ALPHAS = tuple(
    tuple(v / 4.0 for v in ints)
    for ints in product(range(5), repeat=4)
    if sum(ints) == 4
)
IDW_POWERS = (1, 2, 3)
OK_MODELS = ("spherical", "exponential")
LAMBDAS_ORIG = (0.5, 1.0, 1.5, 2.0)
LAMBDAS_ALL = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 8.0, 12.0)


def read_xlsx_sheet(path: Path, idx_1based: int) -> pd.DataFrame:
    ns = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with zipfile.ZipFile(path) as z:
        sst = []
        if "xl/sharedStrings.xml" in z.namelist():
            root = ET.fromstring(z.read("xl/sharedStrings.xml"))
            for si in root.findall("s:si", ns):
                sst.append("".join(t.text or "" for t in si.findall(".//s:t", ns)))
        root = ET.fromstring(z.read(f"xl/worksheets/sheet{idx_1based}.xml"))
        rows = []
        for row in root.findall(".//s:sheetData/s:row", ns):
            rdict = {}
            for c in row.findall("s:c", ns):
                ref = c.attrib.get("r", "")
                col_idx = 0
                for ch in re.sub(r"[0-9]+", "", ref):
                    col_idx = col_idx * 26 + (ord(ch) - 64)
                t = c.attrib.get("t", "")
                v = c.find("s:v", ns)
                if v is None:
                    is_el = c.find("s:is", ns)
                    val = "".join(x.text or "" for x in is_el.findall(".//s:t", ns)) if is_el is not None else None
                else:
                    raw = v.text
                    if t == "s":
                        val = sst[int(raw)]
                    elif t in ("str", "inlineStr"):
                        val = raw
                    else:
                        try:
                            val = float(raw)
                        except Exception:
                            val = raw
                rdict[col_idx] = val
            if rdict:
                rows.append([rdict.get(i, None) for i in range(1, max(rdict.keys()) + 1)])
    return pd.DataFrame(rows[1:], columns=rows[0])


def calc_full_metrics(obs: np.ndarray, pred: np.ndarray) -> dict:
    a = np.asarray(obs, float)
    b = np.asarray(pred, float)
    good = np.isfinite(a) & np.isfinite(b)
    n = int(good.sum())
    if n == 0:
        return dict(N=0, RMSE=np.nan, MAE=np.nan, RB_pct=np.nan,
                    KGE=np.nan, KGE_r=np.nan, KGE_alpha=np.nan, KGE_beta=np.nan,
                    POD=np.nan, FAR=np.nan, CSI=np.nan, Hits=0, Misses=0, False_Alarms=0)
    x, y = a[good], b[good]
    err = y - x
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    rb = float(100.0 * err.sum() / x.sum()) if x.sum() > EPS else np.nan
    sx, sy = float(np.std(x, ddof=1)), float(np.std(y, ddof=1))
    mx, my = float(np.mean(x)), float(np.mean(y))
    if sx > EPS and sy > EPS and mx > EPS:
        r = float(np.corrcoef(x, y)[0, 1])
        alpha = sy / sx
        beta = my / mx
        kge = float(1.0 - np.sqrt((r - 1.0) ** 2 + (alpha - 1.0) ** 2 + (beta - 1.0) ** 2))
    else:
        r = alpha = beta = kge = np.nan
    ox = x >= 1.0
    oy = y >= 1.0
    hits = int((ox & oy).sum())
    misses = int((ox & (~oy)).sum())
    fa = int(((~ox) & oy).sum())
    pod = hits / (hits + misses) if (hits + misses) > 0 else np.nan
    far = fa / (hits + fa) if (hits + fa) > 0 else np.nan
    csi = hits / (hits + misses + fa) if (hits + misses + fa) > 0 else np.nan
    return dict(
        N=n, RMSE=rmse, MAE=mae, RB_pct=rb,
        KGE=kge, KGE_r=r, KGE_alpha=alpha, KGE_beta=beta,
        POD=pod, FAR=far, CSI=csi, Hits=hits, Misses=misses, False_Alarms=fa,
    )


def distance_weight(dist: np.ndarray, p: float) -> np.ndarray:
    d = np.asarray(dist, float)
    if (d < EPS).any():
        return (d < EPS).astype(float) / (d < EPS).sum()
    z = d ** (-p)
    return z / z.sum()


def variogram(h, nugget, partial_sill, rng, kind):
    x = np.asarray(h, float) / rng
    if kind == "spherical":
        k = np.where(x < 1.0, 1.5 * x - 0.5 * x ** 3, 1.0)
    elif kind == "exponential":
        k = 1.0 - np.exp(-3.0 * x)
    else:
        raise ValueError(kind)
    return nugget + partial_sill * k


def fit_variogram(train, values, coords, kind):
    v = values[train].to_numpy(float)
    h, gamma = [], []
    for i, j in combinations(range(len(train)), 2):
        mask = np.isfinite(v[:, i]) & np.isfinite(v[:, j])
        if mask.sum() < 365:
            continue
        delta = v[mask, i] - v[mask, j]
        gamma.append(0.5 * np.mean(delta * delta))
        h.append(float(np.linalg.norm(coords.loc[train[i]].to_numpy() - coords.loc[train[j]].to_numpy())))
    h = np.asarray(h, float)
    gamma = np.asarray(gamma, float)
    maxh = max(float(h.max()), 1.0)
    maxg = max(float(gamma.max()), 1e-5)

    def residual(x):
        return (variogram(h, *x, kind) - gamma) / maxg

    fit = least_squares(
        residual,
        [maxg * 0.05, maxg * 0.95, maxh * 0.5],
        bounds=([0.0, 0.0, maxh / 100.0], [maxg * 2.0, maxg * 5.0, maxh * 10.0]),
        max_nfev=300,
    )
    return tuple(float(x) for x in fit.x)


def kriging_weights(target, active, coords, model, kind):
    xy = coords.loc[active].to_numpy(float)
    dest = coords.loc[[target]].to_numpy(float)
    n = len(active)
    mat = variogram(cdist(xy, xy), *model, kind)
    np.fill_diagonal(mat, 0.0)
    rhs = variogram(cdist(xy, dest).ravel(), *model, kind)
    system = np.zeros((n + 1, n + 1))
    system[:n, :n] = mat
    system[:n, n] = 1.0
    system[n, :n] = 1.0
    b = np.append(rhs, 1.0)
    sol = np.linalg.solve(system, b)
    return sol[:n]


def ok_predict(target, train, values, coords, model, kind, adjust=None):
    data = values[train].to_numpy(float)
    if adjust is None:
        adjust = np.ones(len(train), float)
    raw = np.full(len(values), np.nan)
    unique, inv = np.unique(np.isfinite(data), axis=0, return_inverse=True)
    for i, mask in enumerate(unique):
        rows = inv == i
        active = [s for s, ok in zip(train, mask) if ok]
        if len(active) < MIN_SOURCE_DAYS_OK:
            continue
        ww = kriging_weights(target, active, coords, model, kind)
        raw[rows] = data[rows][:, mask] @ (ww * adjust[mask])
    return np.maximum(raw, 0.0)


def weighted_predict(sample, weights, adjust=None):
    if adjust is None:
        adjust = np.ones(len(weights), float)
    valid = np.isfinite(sample)
    ww = np.where(valid, weights[None, :], 0.0)
    den = ww.sum(axis=1)
    num = (np.where(valid, sample, 0.0) * ww * adjust[None, :]).sum(axis=1)
    out = np.full(len(sample), np.nan)
    np.divide(num, den, out=out, where=den > EPS)
    return out


def training_scales(train, feat):
    scales = np.ones(4)
    for dim in (0, 1, 3):
        v = [feat[a][b][dim] for a, b in combinations(train, 2) if feat[a][b][dim] > EPS]
        scales[dim] = float(np.median(v))
    return scales


def tswrt_weights(target, train, feat, alpha, lam, scales):
    d = np.stack([feat[target][s] for s in train]) / scales
    logw = -lam * (d @ np.asarray(alpha, float))
    z = np.exp(logw - logw.max())
    return z / z.sum()


def fit_amplitude(train, values, elev, twi, scales):
    rows = []
    for u, v in combinations(train, 2):
        su = values[u].to_numpy(float)
        sv = values[v].to_numpy(float)
        m = np.isfinite(su) & np.isfinite(sv)
        if m.sum() < 365:
            continue
        mu_u, mu_v = float(su[m].mean()), float(sv[m].mean())
        if mu_u <= EPS or mu_v <= EPS:
            continue
        dh = (elev[u] - elev[v]) / scales[1]
        dt = (twi[u] - twi[v]) / scales[3]
        rows.append((dh, dt, np.log(mu_u / mu_v)))
    xy = np.asarray(rows, float)
    beta1 = float(np.linalg.lstsq(xy[:, [0]], xy[:, 2], rcond=None)[0][0])
    beta2 = np.linalg.lstsq(xy[:, :2], xy[:, 2], rcond=None)[0]
    means = {s: float(np.nanmean(values[s].to_numpy(float))) for s in train}
    z = np.asarray([elev[s] for s in train], float)
    z0 = float(z.mean())
    X = np.c_[np.ones(len(train)), (z - z0) / scales[1]]
    bgcoef = np.linalg.lstsq(X, np.log(np.asarray([means[s] for s in train])), rcond=None)[0]
    return dict(scales=scales, beta1=beta1, beta2=beta2, bgcoef=bgcoef, bgcenter=z0, means=means)


def amplitude_factors(target, train, version, fit, elev, twi):
    if version == "R0":
        return np.ones(len(train), float)
    sc = fit["scales"]
    h = np.asarray([(elev[target] - elev[s]) / sc[1] for s in train], float)
    t = np.asarray([(twi[target] - twi[s]) / sc[3] for s in train], float)
    if version == "R1":
        return np.exp(np.clip(fit["beta1"] * h, -700, 700))
    if version == "R2":
        b = fit["beta2"]
        return np.exp(np.clip(b[0] * h + b[1] * t, -700, 700))
    if version == "R3":
        b0, b1 = fit["bgcoef"]
        mu_t = float(np.exp(np.clip(b0 + b1 * (elev[target] - fit["bgcenter"]) / sc[1], -700, 700)))
        return mu_t / np.asarray([fit["means"][s] for s in train], float)
    raise ValueError(version)


def main():
    # 1. Load canonical v2 source data & inventory
    v2_st = pd.read_csv(V2_DIR / "source_station_inventory.csv")
    v2_rain = pd.read_csv(V2_DIR / "rain_analysis_mm.csv")
    v2_rain["date"] = pd.to_datetime(v2_rain["date"])

    # Load student Dataset.xlsx for 72S200/82S580 rainfall & ridge R100 pair table
    st_xl = read_xlsx_sheet(XLSX_PATH, 2)
    rain_xl = read_xlsx_sheet(XLSX_PATH, 3)
    pairs_xl = read_xlsx_sheet(XLSX_PATH, 4)

    # Map WRA_01..WRA_09 -> canonical names
    wra_map = {
        "WRA_01": "武陵", "WRA_02": "霧鹿", "WRA_03": "新武(3)",
        "WRA_04": "向陽(2)", "WRA_05": "上里", "WRA_06": "台東(7)",
        "WRA_07": "電光", "WRA_08": "鹿鳴橋", "WRA_09": "利吉國小",
    }
    sources = list(wra_map.keys())
    tests = ["82S580", "72S200"]  # 82S580 in-basin, 72S200 out-of-basin 2.3 km
    ids = sources + tests
    names = {**wra_map, "82S580": "茶改東部分場", "72S200": "東改班鳩分場"}
    location_role = {
        **{s: "Source (in-basin)" for s in sources},
        "82S580": "Low-elev control (in-basin)",
        "72S200": "Low-elev control (out-of-basin 2.3 km)",
    }

    # Build unified daily rainfall DataFrame (3653 days, 2015-01-01..2024-12-31)
    values = pd.DataFrame(index=pd.DatetimeIndex(v2_rain["date"], name="Date"))
    for sid, cname in wra_map.items():
        values[sid] = pd.to_numeric(v2_rain[cname], errors="coerce").to_numpy(float)

    # Low-elevation independent stations from Dataset.xlsx + canonical post-missing-day QC
    raw_test_counts = {}
    qc_test_counts = {}
    for sid, col in [("82S580", "82S580_茶改東部分場"), ("72S200", "72S200_東改班鳩分場")]:
        arr = pd.to_numeric(rain_xl[col], errors="coerce").to_numpy(float)
        arr = np.where(arr < 0, np.nan, arr)
        raw_test_counts[sid] = int(np.isfinite(arr).sum())
        # Exclude first valid day immediately after a missing day (matches 11/24 protocol)
        prev_missing = np.r_[False, ~np.isfinite(arr[:-1])]
        arr_qc = np.where(prev_missing, np.nan, arr)
        qc_test_counts[sid] = int(np.isfinite(arr_qc).sum())
        values[sid] = arr_qc

    # Coordinates, DEM elevation, and TWI (canonical twi_500m for 9 sources; Dataset.xlsx TWI for 2 controls)
    coords_dict = {}
    elev = {}
    twi = {}
    for sid, cname in wra_map.items():
        r = v2_st.loc[v2_st["station"] == cname].iloc[0]
        coords_dict[sid] = (float(r["x"]), float(r["y"]))
        elev[sid] = float(r["dem_elevation_m"])
        twi[sid] = float(r["twi_500m"])
    # Canonical 500-m block-mean DEM TWI (D8 filled, 0.5-deg slope floor, 15 km window as main project); see runs/20261208-low-twi-15km-v1
    canonical_low_twi_500m = {"82S580": 7.7318, "72S200": 5.8019}
    for sid in tests:
        r = st_xl.loc[st_xl["Station_ID"].astype(str) == sid].iloc[0]
        coords_dict[sid] = (float(r["X_3826_m"]), float(r["Y_3826_m"]))
        elev[sid] = float(r["DEM_m"])
        twi[sid] = canonical_low_twi_500m[sid]
    coords = pd.DataFrame.from_dict(coords_dict, orient="index", columns=["X", "Y"])

    # Pairwise features [D_m, H_m, R100, TWI_diff]
    r100_map = {}
    for _, r in pairs_xl.iterrows():
        a, b = str(r["Station_A_ID"]), str(r["Station_B_ID"])
        r100_map[frozenset((a, b))] = float(r["R100"])
    feat = defaultdict(dict)
    for a, b in combinations(ids, 2):
        d_m = float(np.linalg.norm(coords.loc[a].to_numpy() - coords.loc[b].to_numpy()))
        h_m = abs(elev[a] - elev[b])
        r_b = r100_map[frozenset((a, b))]
        t_d = abs(twi[a] - twi[b])
        v = np.asarray([d_m, h_m, r_b, t_d], float)
        feat[a][b] = v
        feat[b][a] = v

    # Precompute folds (9 source LOSOCV + 2 independent tests on full 9 sources)
    folds = {}
    for s in sources:
        train = [x for x in sources if x != s]
        sample = values[train].to_numpy(float)
        obs = values[s].to_numpy(float)
        elig = np.isfinite(obs) & (np.isfinite(sample).sum(axis=1) >= MIN_SOURCE_DAYS_OK)
        sc = training_scales(train, feat)
        ok_fits = {k: fit_variogram(train, values, coords, k) for k in OK_MODELS}
        amp_fit = fit_amplitude(train, values, elev, twi, sc)
        folds[s] = dict(stage="Source_LOSOCV", train=train, sample=sample, obs=obs,
                        elig=elig, scales=sc, ok_fits=ok_fits, amp_fit=amp_fit)

    sc_all = training_scales(sources, feat)
    ok_fits_all = {k: fit_variogram(sources, values, coords, k) for k in OK_MODELS}
    amp_fit_all = fit_amplitude(sources, values, elev, twi, sc_all)
    for t in tests:
        sample = values[sources].to_numpy(float)
        obs = values[t].to_numpy(float)
        elig = np.isfinite(obs) & (np.isfinite(sample).sum(axis=1) >= MIN_SOURCE_DAYS_OK)
        folds[t] = dict(stage="LowElev_Independent", train=sources, sample=sample, obs=obs,
                        elig=elig, scales=sc_all, ok_fits=ok_fits_all, amp_fit=amp_fit_all)

    # ---------- Experiment 1: IDW / OK / TSWRT (R0) ----------
    # Select best IDW p
    idw_scores = []
    for p in IDW_POWERS:
        rmses = []
        for s in sources:
            f = folds[s]
            dists = np.asarray([feat[s][x][0] for x in f["train"]], float)
            pred = weighted_predict(f["sample"], distance_weight(dists, p))
            rmses.append(calc_full_metrics(f["obs"][f["elig"]], pred[f["elig"]])["RMSE"])
        idw_scores.append((p, float(np.mean(rmses))))
    best_p = min(idw_scores, key=lambda x: x[1])[0]

    # Select best OK variogram
    ok_scores = []
    for k in OK_MODELS:
        rmses = []
        for s in sources:
            f = folds[s]
            pred = ok_predict(s, f["train"], values, coords, f["ok_fits"][k], k)
            rmses.append(calc_full_metrics(f["obs"][f["elig"]], pred[f["elig"]])["RMSE"])
        ok_scores.append((k, float(np.mean(rmses))))
    best_ok = min(ok_scores, key=lambda x: x[1])[0]

    # Select best TSWRT across original LAMBDAS_ORIG x 35 ALPHAS, AND full LAMBDAS_ALL
    lam_rows = []
    best_by_lam = {}
    for lam in LAMBDAS_ALL:
        best_a = None
        best_r = np.inf
        best_m_list = None
        for a in ALPHAS:
            ms = []
            for s in sources:
                f = folds[s]
                w = tswrt_weights(s, f["train"], feat, a, lam, f["scales"])
                pred = weighted_predict(f["sample"], w)
                ms.append(calc_full_metrics(f["obs"][f["elig"]], pred[f["elig"]]))
            mean_rmse = float(np.mean([m["RMSE"] for m in ms]))
            if mean_rmse < best_r - 1e-12:
                best_r = mean_rmse
                best_a = a
                best_m_list = ms
        best_by_lam[lam] = (best_a, best_r)
        # Evaluate on low-elev controls
        test_ms = {}
        for t in tests:
            f = folds[t]
            w = tswrt_weights(t, f["train"], feat, best_a, lam, f["scales"])
            pred = weighted_predict(f["sample"], w)
            test_ms[t] = calc_full_metrics(f["obs"][f["elig"]], pred[f["elig"]])
        lam_rows.append(dict(
            Lambda=lam,
            Scope="Original" if lam in LAMBDAS_ORIG else "Exploratory",
            alpha_D=best_a[0], alpha_H=best_a[1], alpha_R=best_a[2], alpha_T=best_a[3],
            Source_RMSE=best_r,
            Source_MAE=float(np.mean([m["MAE"] for m in best_m_list])),
            Source_abs_RB=float(np.mean([abs(m["RB_pct"]) for m in best_m_list])),
            Chagai_82S580_RMSE=test_ms["82S580"]["RMSE"],
            Chagai_82S580_RB=test_ms["82S580"]["RB_pct"],
            Banjiu_72S200_RMSE=test_ms["72S200"]["RMSE"],
            Banjiu_72S200_RB=test_ms["72S200"]["RB_pct"],
            LowElev_Mean_RMSE=float(np.mean([test_ms[t]["RMSE"] for t in tests])),
            LowElev_Mean_MAE=float(np.mean([test_ms[t]["MAE"] for t in tests])),
            LowElev_Mean_abs_RB=float(np.mean([abs(test_ms[t]["RB_pct"]) for t in tests])),
        ))
    df_lam = pd.DataFrame(lam_rows)
    df_lam.to_csv(OUT_DIR / "exp3_lambda_sensitivity_qc.csv", index=False)

    best_lam_orig = min(LAMBDAS_ORIG, key=lambda l: best_by_lam[l][1])
    best_alpha_orig = best_by_lam[best_lam_orig][0]

    # ---------- Experiment 2: Ablation (Equal-weight fixed + Optimal retuned) ----------
    ab_rows = []
    # Equal-weight baseline (0.25, 0.25, 0.25, 0.25) at lam=2.0
    for label, a_vec in [
        ("Equal_Full", (0.25, 0.25, 0.25, 0.25)),
        ("Equal_Remove_D", (0.0, 0.25, 0.25, 0.25)),
        ("Equal_Remove_H", (0.25, 0.0, 0.25, 0.25)),
        ("Equal_Remove_R", (0.25, 0.25, 0.0, 0.25)),
        ("Equal_Remove_T", (0.25, 0.25, 0.25, 0.0)),
    ]:
        s_ms, t_ms = [], {}
        for s in sources:
            f = folds[s]
            w = tswrt_weights(s, f["train"], feat, a_vec, 2.0, f["scales"])
            s_ms.append(calc_full_metrics(f["obs"][f["elig"]], weighted_predict(f["sample"], w)[f["elig"]]))
        for t in tests:
            f = folds[t]
            w = tswrt_weights(t, f["train"], feat, a_vec, 2.0, f["scales"])
            t_ms[t] = calc_full_metrics(f["obs"][f["elig"]], weighted_predict(f["sample"], w)[f["elig"]])
        ab_rows.append(dict(
            Track="Fixed_Equal_Baseline", Variant=label, Lambda=2.0,
            Alpha=str(list(a_vec)),
            Source_RMSE=float(np.mean([m["RMSE"] for m in s_ms])),
            Source_MAE=float(np.mean([m["MAE"] for m in s_ms])),
            Source_abs_RB=float(np.mean([abs(m["RB_pct"]) for m in s_ms])),
            Chagai_RMSE=t_ms["82S580"]["RMSE"], Banjiu_RMSE=t_ms["72S200"]["RMSE"],
            LowElev_Mean_RMSE=float(np.mean([t_ms[t]["RMSE"] for t in tests])),
        ))
    # Retuned ablation over LAMBDAS_ORIG
    for idx_dim, label in [(None, "Retuned_Full"), (0, "Retuned_Remove_D"),
                           (1, "Retuned_Remove_H"), (2, "Retuned_Remove_R"), (3, "Retuned_Remove_T")]:
        cands = [a for a in ALPHAS if idx_dim is None or a[idx_dim] == 0.0]
        best_cfg, best_r, best_ms = None, np.inf, None
        for lam in LAMBDAS_ORIG:
            for a in cands:
                ms = []
                for s in sources:
                    f = folds[s]
                    w = tswrt_weights(s, f["train"], feat, a, lam, f["scales"])
                    ms.append(calc_full_metrics(f["obs"][f["elig"]], weighted_predict(f["sample"], w)[f["elig"]]))
                r_mean = float(np.mean([m["RMSE"] for m in ms]))
                if r_mean < best_r - 1e-12:
                    best_r, best_cfg, best_ms = r_mean, (lam, a), ms
        lam_sel, a_sel = best_cfg
        t_ms = {}
        for t in tests:
            f = folds[t]
            w = tswrt_weights(t, f["train"], feat, a_sel, lam_sel, f["scales"])
            t_ms[t] = calc_full_metrics(f["obs"][f["elig"]], weighted_predict(f["sample"], w)[f["elig"]])
        ab_rows.append(dict(
            Track="Retuned_Orig_Lambda", Variant=label, Lambda=lam_sel,
            Alpha=str(list(a_sel)),
            Source_RMSE=best_r,
            Source_MAE=float(np.mean([m["MAE"] for m in best_ms])),
            Source_abs_RB=float(np.mean([abs(m["RB_pct"]) for m in best_ms])),
            Chagai_RMSE=t_ms["82S580"]["RMSE"], Banjiu_RMSE=t_ms["72S200"]["RMSE"],
            LowElev_Mean_RMSE=float(np.mean([t_ms[t]["RMSE"] for t in tests])),
        ))
    df_ab = pd.DataFrame(ab_rows)
    df_ab.to_csv(OUT_DIR / "exp2_ablation_qc.csv", index=False)

    # ---------- Experiment 4 (and Exp 1 R0 + Exp 5 Stratification): R0–R3 ----------
    st_rows = []
    r0_preds = {}  # (sid, method) -> array
    for ver in ("R0", "R1", "R2", "R3"):
        for sid in ids:
            f = folds[sid]
            adj = amplitude_factors(sid, f["train"], ver, f["amp_fit"], elev, twi)
            # IDW
            dists = np.asarray([feat[sid][x][0] for x in f["train"]], float)
            p_idw = weighted_predict(f["sample"], distance_weight(dists, best_p), adj)
            # OK
            p_ok = ok_predict(sid, f["train"], values, coords, f["ok_fits"][best_ok], best_ok, adj)
            # TSWRT (orig best)
            w_ts = tswrt_weights(sid, f["train"], feat, best_alpha_orig, best_lam_orig, f["scales"])
            p_ts = weighted_predict(f["sample"], w_ts, adj)
            # Adaptive Distance (2nd nearest, matching 11/24)
            d_sorted = np.sort(dists)
            d2 = max(float(d_sorted[1]), 1.0)
            w_ad = np.exp(-4.0 * (dists / d2))
            w_ad = w_ad / w_ad.sum()
            p_ad = weighted_predict(f["sample"], w_ad, adj)

            for mname, pred in [("IDW", p_idw), ("OK", p_ok), ("TSWRT_orig", p_ts), ("AdaptiveDist", p_ad)]:
                if ver == "R0":
                    r0_preds[(sid, mname)] = pred
                m = calc_full_metrics(f["obs"][f["elig"]], pred[f["elig"]])
                st_rows.append(dict(
                    Stage=f["stage"], Location_Role=location_role[sid],
                    Station_ID=sid, Station_Name=names[sid], DEM_m=round(elev[sid], 1),
                    Version=ver, Method=mname,
                    Eligible_Days=int(f["elig"].sum()),
                    Coverage=m["N"] / int(f["elig"].sum()),
                    **m,
                ))
    df_st = pd.DataFrame(st_rows)
    df_st.to_csv(OUT_DIR / "exp1_exp4_station_metrics_qc.csv", index=False)

    # Summary by Stage x Version x Method
    sum_rows = []
    for (stage, ver, mname), g in df_st.groupby(["Stage", "Version", "Method"], sort=False):
        sum_rows.append(dict(
            Stage=stage, Version=ver, Method=mname, Stations=len(g),
            Mean_RMSE=float(g["RMSE"].mean()),
            Mean_MAE=float(g["MAE"].mean()),
            Mean_abs_RB_pct=float(g["RB_pct"].abs().mean()),
            Mean_KGE=float(g["KGE"].mean()),
            Mean_POD=float(g["POD"].mean()),
            Mean_FAR=float(g["FAR"].mean()),
            Mean_CSI=float(g["CSI"].mean()),
            Min_Days=int(g["N"].min()),
        ))
    df_sum = pd.DataFrame(sum_rows)
    df_sum.to_csv(OUT_DIR / "exp1_exp4_summary_qc.csv", index=False)

    # ---------- Experiment 5: Intensity & Seasonal Stratification (R0) ----------
    dates_idx = values.index
    wet_mask = dates_idx.month.isin([5, 6, 7, 8, 9, 10])
    dry_mask = ~wet_mask

    strata_rows = []
    for stage_label, sid_list in [
        ("Source_LOSOCV_9st", sources),
        ("LowElev_InBasin_82S580", ["82S580"]),
        ("LowElev_OutBasin_72S200", ["72S200"]),
        ("LowElev_Mean_2st", tests),
    ]:
        # Intensity bins
        bins = [
            ("<1 mm", lambda o: o < 1.0),
            ("1–<10 mm", lambda o: (o >= 1.0) & (o < 10.0)),
            ("10–<30 mm", lambda o: (o >= 10.0) & (o < 30.0)),
            (">=30 mm", lambda o: o >= 30.0),
            (">=50 mm", lambda o: o >= 50.0),
        ]
        for bname, bfn in bins:
            for mname in ("IDW", "OK", "TSWRT_orig", "AdaptiveDist"):
                ms = []
                for sid in sid_list:
                    f = folds[sid]
                    pred = r0_preds[(sid, mname)]
                    m_mask = f["elig"] & np.isfinite(pred) & bfn(f["obs"])
                    ms.append(calc_full_metrics(f["obs"][m_mask], pred[m_mask]))
                strata_rows.append(dict(
                    Group=stage_label, Stratum_Type="Intensity", Stratum=bname, Method=mname,
                    Mean_Days=float(np.mean([m["N"] for m in ms])),
                    RMSE=float(np.mean([m["RMSE"] for m in ms])),
                    MAE=float(np.mean([m["MAE"] for m in ms])),
                    RB_pct=float(np.mean([m["RB_pct"] for m in ms])),
                ))
        # Seasons
        for sname, smask in [("Dry (Nov–Apr)", dry_mask), ("Wet (May–Oct)", wet_mask)]:
            for mname in ("IDW", "OK", "TSWRT_orig", "AdaptiveDist"):
                ms = []
                for sid in sid_list:
                    f = folds[sid]
                    pred = r0_preds[(sid, mname)]
                    m_mask = f["elig"] & np.isfinite(pred) & smask
                    ms.append(calc_full_metrics(f["obs"][m_mask], pred[m_mask]))
                strata_rows.append(dict(
                    Group=stage_label, Stratum_Type="Season", Stratum=sname, Method=mname,
                    Mean_Days=float(np.mean([m["N"] for m in ms])),
                    RMSE=float(np.mean([m["RMSE"] for m in ms])),
                    MAE=float(np.mean([m["MAE"] for m in ms])),
                    RB_pct=float(np.mean([m["RB_pct"] for m in ms])),
                ))
    df_strata = pd.DataFrame(strata_rows)
    df_strata.to_csv(OUT_DIR / "exp5_stratification_qc.csv", index=False)

    # ---------- Extract RQ3 Elevation-Support Guarded Table from verified 11/24 runs ----------
    cov_1014 = pd.read_csv(ROOT / "experiments/runs/20261124-coverage-r1-v1/scores.csv")
    cov_0809 = pd.read_csv(ROOT / "experiments/runs/20261124-coverage-2008-2009-holdout-v1/scores.csv")
    boot = pd.read_csv(ROOT / "experiments/runs/20261124-event-robustness-v1/bootstrap_intervals.csv")
    cov_all = pd.concat([cov_0809, cov_1014], ignore_index=True)
    cov_all.to_csv(OUT_DIR / "rq3_coverage_2008_2014_combined.csv", index=False)

    manifest = dict(
        date="2026-12-08",
        protocol="Unified 168-day WRA QC + post-missing-day exclusion for 82S580/72S200",
        best_IDW_p=best_p,
        best_OK_model=best_ok,
        best_TSWRT_orig=dict(lam=best_lam_orig, alpha=list(best_alpha_orig)),
        raw_test_days=raw_test_counts,
        qc_test_days=qc_test_counts,
        twi_note="Canonical 500-m block-mean DEM TWI (D8 depression-filled, 0.5-deg slope floor, 15 km DEM window as main project) unified across all 11 stations (82S580=7.7318, 72S200=5.8019; replacing Dataset.xlsx TWI1_2 values 8.3353 and 7.0513).",
    )
    with open(OUT_DIR / "manifest.json", "w", encoding="utf-8") as fp:
        json.dump(manifest, fp, ensure_ascii=False, indent=2)

    # Print concise verification tables
    print("=== MANIFEST ===")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    print("\n=== SUMMARY (Exp1/Exp4 R0-R3) ===")
    print(df_sum.to_string(index=False))
    print("\n=== WULU vs XIANGYANG vs LOW-ELEV CONTROLS (R0-R3, OK & AdaptiveDist & TSWRT_orig) ===")
    sub = df_st[(df_st["Station_Name"].isin(["霧鹿", "向陽(2)", "茶改東部分場", "東改班鳩分場"])) &
                (df_st["Method"].isin(["IDW", "OK", "TSWRT_orig", "AdaptiveDist"]))]
    print(sub[["Station_Name", "Version", "Method", "N", "RMSE", "MAE", "RB_pct", "KGE"]].to_string(index=False))
    print("\n=== EXP3 LAMBDA SENSITIVITY ===")
    print(df_lam[["Lambda", "Scope", "alpha_D", "alpha_H", "Source_RMSE", "Chagai_82S580_RMSE", "Banjiu_72S200_RMSE", "LowElev_Mean_RMSE"]].to_string(index=False))
    print("\n=== EXP5 STRATIFICATION (LowElev_InBasin & LowElev_OutBasin & Source) ===")
    print(df_strata[df_strata["Method"].isin(["IDW", "OK", "TSWRT_orig", "AdaptiveDist"])].to_string(index=False))
    print("\n=== BOOTSTRAP CONTRASTS AVAILABLE ===")
    print(boot["contrast"].unique())
    print(boot[boot["method"] == "adaptive_distance"][["network", "target", "contrast", "metric", "difference", "lower_95", "upper_95"]].to_string(index=False))


if __name__ == "__main__":
    main()
