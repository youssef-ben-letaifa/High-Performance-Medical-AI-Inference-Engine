"""Statistical analysis and publication-grade SVG plots from raw benchmark JSONL logs.

Computes:
1. Unpaired Kalibera & Jones two-level hierarchical bootstrap 95% CIs (RS / PY).
2. Paired ABBA-block bootstrap 95% CIs (cancels CPU governor / thermal drift across blocks).
3. E3 binding, E4 stage decomposition + Amdahl bounds, E5 cold start, E6 RSS & 4D flatness,
   E7 concurrency scaling (up to 64 total threads, real Python RSS), and E9 graph-opt ablation.
4. Pure-SVG plots under artifacts/plots/.
"""

from __future__ import annotations

import json
import math
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "results" / "raw"
OUT_JSON = ROOT / "artifacts" / "analysis_summary.json"
PLOT_DIR = ROOT / "artifacts" / "plots"

BOOTSTRAP_RESAMPLES = 10_000
RNG_SEED = 20261219


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def median_iqr(vals: list[float]) -> dict[str, float]:
    if not vals:
        return {"n": 0, "median": 0.0, "q25": 0.0, "q75": 0.0, "iqr": 0.0, "mean": 0.0}
    arr = np.asarray(vals, dtype=np.float64)
    q25, med, q75 = np.percentile(arr, [25, 50, 75])
    return {
        "n": int(arr.size),
        "median": float(med),
        "q25": float(q25),
        "q75": float(q75),
        "iqr": float(q75 - q25),
        "mean": float(np.mean(arr)),
    }


def hierarchical_ratio_ci(
    rs_by_session: dict[int, list[float]],
    py_by_session: dict[int, list[float]],
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = RNG_SEED,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    rs_sessions = [np.asarray(v, dtype=np.float64) for _, v in sorted(rs_by_session.items()) if v]
    py_sessions = [np.asarray(v, dtype=np.float64) for _, v in sorted(py_by_session.items()) if v]
    if not rs_sessions or not py_sessions:
        return {"ratio": None, "ci_low": None, "ci_high": None, "n_resamples": 0}
    rs_means = np.empty(n_resamples, dtype=np.float64)
    py_means = np.empty(n_resamples, dtype=np.float64)
    n_rs_s, n_py_s = len(rs_sessions), len(py_sessions)
    for b in range(n_resamples):
        s_idx_rs = rng.integers(0, n_rs_s, size=n_rs_s)
        rs_means[b] = sum(
            float(np.mean(rs_sessions[int(i)][rng.integers(0, rs_sessions[int(i)].size, size=rs_sessions[int(i)].size)]))
            for i in s_idx_rs
        ) / n_rs_s
        s_idx_py = rng.integers(0, n_py_s, size=n_py_s)
        py_means[b] = sum(
            float(np.mean(py_sessions[int(i)][rng.integers(0, py_sessions[int(i)].size, size=py_sessions[int(i)].size)]))
            for i in s_idx_py
        ) / n_py_s
    ratios = rs_means / np.where(py_means == 0.0, np.nan, py_means)
    ratios = ratios[np.isfinite(ratios)]
    point = float(np.mean([np.mean(s) for s in rs_sessions]) / np.mean([np.mean(s) for s in py_sessions]))
    lo, hi = np.percentile(ratios, [2.5, 97.5])
    return {"ratio": point, "ci_low": float(lo), "ci_high": float(hi), "n_resamples": int(ratios.size)}


def paired_block_ratio_ci(
    rows: list[dict[str, Any]],
    metric_fn: Any,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = RNG_SEED,
) -> dict[str, Any]:
    """Pair RS-ORT-B and PY-ORT within each (session, exec) ABBA block before bootstrapping."""
    blocks: dict[tuple[int, int], dict[str, list[float]]] = defaultdict(lambda: {"RS-ORT-B": [], "PY-ORT": []})
    for r in rows:
        if r["arm"] in ("RS-ORT-B", "PY-ORT"):
            blocks[(int(r["session"]), int(r["exec"]))][r["arm"]].append(float(metric_fn(r)))
    block_ratios: list[float] = []
    for key in sorted(blocks):
        rs_v = blocks[key]["RS-ORT-B"]
        py_v = blocks[key]["PY-ORT"]
        if rs_v and py_v and statistics.fmean(py_v) > 0:
            block_ratios.append(statistics.fmean(rs_v) / statistics.fmean(py_v))
    if not block_ratios:
        return {"ratio": None, "ci_low": None, "ci_high": None, "n_blocks": 0}
    arr = np.asarray(block_ratios, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_resamples, arr.size))
    boot = np.mean(arr[idx], axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {
        "ratio": float(np.mean(arr)),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "n_blocks": int(arr.size),
        "block_ratios": [float(x) for x in block_ratios],
    }


def svg_wrap(w: int, h: int, title: str, subtitle: str, body: list[str]) -> str:
    return "\n".join(
        [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
            '<rect width="100%" height="100%" fill="#ffffff" rx="6"/>',
            f'<text x="{w/2}" y="26" text-anchor="middle" font-family="Segoe UI, Arial" font-size="14" font-weight="700" fill="#0f172a">{title}</text>',
            f'<text x="{w/2}" y="43" text-anchor="middle" font-family="Segoe UI, Arial" font-size="10.5" fill="#64748b">{subtitle}</text>',
            *body,
            "</svg>\n",
        ]
    )


def write_bar_svg(path: Path, title: str, subtitle: str, labels: list[str], rs_vals: list[float], py_vals: list[float], unit: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    w, h = 760, 340
    pl, pr, pt, pb = 72, 28, 62, 72
    pw, ph = w - pl - pr, h - pt - pb
    vmax = max(max(rs_vals, default=1.0), max(py_vals, default=1.0), 1e-6) * 1.18
    n = max(len(labels), 1)
    gw, bw = pw / n, (pw / n) * 0.32
    b = [
        f'<line x1="{pl}" y1="{pt}" x2="{pl}" y2="{pt+ph}" stroke="#94a3b8"/>',
        f'<line x1="{pl}" y1="{pt+ph}" x2="{pl+pw}" y2="{pt+ph}" stroke="#94a3b8"/>',
    ]
    for tick in range(5):
        frac = tick / 4.0
        yv, yp = vmax * frac, pt + ph - frac * ph
        b.append(f'<line x1="{pl}" y1="{yp:.1f}" x2="{pl+pw}" y2="{yp:.1f}" stroke="#e2e8f0"/>')
        b.append(f'<text x="{pl-8}" y="{yp+4:.1f}" text-anchor="end" font-family="Segoe UI, Arial" font-size="10" fill="#475569">{yv:.0f}</text>')
    for i, lbl in enumerate(labels):
        gx = pl + i * gw
        hr, hp = (rs_vals[i] / vmax) * ph, (py_vals[i] / vmax) * ph
        xr, xp = gx + gw * 0.14, gx + gw * 0.50
        b.append(f'<rect x="{xr:.1f}" y="{pt+ph-hr:.1f}" width="{bw:.1f}" height="{hr:.1f}" rx="2" fill="#2563eb"/>')
        b.append(f'<text x="{xr+bw/2:.1f}" y="{pt+ph-hr-4:.1f}" text-anchor="middle" font-family="Segoe UI, Arial" font-size="9" fill="#1e40af">{rs_vals[i]:.0f}</text>')
        b.append(f'<rect x="{xp:.1f}" y="{pt+ph-hp:.1f}" width="{bw:.1f}" height="{hp:.1f}" rx="2" fill="#ea580c"/>')
        b.append(f'<text x="{xp+bw/2:.1f}" y="{pt+ph-hp-4:.1f}" text-anchor="middle" font-family="Segoe UI, Arial" font-size="9" fill="#9a3412">{py_vals[i]:.0f}</text>')
        b.append(f'<text x="{gx+gw/2:.1f}" y="{pt+ph+16}" text-anchor="middle" font-family="Segoe UI, Arial" font-size="10" fill="#334155">{lbl}</text>')
    b += [
        f'<rect x="{pl}" y="{h-28}" width="12" height="12" rx="2" fill="#2563eb"/>',
        f'<text x="{pl+17}" y="{h-18}" font-family="Segoe UI, Arial" font-size="11" fill="#0f172a">RS-ORT-B ({unit})</text>',
        f'<rect x="{pl+160}" y="{h-28}" width="12" height="12" rx="2" fill="#ea580c"/>',
        f'<text x="{pl+177}" y="{h-18}" font-family="Segoe UI, Arial" font-size="11" fill="#0f172a">PY-ORT ({unit})</text>',
    ]
    path.write_text(svg_wrap(w, h, title, subtitle, b), encoding="utf-8")


def write_forest_svg(path: Path, items: list[tuple[str, float, float, float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    w, h = 760, 120 + len(items) * 28
    pl, pr, pt, pb = 250, 36, 62, 46
    pw = w - pl - pr
    xmin, xmax = 0.0, 1.25
    tx = lambda v: pl + (min(max(v, xmin), xmax) - xmin) / (xmax - xmin) * pw
    b = [
        f'<line x1="{tx(1.0):.1f}" y1="{pt}" x2="{tx(1.0):.1f}" y2="{h-pb}" stroke="#0f172a" stroke-dasharray="4,3"/>',
        f'<line x1="{tx(1.05):.1f}" y1="{pt}" x2="{tx(1.05):.1f}" y2="{h-pb}" stroke="#dc2626" stroke-dasharray="2,3"/>',
        f'<text x="{tx(1.0):.1f}" y="{pt-6}" text-anchor="middle" font-family="Segoe UI, Arial" font-size="9.5" fill="#0f172a">1.00</text>',
        f'<text x="{tx(1.05)+18:.1f}" y="{pt-6}" text-anchor="start" font-family="Segoe UI, Arial" font-size="9.5" fill="#dc2626">1.05 margin</text>',
    ]
    for tick in [0.0, 0.25, 0.5, 0.75, 1.0, 1.25]:
        xx = tx(tick)
        b.append(f'<line x1="{xx:.1f}" y1="{pt}" x2="{xx:.1f}" y2="{h-pb}" stroke="#e2e8f0"/>')
        b.append(f'<text x="{xx:.1f}" y="{h-pb+16}" text-anchor="middle" font-family="Segoe UI, Arial" font-size="9.5" fill="#475569">{tick:.2f}</text>')
    for i, (label, est, lo, hi) in enumerate(items):
        y = pt + 18 + i * 28
        color = "#16a34a" if hi <= 1.0 else ("#2563eb" if hi <= 1.05 else "#d97706")
        b.append(f'<text x="{pl-10}" y="{y+4}" text-anchor="end" font-family="Segoe UI, Arial" font-size="10" fill="#1e293b">{label}</text>')
        b.append(f'<line x1="{tx(lo):.1f}" y1="{y}" x2="{tx(hi):.1f}" y2="{y}" stroke="{color}" stroke-width="2.5"/>')
        b.append(f'<line x1="{tx(lo):.1f}" y1="{y-5}" x2="{tx(lo):.1f}" y2="{y+5}" stroke="{color}" stroke-width="2"/>')
        b.append(f'<line x1="{tx(hi):.1f}" y1="{y-5}" x2="{tx(hi):.1f}" y2="{y+5}" stroke="{color}" stroke-width="2"/>')
        b.append(f'<circle cx="{tx(est):.1f}" cy="{y}" r="4.5" fill="{color}"/>')
        b.append(f'<text x="{w-pr-2}" y="{y+4}" text-anchor="end" font-family="Segoe UI, Arial" font-size="8.8" fill="#475569">{est:.3f} [{lo:.3f},{hi:.3f}]</text>')
    path.write_text(
        svg_wrap(w, h, "Paired ABBA-Block Bootstrap Ratio of Means (RS-ORT-B / PY-ORT)", "Lower is faster/smaller for Rust; 95% CI, 10,000 resamples", b),
        encoding="utf-8",
    )


def write_e4_stacked_svg(path: Path, per_vol: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    vols = [v for v in ["sa_192x224x6.nii.gz", "sa_256x256x4.nii.gz", "sa_320x280x4.nii.gz"] if v in per_vol]
    if not vols:
        return
    stage_colors = [
        ("decode_us", "#0ea5e9", "Decode"),
        ("pre_us", "#8b5cf6", "Pre"),
        ("tile_us", "#eab308", "Tile"),
        ("ort_us", "#1e293b", "ORT kernel"),
        ("post_us", "#f97316", "Post"),
        ("write_us", "#10b981", "Write"),
    ]
    w, h = 760, 340
    pl, pr, pt, pb = 72, 28, 62, 82
    pw, ph = w - pl - pr, h - pt - pb
    totals = []
    for v in vols:
        for key in ("rs_stages_ms_median", "py_stages_ms_median"):
            totals.append(sum(per_vol[v][key].get(s, 0.0) for s, _, _ in stage_colors))
    vmax = max(totals, default=1.0) * 1.15
    b = [
        f'<line x1="{pl}" y1="{pt}" x2="{pl}" y2="{pt+ph}" stroke="#94a3b8"/>',
        f'<line x1="{pl}" y1="{pt+ph}" x2="{pl+pw}" y2="{pt+ph}" stroke="#94a3b8"/>',
    ]
    for tick in range(5):
        frac = tick / 4.0
        yv, yp = vmax * frac, pt + ph - frac * ph
        b.append(f'<line x1="{pl}" y1="{yp:.1f}" x2="{pl+pw}" y2="{yp:.1f}" stroke="#e2e8f0"/>')
        b.append(f'<text x="{pl-8}" y="{yp+4:.1f}" text-anchor="end" font-family="Segoe UI, Arial" font-size="10" fill="#475569">{yv:.0f}</text>')
    gw = pw / len(vols)
    bw = gw * 0.28
    for i, v in enumerate(vols):
        gx = pl + i * gw
        for j, (arm_lbl, skey) in enumerate([("RS", "rs_stages_ms_median"), ("PY", "py_stages_ms_median")]):
            x = gx + (0.16 if j == 0 else 0.52) * gw
            y_cur = pt + ph
            for sname, col, _ in stage_colors:
                val = per_vol[v][skey].get(sname, 0.0)
                sh = (val / vmax) * ph
                if sh > 0.3:
                    b.append(f'<rect x="{x:.1f}" y="{y_cur-sh:.1f}" width="{bw:.1f}" height="{sh:.1f}" fill="{col}"/>')
                y_cur -= sh
            b.append(f'<text x="{x+bw/2:.1f}" y="{pt+ph+14}" text-anchor="middle" font-family="Segoe UI, Arial" font-size="9.5" fill="#334155">{arm_lbl}</text>')
        lbl = v.replace(".nii.gz", "").replace("sa_", "")
        b.append(f'<text x="{gx+gw/2:.1f}" y="{pt+ph+30}" text-anchor="middle" font-family="Segoe UI, Arial" font-size="10" font-weight="600" fill="#0f172a">{lbl}</text>')
    lx = pl
    for _, col, name in stage_colors:
        b.append(f'<rect x="{lx}" y="{h-30}" width="11" height="11" rx="2" fill="{col}"/>')
        b.append(f'<text x="{lx+15}" y="{h-20}" font-family="Segoe UI, Arial" font-size="10" fill="#0f172a">{name}</text>')
        lx += 96
    path.write_text(svg_wrap(w, h, "E4 In-Process Stage Latency Decomposition (Median ms)", "ORT kernel dominates; Rust wins non-ORT stages", b), encoding="utf-8")


def write_e7_curve_svg(path: Path, e7_rows: list[dict[str, Any]]) -> None:
    if not e7_rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    w, h = 760, 340
    pl, pr, pt, pb = 72, 32, 62, 72
    pw, ph = w - pl - pr, h - pt - pb
    max_t = max(int(r.get("total_threads", r["workers"] * r["intra_threads"])) for r in e7_rows)
    max_y = max(float(r["slices_per_sec"]) for r in e7_rows) * 1.15
    tx = lambda t: pl + (math.log2(max(t, 1)) / max(math.log2(max_t), 1)) * pw
    ty = lambda y: pt + ph - (y / max_y) * ph
    b = [
        f'<line x1="{pl}" y1="{pt}" x2="{pl}" y2="{pt+ph}" stroke="#94a3b8"/>',
        f'<line x1="{pl}" y1="{pt+ph}" x2="{pl+pw}" y2="{pt+ph}" stroke="#94a3b8"/>',
        f'<line x1="{tx(16):.1f}" y1="{pt}" x2="{tx(16):.1f}" y2="{pt+ph}" stroke="#64748b" stroke-dasharray="4,3"/>',
        f'<text x="{tx(16):.1f}" y="{pt-6}" text-anchor="middle" font-family="Segoe UI, Arial" font-size="9.5" fill="#475569">16 logical threads</text>',
    ]
    for tick in [1, 2, 4, 8, 16, 32, 64]:
        if tick <= max_t:
            b.append(f'<text x="{tx(tick):.1f}" y="{pt+ph+16}" text-anchor="middle" font-family="Segoe UI, Arial" font-size="10" fill="#475569">{tick}</text>')
    for tick in range(5):
        frac = tick / 4.0
        yv = max_y * frac
        b.append(f'<line x1="{pl}" y1="{ty(yv):.1f}" x2="{pl+pw}" y2="{ty(yv):.1f}" stroke="#e2e8f0"/>')
        b.append(f'<text x="{pl-8}" y="{ty(yv)+4:.1f}" text-anchor="end" font-family="Segoe UI, Arial" font-size="10" fill="#475569">{yv:.0f}</text>')
    # Best throughput per (arm, total_threads)
    series = [("RS-ORT-B", "#2563eb"), ("PY-ORT", "#ea580c")]
    for arm, col in series:
        best_by_t: dict[int, float] = {}
        for r in e7_rows:
            if r["arm"] == arm:
                tt = int(r.get("total_threads", r["workers"] * r["intra_threads"]))
                best_by_t[tt] = max(best_by_t.get(tt, 0.0), float(r["slices_per_sec"]))
        pts = sorted(best_by_t.items())
        if pts:
            poly = " ".join(f"{tx(k):.1f},{ty(v):.1f}" for k, v in pts)
            b.append(f'<polyline fill="none" stroke="{col}" stroke-width="2.5" points="{poly}"/>')
            for k, v in pts:
                b.append(f'<circle cx="{tx(k):.1f}" cy="{ty(v):.1f}" r="4" fill="{col}"/>')
    b += [
        f'<text x="{pl+pw/2}" y="{pt+ph+34}" text-anchor="middle" font-family="Segoe UI, Arial" font-size="10.5" fill="#334155">Total threads (workers x intra_op_threads, log2 scale)</text>',
        f'<rect x="{pl}" y="{h-26}" width="12" height="12" rx="2" fill="#2563eb"/>',
        f'<text x="{pl+17}" y="{h-16}" font-family="Segoe UI, Arial" font-size="11" fill="#0f172a">RS-ORT-B (best slices/s)</text>',
        f'<rect x="{pl+190}" y="{h-26}" width="12" height="12" rx="2" fill="#ea580c"/>',
        f'<text x="{pl+207}" y="{h-16}" font-family="Segoe UI, Arial" font-size="11" fill="#0f172a">PY-ORT (best slices/s)</text>',
    ]
    path.write_text(svg_wrap(w, h, "E7 Concurrency Scaling and Oversubscription (sa_320x280x4)", "8 physical cores / 16 logical threads; 16 concurrent cases", b), encoding="utf-8")


def main() -> int:
    e3_rows = [r for r in load_jsonl(RAW_DIR / "e3_binding.jsonl") if r.get("returncode") == 0]
    e4_rows = [r for r in load_jsonl(RAW_DIR / "e4_e5_e6_pipeline.jsonl") if r.get("returncode") == 0]
    e7_rows = [r for r in load_jsonl(RAW_DIR / "e7_scaling.jsonl") if r.get("failures", 0) == 0]
    e9_rows = [r for r in load_jsonl(RAW_DIR / "e9_graph_opt.jsonl") if r.get("returncode") == 0]
    env_meta_path = RAW_DIR / "env_metadata.json"
    env_meta = json.loads(env_meta_path.read_text(encoding="utf-8")) if env_meta_path.exists() else {}

    # E3
    e3_rs: dict[int, list[float]] = defaultdict(list)
    e3_py: dict[int, list[float]] = defaultdict(list)
    for r in e3_rows:
        (e3_rs if r["arm"] == "RS-ORT-B" else e3_py)[int(r["session"])].append(float(r["mean_us_per_call"]))
    e3_paired = paired_block_ratio_ci(e3_rows, lambda r: r["mean_us_per_call"])
    e3_summary = {
        "rs_ort_b": median_iqr([x for v in e3_rs.values() for x in v]),
        "py_ort": median_iqr([x for v in e3_py.values() for x in v]),
        "ratio_rs_over_py": hierarchical_ratio_ci(e3_rs, e3_py),
        "paired_ratio_rs_over_py": e3_paired,
    }

    # E4/E5/E6
    per_volume: dict[str, Any] = {}
    forest_items: list[tuple[str, float, float, float]] = [
        ("E3 binding (100k calls)", e3_paired["ratio"], e3_paired["ci_low"], e3_paired["ci_high"])
    ] if e3_paired["ratio"] is not None else []
    volumes = sorted({r["volume"] for r in e4_rows})
    for vol in volumes:
        v_rows = [r for r in e4_rows if r["volume"] == vol]
        rs_rows = [r for r in v_rows if r["arm"] == "RS-ORT-B"]
        py_rows = [r for r in v_rows if r["arm"] == "PY-ORT"]
        pt_rows = [r for r in v_rows if r["arm"] == "PY-TORCH"]

        def group_metric(rows: list[dict[str, Any]], fn: Any) -> dict[int, list[float]]:
            d: dict[int, list[float]] = defaultdict(list)
            for r in rows:
                d[int(r["session"])].append(float(fn(r)))
            return d

        ort_fn = lambda r: r["timings"]["ort_us"] / 1000.0
        non_ort_fn = lambda r: (
            r["timings"]["read_us"] + r["timings"]["decode_us"] + r["timings"]["pre_us"]
            + r["timings"]["tile_us"] + r["timings"]["post_us"] + r["timings"]["write_us"]
        ) / 1000.0
        wall_fn = lambda r: r["wall_us"] / 1000.0
        rss_fn = lambda r: r["peak_ws_bytes"] / (1024 * 1024)

        p_ort = paired_block_ratio_ci(v_rows, ort_fn)
        p_non = paired_block_ratio_ci(v_rows, non_ort_fn)
        p_wall = paired_block_ratio_ci(v_rows, wall_fn)
        p_rss = paired_block_ratio_ci(v_rows, rss_fn)

        short = vol.replace(".nii.gz", "").replace("sa_", "")
        if p_ort["ratio"] is not None:
            forest_items.append((f"H2 T_ort ({short})", p_ort["ratio"], p_ort["ci_low"], p_ort["ci_high"]))
        if p_non["ratio"] is not None:
            forest_items.append((f"H3 non-ORT ({short})", p_non["ratio"], p_non["ci_low"], p_non["ci_high"]))
        if p_wall["ratio"] is not None:
            forest_items.append((f"H4 cold wall ({short})", p_wall["ratio"], p_wall["ci_low"], p_wall["ci_high"]))
        if p_rss["ratio"] is not None:
            forest_items.append((f"H5 peak RSS ({short})", p_rss["ratio"], p_rss["ci_low"], p_rss["ci_high"]))

        stages = ["read_us", "decode_us", "pre_us", "tile_us", "ort_us", "post_us", "write_us", "total_us"]
        rs_stages = {k: statistics.median([r["timings"][k] / 1000.0 for r in rs_rows]) for k in stages} if rs_rows else {}
        py_stages = {k: statistics.median([r["timings"][k] / 1000.0 for r in py_rows]) for k in stages} if py_rows else {}
        ort_share = py_stages["ort_us"] / max(sum(py_stages[k] for k in stages[:-1]), 1e-9) if py_stages else 0.0

        per_volume[vol] = {
            "rs_stages_ms_median": rs_stages,
            "py_stages_ms_median": py_stages,
            "py_ort_fraction_of_pipeline": float(ort_share),
            "amdahl_upper_bound_if_non_ort_free": float(1.0 / max(ort_share, 1e-9)) if ort_share > 0 else math.inf,
            "h2_ort_ratio": hierarchical_ratio_ci(group_metric(rs_rows, ort_fn), group_metric(py_rows, ort_fn)),
            "h2_ort_paired": p_ort,
            "h3_non_ort_ratio": hierarchical_ratio_ci(group_metric(rs_rows, non_ort_fn), group_metric(py_rows, non_ort_fn)),
            "h3_non_ort_paired": p_non,
            "h4_cold_wall_ratio": hierarchical_ratio_ci(group_metric(rs_rows, wall_fn), group_metric(py_rows, wall_fn)),
            "h4_cold_wall_paired": p_wall,
            "h5_peak_rss_ratio": hierarchical_ratio_ci(group_metric(rs_rows, rss_fn), group_metric(py_rows, rss_fn)),
            "h5_peak_rss_paired": p_rss,
            "rs_wall_ms": median_iqr([wall_fn(r) for r in rs_rows]),
            "py_wall_ms": median_iqr([wall_fn(r) for r in py_rows]),
            "pt_wall_ms": median_iqr([wall_fn(r) for r in pt_rows]),
            "rs_rss_mib": median_iqr([rss_fn(r) for r in rs_rows]),
            "py_rss_mib": median_iqr([rss_fn(r) for r in py_rows]),
            "pt_rss_mib": median_iqr([rss_fn(r) for r in pt_rows]),
        }

    # E9 graph-opt ablation
    e9_summary: dict[str, Any] = {}
    for lvl in ["disable", "basic", "extended", "all"]:
        sub = [r for r in e9_rows if r["graph_opt"] == lvl]
        if sub:
            e9_summary[lvl] = {
                "RS-ORT-B_ort_ms": median_iqr([r["timings"]["ort_us"] / 1000.0 for r in sub if r["arm"] == "RS-ORT-B"]),
                "PY-ORT_ort_ms": median_iqr([r["timings"]["ort_us"] / 1000.0 for r in sub if r["arm"] == "PY-ORT"]),
            }

    # E7 best cells
    e7_best: dict[str, Any] = {}
    for arm in ["RS-ORT-B", "PY-ORT"]:
        sub = [r for r in e7_rows if r["arm"] == arm]
        if sub:
            e7_best[arm] = max(sub, key=lambda r: float(r["slices_per_sec"]))

    # Plots
    if per_volume:
        vlabels = [v.replace(".nii.gz", "").replace("sa_", "") for v in volumes]
        write_bar_svg(
            PLOT_DIR / "e5_cold_wall_ms.svg",
            "E5 Cold Process Launch to Output Mask (Median ms)",
            "Fresh process per launch; ABBA interleaved across 2 sessions",
            vlabels,
            [per_volume[v]["rs_wall_ms"]["median"] for v in volumes],
            [per_volume[v]["py_wall_ms"]["median"] for v in volumes],
            "ms",
        )
        write_bar_svg(
            PLOT_DIR / "e6_peak_rss_mib.svg",
            "E6 Out-of-Process Peak Working Set (Median MiB)",
            "Win32 PeakWorkingSetSize on real interpreter (no trampoline stub)",
            vlabels,
            [per_volume[v]["rs_rss_mib"]["median"] for v in volumes],
            [per_volume[v]["py_rss_mib"]["median"] for v in volumes],
            "MiB",
        )
        write_e4_stacked_svg(PLOT_DIR / "e4_stage_decomposition.svg", per_volume)
    if forest_items:
        write_forest_svg(PLOT_DIR / "h_forest_plot.svg", forest_items)
    if e7_rows:
        write_e7_curve_svg(PLOT_DIR / "e7_scaling_curve.svg", e7_rows)

    summary = {
        "env_metadata": env_meta,
        "e3_binding": e3_summary,
        "e4_e5_e6_per_volume": per_volume,
        "e7_grid": e7_rows,
        "e7_best": e7_best,
        "e9_graph_opt": e9_summary,
        "real_cohort_acdc": "NOT RUN (no external dataset provided in data/)",
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_JSON} and SVG plots in {PLOT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
