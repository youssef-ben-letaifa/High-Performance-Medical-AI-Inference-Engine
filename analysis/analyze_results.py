"""Statistical analysis of raw benchmark JSONL logs (Kalibera & Jones hierarchical bootstrap).

Reads ONLY from results/raw/*.jsonl and writes artifacts/analysis_summary.json plus pure-SVG plots
under artifacts/plots/. Never fabricates missing data.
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
    """Kalibera & Jones two-level hierarchical bootstrap CI for ratio of means (RS / PY)."""
    rng = np.random.default_rng(seed)
    rs_sessions = [np.asarray(v, dtype=np.float64) for _, v in sorted(rs_by_session.items()) if v]
    py_sessions = [np.asarray(v, dtype=np.float64) for _, v in sorted(py_by_session.items()) if v]
    if not rs_sessions or not py_sessions:
        return {"ratio": None, "ci_low": None, "ci_high": None, "n_resamples": 0}

    rs_means = np.empty(n_resamples, dtype=np.float64)
    py_means = np.empty(n_resamples, dtype=np.float64)
    n_rs_s = len(rs_sessions)
    n_py_s = len(py_sessions)
    for b in range(n_resamples):
        s_idx_rs = rng.integers(0, n_rs_s, size=n_rs_s)
        vals_rs: list[float] = []
        for idx in s_idx_rs:
            arr = rs_sessions[int(idx)]
            vals_rs.append(float(np.mean(arr[rng.integers(0, arr.size, size=arr.size)])))
        rs_means[b] = sum(vals_rs) / n_rs_s

        s_idx_py = rng.integers(0, n_py_s, size=n_py_s)
        vals_py: list[float] = []
        for idx in s_idx_py:
            arr = py_sessions[int(idx)]
            vals_py.append(float(np.mean(arr[rng.integers(0, arr.size, size=arr.size)])))
        py_means[b] = sum(vals_py) / n_py_s

    ratios = rs_means / np.where(py_means == 0.0, np.nan, py_means)
    ratios = ratios[np.isfinite(ratios)]
    point = float(
        np.mean([np.mean(s) for s in rs_sessions]) / np.mean([np.mean(s) for s in py_sessions])
    )
    lo, hi = np.percentile(ratios, [2.5, 97.5])
    return {
        "ratio": point,
        "ci_low": float(lo),
        "ci_high": float(hi),
        "n_resamples": int(ratios.size),
    }


def write_bar_svg(path: Path, title: str, labels: list[str], rs_vals: list[float], py_vals: list[float], unit: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    w, h = 760, 320
    pad_l, pad_r, pad_t, pad_b = 70, 30, 50, 75
    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b
    vmax = max(max(rs_vals, default=1.0), max(py_vals, default=1.0), 1e-6) * 1.15
    n = max(len(labels), 1)
    grp_w = plot_w / n
    bar_w = grp_w * 0.32
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{w/2}" y="26" text-anchor="middle" font-family="Segoe UI, Arial" font-size="14" font-weight="600" fill="#111827">{title}</text>',
        f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t+plot_h}" stroke="#9ca3af"/>',
        f'<line x1="{pad_l}" y1="{pad_t+plot_h}" x2="{pad_l+plot_w}" y2="{pad_t+plot_h}" stroke="#9ca3af"/>',
    ]
    for tick in range(5):
        frac = tick / 4.0
        yv = vmax * frac
        yp = pad_t + plot_h - frac * plot_h
        lines.append(f'<line x1="{pad_l}" y1="{yp:.1f}" x2="{pad_l+plot_w}" y2="{yp:.1f}" stroke="#e5e7eb"/>')
        lines.append(f'<text x="{pad_l-8}" y="{yp+4:.1f}" text-anchor="end" font-family="Segoe UI, Arial" font-size="10" fill="#4b5563">{yv:.1f}</text>')
    for i, lbl in enumerate(labels):
        gx = pad_l + i * grp_w
        h_rs = (rs_vals[i] / vmax) * plot_h
        h_py = (py_vals[i] / vmax) * plot_h
        xr = gx + grp_w * 0.14
        xp = gx + grp_w * 0.50
        lines.append(f'<rect x="{xr:.1f}" y="{pad_t+plot_h-h_rs:.1f}" width="{bar_w:.1f}" height="{h_rs:.1f}" fill="#2563eb"/>')
        lines.append(f'<rect x="{xp:.1f}" y="{pad_t+plot_h-h_py:.1f}" width="{bar_w:.1f}" height="{h_py:.1f}" fill="#ea580c"/>')
        lines.append(f'<text x="{gx+grp_w/2:.1f}" y="{pad_t+plot_h+16}" text-anchor="middle" font-family="Segoe UI, Arial" font-size="10" fill="#374151">{lbl}</text>')
    lines.append(f'<rect x="{pad_l}" y="{h-28}" width="12" height="12" fill="#2563eb"/>')
    lines.append(f'<text x="{pad_l+17}" y="{h-18}" font-family="Segoe UI, Arial" font-size="11" fill="#111827">RS-ORT-B ({unit})</text>')
    lines.append(f'<rect x="{pad_l+150}" y="{h-28}" width="12" height="12" fill="#ea580c"/>')
    lines.append(f'<text x="{pad_l+167}" y="{h-18}" font-family="Segoe UI, Arial" font-size="11" fill="#111827">PY-ORT ({unit})</text>')
    lines.append("</svg>")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    e3_rows = [r for r in load_jsonl(RAW_DIR / "e3_binding.jsonl") if r.get("returncode") == 0]
    e4_rows = [r for r in load_jsonl(RAW_DIR / "e4_e5_e6_pipeline.jsonl") if r.get("returncode") == 0]
    e7_rows = [r for r in load_jsonl(RAW_DIR / "e7_scaling.jsonl") if r.get("failures", 0) == 0]
    env_meta_path = RAW_DIR / "env_metadata.json"
    env_meta = json.loads(env_meta_path.read_text(encoding="utf-8")) if env_meta_path.exists() else {}

    # E3 analysis
    e3_rs: dict[int, list[float]] = defaultdict(list)
    e3_py: dict[int, list[float]] = defaultdict(list)
    for r in e3_rows:
        (e3_rs if r["arm"] == "RS-ORT-B" else e3_py)[int(r["session"])].append(float(r["mean_us_per_call"]))
    e3_summary = {
        "rs_ort_b": median_iqr([x for v in e3_rs.values() for x in v]),
        "py_ort": median_iqr([x for v in e3_py.values() for x in v]),
        "ratio_rs_over_py": hierarchical_ratio_ci(e3_rs, e3_py),
    }

    # E4/E5/E6 analysis per volume
    per_volume: dict[str, Any] = {}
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

        rs_ort = group_metric(rs_rows, lambda r: r["timings"]["ort_us"] / 1000.0)
        py_ort = group_metric(py_rows, lambda r: r["timings"]["ort_us"] / 1000.0)
        non_ort_fn = lambda r: (
            r["timings"]["read_us"]
            + r["timings"]["decode_us"]
            + r["timings"]["pre_us"]
            + r["timings"]["tile_us"]
            + r["timings"]["post_us"]
            + r["timings"]["write_us"]
        ) / 1000.0
        rs_non = group_metric(rs_rows, non_ort_fn)
        py_non = group_metric(py_rows, non_ort_fn)
        rs_wall = group_metric(rs_rows, lambda r: r["wall_us"] / 1000.0)
        py_wall = group_metric(py_rows, lambda r: r["wall_us"] / 1000.0)
        rs_rss = group_metric(rs_rows, lambda r: r["peak_ws_bytes"] / (1024 * 1024))
        py_rss = group_metric(py_rows, lambda r: r["peak_ws_bytes"] / (1024 * 1024))
        pt_wall = [r["wall_us"] / 1000.0 for r in pt_rows]
        pt_rss = [r["peak_ws_bytes"] / (1024 * 1024) for r in pt_rows]

        # Per-stage medians (ms)
        stages = ["read_us", "decode_us", "pre_us", "tile_us", "ort_us", "post_us", "write_us", "total_us"]
        rs_stages = {k: statistics.median([r["timings"][k] / 1000.0 for r in rs_rows]) for k in stages} if rs_rows else {}
        py_stages = {k: statistics.median([r["timings"][k] / 1000.0 for r in py_rows]) for k in stages} if py_rows else {}
        ort_share = (
            py_stages["ort_us"] / max(sum(py_stages[k] for k in stages[:-1]), 1e-9) if py_stages else 0.0
        )
        amdahl_max_speedup = 1.0 / max(ort_share, 1e-9) if ort_share > 0 else math.inf

        per_volume[vol] = {
            "rs_stages_ms_median": rs_stages,
            "py_stages_ms_median": py_stages,
            "py_ort_fraction_of_pipeline": float(ort_share),
            "amdahl_upper_bound_if_non_ort_free": float(amdahl_max_speedup),
            "h2_ort_ratio": hierarchical_ratio_ci(rs_ort, py_ort),
            "h3_non_ort_ratio": hierarchical_ratio_ci(rs_non, py_non),
            "h4_cold_wall_ratio": hierarchical_ratio_ci(rs_wall, py_wall),
            "h5_peak_rss_ratio": hierarchical_ratio_ci(rs_rss, py_rss),
            "rs_wall_ms": median_iqr([x for v in rs_wall.values() for x in v]),
            "py_wall_ms": median_iqr([x for v in py_wall.values() for x in v]),
            "pt_wall_ms": median_iqr(pt_wall),
            "rs_rss_mib": median_iqr([x for v in rs_rss.values() for x in v]),
            "py_rss_mib": median_iqr([x for v in py_rss.values() for x in v]),
            "pt_rss_mib": median_iqr(pt_rss),
        }

    # Plots
    if per_volume:
        vlabels = [v.replace(".nii.gz", "").replace("sa_", "") for v in volumes]
        write_bar_svg(
            PLOT_DIR / "e5_cold_wall_ms.svg",
            "E5 Cold Process Launch to Output Mask (Median ms)",
            vlabels,
            [per_volume[v]["rs_wall_ms"]["median"] for v in volumes],
            [per_volume[v]["py_wall_ms"]["median"] for v in volumes],
            "ms",
        )
        write_bar_svg(
            PLOT_DIR / "e6_peak_rss_mib.svg",
            "E6 Out-of-Process Peak Working Set (Median MiB)",
            vlabels,
            [per_volume[v]["rs_rss_mib"]["median"] for v in volumes],
            [per_volume[v]["py_rss_mib"]["median"] for v in volumes],
            "MiB",
        )

    # E7 best cells
    e7_best: dict[str, Any] = {}
    for arm in ["RS-ORT-B", "PY-ORT"]:
        sub = [r for r in e7_rows if r["arm"] == arm]
        if sub:
            best = max(sub, key=lambda r: float(r["slices_per_sec"]))
            e7_best[arm] = best

    summary = {
        "env_metadata": env_meta,
        "e3_binding": e3_summary,
        "e4_e5_e6_per_volume": per_volume,
        "e7_grid": e7_rows,
        "e7_best": e7_best,
        "real_cohort_acdc": "NOT RUN (no external dataset provided in data/)",
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_JSON} and SVG plots in {PLOT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
