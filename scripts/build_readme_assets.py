"""Generate tracked, publication-grade SVG charts and synthetic overlay PNGs for README.md.

Reads strictly from real project artifacts (artifacts/analysis_summary.json,
artifacts/s2_quantization/s2_quantization_report.json, synthetic fixtures).
Zero external dependencies beyond stdlib, numpy, and nibabel.
"""
# ruff: noqa: E501

from __future__ import annotations

import json
import math
import struct
import zlib
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "assets"


def save_png_rgb(path: Path, rgb: np.ndarray, scale: int = 1) -> None:
    if scale > 1:
        rgb = np.repeat(np.repeat(rgb, scale, axis=0), scale, axis=1)
    h, w, _ = rgb.shape
    raw = b"".join(b"\x00" + rgb[y].tobytes() for y in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(raw, 9))
        + chunk(b"IEND", b"")
    )
    path.write_bytes(png)


def overlay_rgb(
    img_2d: np.ndarray,
    mask_2d: np.ndarray | None,
    palette: dict[int, tuple[int, int, int]],
    alpha: float = 0.58,
) -> np.ndarray:
    lo, hi = float(np.min(img_2d)), float(np.max(img_2d))
    norm = (img_2d - lo) / max(hi - lo, 1e-6)
    gray = np.clip(norm * 255.0, 0, 255).astype(np.uint8)
    rgb = np.stack([gray, gray, gray], axis=-1).astype(np.float32)
    if mask_2d is not None:
        for cls_id, col in palette.items():
            if cls_id == 0:
                continue
            m = mask_2d == cls_id
            if np.any(m):
                for ch in range(3):
                    rgb[:, :, ch][m] = (1.0 - alpha) * rgb[:, :, ch][m] + alpha * col[ch]
    return np.clip(rgb, 0, 255).astype(np.uint8)


def inferno_like(norm: np.ndarray) -> np.ndarray:
    sx = np.array([0.0, 0.25, 0.5, 0.75, 1.0], dtype=np.float32)
    r = np.interp(norm, sx, [10, 90, 185, 240, 252])
    g = np.interp(norm, sx, [8, 20, 58, 130, 245])
    b = np.interp(norm, sx, [35, 110, 88, 30, 164])
    return np.clip(np.stack([r, g, b], axis=-1), 0, 255).astype(np.uint8)


def pad_to_square(rgb: np.ndarray, size: int = 256) -> np.ndarray:
    h, w, _ = rgb.shape
    canvas = np.full((size, size, 3), 15, dtype=np.uint8)
    scale = min(size / h, size / w)
    nh, nw = int(round(h * scale)), int(round(w * scale))
    ys = (np.arange(nh) * h / nh).astype(int)
    xs = (np.arange(nw) * w / nw).astype(int)
    resized = rgb[np.ix_(ys, xs)]
    y0, x0 = (size - nh) // 2, (size - nw) // 2
    canvas[y0 : y0 + nh, x0 : x0 + nw] = resized
    return canvas


def svg_card(w: int, h: int, title: str, subtitle: str, body: list[str]) -> str:
    return "\n".join(
        [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img">',
            "<defs>",
            '  <linearGradient id="hdrGrad" x1="0%" y1="0%" x2="100%" y2="0%">',
            '    <stop offset="0%" stop-color="#0f172a"/><stop offset="100%" stop-color="#1e293b"/>',
            "  </linearGradient>",
            "</defs>",
            f'<rect width="{w}" height="{h}" rx="10" fill="#ffffff" stroke="#cbd5e1" stroke-width="1"/>',
            f'<rect width="{w}" height="52" rx="10" fill="url(#hdrGrad)"/>',
            f'<rect y="42" width="{w}" height="10" fill="url(#hdrGrad)"/>',
            f'<text x="20" y="24" font-family="Segoe UI, Inter, Arial, sans-serif" font-size="14" font-weight="700" fill="#f8fafc">{title}</text>',
            f'<text x="20" y="42" font-family="Segoe UI, Inter, Arial, sans-serif" font-size="10.5" fill="#94a3b8">{subtitle}</text>',
            *body,
            "</svg>\n",
        ]
    )


def build_architecture_svg() -> None:
    w, h = 920, 290
    b = [
        # Top crates row
        '<text x="20" y="76" font-family="Segoe UI, Arial" font-size="10.5" font-weight="700" fill="#475569">8-CRATE WORKSPACE  ·  #![forbid(unsafe_code)]  ·  0 UNSAFE  ·  0 CLIPPY WARNINGS (-D warnings)</text>',
    ]
    crates = [
        ("medinfer-core", "types, ModelSpec, errors", "#8c1515", "#fdf2f2"),
        ("medinfer-io", "NIfTI-1.1, atomic write", "#1e3a8a", "#eff6ff"),
        ("medinfer-preproc", "MinMax01, ZScore, slice", "#1e3a8a", "#eff6ff"),
        ("medinfer-tiling", "MONAI windowing (E2=0.0)", "#1e3a8a", "#eff6ff"),
        ("medinfer-runtime", "ort 2.0-rc.15 (api-31)", "#0f172a", "#f1f5f9"),
        ("medinfer-postproc", "softmax, argmax, Dice", "#1e3a8a", "#eff6ff"),
        ("medinfer-bench", "StageTimer, JSONL", "#1e3a8a", "#eff6ff"),
        ("medinfer-cli", "5 subcommands", "#8c1515", "#fdf2f2"),
    ]
    cw, gap = 104, 7
    for i, (name, desc, stroke, fill) in enumerate(crates):
        x = 20 + i * (cw + gap)
        b.append(f'<rect x="{x}" y="86" width="{cw}" height="48" rx="6" fill="{fill}" stroke="{stroke}" stroke-width="1.3"/>')
        b.append(f'<text x="{x+cw/2}" y="106" text-anchor="middle" font-family="Consolas, monospace" font-size="9.5" font-weight="700" fill="{stroke}">{name}</text>')
        b.append(f'<text x="{x+cw/2}" y="122" text-anchor="middle" font-family="Segoe UI, Arial" font-size="8.2" fill="#475569">{desc}</text>')

    # DLL guard banner
    b.append('<rect x="20" y="148" width="880" height="32" rx="6" fill="#fef2f2" stroke="#b91c1c" stroke-width="1" stroke-dasharray="4,3"/>')
    b.append('<text x="460" y="168" text-anchor="middle" font-family="Segoe UI, Arial" font-size="10.5" fill="#7f1d1d"><tspan font-weight="700">Explicit DLL SHA-256 Guard:</tspan> blocks C:\\WINDOWS\\system32\\onnxruntime.dll (1.17) · verifies exact Python wheel onnxruntime 1.31.0 (7f6af4d2…) before ort::init_from</text>')

    # Bottom 10 canonical stages
    b.append('<text x="20" y="206" font-family="Segoe UI, Arial" font-size="10.5" font-weight="700" fill="#475569">10 CANONICAL PIPELINE STAGES (IDENTICAL SEMANTICS IN RUST &amp; PYTHON REFERENCE)</text>')
    stages = [
        ("S01", "Header", "NIfTI-1.1", "#0ea5e9"),
        ("S02", "Decode", "slope/inter", "#0284c7"),
        ("S03–04", "Normalize", "MinMax/Z", "#8b5cf6"),
        ("S05–06", "Tile 2D", "pad+clamp", "#eab308"),
        ("S07", "ORT CPU", "fp32 graph", "#0f172a"),
        ("S08", "Stitch", "avg/count", "#ca8a04"),
        ("S09", "Activate", "smx+argm", "#f97316"),
        ("S10", "Write", "atomic mv", "#16a34a"),
    ]
    sw, sgap = 98, 13.5
    for i, (code, label, sub, col) in enumerate(stages):
        x = 20 + i * (sw + sgap)
        b.append(f'<rect x="{x:.1f}" y="216" width="{sw}" height="52" rx="6" fill="#f8fafc" stroke="{col}" stroke-width="1.6"/>')
        b.append(f'<rect x="{x:.1f}" y="216" width="{sw}" height="16" rx="5" fill="{col}"/>')
        b.append(f'<text x="{x+sw/2:.1f}" y="227.5" text-anchor="middle" font-family="Segoe UI, Arial" font-size="9" font-weight="700" fill="#ffffff">{code}</text>')
        b.append(f'<text x="{x+sw/2:.1f}" y="246" text-anchor="middle" font-family="Segoe UI, Arial" font-size="10" font-weight="600" fill="#0f172a">{label}</text>')
        b.append(f'<text x="{x+sw/2:.1f}" y="259" text-anchor="middle" font-family="Segoe UI, Arial" font-size="8.5" fill="#64748b">{sub}</text>')
        if i < len(stages) - 1:
            ax = x + sw + 2
            b.append(f'<line x1="{ax:.1f}" y1="242" x2="{ax+9.5:.1f}" y2="242" stroke="#64748b" stroke-width="1.5"/>')
            b.append(f'<polygon points="{ax+9.5:.1f},238.5 {ax+9.5:.1f},245.5 {ax+13:.1f},242" fill="#64748b"/>')

    (OUT / "architecture.svg").write_text(
        svg_card(
            w,
            h,
            "MedInfer-RS System Architecture",
            "Modular zero-unsafe Rust workspace · Declarative ModelSpec · Verified identical ONNX Runtime 1.31.0 binary",
            b,
        ),
        encoding="utf-8",
    )


def build_forest_svg(summary: dict[str, Any]) -> None:
    e3p = summary["e3_binding"]["paired_ratio_rs_over_py"]
    pv = summary["e4_e5_e6_per_volume"]
    vols = [
        ("sa_192x224x6.nii.gz", "192x224x6"),
        ("sa_256x256x4.nii.gz", "256x256x4"),
        ("sa_320x280x4.nii.gz", "320x280x4"),
        ("sa_cine_256x256x4x4.nii.gz", "cine x4"),
        ("sa_cine_256x256x4x12.nii.gz", "cine x12"),
    ]
    items: list[tuple[str, float, float, float]] = [
        ("E3 binding (100k calls)", e3p["ratio"], e3p["ci_low"], e3p["ci_high"])
    ]
    for vf, vl in vols:
        for k, nm in [
            ("h2_ort_paired", f"H2 T_ort ({vl})"),
            ("h3_non_ort_paired", f"H3 non-ORT ({vl})"),
            ("h4_cold_wall_paired", f"H4 cold ({vl})"),
            ("h5_peak_rss_paired", f"H5 peak RSS ({vl})"),
        ]:
            x = pv[vf][k]
            items.append((nm, x["ratio"], x["ci_low"], x["ci_high"]))

    w, h = 900, 130 + len(items) * 23
    pl, pr, pt, pb = 220, 145, 80, 44
    pw = w - pl - pr
    xmin, xmax = 0.0, 1.15
    tx = lambda v: pl + (min(max(v, xmin), xmax) - xmin) / (xmax - xmin) * pw

    b = [
        f'<text x="{pl+pw/2}" y="70" text-anchor="middle" font-family="Segoe UI, Arial" font-size="10" fill="#64748b">← Rust faster / smaller   |   1.00 = parity   |   1.05 = non-inferiority margin</text>',
    ]
    for tick in [0.0, 0.25, 0.50, 0.75, 1.00, 1.05]:
        xx = tx(tick)
        col = "#dc2626" if tick == 1.05 else ("#0f172a" if tick == 1.00 else "#e2e8f0")
        dash = ' stroke-dasharray="3,3"' if tick in (1.00, 1.05) else ""
        b.append(f'<line x1="{xx:.1f}" y1="{pt}" x2="{xx:.1f}" y2="{h-pb}" stroke="{col}" stroke-width="1.1"{dash}/>')
        lbl_col = "#dc2626" if tick == 1.05 else "#475569"
        if tick != 1.05:
            b.append(f'<text x="{xx:.1f}" y="{h-pb+16}" text-anchor="middle" font-family="Segoe UI, Arial" font-size="9.5" fill="{lbl_col}">{tick:.2f}</text>')
    for i, (lbl, est, lo, hi) in enumerate(items):
        y = pt + 14 + i * 23
        if i % 2 == 0:
            b.append(f'<rect x="18" y="{y-10}" width="{w-36}" height="22" fill="#f8fafc" rx="2"/>')
        col = "#15803d" if hi <= 1.0 else ("#2563eb" if hi <= 1.05 else "#d97706")
        b.append(f'<text x="{pl-10}" y="{y+4}" text-anchor="end" font-family="Segoe UI, Arial" font-size="10" fill="#1e293b">{lbl}</text>')
        b.append(f'<line x1="{tx(lo):.1f}" y1="{y}" x2="{tx(hi):.1f}" y2="{y}" stroke="{col}" stroke-width="2.6"/>')
        b.append(f'<line x1="{tx(lo):.1f}" y1="{y-5}" x2="{tx(lo):.1f}" y2="{y+5}" stroke="{col}" stroke-width="2"/>')
        b.append(f'<line x1="{tx(hi):.1f}" y1="{y-5}" x2="{tx(hi):.1f}" y2="{y+5}" stroke="{col}" stroke-width="2"/>')
        b.append(f'<circle cx="{tx(est):.1f}" cy="{y}" r="4.2" fill="{col}"/>')
        b.append(f'<text x="{w-pr+10}" y="{y+4}" font-family="Consolas, monospace" font-size="9.2" fill="#334155">{est:.3f} [{lo:.3f}, {hi:.3f}]</text>')
    b.append(f'<rect x="20" y="{h-22}" width="10" height="10" rx="2" fill="#15803d"/><text x="35" y="{h-13}" font-family="Segoe UI, Arial" font-size="9.5" fill="#334155">CI upper ≤ 1.00 (faster/smaller)</text>')
    b.append(f'<rect x="235" y="{h-22}" width="10" height="10" rx="2" fill="#2563eb"/><text x="250" y="{h-13}" font-family="Segoe UI, Arial" font-size="9.5" fill="#334155">CI upper ≤ 1.05 (non-inferior)</text>')
    b.append(f'<rect x="440" y="{h-22}" width="10" height="10" rx="2" fill="#d97706"/><text x="455" y="{h-13}" font-family="Segoe UI, Arial" font-size="9.5" fill="#334155">Borderline (1.051 / 1.062)</text>')

    (OUT / "forest_paired_ci.svg").write_text(
        svg_card(
            w,
            h,
            "Paired ABBA-Block Ratio of Means (RS-ORT-B / PY-ORT)",
            "10,000 bootstrap resamples · n = 6 adjacent blocks per volume · Identical onnxruntime 1.31.0 DLL",
            b,
        ),
        encoding="utf-8",
    )


def build_e4_svg(summary: dict[str, Any]) -> None:
    pv = summary["e4_e5_e6_per_volume"]
    vols = [("sa_192x224x6.nii.gz", "192x224x6"), ("sa_256x256x4.nii.gz", "256x256x4"), ("sa_320x280x4.nii.gz", "320x280x4")]
    stages = [
        ("decode_us", "#0ea5e9", "Decode"),
        ("pre_us", "#8b5cf6", "Preprocess"),
        ("tile_us", "#eab308", "Tile / Stitch"),
        ("ort_us", "#0f172a", "ORT Kernel"),
        ("post_us", "#f97316", "Postprocess"),
        ("write_us", "#16a34a", "Atomic Write"),
    ]
    w, h = 900, 360
    pl, pr, pt, pb = 70, 30, 82, 82
    pw, ph = w - pl - pr, h - pt - pb
    totals = [sum(pv[v][sk].get(s, 0.0) for s, _, _ in stages) for v, _ in vols for sk in ("rs_stages_ms_median", "py_stages_ms_median")]
    vmax = max(totals, default=1.0) * 1.18
    b = [
        f'<line x1="{pl}" y1="{pt}" x2="{pl}" y2="{pt+ph}" stroke="#94a3b8"/>',
        f'<line x1="{pl}" y1="{pt+ph}" x2="{pl+pw}" y2="{pt+ph}" stroke="#94a3b8"/>',
    ]
    for tick in range(5):
        frac = tick / 4.0
        yv, yp = vmax * frac, pt + ph - frac * ph
        b.append(f'<line x1="{pl}" y1="{yp:.1f}" x2="{pl+pw}" y2="{yp:.1f}" stroke="#e2e8f0"/>')
        b.append(f'<text x="{pl-10}" y="{yp+4:.1f}" text-anchor="end" font-family="Segoe UI, Arial" font-size="10" fill="#475569">{yv:.0f}</text>')
    b.append(f'<text x="20" y="{pt+ph/2}" text-anchor="middle" transform="rotate(-90 20 {pt+ph/2})" font-family="Segoe UI, Arial" font-size="10.5" fill="#475569">Median time (ms)</text>')
    gw = pw / len(vols)
    bw = gw * 0.27
    for i, (vf, vl) in enumerate(vols):
        gx = pl + i * gw
        for j, (albl, skey) in enumerate([("RS-ORT-B", "rs_stages_ms_median"), ("PY-ORT", "py_stages_ms_median")]):
            x = gx + (0.16 if j == 0 else 0.54) * gw
            yc = pt + ph
            tot = 0.0
            for sname, col, _ in stages:
                val = pv[vf][skey].get(sname, 0.0)
                tot += val
                sh = (val / vmax) * ph
                if sh > 0.35:
                    b.append(f'<rect x="{x:.1f}" y="{yc-sh:.1f}" width="{bw:.1f}" height="{sh:.1f}" fill="{col}"/>')
                yc -= sh
            b.append(f'<text x="{x+bw/2:.1f}" y="{yc-5:.1f}" text-anchor="middle" font-family="Consolas, monospace" font-size="9.2" font-weight="700" fill="#0f172a">{tot:.1f} ms</text>')
            b.append(f'<text x="{x+bw/2:.1f}" y="{pt+ph+15}" text-anchor="middle" font-family="Segoe UI, Arial" font-size="9.5" fill="#334155">{albl}</text>')
        b.append(f'<text x="{gx+gw/2:.1f}" y="{pt+ph+32}" text-anchor="middle" font-family="Segoe UI, Arial" font-size="10.5" font-weight="700" fill="#0f172a">{vl}</text>')
    lx = 110
    for _, col, nm in stages:
        b.append(f'<rect x="{lx}" y="{h-30}" width="12" height="12" rx="2" fill="{col}"/>')
        b.append(f'<text x="{lx+17}" y="{h-20}" font-family="Segoe UI, Arial" font-size="10" fill="#1e293b">{nm}</text>')
        lx += 116
    (OUT / "e4_stage_decomposition.svg").write_text(
        svg_card(w, h, "E4 In-Process Stage Latency Decomposition", "Neural kernel (dark) dominates both arms; Rust reduces decode, tile, postprocess, and atomic write", b),
        encoding="utf-8",
    )


def build_e5_e6_dual_svg(summary: dict[str, Any]) -> None:
    pv = summary["e4_e5_e6_per_volume"]
    vols = [
        ("sa_192x224x6.nii.gz", "192x224"),
        ("sa_256x256x4.nii.gz", "256x256"),
        ("sa_320x280x4.nii.gz", "320x280"),
        ("sa_cine_256x256x4x4.nii.gz", "cine x4"),
        ("sa_cine_256x256x4x12.nii.gz", "cine x12"),
    ]
    w, h = 900, 350
    b: list[str] = []
    # Left panel: E5 Cold Start (log10)
    lpl, lpw, pt, ph = 62, 360, 86, 185
    b.append(f'<text x="{lpl+lpw/2}" y="72" text-anchor="middle" font-family="Segoe UI, Arial" font-size="11.5" font-weight="700" fill="#0f172a">E5: Cold Launch to Mask (ms, log scale)</text>')
    b.append(f'<line x1="{lpl}" y1="{pt}" x2="{lpl}" y2="{pt+ph}" stroke="#94a3b8"/>')
    b.append(f'<line x1="{lpl}" y1="{pt+ph}" x2="{lpl+lpw}" y2="{pt+ph}" stroke="#94a3b8"/>')
    lo_l, hi_l = math.log10(100), math.log10(10000)
    ty_l = lambda v: pt + ph - ((math.log10(max(v, 100)) - lo_l) / (hi_l - lo_l)) * ph
    for tk in [100, 300, 1000, 3000, 10000]:
        yy = ty_l(tk)
        b.append(f'<line x1="{lpl}" y1="{yy:.1f}" x2="{lpl+lpw}" y2="{yy:.1f}" stroke="#e2e8f0"/>')
        b.append(f'<text x="{lpl-7}" y="{yy+3.5:.1f}" text-anchor="end" font-family="Segoe UI, Arial" font-size="9" fill="#475569">{tk}</text>')
    gw = lpw / len(vols)
    bw = gw * 0.24
    for i, (vf, vl) in enumerate(vols):
        gx = lpl + i * gw
        for j, (val, col) in enumerate([
            (pv[vf]["rs_wall_ms"]["median"], "#2563eb"),
            (pv[vf]["py_wall_ms"]["median"], "#ea580c"),
            (pv[vf]["pt_wall_ms"]["median"] if pv[vf]["pt_wall_ms"]["n"] > 0 else 0, "#8c1515"),
        ]):
            if val <= 0:
                continue
            yy = ty_l(val)
            x = gx + 8 + j * (bw + 2)
            b.append(f'<rect x="{x:.1f}" y="{yy:.1f}" width="{bw:.1f}" height="{pt+ph-yy:.1f}" rx="2" fill="{col}"/>')
        b.append(f'<text x="{gx+gw/2:.1f}" y="{pt+ph+16}" text-anchor="middle" font-family="Segoe UI, Arial" font-size="9" fill="#334155">{vl}</text>')

    # Right panel: E6 Peak RSS (linear)
    rpl, rpw = 498, 370
    b.append(f'<text x="{rpl+rpw/2}" y="72" text-anchor="middle" font-family="Segoe UI, Arial" font-size="11.5" font-weight="700" fill="#0f172a">E6: Out-of-Process Peak Working Set (MiB)</text>')
    b.append(f'<line x1="{rpl}" y1="{pt}" x2="{rpl}" y2="{pt+ph}" stroke="#94a3b8"/>')
    b.append(f'<line x1="{rpl}" y1="{pt+ph}" x2="{rpl+rpw}" y2="{pt+ph}" stroke="#94a3b8"/>')
    vmax = 360.0
    ty_r = lambda v: pt + ph - (v / vmax) * ph
    for tk in [0, 90, 180, 270, 360]:
        yy = ty_r(tk)
        b.append(f'<line x1="{rpl}" y1="{yy:.1f}" x2="{rpl+rpw}" y2="{yy:.1f}" stroke="#e2e8f0"/>')
        b.append(f'<text x="{rpl-7}" y="{yy+3.5:.1f}" text-anchor="end" font-family="Segoe UI, Arial" font-size="9" fill="#475569">{tk}</text>')
    gw2 = rpw / len(vols)
    bw2 = gw2 * 0.24
    for i, (vf, vl) in enumerate(vols):
        gx = rpl + i * gw2
        for j, (val, col) in enumerate([
            (pv[vf]["rs_rss_mib"]["median"], "#2563eb"),
            (pv[vf]["py_rss_mib"]["median"], "#ea580c"),
            (pv[vf]["pt_rss_mib"]["median"] if pv[vf]["pt_rss_mib"]["n"] > 0 else 0, "#8c1515"),
        ]):
            if val <= 0:
                continue
            yy = ty_r(val)
            x = gx + 8 + j * (bw2 + 2)
            b.append(f'<rect x="{x:.1f}" y="{yy:.1f}" width="{bw2:.1f}" height="{pt+ph-yy:.1f}" rx="2" fill="{col}"/>')
            if j == 0:
                b.append(f'<text x="{x+bw2/2:.1f}" y="{yy-4:.1f}" text-anchor="middle" font-family="Segoe UI, Arial" font-size="7.8" fill="#1e40af">{val:.0f}</text>')
        b.append(f'<text x="{gx+gw2/2:.1f}" y="{pt+ph+16}" text-anchor="middle" font-family="Segoe UI, Arial" font-size="9" fill="#334155">{vl}</text>')

    # Shared legend
    lx = 260
    for nm, col in [("RS-ORT-B", "#2563eb"), ("PY-ORT", "#ea580c"), ("PY-TORCH (3D anchor)", "#8c1515")]:
        b.append(f'<rect x="{lx}" y="{h-30}" width="12" height="12" rx="2" fill="{col}"/>')
        b.append(f'<text x="{lx+17}" y="{h-20}" font-family="Segoe UI, Arial" font-size="10.5" fill="#0f172a">{nm}</text>')
        lx += 130

    (OUT / "e5_e6_cold_and_rss.svg").write_text(
        svg_card(w, h, "E5 Cold Start Latency & E6 Peak Working Set", "Win32 PeakWorkingSetSize on real interpreter (trampoline stub bypassed) · Streaming 4D RSS flat: 56.93 vs 56.90 MiB", b),
        encoding="utf-8",
    )


def build_e7_svg(summary: dict[str, Any]) -> None:
    rows = summary["e7_grid"]
    w, h = 900, 355
    pl, pr, pt, pb = 70, 35, 80, 82
    pw, ph = w - pl - pr, h - pt - pb
    max_t, max_y = 64, 65.0
    tx = lambda t: pl + (math.log2(max(t, 1)) / math.log2(max_t)) * pw
    ty = lambda y: pt + ph - (y / max_y) * ph
    b = [
        f'<line x1="{pl}" y1="{pt}" x2="{pl}" y2="{pt+ph}" stroke="#94a3b8"/>',
        f'<line x1="{pl}" y1="{pt+ph}" x2="{pl+pw}" y2="{pt+ph}" stroke="#94a3b8"/>',
        f'<line x1="{tx(16):.1f}" y1="{pt}" x2="{tx(16):.1f}" y2="{pt+ph}" stroke="#8c1515" stroke-width="1.2" stroke-dasharray="4,3"/>',
        f'<text x="{tx(16)+6:.1f}" y="{pt+12}" font-family="Segoe UI, Arial" font-size="9.5" font-weight="600" fill="#8c1515">16 logical threads (8C / 16T)</text>',
    ]
    for tk in [1, 2, 4, 8, 16, 32, 64]:
        b.append(f'<line x1="{tx(tk):.1f}" y1="{pt}" x2="{tx(tk):.1f}" y2="{pt+ph}" stroke="#f1f5f9"/>')
        b.append(f'<text x="{tx(tk):.1f}" y="{pt+ph+16}" text-anchor="middle" font-family="Segoe UI, Arial" font-size="10" fill="#475569">{tk}</text>')
    for yv in [0, 15, 30, 45, 60]:
        b.append(f'<line x1="{pl}" y1="{ty(yv):.1f}" x2="{pl+pw}" y2="{ty(yv):.1f}" stroke="#e2e8f0"/>')
        b.append(f'<text x="{pl-10}" y="{ty(yv)+4:.1f}" text-anchor="end" font-family="Segoe UI, Arial" font-size="10" fill="#475569">{yv}</text>')
    b.append(f'<text x="{pl+pw/2}" y="{pt+ph+34}" text-anchor="middle" font-family="Segoe UI, Arial" font-size="10.5" fill="#334155">Total threads (workers × intra_op_num_threads, log₂ scale)</text>')
    b.append(f'<text x="20" y="{pt+ph/2}" text-anchor="middle" transform="rotate(-90 20 {pt+ph/2})" font-family="Segoe UI, Arial" font-size="10.5" fill="#475569">Throughput (slices/s)</text>')

    def curve(arm: str, spin: int) -> list[tuple[int, float]]:
        pts: dict[int, float] = {}
        for r in rows:
            if r["arm"] == arm and int(r["spinning"]) == spin:
                tt = int(r["total_threads"])
                pts[tt] = max(pts.get(tt, 0.0), float(r["slices_per_sec"]))
        return sorted(pts.items())

    styles = [
        ("RS-ORT-B", 0, "#2563eb", "", "RS-ORT-B (spin=0, peak 55.15)"),
        ("RS-ORT-B", 1, "#2563eb", ' stroke-dasharray="6,4"', "RS-ORT-B (spin=1, -42.5% @ 64T)"),
        ("PY-ORT", 0, "#ea580c", "", "PY-ORT (spin=0, peak 27.59)"),
        ("PY-ORT", 1, "#ea580c", ' stroke-dasharray="6,4"', "PY-ORT (spin=1, -46.6% @ 64T)"),
    ]
    for arm, spin, col, dash, _ in styles:
        pts = curve(arm, spin)
        if pts:
            poly = " ".join(f"{tx(k):.1f},{ty(v):.1f}" for k, v in pts)
            b.append(f'<polyline fill="none" stroke="{col}" stroke-width="2.6"{dash} points="{poly}"/>')
            for k, v in pts:
                fill = col if spin == 0 else "#ffffff"
                b.append(f'<circle cx="{tx(k):.1f}" cy="{ty(v):.1f}" r="4" fill="{fill}" stroke="{col}" stroke-width="2"/>')

    # Annotate collapse arrow at 64T
    b.append(f'<line x1="{tx(64)-14:.1f}" y1="{ty(55.15):.1f}" x2="{tx(64)-14:.1f}" y2="{ty(31.73):.1f}" stroke="#b91c1c" stroke-width="1.5"/>')
    b.append(f'<text x="{tx(64)-20:.1f}" y="{ty(43.5):.1f}" text-anchor="end" font-family="Segoe UI, Arial" font-size="9.5" font-weight="700" fill="#b91c1c">-42.5%</text>')

    lx = 60
    for _, spin, col, dash, lbl in styles:
        b.append(f'<line x1="{lx}" y1="{h-22}" x2="{lx+22}" y2="{h-22}" stroke="{col}" stroke-width="2.5"{dash}/>')
        b.append(f'<text x="{lx+27}" y="{h-18}" font-family="Segoe UI, Arial" font-size="9.5" fill="#1e293b">{lbl}</text>')
        lx += 210

    (OUT / "e7_spinning_cliff.svg").write_text(
        svg_card(w, h, "E7 Concurrency Scaling & Thread-Spinning Cliff", "16 concurrent sa_320x280x4 cases (64 slices) · Disabling allow_spinning eliminates oversubscription collapse", b),
        encoding="utf-8",
    )


def build_s2_svg(s2: dict[str, Any]) -> None:
    cases = s2["cases"]
    w, h = 900, 325
    pt, ph = 86, 165
    b: list[str] = []
    # Left: ORT latency FP32 vs QUInt8
    lpl, lpw = 66, 360
    b.append(f'<text x="{lpl+lpw/2}" y="72" text-anchor="middle" font-family="Segoe UI, Arial" font-size="11.5" font-weight="700" fill="#0f172a">ORT Kernel Latency (ms — lower is faster)</text>')
    b.append(f'<line x1="{lpl}" y1="{pt}" x2="{lpl}" y2="{pt+ph}" stroke="#94a3b8"/>')
    b.append(f'<line x1="{lpl}" y1="{pt+ph}" x2="{lpl+lpw}" y2="{pt+ph}" stroke="#94a3b8"/>')
    vmax = max(c["int8_ort_ms_median"] for c in cases) * 1.18
    ty_l = lambda v: pt + ph - (v / vmax) * ph
    for tk in range(5):
        yv = vmax * tk / 4.0
        b.append(f'<line x1="{lpl}" y1="{ty_l(yv):.1f}" x2="{lpl+lpw}" y2="{ty_l(yv):.1f}" stroke="#e2e8f0"/>')
        b.append(f'<text x="{lpl-7}" y="{ty_l(yv)+3.5:.1f}" text-anchor="end" font-family="Segoe UI, Arial" font-size="9" fill="#475569">{yv:.0f}</text>')
    gw = lpw / len(cases)
    bw = gw * 0.30
    for i, c in enumerate(cases):
        gx = lpl + i * gw
        for j, (val, col) in enumerate([(c["fp32_ort_ms_median"], "#2563eb"), (c["int8_ort_ms_median"], "#8c1515")]):
            x = gx + 16 + j * (bw + 4)
            yy = ty_l(val)
            b.append(f'<rect x="{x:.1f}" y="{yy:.1f}" width="{bw:.1f}" height="{pt+ph-yy:.1f}" rx="2" fill="{col}"/>')
            b.append(f'<text x="{x+bw/2:.1f}" y="{yy-4:.1f}" text-anchor="middle" font-family="Segoe UI, Arial" font-size="8.5" fill="#1e293b">{val:.0f}</text>')
        lbl = c["volume"].replace(".nii.gz", "").replace("sa_", "")
        b.append(f'<text x="{gx+gw/2:.1f}" y="{pt+ph+16}" text-anchor="middle" font-family="Segoe UI, Arial" font-size="9.5" fill="#334155">{lbl}</text>')

    # Right: Per-class Dice vs FP32
    rpl, rpw = 500, 368
    b.append(f'<text x="{rpl+rpw/2}" y="72" text-anchor="middle" font-family="Segoe UI, Arial" font-size="11.5" font-weight="700" fill="#0f172a">Foreground Dice vs FP32 Mask</text>')
    b.append(f'<line x1="{rpl}" y1="{pt}" x2="{rpl}" y2="{pt+ph}" stroke="#94a3b8"/>')
    b.append(f'<line x1="{rpl}" y1="{pt+ph}" x2="{rpl+rpw}" y2="{pt+ph}" stroke="#94a3b8"/>')
    lo_d, hi_d = 0.95, 1.005
    ty_r = lambda v: pt + ph - ((v - lo_d) / (hi_d - lo_d)) * ph
    for tk in [0.95, 0.96, 0.97, 0.98, 0.99, 1.00]:
        b.append(f'<line x1="{rpl}" y1="{ty_r(tk):.1f}" x2="{rpl+rpw}" y2="{ty_r(tk):.1f}" stroke="#e2e8f0"/>')
        b.append(f'<text x="{rpl-7}" y="{ty_r(tk)+3.5:.1f}" text-anchor="end" font-family="Segoe UI, Arial" font-size="9" fill="#475569">{tk:.2f}</text>')
    gw2 = rpw / len(cases)
    bw2 = gw2 * 0.22
    for i, c in enumerate(cases):
        gx = rpl + i * gw2
        for j, (cid, col) in enumerate([("1", "#ef4444"), ("2", "#22c55e"), ("3", "#3b82f6")]):
            val = c["per_class_dice"][cid]
            x = gx + 14 + j * (bw2 + 3)
            yy = ty_r(val)
            b.append(f'<rect x="{x:.1f}" y="{yy:.1f}" width="{bw2:.1f}" height="{pt+ph-yy:.1f}" rx="2" fill="{col}"/>')
        lbl = c["volume"].replace(".nii.gz", "").replace("sa_", "")
        b.append(f'<text x="{gx+gw2/2:.1f}" y="{pt+ph+16}" text-anchor="middle" font-family="Segoe UI, Arial" font-size="9.5" fill="#334155">{lbl}</text>')

    b.append(f'<rect x="70" y="{h-26}" width="11" height="11" rx="2" fill="#2563eb"/><text x="86" y="{h-17}" font-family="Segoe UI, Arial" font-size="9.5" fill="#1e293b">FP32 (6.55 MB)</text>')
    b.append(f'<rect x="200" y="{h-26}" width="11" height="11" rx="2" fill="#8c1515"/><text x="216" y="{h-17}" font-family="Segoe UI, Arial" font-size="9.5" fill="#1e293b">QUInt8 dynamic (2.55 MB, 0.75–0.78× speed)</text>')
    b.append(f'<rect x="505" y="{h-26}" width="11" height="11" rx="2" fill="#ef4444"/><text x="521" y="{h-17}" font-family="Segoe UI, Arial" font-size="9.5" fill="#1e293b">LV pool</text>')
    b.append(f'<rect x="590" y="{h-26}" width="11" height="11" rx="2" fill="#22c55e"/><text x="606" y="{h-17}" font-family="Segoe UI, Arial" font-size="9.5" fill="#1e293b">Myocardium</text>')
    b.append(f'<rect x="690" y="{h-26}" width="11" height="11" rx="2" fill="#3b82f6"/><text x="706" y="{h-17}" font-family="Segoe UI, Arial" font-size="9.5" fill="#1e293b">RV pool</text>')

    (OUT / "s2_quantization_ablation.svg").write_text(
        svg_card(w, h, "S2 Dynamic QUInt8 Quantization Ablation (Negative Speed Finding)", "61% smaller artifact on disk, but +28–33% slower ORT latency and 451–1,381 flipped voxels/volume", b),
        encoding="utf-8",
    )


def build_composite_overlays_png() -> None:
    in_320 = np.asarray(nib.load(str(ROOT / "tests/fixtures/synthetic/sa_320x280x4.nii.gz")).dataobj, dtype=np.float32)[:, :, 1]
    rs_320 = np.asarray(nib.load(str(ROOT / "artifacts/parity/sa_320x280x4/rs_ort_mask.nii.gz")).dataobj, dtype=np.uint8)[:, :, 1]
    q8_320 = np.asarray(nib.load(str(ROOT / "artifacts/s2_quantization/sa_320x280x4/int8/mask.nii.gz")).dataobj, dtype=np.uint8)[:, :, 1]
    pal4 = {1: (239, 68, 68), 2: (34, 197, 94), 3: (59, 130, 246)}
    pal5 = {1: (239, 68, 68), 2: (34, 197, 94), 3: (59, 130, 246), 4: (168, 85, 247)}
    in_192 = np.asarray(nib.load(str(ROOT / "tests/fixtures/synthetic/sa_192x224x6.nii.gz")).dataobj, dtype=np.float32)[:, :, 2]
    rs_s1 = np.asarray(nib.load(str(ROOT / "artifacts/s1_generality/rs_basicunet_mask.nii.gz")).dataobj, dtype=np.uint8)[:, :, 2]
    c_pt = np.load(ROOT / "artifacts/parity/sa_constant_128x128x3/py_torch_stages/S07_logits_0.npy")
    c_rs = np.fromfile(ROOT / "artifacts/parity/sa_constant_128x128x3/rs_ort_stages/S07_logits_0.f32", dtype="<f4").reshape(c_pt.shape)
    hmap = np.max(np.abs(c_pt - c_rs)[0], axis=0)
    hnorm = np.clip((hmap - hmap.min()) / max(float(hmap.max() - hmap.min()), 1e-6), 0.0, 1.0)

    panels = [
        pad_to_square(overlay_rgb(in_320, None, pal4), 220),
        pad_to_square(overlay_rgb(in_320, rs_320, pal4), 220),
        pad_to_square(overlay_rgb(in_320, (rs_320 != q8_320).astype(np.uint8), {1: (250, 204, 21)}, alpha=0.88), 220),
        pad_to_square(overlay_rgb(in_192, rs_s1, pal5), 220),
        pad_to_square(inferno_like(hnorm), 220),
    ]
    gap = np.full((220, 8, 3), 255, dtype=np.uint8)
    strip = np.concatenate(
        [panels[0], gap, panels[1], gap, panels[2], gap, panels[3], gap, panels[4]], axis=1
    )
    save_png_rgb(OUT / "synthetic_overlays_panel.png", strip, scale=1)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    summary = json.loads((ROOT / "artifacts" / "analysis_summary.json").read_text(encoding="utf-8"))
    s2 = json.loads((ROOT / "artifacts" / "s2_quantization" / "s2_quantization_report.json").read_text(encoding="utf-8"))
    build_architecture_svg()
    build_forest_svg(summary)
    build_e4_svg(summary)
    build_e5_e6_dual_svg(summary)
    build_e7_svg(summary)
    build_s2_svg(s2)
    build_composite_overlays_png()
    print("Generated all tracked README visual assets in docs/assets/.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
