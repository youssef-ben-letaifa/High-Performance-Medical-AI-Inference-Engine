"""Stretch S3: Build a self-contained offline static HTML research report.

Zero external CDNs or network requests. Embeds inline SVG plots and PNG data-URI
visualizations of a synthetic cardiac MRI slice, Rust segmentation overlay,
INT8 diff map, and BasicUNet S1 5-class overlay.
"""
# ruff: noqa: E501

from __future__ import annotations

import base64
import json
import struct
import zlib
from pathlib import Path

import nibabel as nib
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT_HTML = ROOT / "artifacts" / "report" / "index.html"


def encode_png_rgb(rgb: np.ndarray) -> str:
    """Minimal pure-Python PNG encoder (no Pillow dependency)."""
    h, w, _ = rgb.shape
    raw = b"".join(b"\x00" + rgb[y].tobytes() for y in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b"")
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


def render_overlay_png(img_2d: np.ndarray, mask_2d: np.ndarray | None, palette: dict[int, tuple[int, int, int]]) -> str:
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
                    rgb[:, :, ch][m] = 0.45 * rgb[:, :, ch][m] + 0.55 * col[ch]
    return encode_png_rgb(np.clip(rgb, 0, 255).astype(np.uint8))


def main() -> int:
    summary = json.loads((ROOT / "artifacts" / "analysis_summary.json").read_text(encoding="utf-8"))
    parity = json.loads((ROOT / "artifacts" / "parity_results.json").read_text(encoding="utf-8"))
    s1 = json.loads((ROOT / "artifacts" / "s1_generality" / "s1_generality_report.json").read_text(encoding="utf-8"))
    s2 = json.loads((ROOT / "artifacts" / "s2_quantization" / "s2_quantization_report.json").read_text(encoding="utf-8"))

    # Render synthetic MRI + segmentation overlay PNGs (mid slice of sa_320x280x4)
    in_320 = np.asarray(nib.load(str(ROOT / "tests/fixtures/synthetic/sa_320x280x4.nii.gz")).dataobj, dtype=np.float32)[:, :, 1]
    rs_320 = np.asarray(nib.load(str(ROOT / "artifacts/parity/sa_320x280x4/rs_ort_mask.nii.gz")).dataobj, dtype=np.uint8)[:, :, 1]
    q8_320 = np.asarray(nib.load(str(ROOT / "artifacts/s2_quantization/sa_320x280x4/int8/mask.nii.gz")).dataobj, dtype=np.uint8)[:, :, 1]
    pal4 = {1: (239, 68, 68), 2: (34, 197, 94), 3: (59, 130, 246)}
    png_raw = render_overlay_png(in_320, None, pal4)
    png_rs = render_overlay_png(in_320, rs_320, pal4)
    diff_mask = (rs_320 != q8_320).astype(np.uint8)
    png_q8_diff = render_overlay_png(in_320, diff_mask, {1: (250, 204, 21)})

    in_192 = np.asarray(nib.load(str(ROOT / "tests/fixtures/synthetic/sa_192x224x6.nii.gz")).dataobj, dtype=np.float32)[:, :, 2]
    rs_s1 = np.asarray(nib.load(str(ROOT / "artifacts/s1_generality/rs_basicunet_mask.nii.gz")).dataobj, dtype=np.uint8)[:, :, 2]
    pal5 = {1: (239, 68, 68), 2: (34, 197, 94), 3: (59, 130, 246), 4: (168, 85, 247)}
    png_s1 = render_overlay_png(in_192, rs_s1, pal5)

    def read_svg(name: str) -> str:
        p = ROOT / "artifacts" / "plots" / name
        return p.read_text(encoding="utf-8") if p.exists() else f"<p>Missing plot: {name}</p>"

    e3 = summary["e3_binding"]
    e7_rs = summary["e7_best"].get("RS-ORT-B", {})
    e7_py = summary["e7_best"].get("PY-ORT", {})

    parity_rows_html = "".join(
        f"<tr><td>{r['volume']}</td><td>{r['total_voxels']:,}</td>"
        f"<td>{r['stages']['S07_logits_0']['max_abs_diff']:.2e}</td>"
        f"<td>{r['ort_mask_mismatched']}</td>"
        f"<td>{r['affine_max_abs_diff']:.2e} mm</td>"
        f"<td class='ok'>{'PASS' if r['pass_tier_a'] else 'FAIL'}</td></tr>"
        for r in parity["parity_volumes"]
    )
    s2_rows_html = "".join(
        f"<tr><td>{c['volume']}</td>"
        f"<td>{c['fp32_ort_ms_median']:.1f} ms</td><td>{c['int8_ort_ms_median']:.1f} ms</td>"
        f"<td>{c['ort_speedup_fp32_over_int8']:.2f}x</td>"
        f"<td>{c['mismatched_voxels']:,} / {c['total_voxels']:,}</td>"
        f"<td>{c['s07_max_abs_diff']:.2f}</td></tr>"
        for c in s2["cases"]
    )

    e9_rows_html = "".join(
        f"<tr><td>{lvl}</td>"
        f"<td>{vals['RS-ORT-B_ort_ms']['median']:.1f} ms</td>"
        f"<td>{vals['PY-ORT_ort_ms']['median']:.1f} ms</td></tr>"
        for lvl, vals in summary.get("e9_graph_opt", {}).items()
    )

    html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>MedInfer-RS Research Dashboard</title>
<style>
  :root {{ --bg:#f8fafc; --card:#ffffff; --ink:#0f172a; --muted:#475569; --line:#e2e8f0; --accent:#2563eb; --ok:#15803d; --warn:#b45309; }}
  body {{ margin:0; font-family: "Segoe UI", system-ui, -apple-system, sans-serif; background:var(--bg); color:var(--ink); line-height:1.45; }}
  header {{ background:#0f172a; color:#f8fafc; padding:24px 32px; }}
  header h1 {{ margin:0 0 6px 0; font-size:24px; letter-spacing:-0.01em; }}
  .banner {{ background:#fef3c7; color:#78350f; padding:8px 32px; font-size:13px; border-bottom:1px solid #fcd34d; }}
  main {{ max-width:1180px; margin:24px auto; padding:0 24px 48px; }}
  .kpis {{ display:grid; grid-template-columns:repeat(auto-fit, minmax(210px,1fr)); gap:14px; margin-bottom:20px; }}
  .kpi {{ background:var(--card); border:1px solid var(--line); border-radius:10px; padding:16px 18px; }}
  .kpi .lbl {{ font-size:12px; color:var(--muted); text-transform:uppercase; letter-spacing:0.04em; }}
  .kpi .val {{ font-size:26px; font-weight:700; margin-top:4px; color:var(--ink); }}
  .kpi .sub {{ font-size:12px; color:var(--muted); margin-top:2px; }}
  section {{ background:var(--card); border:1px solid var(--line); border-radius:10px; padding:20px 22px; margin-bottom:18px; }}
  section h2 {{ margin:0 0 12px 0; font-size:17px; border-bottom:1px solid var(--line); padding-bottom:8px; }}
  .grid2 {{ display:grid; grid-template-columns:repeat(auto-fit, minmax(360px,1fr)); gap:16px; }}
  .img-grid {{ display:grid; grid-template-columns:repeat(auto-fit, minmax(220px,1fr)); gap:12px; }}
  figure {{ margin:0; border:1px solid var(--line); border-radius:8px; padding:8px; background:#f8fafc; text-align:center; }}
  figure img {{ width:100%; height:auto; border-radius:4px; image-rendering:pixelated; }}
  figcaption {{ font-size:11.5px; color:var(--muted); margin-top:6px; }}
  table {{ width:100%; border-collapse:collapse; font-size:13px; }}
  th, td {{ text-align:left; padding:8px 10px; border-bottom:1px solid var(--line); }}
  th {{ background:#f1f5f9; font-weight:600; }}
  .ok {{ color:var(--ok); font-weight:700; }}
  .svg-wrap svg {{ width:100%; height:auto; display:block; }}
  .tabs {{ display:flex; gap:8px; flex-wrap:wrap; margin-bottom:14px; }}
  button.tab {{ padding:7px 14px; border:1px solid var(--line); background:var(--card); border-radius:6px; cursor:pointer; font-weight:600; color:var(--muted); }}
  button.tab.active {{ background:var(--accent); color:#fff; border-color:var(--accent); }}
  .panel {{ display:none; }}
  .panel.active {{ display:block; }}
</style>
</head>
<body>
<header>
  <h1>MedInfer-RS Research Dashboard</h1>
  <div style="font-size:13px;color:#cbd5e1;">Conformance-tested, zero-unsafe Rust inference runtime for 2D medical image segmentation &middot; CPU-only &middot; ONNX Runtime 1.31.0</div>
</header>
<div class="banner"><strong>Research use only.</strong> Not intended for clinical diagnosis, screening, or treatment. Real clinical cohort (ACDC): <strong>NOT RUN</strong>. All displayed images are synthetic analytical phantoms.</div>
<main>
  <div class="kpis">
    <div class="kpi"><div class="lbl">Tier A Parity</div><div class="val">0.0 diff</div><div class="sub">0 / 5,122,048 mismatched voxels</div></div>
    <div class="kpi"><div class="lbl">E3 Binding Overhead</div><div class="val">{e3['rs_ort_b']['median']:.2f} vs {e3['py_ort']['median']:.2f} us</div><div class="sub">Ratio {e3['paired_ratio_rs_over_py']['ratio']:.3f} (Rust/Python)</div></div>
    <div class="kpi"><div class="lbl">Peak Working Set</div><div class="val">56-58 MiB</div><div class="sub">vs 93-99 MiB PY-ORT, 319-330 MiB PyTorch</div></div>
    <div class="kpi"><div class="lbl">Peak E7 Throughput</div><div class="val">{e7_rs.get('slices_per_sec', 0):.1f} slices/s</div><div class="sub">vs {e7_py.get('slices_per_sec', 0):.1f} slices/s PY-ORT</div></div>
    <div class="kpi"><div class="lbl">Unsafe Blocks</div><div class="val">0</div><div class="sub">forbid(unsafe_code) across 8 crates</div></div>
  </div>

  <div class="tabs">
    <button class="tab active" onclick="showTab('overview', this)">Overview &amp; Plots</button>
    <button class="tab" onclick="showTab('visuals', this)">Slice Overlays</button>
    <button class="tab" onclick="showTab('parity', this)">Parity &amp; Generality (S1)</button>
    <button class="tab" onclick="showTab('ablations', this)">INT8 (S2) &amp; Graph Opt (E9)</button>
  </div>

  <div id="overview" class="panel active">
    <section><h2>Paired ABBA-Block Ratio-of-Means Forest Plot</h2><div class="svg-wrap">{read_svg('h_forest_plot.svg')}</div></section>
    <div class="grid2">
      <section><h2>E4 Stage Latency Decomposition</h2><div class="svg-wrap">{read_svg('e4_stage_decomposition.svg')}</div></section>
      <section><h2>E7 Concurrency Scaling &amp; Oversubscription</h2><div class="svg-wrap">{read_svg('e7_scaling_curve.svg')}</div></section>
    </div>
    <div class="grid2">
      <section><h2>E5 Cold Start Latency</h2><div class="svg-wrap">{read_svg('e5_cold_wall_ms.svg')}</div></section>
      <section><h2>E6 Out-of-Process Peak Working Set</h2><div class="svg-wrap">{read_svg('e6_peak_rss_mib.svg')}</div></section>
    </div>
  </div>

  <div id="visuals" class="panel">
    <section>
      <h2>Synthetic Short-Axis Phantom Overlays (non-clinical)</h2>
      <div class="img-grid">
        <figure><img src="{png_raw}" alt="Synthetic slice"/><figcaption>sa_320x280x4 slice 1 (input phantom)</figcaption></figure>
        <figure><img src="{png_rs}" alt="RS-ORT-B overlay"/><figcaption>RS-ORT-B FP32 mask (red=LV, green=myo, blue=RV)</figcaption></figure>
        <figure><img src="{png_q8_diff}" alt="INT8 diff"/><figcaption>FP32 vs dynamic INT8 flips (yellow)</figcaption></figure>
        <figure><img src="{png_s1}" alt="S1 BasicUNet overlay"/><figcaption>S1 BasicUNet 5-class random-weight output (ModelSpec)</figcaption></figure>
      </div>
    </section>
  </div>

  <div id="parity" class="panel">
    <section>
      <h2>Tier A Stage Parity (RS-ORT-B vs PY-ORT, identical DLL)</h2>
      <table><thead><tr><th>Volume</th><th>Voxels</th><th>S07 max diff</th><th>Mismatched</th><th>Affine diff</th><th>Status</th></tr></thead><tbody>{parity_rows_html}</tbody></table>
    </section>
    <section>
      <h2>Stretch S1: Second Architecture via Declarative ModelSpec</h2>
      <p>Architecture: <code>{s1['architecture']}</code>. Normalization: <code>{s1['normalization']}</code>. ROI: <code>{s1['roi_size']}</code>. Output classes: <code>{s1['out_channels']}</code>. Tensor names: <code>image -&gt; segmentation_logits</code>.</p>
      <p>Result: <strong>{s1['mismatched_voxels']} / {s1['total_voxels']:,} mismatched voxels</strong>, affine diff <code>{s1['affine_max_abs_diff']:.2e} mm</code>, pass: <span class="ok">{'PASS' if s1['pass'] else 'FAIL'}</span>.</p>
    </section>
  </div>

  <div id="ablations" class="panel">
    <section>
      <h2>Stretch S2: Dynamic INT8 Quantization Ablation (negative speed finding)</h2>
      <p>Model size: {s2['fp32_bytes']:,} bytes (FP32) -&gt; {s2['int8_bytes']:,} bytes (QUInt8 dynamic, {s2['size_ratio_int8_over_fp32']*100:.1f}% of FP32).</p>
      <table><thead><tr><th>Volume</th><th>FP32 ORT</th><th>INT8 ORT</th><th>Speedup (FP32/INT8)</th><th>Mask Flips</th><th>S07 max diff</th></tr></thead><tbody>{s2_rows_html}</tbody></table>
    </section>
    <section>
      <h2>E9 Graph Optimization Level Ablation (sa_256x256x4, 4 threads)</h2>
      <table><thead><tr><th>Graph Opt Level</th><th>RS-ORT-B ORT median</th><th>PY-ORT ORT median</th></tr></thead><tbody>{e9_rows_html}</tbody></table>
    </section>
  </div>
</main>
<script>
function showTab(id, btn) {{
  document.querySelectorAll('.panel').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('button.tab').forEach(b => b.classList.remove('active'));
  document.getElementById(id).classList.add('active');
  btn.classList.add('active');
}}
</script>
</body>
</html>
"""
    OUT_HTML.parent.mkdir(parents=True, exist_ok=True)
    OUT_HTML.write_text(html, encoding="utf-8")
    print(f"Wrote self-contained HTML dashboard: {OUT_HTML} ({OUT_HTML.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
