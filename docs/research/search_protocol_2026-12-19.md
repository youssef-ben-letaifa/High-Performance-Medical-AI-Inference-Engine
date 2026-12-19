# Research search protocol log (2026-12-19)

Date executed 2026-12-19. All queries were read-only HTTP GET calls via PowerShell `Invoke-RestMethod` / `Invoke-WebRequest` or `search_web` with User-Agent `MedInferRS-Research/0.1 (research verification)`.

## Registry and upstream metadata endpoints

- crates.io crate endpoints (`https://crates.io/api/v1/crates/<name>`) for `ort`, `ort-sys`, `nifti`, `ndarray`, `rayon`, `clap`, `serde`, `serde_json`, `thiserror`, `tracing`, `tracing-subscriber`, `criterion`, `sha2`, `medrs`, `ritk-core`, `brainiac`.
- crates.io version lists for `ort` (checking all `1.x` for `yanked=false` returned `0`), `ort-sys`, and `nifti`.
- PyPI JSON endpoints (`https://pypi.org/pypi/<name>/json`) for `onnxruntime`, `monai`, `monai-deploy-app-sdk`, `nibabel`, `numpy`, `torch`, `onnx`, `onnxscript`, `scipy`.
- GitHub API and raw content for `pykeio/ort` tags `v2.0.0-rc.12` through `v2.0.0-rc.15`, release notes, issue `#583`, `Enet4/nifti-rs` tags `v0.17.0` and `v0.18.0`, `Project-MONAI/MONAI` tag `1.6.2`, and `Project-MONAI/model-zoo` `hosting_storage_v1` release assets.
- Hugging Face API and raw files for `MONAI/ventricular_short_axis_3label` (`refs`, `docs/README.md`, `configs/metadata.json`, `configs/inference.json`, `LICENSE`, `0.3.4` vs `0.3.5` metadata).

## Bibliographic verification endpoints

- CrossRef API `https://api.crossref.org/works/10.1007/978-3-030-12029-0_40` (HTTP 200)
- CrossRef API `https://api.crossref.org/works/10.1145/2464157.2464160` (HTTP 200)
- OpenAlex API `https://api.openalex.org/works/https://doi.org/10.1007/978-3-030-12029-0_40` (HTTP 200)
- arXiv API `https://export.arxiv.org/api/query?id_list=2007.10899` (HTTP 200)
- Springer raw HTML check `https://link.springer.com/book/10.1007/978-3-030-12029-0` (HTTP 200, `11395` not present in raw HTML)
- Web searches for `11395 978-3-030-12029-0 Springer STACOM`, `ACM Artifact Review and Badging 1.1`, `Kalibera Jones 2007.10899`, and `site:onnxruntime.ai` session options.

## Prior-art API queries and counts

1. `https://crates.io/api/v1/crates?q=nifti%20onnx&per_page=10&sort=downloads` returned `meta.total=20`.
2. `https://crates.io/api/v1/crates?q=medical%20segmentation%20onnx&per_page=10&sort=downloads` returned `meta.total=22`.
3. `https://crates.io/api/v1/crates?q=monai&per_page=10&sort=downloads` returned `meta.total=8`.
4. `https://crates.io/api/v1/crates?q=cardiac%20mri&per_page=10&sort=downloads` returned `meta.total=0`.
5. `https://crates.io/api/v1/crates?q=dicom%20onnx&per_page=10&sort=downloads` returned `meta.total=20`.
6. `https://crates.io/api/v1/crates?q=nifti%20inference&per_page=10&sort=downloads` returned `meta.total=31`.
7. `https://crates.io/api/v1/crates?q=nifti&per_page=10&sort=downloads` returned `meta.total=163`.
8. `https://api.github.com/search/repositories?q=nifti%20onnx%20rust&per_page=8&sort=stars` returned `total_count=1` (`ArioMoniri/semikap`).
9. `https://api.github.com/search/repositories?q=monai%20rust&per_page=8&sort=stars` returned `total_count=1` (`liamchalcroft/med-rs`).
10. `https://api.github.com/search/repositories?q=medical%20segmentation%20onnx%20rust&per_page=8&sort=stars` returned `total_count=1` (`ArioMoniri/semikap`).
11. `https://api.github.com/search/repositories?q=cardiac%20mri%20rust&per_page=8&sort=stars` returned `total_count=0`.
12. `https://api.github.com/search/repositories?q=monai%20deploy%20app%20sdk&per_page=8&sort=stars` returned `total_count=1` (`Project-MONAI/monai-deploy-app-sdk`).
13. `https://export.arxiv.org/api/query?search_query=all:onnx+AND+all:nifti+AND+all:rust&max_results=8` returned `totalResults=0`.
14. `https://export.arxiv.org/api/query?search_query=all:rust+AND+all:monai&max_results=8` returned `totalResults=0`.
15. `https://export.arxiv.org/api/query?search_query=all:rust+AND+all:medical+AND+all:segmentation&max_results=8` returned `totalResults=0`.
16. `https://export.arxiv.org/api/query?search_query=all:onnx+AND+all:medical+AND+all:segmentation+AND+all:latency&max_results=8` returned `totalResults=0`.
17. `https://api.openalex.org/works?search=Rust%20ONNX%20NIfTI%20medical%20segmentation&per-page=5&sort=relevance_score:desc` returned `meta.count=0`.
18. `https://api.openalex.org/works?search=MONAI%20Deploy%20latency%20benchmark%20ONNX&per-page=5&sort=relevance_score:desc` returned `meta.count=0`.
19. `https://api.openalex.org/works?search=cardiac%20MRI%20segmentation%20Rust%20inference&per-page=5&sort=relevance_score:desc` returned `meta.count=0`.
