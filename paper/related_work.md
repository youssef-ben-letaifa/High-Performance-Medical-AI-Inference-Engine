# Related work

Draft section prepared on 2026-12-19 from the verified sources in `docs/RESEARCH_AND_SOURCE_REVIEW.md` and the logged search protocol in `docs/RELATED_WORK_MATRIX.md`.

## Cardiac segmentation model and Python deployment ecosystems

The target network in this work is the MONAI `ventricular_short_axis_3label` bundle (tag `0.3.5` on Hugging Face), which implements 2D short-axis cardiac MRI segmentation of left-ventricle blood pool, myocardium, and right-ventricle blood pool. Its architecture and training scheme follow Kerfoot et al. (2019), presented at STACOM 2018 (DOI `10.1007/978-3-030-12029-0_40`, pages 371-380). The bundle configuration specifies a `SliceInferer` operating on `256 x 256` 2D patches along `spatial_dim=2`, with library defaults supplied by MONAI `SlidingWindowInferer` (`overlap=0.25`, `mode="constant"`, `padding_mode="constant"`, `cval=0`), followed by `Activationsd(softmax=true)`, `Invertd(nearest_interp=false, to_tensor=true)`, `AsDiscreted(argmax=true)`, and `SaveImaged`.

In Python production settings, Project MONAI provides the MONAI Deploy App SDK (`4.0.0` on PyPI) for packaging healthcare imaging workflows into directed acyclic graphs with orientation and spacing transforms, and MONAI Label for interactive annotation loops. Neither framework targets a CPU-only Rust inference runtime or isolates cross-language ONNX Runtime binding overhead against a matched Python reference.

## Rust medical imaging and inference crates

Within the Rust ecosystem, `nifti` (`0.18.0`) provides pure-Rust NIfTI-1.1 parsing and `ndarray`-backed writing, while `med-rs` / `medrs` (`0.3.0`) focuses on fast NIfTI I/O, crop-first patch reads, and spatial preprocessing transforms for Python training frameworks (MONAI, PyTorch, and JAX). `ritk` (`ritk-core` `0.13.0` and sibling crates) targets general native medical image processing, and `brainiac` (`0.2.0`) targets brain MRI foundation model inference using Burn ML rather than ONNX Runtime. On the browser side, `semikap` explores ONNX medical-imaging inference in TypeScript over WebGPU. For native CPU ONNX execution, `ort` (`2.0.0-rc.15`, pre-release, with all `1.x` releases yanked on crates.io) wraps ONNX Runtime `1.31`, exposing session threading, arena, and memory-pattern controls as well as `load-dynamic` loading via `ORT_DYLIB_PATH` and `ort::util::probe`.

## Closest prior work and methodological foundations

The closest prior work is CardioQuant-RS by the same author. As described in the project specification (without codebase inspection in this study), CardioQuant-RS implements a Rust inference engine matching PyTorch for `ventricular_short_axis_3label` alongside a zero-shot ACDC audit, test-time augmentation, topology cleanup, 4D quantification, and measurement-aware quality control. MedInfer-RS narrows its scope to the reusable, contract-frozen runtime layer beneath such applications, stopping at geometry-preserving segmentation masks and focusing on differential stage-wise conformance, tiling equivalence, independent NIfTI-1 geometry oracle tests, and hostile-input handling.

For experimental rigor, MedInfer-RS adopts the multi-level repetition model, dimensioning runs, ratio-of-means effect-size confidence intervals, and hierarchical bootstrap procedure of Kalibera and Jones (ISMM 2013, DOI `10.1145/2464157.2464160`, and technical report arXiv `2007.10899`). Artifact organization follows the ACM Artifact Review and Badging v1.1 vocabulary (`Artifacts Available`, `Artifacts Evaluated - Functional`, `Artifacts Evaluated - Reusable`, and `Results Reproduced`).

## Positioning statement

To our knowledge, as of 2026-12-19, with the search protocol recorded in `docs/RELATED_WORK_MATRIX.md` and `docs/research/search_protocol_2026-12-19.md`, no prior open-source crate or peer-reviewed paper combines a CPU-only Rust runtime for MONAI `ventricular_short_axis_3label` with stage-wise differential conformance, independent NIfTI-1 geometry oracle testing, and a Kalibera and Jones latency decomposition comparing Rust and Python over the identical ONNX Runtime binary.

## References

- Kerfoot, E., Clough, J., Oksuz, I., Lee, J., King, A. P., and Schnabel, J. A. (2019). Left-Ventricle Quantification Using Residual U-Net. *Statistical Atlases and Computational Models of the Heart. Atrial Segmentation and LV Quantification Challenges* (STACOM 2018), pp. 371-380. Springer International Publishing. DOI `10.1007/978-3-030-12029-0_40`. (LNCS volume `11395` reported in bundle README and secondary index, `[UNVERIFIED on Springer raw HTML]`.)
- Kalibera, T., and Jones, R. (2013). Rigorous benchmarking in reasonable time. *Proceedings of the 2013 International Symposium on Memory Management* (ISMM 2013), pp. 63-74. ACM. DOI `10.1145/2464157.2464160`.
- Kalibera, T., and Jones, R. (2020, orig. Nov 2013). Quantifying Performance Changes with Effect Size Confidence Intervals. arXiv `2007.10899`.
- ACM (2020). Artifact Review and Badging, Version 1.1 (August 24, 2020).
- MONAI `ventricular_short_axis_3label` bundle, tag `0.3.5`, Hugging Face (`https://huggingface.co/MONAI/ventricular_short_axis_3label`), commit `eefc17c8e002cc8a567bbfce8f02d7d3116408f4`.
- `pykeio/ort` `v2.0.0-rc.15` (`https://github.com/pykeio/ort`) and issue `#583` (`https://github.com/pykeio/ort/issues/583`).
- `Enet4/nifti-rs` `v0.18.0` (`https://github.com/Enet4/nifti-rs`).
- `liamchalcroft/med-rs` `0.3.0` (`https://github.com/liamchalcroft/med-rs`).
- `Project-MONAI/monai-deploy-app-sdk` `4.0.0` (`https://github.com/Project-MONAI/monai-deploy-app-sdk`).
