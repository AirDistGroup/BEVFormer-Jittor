# BEVFormer-Jittor

BEVFormer-Jittor runs **BEVFormer** using JTorch and Jittor. The model combines four synchronized UAV camera views with a history BEV to predict 3D boxes, class labels and confidence scores. JTorch provides the `torch` interface throughout inference; the runtime uses Jittor CUDA operators.

This repository contains the validated inference implementation with a direct temporal mean and GPU index reuse across the three Encoder layers within each frame. The accuracy and performance comparisons below use this optimized version.

[BEVFormer implementation](https://github.com/fundamentalvision/BEVFormer) · [Air-Co-Pred dataset](https://huggingface.co/datasets/BRUCE-WZC/AIR) · [JTorch](https://github.com/JITTorch/jtorch) · [Jittor](https://github.com/Jittor/jittor)

## Run the three-scene example

Use an x86-64 Linux or WSL2 shell with an NVIDIA driver, CUDA Toolkit including `nvcc`, `g++`, Git, and Python 3.11 with development headers and `venv`. The tested toolkit is CUDA 12.8. OpenCV also requires the system OpenGL and GLib libraries. From the repository root:

```bash
export CUDA_HOME=/path/to/cuda
bash install_jtorch.sh
```

The installer creates `.venv`, installs the pinned dependencies and checks JTorch CUDA execution. Set `JTORCH_BASE_PYTHON=/path/to/python3.11` to select the base interpreter. For an existing JTorch environment, set `JTORCH_PYTHON=/path/to/env/bin/python` and skip installation.

**Checkpoint.** Obtain the converted `bevformer_tiny_e24` weights separately and place them at `checkpoints/weights.npz`. The expected checkpoint and NPZ hashes are listed in [the checkpoint instructions](checkpoints/README.md). The archive contains source, examples and documentation; weights are supplied separately. If you have the original `.pth`, export it once in the original **PyTorch** environment:

```bash
/path/to/pytorch-env/bin/python export_weights.py /path/to/bevformer_tiny_e24.pth checkpoints/weights.npz
```

Run the included three different scenes:

```bash
bash run.sh --weights checkpoints/weights.npz \
  --ann-file examples/three_scenes/infos.pkl --data-root . \
  --output outputs/three_scenes

.venv/bin/python scripts/render_detections.py \
  --ann-file examples/three_scenes/infos.pkl --data-root . \
  --predictions outputs/three_scenes --output outputs/three_scenes/figures
```

When using an existing environment, replace `.venv/bin/python` with its interpreter. The first run compiles Jittor operators; subsequent runs reuse `.jittor-cache`. Choose a fresh output directory for each run. The example contains the first frame of each scene, so each begins with an empty history BEV.

| Output | Contents |
| --- | --- |
| `detections_0000.npz` … `detections_0002.npz` | Up to 300 decoded boxes, class IDs and confidence scores per frame |
| `weight_mapping.json` | Checked parameter names, shapes and exact weight transfer |
| `run.json` | Frame tokens and inference timings, including decoding and CPU output copies |
| `figures/case_0000.jpg` … | Four input views and the predicted BEV boxes with score ≥0.10 |

### Custom sequences and outputs

Use an AirCoPred annotation pickle with the same structure as [the included example](examples/three_scenes/README.md). `--data-root` is the directory against which the index's image paths resolve. For an index containing `data/AirCoPred/...`, use the parent directory of `data/`.

```bash
bash run.sh --weights checkpoints/weights.npz \
  --ann-file /path/to/data/AirCoPred/aircopred_infos_temporal_val.pkl \
  --data-root /path/to --output outputs/validation
```

Frames are sorted by timestamp. History BEV is carried between frames and reset when the scene token changes. Add `--limit 1` for a single-frame check. This implementation performs inference for the supplied BEVFormer configuration.

| Model input | Shape / meaning |
| --- | --- |
| Images | FP32 `[1,4,3,480,800]` after RGB normalization, 0.5 resizing and padding to multiples of 32 |
| Camera geometry | Four calibrated camera-to-lidar transforms and intrinsics |
| Pose and sequence metadata | Ego position, rotation, timestamp and scene token |

The network follows **ResNet-50 → FPN → BEV Encoder → Detection Decoder → Detection Head**. It uses a 50×50 BEV grid, three Encoder layers, six Decoder layers and 900 object queries.

| NPZ key | Shape | Meaning |
| --- | --- | --- |
| `/0/pts_bbox/boxes_3d/tensor` | `(N,9)` | `[x,y,z,w,l,h,yaw,vx,vy]`; bottom-center boxes in lidar coordinates, meters and radians |
| `/0/pts_bbox/labels_3d` | `(N,)` | Class indices in the original ten-class order |
| `/0/pts_bbox/scores_3d` | `(N,)` | Confidence scores |

Class order: car, truck, construction vehicle, bus, trailer, barrier, motorcycle, bicycle, pedestrian, traffic cone. There are at most 300 output boxes after spatial-range filtering.

## Comparison with upstream PyTorch

**Test environment.** NVIDIA RTX 4060 Laptop GPU (8 GiB), Ubuntu 24.04 on WSL2, FP32, batch size 1, TF32 disabled. The baseline used Python 3.8.20, PyTorch 1.9.1+cu111, MMCV-full 1.4.0, MMDetection 2.14.0 and MMDetection3D 0.17.1. The port used Python 3.11.18, JTorch 0.1.8, Jittor 1.3.11.0 and CUDA Toolkit 12.8.93. Both backends used matching inputs and weights from the same checkpoint.

### Three Air-Co-Pred scenes

The cases are validation indices 0, 39 and 80 from three different scenes. Each uses four camera views and an empty history BEV. All 300 detections match in each case. The visualizations show boxes with confidence ≥0.10; the table compares all output boxes.

| Scene | PyTorch / JTorch boxes | Matched boxes | Mean center difference (m) | Score absolute difference, P99 |
| --- | ---: | ---: | ---: | ---: |
| Urban intersection (case 1) | 300 / 300 | 300 | 1.89e-5 | 1.39e-6 |
| Tree-lined residential junction (case 2) | 300 / 300 | 300 | 1.99e-5 | 1.28e-6 |
| Curved multilane junction (case 3) | 300 / 300 | 300 | 1.85e-5 | 1.13e-6 |

![Four UAV inputs and PyTorch/JTorch BEV predictions for case 1](docs/figures/final/case_0000.jpg)

| Other scenes | Input and prediction comparison |
| --- | --- |
| Tree-lined residential junction | [Case 2](docs/figures/final/case_0001.jpg) |
| Curved multilane junction | [Case 3](docs/figures/final/case_0002.jpg) |

### Forward latency

Each backend ran serially on the same GPU. Inputs were resident on the GPU, followed by ten warm-up forwards and 60 measured forwards per scene. The interval covers Backbone through raw Detection Head output and waits for GPU completion. Preprocessing, uploads, box decoding, CPU output copies and disk writes are excluded. JTorch's current-frame index preparation is included.

| Scene | PyTorch P50 / P95 (ms) | JTorch P50 / P95 (ms) | P50 speedup |
| --- | ---: | ---: | ---: |
| Case 1 | 84.97 / 88.58 | 70.80 / 74.89 | 1.20× |
| Case 2 | 85.44 / 89.62 | 68.57 / 74.96 | 1.25× |
| Case 3 | 86.29 / 91.80 | 70.53 / 77.01 | 1.22× |

The largest reduction is in ResNet-50: about 62 ms to 43–44 ms. Encoder and Decoder gains vary by scene. The module chart uses separate synchronization at each output boundary; overall speedup uses the independently measured whole forward above. CLI `run.json` timings include decoding and are a different measurement scope.

![Module latency for three cases](docs/figures/final/module_latency.png)

### Module-wise error

The charts follow the five major module outputs. The upper panel compares output root mean square (RMS); the lower panel shows mean absolute error and mean element-wise relative error. Relative error is `abs(JTorch - PyTorch) / max(abs(PyTorch), 1e-6)` and is displayed as a percentage.

![Module output RMS and error for case 1](docs/figures/final/module_forward_0000.png)

[Case 2 error chart](docs/figures/final/module_forward_0001.png) · [Case 3 error chart](docs/figures/final/module_forward_0002.png) · [All module measurements](docs/figures/final/module_metrics.csv)

### Full validation

Both implementations were rerun on all **30 scenes and 1,200 frames** using the original evaluator. Input hashes and frame coverage match.

| Metric | PyTorch | JTorch | Absolute difference | Speedup |
| --- | ---: | ---: | ---: | ---: |
| mAP | 0.07587649 | 0.07587580 | 6.89e-7 | — |
| NDS | 0.06429381 | 0.06429328 | 5.30e-7 | — |
| Read-to-output time | 1,038.4 s | 825.7 s | — | 1.26× |

Total time includes reading, preprocessing, uploads, input hashing, inference and per-frame output writes; the first three frames also capture module outputs. Model loading, extra warm-up measurements and metric calculation are outside this interval. These totals describe the validation harness, while the table above measures pure forward.

**359,998 / 360,000 boxes matched.** Frames 334 and 873 each replace one low-score box at the Top-300 boundary (scores about 0.0052 and 0.0064). All raw prediction-head error checks passed. The filtered AirCoPred ground truth contains cars and pedestrians; metrics retain the original ten-class average and the evaluator's handling of missing velocity labels.

[Case measurements](migration/final_validation/cases_comparison.json) · [Full output comparison](migration/final_validation/full_comparison.json) · [Task metrics](migration/final_validation/task_comparison.json)

## Repository layout

```text
bevformer_jtorch/       Final tested inference model and CUDA attention
infer.py / run.sh       Standalone chronological inference
install_jtorch.sh       Environment setup and CUDA check
export_weights.py      One-time export in the original PyTorch environment
scripts/               Runtime check and detection visualization
examples/three_scenes/ Three four-camera examples and calibration index
checkpoints/           Instructions for separately supplied weights
docs/                  Comparison figures and source hashes
migration/             Final comparison records
```

The repository runs independently of the original workspace and OpenMMLab packages. Full-dataset mAP/NDS evaluation was performed with the original evaluator; this repository includes its measured results. The original tested source hashes are recorded in [tested_source_sha256.json](docs/tested_source_sha256.json); [current source hashes](docs/source_sha256.json) reflect subsequent naming changes in comments and diagnostic messages. Model computation is unchanged.

## Acknowledgments and citation

The architecture follows *BEVFormer: Learning Bird's-Eye-View Representation from Multi-Camera Images via Spatiotemporal Transformers* (ECCV 2022). Please cite the original BEVFormer paper when using the model. Thanks to the BEVFormer, Air-Co-Pred, JTorch, Jittor and OpenMMLab projects for the model, dataset and runtime components.

See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for provenance and upstream references.
