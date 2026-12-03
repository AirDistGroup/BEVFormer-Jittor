# Third-party provenance

The inference implementation follows the supplied BEVFormer model and checkpoint configuration. It includes a ResNet-50 backbone, FPN, temporal and spatial attention, Transformer decoding and FP32 bilinear deformable sampling implemented for JTorch/Jittor.

| Component | Upstream |
| --- | --- |
| Model architecture | [BEVFormer](https://github.com/fundamentalvision/BEVFormer) |
| Original model conventions and evaluator | [MMDetection3D](https://github.com/open-mmlab/mmdetection3d), [MMCV](https://github.com/open-mmlab/mmcv) |
| Torch-compatible interface | [JTorch](https://github.com/JITTorch/jtorch) |
| Compilation and CUDA runtime | [Jittor](https://github.com/Jittor/jittor) |
| Example images and calibration | [Air-Co-Pred](https://huggingface.co/datasets/BRUCE-WZC/AIR) |

The three examples are copied from the supplied AirCoPred validation dataset. Their source scene and sample identifiers are recorded in `examples/three_scenes/source_manifest.json`. Only the example index's image paths are relocated; image bytes and camera/pose values are retained.

Weights are distributed separately. Third-party code, data and weights remain subject to their respective upstream terms. This package does not assign a new blanket license to these materials.
