# Three-scene inference example

These are the three cases compared in the project README: validation indices **0, 39 and 80**, each the first frame of a different scene. `infos.pkl` stores the corresponding calibration and metadata. The 12 JPEGs retain their original bytes.

Run from the repository root with `--ann-file examples/three_scenes/infos.pkl --data-root .`. The index image paths are relative to that root. The source sample IDs are in [source_manifest.json](source_manifest.json).

The index is a Python pickle dictionary with `infos` and `metadata`. Each info entry contains `timestamp`, `token`, `scene_token`, `prev`, `next`, `lidar_path`, `ego2global_translation`, `ego2global_rotation` and an ordered `cams` mapping with four entries. Each camera contains `data_path`, `sensor2lidar_rotation`, `sensor2lidar_translation` and `cam_intrinsic`. The supplied example also retains the original annotation fields, which inference does not consume. Use trusted annotation pickle files.

Preprocessing reads each 1600×900 BGR image, converts it to RGB, normalizes it, resizes by 0.5 and pads to 480×800. Mean is `[123.675,116.28,103.53]`; standard deviation is `[58.395,57.12,57.375]`. Camera projection coordinates are adjusted for resizing. The model keeps a fixed four-camera order within each sequence.
