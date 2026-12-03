"""Standalone chronological AirCoPred inference; no native reference required."""
import argparse
import json
import time
from pathlib import Path

import jittor as jt
import numpy as np
import torch

from bevformer_jtorch.data import AirCoPredDataset
from bevformer_jtorch.model import BEVFormer
from bevformer_jtorch.weights import load_numpy_state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights', type=Path, required=True, help='Exported native state_dict NPZ')
    parser.add_argument('--ann-file', type=Path, required=True)
    parser.add_argument('--data-root', type=Path, required=True,
                        help='Root against which index image paths (e.g. data/AirCoPred/...) resolve')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--limit', type=int)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error('--limit must be positive')
    if (args.output / 'run.json').exists():
        parser.error('Output already contains a completed run; choose a fresh directory')
    args.output.mkdir(parents=True, exist_ok=True)
    jt.flags.use_cuda = 1
    jt.flags.use_tensorcore = 0
    dataset = AirCoPredDataset(args.ann_file, args.data_root)
    count = min(len(dataset), args.limit or len(dataset))
    if not count:
        raise ValueError('Empty dataset')
    model = BEVFormer().eval()
    with np.load(args.weights) as state:
        mapping = load_numpy_state(model, state)
    (args.output / 'weight_mapping.json').write_text(json.dumps(mapping, indent=2))
    tokens, forward_ms, end_to_end_ms = [], [], []
    with torch.no_grad():
        for index in range(count):
            jt.sync_all(True)
            start = time.perf_counter()
            batch = dataset[index]
            tokens.append(batch['img_metas'][0][0]['sample_idx'])
            batch['img'] = [jt.array(value) for value in batch['img']]
            jt.sync_all(True)
            ready = time.perf_counter()
            result = model(**batch)[0]['pts_bbox']
            jt.sync_all(True)
            finish = time.perf_counter()
            forward_ms.append((finish - ready) * 1000)
            end_to_end_ms.append((finish - start) * 1000)
            np.savez(args.output / f'detections_{index:04d}.npz', **{
                '/0/pts_bbox/boxes_3d/tensor': result['boxes_3d']['tensor'],
                '/0/pts_bbox/scores_3d': result['scores_3d'],
                '/0/pts_bbox/labels_3d': result['labels_3d'],
            })
            print(f'{index + 1}/{count}: {forward_ms[-1]:.2f} ms', flush=True)
    report = dict(backend='jtorch', samples=count, sample_tokens=tokens,
                  precision='float32', batch_size=1,
                  annotation_file=str(args.ann_file.resolve()),
                  weights=str(args.weights.resolve()),
                  sequence_forward_ms=forward_ms,
                  sequence_end_to_end_ms=end_to_end_ms,
                  timing_boundary='CPU decoded outputs; E2E includes image preprocessing and HtoD, excludes file writes',
                  sequence_timings_include_capture=False,
                  first_forward_may_include_jit=True)
    (args.output / 'run.json').write_text(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
