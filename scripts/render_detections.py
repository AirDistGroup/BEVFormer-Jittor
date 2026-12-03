"""Render four input views and decoded BEV detections using NumPy and OpenCV."""
import argparse
import pickle
from pathlib import Path

import cv2
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ann-file', type=Path, required=True)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--predictions', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--threshold', type=float, default=0.10)
    args = parser.parse_args()
    with args.ann_file.open('rb') as stream:
        infos = sorted(pickle.load(stream)['infos'], key=lambda item: item['timestamp'])
    args.output.mkdir(parents=True, exist_ok=True)
    paths = sorted(args.predictions.glob('detections_*.npz'))
    if not paths:
        parser.error('No detections_*.npz files found')
    for path in paths:
        index = int(path.stem.split('_')[-1])
        info = infos[index]
        canvas = np.full((1040, 1280, 3), 255, dtype=np.uint8)
        cv2.putText(canvas, f'BEVFormer-Jittor | Case {index + 1}', (25, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.85, (30, 30, 30), 2, cv2.LINE_AA)
        for camera_index, (name, camera) in enumerate(info['cams'].items()):
            image_path = args.data_root / camera['data_path']
            image = cv2.imread(str(image_path))
            if image is None:
                raise FileNotFoundError(image_path)
            x = camera_index * 320
            canvas[75:255, x:x + 320] = cv2.resize(image, (320, 180))
            cv2.putText(canvas, name, (x + 12, 65), cv2.FONT_HERSHEY_SIMPLEX,
                        0.55, (30, 30, 30), 1, cv2.LINE_AA)
        left, top, side = 290, 315, 700

        def project(points):
            return np.rint(np.column_stack((left + (points[:, 0] + 65) / 130 * side,
                                            top + (65 - points[:, 1]) / 130 * side))).astype(np.int32)

        for value in range(-60, 61, 20):
            p = project(np.array([[value, -65], [value, 65]]))
            cv2.line(canvas, tuple(p[0]), tuple(p[1]), (230, 230, 230), 1)
            p = project(np.array([[-65, value], [65, value]]))
            cv2.line(canvas, tuple(p[0]), tuple(p[1]), (230, 230, 230), 1)
            cv2.putText(canvas, str(value), (left - 42, int(p[0, 1]) + 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (50, 50, 50), 1)
        with np.load(path) as result:
            boxes = result['/0/pts_bbox/boxes_3d/tensor']
            scores = result['/0/pts_bbox/scores_3d']
        selected = boxes[scores >= args.threshold]
        for box in selected:
            x, y, _, width, length, _, yaw = box[:7]
            corners = np.array([[-width, -length], [width, -length],
                                [width, length], [-width, length]]) / 2
            rotation = np.array([[np.cos(yaw), -np.sin(yaw)],
                                 [np.sin(yaw), np.cos(yaw)]])
            polygon = project(corners @ rotation.T + [x, y])
            cv2.polylines(canvas, [polygon], True, (120, 110, 0), 2, cv2.LINE_AA)
        cv2.rectangle(canvas, (left, top), (left + side, top + side), (60, 60, 60), 1)
        cv2.putText(canvas, f'BEV | score >= {args.threshold:.2f} | {len(selected)} boxes | x right, y up (m)',
                    (left, 295), cv2.FONT_HERSHEY_SIMPLEX, 0.53, (30, 30, 30), 1, cv2.LINE_AA)
        destination = args.output / f'case_{index:04d}.jpg'
        if not cv2.imwrite(str(destination), canvas):
            raise OSError(f'Could not write {destination}')
        print(destination)


if __name__ == '__main__':
    main()
