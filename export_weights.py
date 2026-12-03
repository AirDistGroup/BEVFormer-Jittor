"""Run in the original PyTorch environment on the trusted project checkpoint."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Output exists; choose a new output path')
    # The validated baseline is PyTorch 1.9.1, before weights_only was added.
    checkpoint = torch.load(str(args.checkpoint), map_location='cpu')
    state = checkpoint['state_dict']
    arrays = {}
    for key, tensor in state.items():
        name = key[7:] if key.startswith('module.') else key
        if name in arrays:
            raise ValueError('Duplicate normalized state key: ' + name)
        arrays[name] = tensor.detach().cpu().numpy()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('wb') as stream:
        np.savez(stream, **arrays)
    digest = hashlib.sha256()
    with args.checkpoint.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    manifest = dict(checkpoint_sha256=digest.hexdigest(), torch_version=torch.__version__,
                    states={key:dict(shape=list(value.shape), dtype=str(value.dtype))
                            for key,value in arrays.items()})
    args.output.with_suffix('.json').write_text(json.dumps(manifest, indent=2))
    print(f'Exported {len(arrays)} states to {args.output}')


if __name__ == '__main__':
    main()
