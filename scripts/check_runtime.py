"""Check that torch resolves to JTorch and CUDA executes correctly."""
import os
import sys
from pathlib import Path

config = Path(sys.base_prefix) / 'bin' / f'python{sys.version_info.major}.{sys.version_info.minor}-config'
if config.is_file():
    os.environ.setdefault('python_config_path', str(config))

import numpy as np
import jittor as jt
import torch

jt.flags.use_cuda = 1
jt.flags.use_tensorcore = 0
x = torch.tensor([1., 2., 3.])
assert isinstance(x, jt.Var), 'torch must resolve to JTorch, not native PyTorch'
np.testing.assert_array_equal((x * x).numpy(), [1., 4., 9.])
jt.sync_all(True)
print('JTorch CUDA check passed')
print('torch module:', torch.__file__)
print('Jittor version:', jt.__version__)
