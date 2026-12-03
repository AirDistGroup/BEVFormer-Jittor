# Inference weights

Place the converted NPZ at `checkpoints/weights.npz`. Weights are supplied separately from the source archive.

The final validation used `bevformer_tiny_e24.pth`, exported without changing tensor names, layouts or values. The inference loader validates all parameter names, shapes and dtypes. Training-only BatchNorm counters are omitted after checking their matching running statistics.

| File | SHA-256 |
| --- | --- |
| Original `bevformer_tiny_e24.pth` | `d18cd7582135ab1cd5d44635f79cd237a73f2b8f6fe1aea54722398ff80e0221` |
| Exported `weights.npz` | `ab451bbe1deaeaa3d7c959b570f93e63987099314c9144577429c1ad3911fe65` |

To export from the original checkpoint, use the original PyTorch environment (tested with PyTorch 1.9.1):

```bash
/path/to/pytorch-env/bin/python export_weights.py /path/to/bevformer_tiny_e24.pth checkpoints/weights.npz
```

For inference, return to the JTorch environment. The exported NPZ is approximately 134.5 MB. A re-export can have different ZIP container bytes; parameter names and tensor values are the model's source of truth.
