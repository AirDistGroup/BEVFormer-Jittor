"""Strict named-state transfer from native NumPy exports to JTorch modules."""
import numpy as np
import jittor as jt


def load_numpy_state(module, source, prefix=''):
    target = module.state_dict()
    selected = {key[len(prefix):]: source[key] for key in source if key.startswith(prefix)}
    missing = set(target) - set(selected)
    extra = set(selected) - set(target)
    # PyTorch increments these only while training; JTorch BN has no such buffer.
    allowed = {key for key in extra if key.endswith('.num_batches_tracked')}
    if missing or extra-allowed:
        raise ValueError(f'State mismatch: missing={sorted(missing)}, unexpected={sorted(extra-allowed)}')
    records = {}
    for key, value in target.items():
        array = selected[key]
        if tuple(value.shape)!=array.shape or str(value.dtype)!=str(array.dtype):
            raise ValueError(f'State shape/dtype mismatch for {prefix+key}: '
                             f'{value.shape}/{value.dtype} versus {array.shape}/{array.dtype}')
        value.assign(jt.array(array))
        np.testing.assert_array_equal(value.numpy(), array)
        records[prefix+key] = dict(shape=list(array.shape),dtype=str(array.dtype),copied_exactly=True)
    for key in allowed:
        array = selected[key]
        if array.shape!=() or array.dtype!=np.dtype('int64'):
            raise ValueError(f'Unexpected BatchNorm counter representation: {prefix+key}')
        parent = key.rsplit('.',1)[0]
        if parent+'.running_mean' not in target or parent+'.running_var' not in target:
            raise ValueError(f'Counter without matching BatchNorm statistics: {prefix+key}')
        records[prefix+key] = dict(shape=[],dtype='int64',
            conversion='Omitted training-only BatchNorm batch counter; running statistics retained')
    return records
