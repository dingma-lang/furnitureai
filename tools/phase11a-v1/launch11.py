"""Create one exclusive run after offline checks. No retry path."""
import os
import subprocess
import sys
from setup11 import RUN, HERE, inputs, baseline_gate, dataset, split, read, check, emit, usage

if __name__=='__main__':
    ctx,dev,raw=inputs()
    check(split(dataset(ctx))==read(HERE/'protocol.json'),'Dataset drift')
    m=baseline_gate(dev,raw)
    RUN.mkdir(exist_ok=False)
    emit('baseline.json',dict(passed=True,metrics=m))
    env=dict(os.environ,HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',
             PYTHONDONTWRITEBYTECODE='1',CUBLAS_WORKSPACE_CONFIG=':4096:8',OMP_NUM_THREADS='2',
             OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2',CUDA_CACHE_DISABLE='1')
    try:
        code=subprocess.run([sys.executable,'-B',str(HERE/'train11.py')],env=env,timeout=595).returncode
    except subprocess.TimeoutExpired:
        emit('failure.json',dict(reason='595-second hard timeout'))
        raise
    emit('status.json',dict(code=code,storage=usage()))
    check(code==0 and (RUN/'complete.json').exists(),'Stopped. Do not retry.')
