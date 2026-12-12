"""Create one exclusive run and enforce a wall clock watchdog."""
import os
import subprocess
import sys
from common_b import RUN,HERE,C,check,scope,baseline_gate,emit,sha


if __name__=='__main__':
    rows,dev,raw=scope()
    baseline_gate(dev,raw)
    check(subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()==C['parent'],'Wrong parent')
    RUN.mkdir(exist_ok=False)
    emit('launch.json',dict(config=C,files={p.name:sha(p) for p in HERE.glob('*.py')}))
    env=dict(os.environ,HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',
             PYTHONDONTWRITEBYTECODE='1',CUBLAS_WORKSPACE_CONFIG=':4096:8',OMP_NUM_THREADS='2',
             OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2',CUDA_CACHE_DISABLE='1')
    try:
        code=subprocess.run([sys.executable,'-B',str(HERE/'train_b.py')],env=env,timeout=595).returncode
    except subprocess.TimeoutExpired:
        emit('timeout.json',dict(seconds=595))
        raise
    emit('status.json',dict(code=code))
    check(code==0 and (RUN/'complete.json').exists(),'Stopped, no retry')
