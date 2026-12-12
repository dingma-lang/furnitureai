"""One authorized recovery, original 11B settings and a new exclusive destination."""
import os
import subprocess
import sys
from common_b import (C,HERE,ROOT,INTERRUPTED,RECOVERY,PRIOR,sha,read,check,
                      atomic_json,baseline_gate,scope,usage)

PARENT='d30c2faee7a94781902b889fdc013d469204355d'
CONFIG='d44e1cf226ce6a4508e0708ac51ce4c573fd9486a139f7f25bfcfea49376a5e8'


def preservation():
    attempt=read(HERE/'attempt.json')
    model=read(INTERRUPTED/'model.json')
    exit_state=read(INTERRUPTED/'exit.json')
    check({p.name:sha(p) for p in INTERRUPTED.iterdir()}==attempt['private_hashes'],'Interrupted output drift')
    check(all(exit_state[k]==0 for k in ('epochs','updates','forwards','completed')) and
          exit_state==attempt['exit'] and exit_state['seconds']<=2.20,'Recovery allowance')
    check(model['frozen']==attempt['original_state']==read(PRIOR/'complete.json')['frozen'],'Original state')
    check(sha(HERE/'config.json')==CONFIG and C==read(INTERRUPTED/'launch.json')['config'],'Changed settings')
    check(sha(HERE/'capture_b.py')=='b20a2a27a0cbf9448a71b5a8f41f68832a254760a47dd3fc6b94c7287c8d00f8',
          'Wrong cache implementation')
    for name in ('train_b.py','chair_b.py'):
        check(sha(HERE/name)==attempt['launched_files'][name],'Training drift')
    for path,h in model['pins']['historical'].items():
        check(sha(ROOT/path)==h,'Historical weight change')
    base=ROOT/'models/owlv2-original-baseline-20261103'
    for kind in ('model','processor'):
        for name,h in model['pins'][kind]['files'].items():
            check(sha(base/name)==h,'Baseline drift')
    rows,dev,raw=scope()
    old=read(PRIOR/'complete.json')
    for item in old['snapshots'].values():
        check(sha(PRIOR/'final'/item['file'])==item['sha256'],'11A prediction drift')
    check(baseline_gate(dev,raw)['tp']==42,'Baseline mismatch')
    return dict(interrupted=exit_state,config_sha256=CONFIG,prior_sha256=sha(PRIOR/'adapter.pt'),
                historical_predictions=len(old['snapshots']),photographs=len(rows))


def launch():
    check(subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()==PARENT,'Parent drift')
    check(subprocess.check_output(['git','branch','--show-current'],text=True).strip()==
          'experiment/phase11b-chair-semantic-adapter','Wrong branch')
    report=preservation()
    check(not RECOVERY.exists() and usage()==read(HERE/'attempt.json')['private_allocated_bytes'],'Fresh output required')
    print('Preflight verified',report,flush=True)
    RECOVERY.mkdir(exist_ok=False)
    atomic_json(RECOVERY/'launch.json',dict(config=C,preflight=report,files={p.name:sha(p) for p in HERE.glob('*.py')}),
                overwrite=False)
    env=dict(os.environ,FURNITURE_11B_RECOVERY='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
             HF_HUB_DISABLE_TELEMETRY='1',PYTHONDONTWRITEBYTECODE='1',CUBLAS_WORKSPACE_CONFIG=':4096:8',
             OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2',CUDA_CACHE_DISABLE='1')
    try:
        with (RECOVERY/'worker.log').open('xb') as log:
            code=subprocess.run([sys.executable,'-B',str(HERE/'train_b.py')],env=env,timeout=595,
                                stdout=log,stderr=subprocess.STDOUT).returncode
    except subprocess.TimeoutExpired:
        atomic_json(RECOVERY/'timeout.json',dict(seconds=595),overwrite=False)
        raise
    atomic_json(RECOVERY/'status.json',dict(code=code),overwrite=False)
    print((RECOVERY/'worker.log').read_text()[-4000:],flush=True)
    check(code==0 and (RECOVERY/'complete.json').is_file(),'Recovery stopped. No retries.')


if __name__=='__main__':
    launch()
