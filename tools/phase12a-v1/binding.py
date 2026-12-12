import sys
from render import HERE,ROOT,OUT,CLASSES,sha,read,write,require
from quality import rooms
sys.path.insert(0,str(HERE.parent/'phase11b-v1'))
from common_b import C,RECOVERY as R,PRIOR
PLAN=read(HERE/'experiment.json')


def anchor():
    import torch
    from chair_b import Chair
    require(sha(R/'adapter.pt')==PLAN['adapter'],'11B fingerprint')
    ckpt=torch.load(R/'adapter.pt',map_location='cpu',weights_only=True)
    require(ckpt['config']==C and ckpt['updates']==70 and C['original_prompts']==[
        'a photo of a '+x for x in CLASSES] and len(C['chair_only'])==9,'11B config')
    net=Chair()
    net.load_state_dict(ckpt['adapter'],strict=True)
    return net.eval().requires_grad_(False)


def historical():
    sys.path.insert(0,str(HERE.parent/'phase11f-v1'))
    from assessment import preservation
    old=preservation()
    require(old==read(HERE.parent/'phase11f-v1/assessment.json')['history'],'History drift')
    require(old['adapter']==PLAN['adapter'] and old['original']==PLAN['detector'] and
            sha(R/'complete.json')=='93f251d6e489a5ef317e3130f2a49a280fea05b627b70b34a7a1ca1b4637ebca',
            'Frozen checkpoint identities')
    done=read(R/'complete.json')
    for code,digest in read(R/'launch.json')['files'].items():
        require(sha(HERE.parent/'phase11b-v1'/code)==digest,'Historical code')
    for rec in done['receipts'].values():
        require(sha(R/rec['file'])==rec['sha256'],'Semantic cache')
    for rec in done['snapshots'].values():
        require(sha(R/'final'/rec['file'])==rec['sha256'],'11B outputs')
    return dict(old,real_caches=len(done['receipts']),phase11f={p.name:sha(p) for p in
        (HERE.parent/'phase11f-v1').glob('*.json')})


def preflight():
    from capture_b import fingerprint, original, BASE, save
    from chair_b import features, checked
    import torch
    from transformers import Owlv2ForObjectDetection,Owlv2Processor
    a=anchor()
    data=rooms()
    require(sha(OUT/'render.json')==read(OUT/'quality.json')['seal'],'Unsealed')
    return dict(history=historical(),scene_hash=sha(OUT/'render.json'),quality_hash=sha(OUT/'quality.json'),
        experiment=sha(HERE/'experiment.json'),plan=PLAN,scenes=len(data),capture=sha(HERE/'frozen.py'),
        binding=sha(HERE/'binding.py'),cpu_frozen=all(not p.requires_grad for p in a.parameters()))


if __name__=='__main__':
    p=preflight()
    write(OUT/'preflight.json',p)
    print('Historical verification',p['history']['real_caches'],'synthetic',p['scenes'])
