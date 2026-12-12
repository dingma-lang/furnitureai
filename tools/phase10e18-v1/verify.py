"""Read-only replay of exact local output, source boundaries, model and room fingerprints."""
import json
import sys
from pathlib import Path

from prepare import HERE, ROOT, OUT, INPUTS, build, checked, ensure, sha, summarize
from proposals import proposal_bundle, acquisition
sys.path.insert(0,str(ROOT/'tools/phase10e17-v1'))
from projects import DRAFTS, latest, load_projects


def verify():
    read=lambda path:json.loads(path.read_bytes())
    manifest=read(OUT/'checksums.json')
    ensure(manifest==read(HERE/'output-hashes.json'),'Output version differs from recorded results')
    ensure(set(manifest)=={'native-import.json','machine-proposals.json','conditional-acquisition.json','summary.json'},
           'Incomplete output manifest')
    for name,h in manifest.items():
        ensure(sha(OUT/name)==h,'Output hash changed')
    rows=build()
    native=read(OUT/'native-import.json')
    ensure(rows==native['photos'] and native['inputs']==INPUTS,'Native reconstruction differs')
    stats=summarize(rows)
    summary=read(OUT/'summary.json')
    ensure(all(summary[k]==v for k,v in stats.items()),'Counts changed')
    ensure(read(OUT/'machine-proposals.json')==proposal_bundle(rows),'Model-proposal replay differs')
    ensure(read(OUT/'conditional-acquisition.json')==acquisition(),'Rights shortlist differs')
    ensure(not any(p['active'] or any(s!='unknown' for s in p['coverage'].values()) for p in rows),'Completeness drift')
    expected={(p['image_id'],a['id']) for p in rows for a in p['context'] if 'assistant_scene_assessment' in a}
    ensure(len(expected)==13,'Missing scene evidence')
    real=load_projects()
    for key in real:
        ensure(latest(DRAFTS/key) is None, 'Private review status changed; leave it intact and update the report')
    cfg=checked('binding.json')
    models={cfg['checkpoint']:cfg['checkpoint_sha256'],
            cfg['original_base']+'/model.safetensors':cfg['original_base_sha256'],
            'data/open-images/experiments/phase5c-v1/heads-lr3e-5/checkpoints/step-00028-epoch-003-423df965eed9.pt':'d7c30f22eacd0483062b17f44776ff769f886a5a5f546fbf81e5f3d2b4e877a6',
            'models/siglip2-base-patch16-224-phase2a-v1/model.safetensors':'612923381c76ec5a9bed335d1c48827e3f2e506ac31b044b63b2031fadee6a0b'}
    for path,h in models.items():
        ensure(sha(ROOT/path)==h,'Model fingerprint changed: '+path)
    print('PASS: four output checksums, deterministic CPU replay, two inactive real projects, four checkpoint hashes')


if __name__=='__main__':
    verify()
