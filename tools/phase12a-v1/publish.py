"""Publish only compact synthetic configuration, public metrics and hashed groups."""
from render import OUT,HERE,read,write,sha,used,require


def publish():
    results=read(OUT/'results.json')
    require(not results['training_query_summary']['passed'] and
            results['decision']['status']=='stopped_before_updates','Decision')
    reports={}
    for name in ('synthetic_diagnostic','exposed'):
        reports[name]=results[name]
    seal=read(OUT/'render.json')
    specs=read(OUT/'specs.json')
    evidence=read(OUT/'qualification.json')['records']['11B']
    rooms=[]
    for i,c in enumerate(specs):
        s=read(OUT/f'room{i:02}/scene.json')
        rooms.append(dict(i=i,seed=c['seed'],partition=c['partition'],family=c['family'],camera=[
            c['eye'],c['aim'],c['fov']],sun=c['sun'],layout=[o['kind'] for o in c['objects']],
            geometry_sha256=s['geometry_sha256'],sha256=seal['records'][i],rgb=s['files']['rgb.png']))
    record=dict(generator='design.spec(index)',resolution=[768,576],renderer=seal['renderer'],
                seconds=seal['seconds'],scene_config_sha256=sha(OUT/'specs.json'),records=rooms)
    detail=dict(quality=results['quality'],capture=results['capture'],private_storage_bytes=used(),
                max_alignment_error=results['max_alignment_error'],decision=results['decision'],
                evidence=results['training_query_summary'],real_diagnostic=results['real_diagnostic'],
                fragment_candidates=[dict(room=r['i'],**v) for r in evidence for v in r['candidates']],
                negative_candidates=[dict(room=r['i'],**v) for r in evidence for v in r['negative']],
                config_sha256=sha(HERE/'experiment.json'),results_sha256=sha(OUT/'results.json'),
                cache_receipt_sha256=sha(OUT/'synthetic-cache/done.json'),**reports)
    for name,data in [('scenes',record),('metrics',detail)]:
        path=HERE/(name+'.json')
        if path.exists():
            require(read(path)==data,'Report drift')
        else:
            write(path,data)


if __name__=='__main__':
    publish()
