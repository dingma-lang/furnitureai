from common12b import DIR,OUT,PLAN,sha,read,write,require,history
from binding import anchor
from verify_b12 import validate_all,summarize


def run():
    rows=validate_all()
    quality=read(OUT/'quality.json')
    require(quality['seal']==sha(OUT/'render.json') and quality['train']==summarize(rows[:48])
            and quality['diagnostic']==summarize(rows[48:]),'Seal drift')
    native=read(OUT/'registration.json')
    clipped={(r['config']['scene'],a['id']) for r in rows for a in r['objects'] if a.get('truncated')}
    require(native['native_discrepancies']==0 and
            {(x['scene'],x['instance']) for x in native['clipped_native_overrides']}==clipped,'Registration')
    for x in native['clipped_native_overrides']:
        a=rows[x['scene']]['objects'][x['instance']-1]
        require(x['native_pixels']-x['native_hidden']==a['visible_pixels'] and
                x['native_hidden']==sum(x['native_occluders'].values()),'Native silhouette')
    require(history()==read(OUT/'prior.json'),'Historical drift')
    require(all(not p.requires_grad for p in anchor().parameters()),'Frozen')
    write(OUT/'preflight.json',dict(scene_hash=sha(OUT/'render.json'),quality=sha(OUT/'quality.json'),
          experiment=sha(DIR/'plan.json'),plan=PLAN,capture=sha(DIR/'capture12b.py'),
          registration=sha(OUT/'registration.json'),prior=sha(OUT/'prior.json')))
    print('Ready',len(rows),len(clipped))


if __name__=='__main__':
    run()
