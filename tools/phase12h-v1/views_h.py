"""Render compact views of published CPU measurements. No model or private input."""
from collections import defaultdict
import csv
import json
from pathlib import Path
import xml.etree.ElementTree as ET

HERE=Path(__file__).resolve().parent
STYLES={'original':('Original OWLv2','#7d899a','4 3'),'12D':('Phase 12D','#964ab4','6 4'),
        '11B':('Phase 11B','#006b65',''), 'dino':('Grounding DINO Tiny','#c14520','')}


def draw(data,scope):
    out=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 940 395" role="img">',
         '<title>Precision versus recall for '+scope+' on the 19 exposed photographs</title>',
         '<rect width="940" height="395" fill="#f8fafc"/>',
         '<g font-family="system-ui,sans-serif" fill="#25344a" font-size="12">',
         '<text x="20" y="25" font-size="16" font-weight="bold">Exposed panel · '+scope+'</text>']
    for n,(arm,(label,color,dash)) in enumerate(STYLES.items()):
        x=270+159*n
        out.extend([f'<path d="M{x} 21h24" stroke="{color}" stroke-width="3" stroke-dasharray="{dash or "none"}"/>',
                    f'<text x="{x+30}" y="25">{label}</text>'])
    for b,band in enumerate(('50','75')):
        x=60+460*b
        out.append(f'<text x="{x}" y="57" font-weight="bold">IoU ≥ 0.{band}</text>')
        out.append(f'<text x="{x+194}" y="379" text-anchor="middle">Recall</text>')
        out.append(f'<text transform="translate({x-45},208) rotate(-90)" text-anchor="middle">Precision</text>')
        for i in range(6):
            y=336-i*52
            z=x+78*i
            out.append(f'<path d="M{x} {y}h390M{z} 76v260" stroke="#dce3ea"/>')
            out.append(f'<text x="{x-6}" y="{y+4}" text-anchor="end">{20*i}%</text>')
            out.append(f'<text x="{z}" y="354" text-anchor="middle">{20*i}%</text>')
        for arm,(label,color,dash) in STYLES.items():
            points=data[scope,band,arm]
            assert points
            def xy(r):
                return (x+390*float(r['recall']),336-260*float(r['precision']))
            # Remove redundant vertices on vertical lines without changing the trace.
            keep=[v for j,v in enumerate(points) if j==0 or j==len(points)-1 or
                  points[j-1]['TP']!=v['TP'] or points[j+1]['TP']!=v['TP']]
            trace=' '.join('%.2f,%.2f'%xy(v) for v in keep)
            out.append(f'<polyline fill="none" stroke="{color}" stroke-width="2" stroke-dasharray="{dash or "none"}" points="{trace}"/>')
            active=[p for p in points if float(p['inclusive_score'])>=.15]
            if active:
                a=active[-1]
                u,v=xy(a)
                out.append(f'<circle cx="{u}" cy="{v}" r="4" fill="{color}" stroke="white"><title>{label} at 0.15 · {a["TP"]} TP and {a["FP"]} FP</title></circle>')
    out.append('</g></svg>')
    s='\n'.join(out)
    ET.fromstring(s)
    return s


def render():
    curves=defaultdict(list)
    with (HERE/'precision-recall.csv').open() as f:
        for r in csv.DictReader(f):
            curves[r['scope'],r['iou_percent'],r['arm']].append(r)
    with (HERE/'precision-recall.svg').open('x') as f:
        f.write(draw(curves,'all')+'\n')
    with (HERE/'categories.html').open('x') as f:
        f.write("""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Furniture detection · Phase 12H</title><style>body{max-width:1060px;padding:3%;margin:auto;font:16px/1.5 system-ui;color:#25344a}
summary{cursor:pointer;background:#eef4f9;margin-top:12px;padding:10px;font-weight:650}svg{width:100%}</style>
<h1>Precision and recall on 19 exposed photographs</h1><p>Open a category to compare overlap thresholds.
Dots indicate the 0.15 operating point and may overlap. Lines connect observed points for readability.
No intermediate scores are used for matching. The pooled view covers 39 Chairs, 13 Sofas and 9 Beds.
<a href="precision-recall.csv">Inspect all threshold steps</a>.</p>""")
        for s in ['all','chair','sofa','bed']:
            f.write('<details'+(' open' if s=='all' else '')+'><summary>'+s.title()+'</summary>'+draw(curves,s)+'</details>')
        f.write('</html>\n')
    r=json.loads((HERE/'results.json').read_text())
    with (HERE/'frames.csv').open('x') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['cohort','photo','group','arm','matches50','matches75','detections','partial_hits',
                    'duplicate_candidates','fragment_candidates','unscored','scored_fp','added_vs_11B','lost_vs_11B'])
        for role in ('diagnostic','exposed'):
            for i in range(r[role]['photos']):
                a=r[role]['vs_11B']
                for arm in ['original','11B','12D','dino','reference']:
                    v=a['dino' if arm=='11B' else arm]['frames'][i]
                    stats=v['counts'][0 if arm=='11B' else 1]
                    flags=['',''] if arm=='11B' else [json.dumps(v[k],sort_keys=True) for k in ('new','lost')]
                    w.writerow([role,v['photo'],v['group'],arm,*stats,*([''] if role=='diagnostic' else []),*flags])


if __name__=='__main__':
    render()
