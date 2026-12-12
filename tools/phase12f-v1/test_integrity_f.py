"""Local, read-only receipt checks. Requires the recorded private inference run."""
import unittest

from policy_f import OUT,DIR,PLAN,read,sha
from prepare_f import verify_lock,history,budget,R,E,ROOT


class Receipts(unittest.TestCase):
    def test_preservation(self):
        verify_lock()
        record=read(OUT/'baseline.json')
        self.assertEqual(history(),record['prior'])
        self.assertEqual(record['replay'],read(E/'recall.json'))
        self.assertEqual(sha(R/'adapter.pt'),PLAN['adapter'])
        self.assertLess(budget(),PLAN['max_bytes'])

    def test_capture_and_limits(self):
        images,groups=set(),set()
        n=0
        elapsed=0.
        for stage in ('pilot','final'):
            folder=OUT/stage
            if stage=='final' and not read(DIR/'pilot.json')['gate']['passed']:
                self.assertFalse(folder.exists())
                self.assertFalse((OUT/'final-inputs.json').exists())
                return
            summary=read(DIR/f'{stage}.json')
            self.assertEqual(summary,read(OUT/f'{stage}-report.json'))
            self.assertEqual(summary['lock'],sha(OUT/'lock.json'))
            self.assertEqual(summary['baseline'],sha(OUT/'baseline.json'))
            self.assertEqual(summary['receipt'],sha(folder/'done.json'))
            self.assertEqual(summary['manifest'],sha(OUT/f'{stage}-inputs.json'))
            done=read(folder/'done.json')
            inputs=read(OUT/f'{stage}-inputs.json')
            self.assertEqual(done['inputs'],summary['manifest'])
            self.assertEqual(done['frozen'],read(R/'model.json')['frozen'])
            self.assertEqual(done['adapter'],PLAN['adapter'])
            scope=['train'] if stage=='pilot' else ['diagnostic','exposed']
            self.assertEqual([p['role'] for p in inputs['photos']],
                             [k for k in scope for _ in range(PLAN['photos'][k])])
            for role in scope:
                self.assertEqual(summary[role]['details_sha256'],sha(OUT/f'{role}-provenance.json'))
            i=0
            for p in inputs['photos']:
                self.assertNotIn(p['sha256'],images)
                self.assertNotIn(p['group'],groups)
                images.add(p['sha256'])
                groups.add(p['group'])
                self.assertEqual(sha(ROOT/p['path']),p['sha256'])
                self.assertLessEqual(len(p['views']),3)
                for j,view in enumerate(p['views']):
                    intent=read(folder/f'intent-{i:03}.json')
                    self.assertEqual(intent.pop('state')['forwards'],i)
                    self.assertEqual(intent,dict(photo=p['sha256'],view=j,crop=view['crop'],
                                                 index=i,inputs=done['inputs']))
                    rec=read(folder/f'{i:03}.json')
                    self.assertEqual(rec,done['receipts'][i])
                    self.assertEqual({k:rec[k] for k in intent},intent)
                    self.assertEqual(rec['cache'],sha(folder/f'{i:03}.npz'))
                    self.assertLess(rec['max_logit_error'],1e-5)
                    i+=1
            self.assertEqual(i,inputs['views'])
            self.assertEqual(i,len(list(folder.glob('*.npz'))))
            self.assertEqual(i,len(list(folder.glob('intent-*.json'))))
            t=read(folder/'exit.json')
            n+=i
            elapsed+=t['seconds']
            self.assertEqual(t,summary['resources'])
            self.assertEqual([t[k] for k in ('completed','forwards','cumulative_forwards','updates')],[i,i,n,0])
            self.assertEqual(t['cumulative_seconds'],elapsed)
            self.assertLess(t['peak_allocated'],PLAN['max_allocated'])
            self.assertLess(elapsed,PLAN['max_seconds'])
            self.assertLessEqual(n,PLAN['max_forwards'])

    def test_pilot_matches_and_rejections(self):
        """Explain the pilot misses using only the recorded decisions. Never re-merge."""
        from collections import Counter
        from policy_f import post,metric,CLASSES,CUT
        from prepare_f import partitions,cached
        from report_f import annotation,summarize,gate
        from outcomes_f import _known,_details
        import torch
        import numpy as np
        torch.set_num_threads(1)
        expected=read(DIR/'pilot.json')['train']
        docs=read(OUT/'pilot-inputs.json')['photos']
        private=read(OUT/'train-provenance.json')
        parts,_=partitions()
        truth=[]
        arms={'11B':{},'12F':{}}
        shots={}
        decisions={}
        view_ids={}
        idx=0
        for photo,saved in zip(docs,private,strict=True):
            uid=photo['image_id']
            row=parts['train'][photo['index']]
            self.assertEqual(uid,saved['uid'])
            self.assertEqual(uid,row['image_id'])
            truth.append(annotation('diagnostic',row))
            boxes,y,_=cached(row)
            arms['11B'][uid]=post(boxes,y['scores'],y['labels'])
            arms['12F'][uid]=saved['kept']
            shots[uid]=[[x/s for x,s in zip(v['crop'],photo['dims']*2)] for v in photo['views']]
            decisions[uid]=saved['decisions']
            view_ids[uid]=range(idx,idx+len(photo['views']))
            idx+=len(photo['views'])
        result=summarize('train',truth,arms)
        self.assertEqual(result,{k:expected[k] for k in result})
        result.update({k:expected[k] for k in ('scoped','crop','registration')})
        self.assertEqual(gate(truth,arms,result),expected['gate'])
        known=_known(truth)
        hits=_details(truth,arms['11B'],known)['hits']
        counts=Counter()
        for key,target in known.items():
            if key in hits:
                continue
            uid,c,_=key
            box=target['box']
            fraction=max(metric.inter(v,box)/metric.area(box) for v in shots[uid])
            counts['complete' if fraction>=1-1e-8 else 'part' if fraction>=.5 else 'under_half']+=1
            nearby=[v for v in decisions[uid] if metric.iou(v['box'],box)>=.5]
            same=[v for v in nearby if v['label']==c]
            counts['same' if same else 'other_only' if nearby else 'no_match']+=1
            counts.update('veto_'+v['action'] for v in same)
            # Trace all raw predictions even when no proposal survived crop NMS.
            peaks=[]
            winner=False
            for i in view_ids[uid]:
                with np.load(OUT/'pilot'/f'{i:03}.npz',allow_pickle=False) as f:
                    b=f['boxes']
                    extent=np.minimum(b[:,2:],box[2:])-np.maximum(b[:,:2],box[:2])
                    intersection=np.maximum(extent,0).prod(1)
                    union=metric.area(box)+(b[:,2:]-b[:,:2]).prod(1)-intersection
                    scores=f['scores'][f['valid'] & (intersection/union>=.5)]
                    if len(scores):
                        peaks.append(scores.max(0))
                        idx_c=CLASSES.index(c)
                        winner |= bool(((scores.argmax(1)==idx_c) & (scores[:,idx_c]>=CUT)).any())
            if not peaks:
                counts['raw_no_geometry']+=1
            elif max(v[CLASSES.index(c)] for v in peaks)<CUT:
                counts['raw_low_class']+=1
            else:
                counts['raw_class_above']+=1
                counts['raw_winner' if winner else 'raw_other_won']+=1
        self.assertEqual({k:v for k,v in counts.items() if not k.startswith('raw_')},
                         dict(complete=10,part=3,under_half=1,same=2,other_only=4,no_match=8,
                              veto_boundary=1,veto_discount=1))
        self.assertEqual([counts[k] for k in ('raw_no_geometry','raw_low_class','raw_class_above')],[3,5,6])
        print('Missed targets and crop evidence',dict(counts))
