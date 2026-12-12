"""Read-only checks on the single assessment and policy receipts. No new policy execution."""
import unittest
from collections import Counter
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from audit_g import aggregate,code,evidence,short
from cache_g import DIR,OUT,CLASSES,PLAN,CUT,read,sha,seals,training
from competition_g import used,gate,lock
from match_g import overlaps
from quality_d import metric


def count_optimal(mask,boxes):
    selected=np.flatnonzero(mask.any(0))
    if not len(selected):
        return 0
    _,inverse=np.unique(boxes[selected],axis=0,return_inverse=True)
    compressed=np.zeros((len(mask),int(inverse.max())+1),dtype=np.int8)
    np.maximum.at(compressed.T,inverse,mask[:,selected].T)
    rows,cols=linear_sum_assignment(compressed,maximize=True)
    return int(compressed[rows,cols].sum())


class Records(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.audit=read(DIR/'assessment.json')
        cls.result=read(DIR/'result.json')
        cls.rows=read(OUT/'photos.json')
        cls.inventory=read(DIR/'inventory.json')
        cls.pilot=cls.result['train']
        cls.log=read(OUT/'train-decisions.json')

    def test_preservation(self):
        self.assertEqual(self.audit['before'],seals())
        self.assertEqual(self.audit['code'],code())
        self.assertEqual(self.audit['private'],sha(OUT/'photos.json'))
        self.assertEqual(self.audit['inventory'],sha(DIR/'inventory.json'))
        self.assertEqual(self.result['lock'],sha(OUT/'intent.json'))
        self.assertEqual(self.result['pilot'],sha(OUT/'pilot.json'))
        self.assertEqual(self.pilot,read(OUT/'pilot.json'))
        self.assertEqual(self.pilot['decisions'],sha(OUT/'train-decisions.json'))
        self.assertEqual(self.result['code'],lock())
        self.assertEqual(lock(),read(OUT/'intent.json'))
        self.assertFalse(torch.cuda.is_initialized())
        self.assertEqual(used(),self.result['allocated_bytes'])
        self.assertLess(used(),PLAN['max_private_bytes'])

    def test_gate(self):
        a=self.pilot
        self.assertEqual(evidence(self.rows),self.audit['evidence'])
        self.assertTrue(self.audit['evidence']['eligible'])
        self.assertEqual(gate(a),a['gate'])
        self.assertFalse(a['gate']['passed'])
        for role in ('diagnostic','exposed'):
            self.assertNotIn(role,self.result)
            self.assertFalse((OUT/(role+'-decisions.json')).exists())
        self.assertEqual(a['11B'],a['12G'])
        self.assertEqual(a['negative_scope'],dict(entries=30,before=0,after=0,new=0))
        self.assertEqual(Counter(e['reason'] for r in self.log for e in r['events']),a['candidates'])
        self.assertEqual(a['candidates'],dict(margin=41,boundary=9,cross_label=7,same_object=4))

    def test_no_double_counting(self):
        self.assertEqual(len({p['photo'] for p in self.rows}),55)
        self.assertEqual(len({p['group'] for p in self.rows}),52)
        self.assertEqual(len({(p['object'],p['iou']) for p in self.inventory}),len(self.inventory))
        for band,arms in self.audit['cohorts'].items():
            for name,data in arms.items():
                self.assertEqual(aggregate(self.rows,band,name),data)
                self.assertEqual(data['full']['observed']+sum(data['causes'].values()),158)
                self.assertNotIn('observed',data['union'])
                for key in data['union']:
                    self.assertEqual(data['union'][key],data['full'][key]+
                                     data['pilot_union'][key]-data['pilot_full'][key])
                actual=[r[name] for r in self.inventory if r['iou']==band and r[name]['cause']!='hit']
                self.assertEqual(Counter(r['cause'] for r in actual),data['causes'])

    def test_independent_assignment_and_inventory(self):
        inventory={(r['object'],r['iou']):r for r in self.inventory}
        competition=Counter()
        for (p,full,views,_),row,entry in zip(training(),self.rows,self.log,strict=True):
            self.assertEqual(row['photo'],short(p['image_id']))
            self.assertEqual(row['photo'],entry['photo'])
            targets=p['targets']
            labels=[CLASSES.index(g['label']) for g in targets]
            for kind,sources in [('full',[full]),('union',[full,*views]),('crop',views)]:
                if not sources:
                    continue
                boxes=np.concatenate([x['box'] for x in sources])
                overlap=overlaps([g['norm'] for g in targets],boxes)
                for name,src in [('original','original'),('11B','adapted')]:
                    values=np.concatenate([x[src] for x in sources])
                    for band in ['50','75']:
                        t=int(band)/100
                        expected=row[band][name][kind]
                        eligible=overlap>=t
                        self.assertEqual(count_optimal(eligible,boxes),expected['D'])
                        self.assertEqual(count_optimal(eligible & (values[:,labels].T>=CUT),boxes),expected['B'])
                        if kind=='union':
                            continue
                        for i,g in enumerate(targets):
                            key=(short([p['image_id'],g['id']]),band)
                            if key not in inventory:
                                continue
                            info=inventory[key][name]
                            if kind=='crop':
                                if info['cause']=='hit':
                                    continue
                                info=info['crop']
                            self.assertEqual(info['max_iou'],float(overlap[i].max()))
                            if not eligible[i].any():
                                self.assertEqual(info['cause'],'geometry')
                                continue
                            q=info['q']-(3600 if kind=='crop' else 0)
                            self.assertEqual(info['scores'],values[q].tolist())
                            self.assertEqual(info['score'],float(values[eligible[i],labels[i]].max()))
                            if kind=='full' and band=='50' and name=='11B' and info['cause']=='competition':
                                events=[e for e in entry['events'] if e['label']==g['label'] and
                                        metric.iou(e['box'],g['norm'])>=t]
                                if events:
                                    competition.update(e['reason'] for e in events)
                                else:
                                    self.assertEqual(sum(values[q]>values[q,labels[i]]),2)
                                    competition['third']+=1
        self.assertEqual(competition,dict(cross_label=2,margin=1,third=1))
