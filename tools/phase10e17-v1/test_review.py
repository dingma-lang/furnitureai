import copy
import hashlib
from http.client import HTTPConnection
import json
import os
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from browser_test import synthetic
from intake15 import CATEGORIES, SCHEMA
from projects import TAXONOMY, identity, latest, load_projects, save, validate
from serve import server
from submission import check, exclusions


class ReviewTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)
        self.project = synthetic(self.folder)
        self.doc = dict(schema='modern-room-review-draft-v1', active=False, revision=0, identity=identity(self.project),
                        annotations=[], completeness={c:dict(status='unknown') for c in CATEGORIES})

    def test_empty_seed_remains_inactive(self):
        self.assertEqual(save(self.folder, self.project, self.doc), 1)
        saved = latest(self.folder)
        self.assertFalse(saved['active'])
        self.assertEqual(saved['annotations'], [])
        self.assertEqual(os.stat(self.folder/'draft-00000001.json').st_mode & 0o077, 0)

    def test_exact_source_and_oriented_extent(self):
        d = copy.deepcopy(self.doc)
        d['identity']['photo']['width'] += 1
        with self.assertRaisesRegex(ValueError, 'identity'):
            validate(self.project,d)
        self.doc['annotations'] = [dict(id='drawn', box=[0,0,401,10], origin='manual_proposal', decision='proposal',
                                        explicit_human_confirmation=False)]
        with self.assertRaisesRegex(ValueError, 'extent'):
            validate(self.project,self.doc)

    def test_activation_and_incomplete_review_rejected(self):
        for key,val in [('active',True),('schema','other')]:
            with self.assertRaises(ValueError):
                validate(self.project,dict(self.doc,**{key:val}))
        self.doc['completeness']['bed'] = dict(status='complete',evidence='test',reviewed_at='2026-02-31',reviewer='fixture')
        with self.assertRaisesRegex(ValueError,'date'):
            validate(self.project,self.doc)
        self.doc['completeness'].pop('chair')
        with self.assertRaisesRegex(ValueError,'seven'):
            validate(self.project,self.doc)

    def test_synthetic_confirmed_requires_evidence_and_stays_inactive(self):
        a = dict(id='drawn',box=[0,0,100,100],category='chair',origin='manual_proposal',
                 decision='confirmed',explicit_human_confirmation=True)
        self.doc['annotations']=[a]
        with self.assertRaisesRegex(ValueError,'evidence'):
            validate(self.project,self.doc)
        a.update(reviewer='synthetic',reviewed_at='2026-01-01',evidence='synthetic fixture only')
        save(self.folder,self.project,self.doc)
        self.assertFalse(latest(self.folder)['active'])
        self.assertEqual(latest(self.folder)['completeness']['chair']['status'],'unknown')

    def test_native_evidence_cannot_be_rewritten(self):
        env=self.project['source_annotations']
        native=env['annotations'][0]
        self.doc['annotations']=[dict(native, origin='source_proposal',source_file_sha256=env['source_file_sha256'],
                                      decision='proposal',explicit_human_confirmation=False)]
        validate(self.project,self.doc)
        self.doc['annotations'][0]['native_annotation']={'different':True}
        with self.assertRaisesRegex(ValueError,'provenance'):
            validate(self.project,self.doc)

    def test_simultaneous_saves_leave_one_immutable_revision(self):
        with ThreadPoolExecutor(2) as pool:
            jobs=[pool.submit(save,self.folder,self.project,self.doc) for _ in range(2)]
        self.assertEqual(sum(j.exception() is None for j in jobs),1)
        self.assertTrue(any(isinstance(j.exception(),FileExistsError) for j in jobs))
        self.assertEqual(latest(self.folder)['revision'],1)

    def test_private_server_boundaries(self):
        with server(0,{'fixture':self.project},self.folder) as http:
            thread=threading.Thread(target=http.serve_forever,daemon=True)
            thread.start()
            try:
                conn=HTTPConnection('127.0.0.1',http.server_port)
                for method,path,headers,status in [
                    ('GET','/',{'Host':'foreign.invalid'},403),
                    ('GET','/../rights-ledger.json',{},404),
                    ('POST','/draft/fixture',{'Origin':'https://foreign.invalid'},403),
                    ('POST','/activate',{'Origin':f'http://127.0.0.1:{http.server_port}'},404)]:
                    conn.request(method,path,headers=headers)
                    reply=conn.getresponse()
                    self.assertEqual(reply.status,status)
                    reply.read()
                conn.close()
            finally:
                http.shutdown()
                thread.join()

    def receipt(self):
        grant=self.folder/'private-grant.txt'
        grant.write_text('Synthetic permission evidence for automated test only')
        return dict(schema=SCHEMA,taxonomy_version=TAXONOMY,slot='T1',purpose='training',
                    photo=self.project['photo'],photo_ids=['synthetic-id'],source='private fixture',
                    creator_id='fixture-creator',source_group_id='fixture-group',capture_group_id='fixture-session',
                    room_group_ids=['fixture-room'],credit='fixture',permission_evidence=grant.name,
                    permission_evidence_sha256=hashlib.sha256(grant.read_bytes()).hexdigest(),permission_date='2026-01-01',
                    explicit_confirmation=True,privacy_and_third_party_rights_resolved=True,orientation_explicitly_checked=True,
                    scopes={k:True for k in ('storage','annotation_and_modification','model_training_or_evaluation','commercial_model_distribution')},
                    annotations_active=False,training_authorized=False,annotations=[],class_completeness=self.doc['completeness']),grant

    def test_receipt_only_advances_to_private_review(self):
        r,grant=self.receipt()
        verified=check(r,self.project['file'],grant,[],(set(),set(),set()))
        self.assertEqual(verified['admission'],'pending')
        self.assertFalse(verified['active'])

    def test_permission_scope_and_content_checks(self):
        r,grant=self.receipt()
        r['scopes']['commercial_model_distribution']=False
        with self.assertRaisesRegex(ValueError,'Consent'):
            check(r,self.project['file'],grant,[],(set(),set(),set()))
        r['scopes']['commercial_model_distribution']=True
        grant.write_text('changed')
        with self.assertRaisesRegex(ValueError,'evidence bytes'):
            check(r,self.project['file'],grant,[],(set(),set(),set()))

    def test_transitive_partition_conflict(self):
        r,grant=self.receipt()
        def previous(i,purpose,creator,room):
            return dict(r,slot=i, purpose=purpose, creator_id=creator,room_group_ids=[room],
                        source_group_id=i,capture_group_id=i,photo_ids=[i],photo={'image_sha256':i})
        others=[previous('E1','independent_evaluation','someone','shared-room'),
                previous('T2','training',r['creator_id'],'shared-room')]
        with self.assertRaisesRegex(ValueError,'spans partitions'):
            check(r,self.project['file'],grant,others,(set(),set(),set()))

    def test_unknown_groups_and_exposed_conflicts_block(self):
        r,grant=self.receipt()
        with self.assertRaisesRegex(ValueError,'Historical'):
            check(r,self.project['file'],grant,[],(set(),{r['photo']['image_sha256']},set()))
        r['room_group_ids']=['unknown-room:1']
        with self.assertRaisesRegex(ValueError,'Unresolved'):
            check(r,self.project['file'],grant,[],(set(),set(),set()))

    def test_real_project_scope_and_exposure_registry(self):
        projects=load_projects()
        self.assertEqual(set(projects),{'178637758','195256255'})
        ids,hashes,groups=exclusions()
        for p in projects.values():
            self.assertIn(p['source_id'],ids)
            self.assertIn(p['photo']['image_sha256'],hashes)
            self.assertIn(p['source_group'],groups)
            self.assertIsNone(p['source_annotations'])


if __name__=='__main__':
    unittest.main()
