"""Offline E19 checks. Fixtures are the approved records and synthetic geometry."""
import unittest

import audit


class RightsTests(unittest.TestCase):
    def setUp(self):
        self.proposal = audit.read(audit.OUT/'conditional-acquisition.json')
        self.rows = audit.scope(self.proposal)

    def test_extra_or_repeated_source(self):
        self.proposal['records'].append(self.rows[141346])
        with self.assertRaisesRegex(ValueError, 'ID list'):
            audit.scope(self.proposal)
        self.proposal['records'].pop()
        self.rows[28281]['source_photo_id'] = self.rows[42492]['source_photo_id']
        with self.assertRaisesRegex(ValueError, 'Source or target'):
            audit.scope(self.proposal)

    def test_scope_limits_and_substitution(self):
        for key in audit.LIMITS:
            doc = audit.read(audit.OUT/'conditional-acquisition.json')
            doc['evidence_limits'][key] = -1
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, 'bounds'):
                audit.scope(doc)
        self.proposal['substitutions'] = True
        with self.assertRaisesRegex(ValueError, 'bounds'):
            audit.scope(self.proposal)

    def test_target_replacement(self):
        self.rows[141346]['lvis_ids'].remove(511361)
        with self.assertRaisesRegex(ValueError, 'Source or target'):
            audit.scope(self.proposal)

    def test_no_permission_from_metadata(self):
        records = audit.checked('rights-by-ID.json')['records']
        for row in self.rows.values():
            receipt, = [r for r in records if r['image_id'] == row['image_id']]
            decision = audit.decision(receipt, row, [])
            self.assertEqual(decision['status'], 'B')
            self.assertIsNone(decision['verified_licence'])
            self.assertFalse(decision['acquisition_eligible'] or decision['training_admitted'])
            with self.assertRaisesRegex(ValueError, 'changed rights'):
                audit.decision(dict(receipt, metadata_creator_aliases=['synthetic']), row, [])
            with self.assertRaisesRegex(ValueError, 'identity mismatch'):
                audit.decision(dict(receipt, source_photo_id='swapped'), row, [])

    def test_access_stays_closed(self):
        access = audit.access_record()
        self.assertEqual(access['source_page_route'], 'closed')
        self.assertEqual(access['remote_requests'], 0)
        self.assertTrue(access['api_key_required'])
        self.assertFalse(access['credentials_inspected'] or access['intended_use_permission_documented'])

    def test_partition_isolation(self):
        audit.verify_history(self.rows)
        partitions = audit.identity_rows()
        for name, count in [('optimization', 59), ('inner_development', 19),
                            ('combined_development', 36), ('phase5_frozen_evaluation', 60)]:
            self.assertEqual(len(partitions[name]), 2*count)
        for row in self.rows.values():
            for name, tokens in partitions.items():
                self.assertTrue(tokens.isdisjoint([row['image_id'], row['source_photo_id']]), name)

    def test_saved_counts_and_conflict(self):
        report = audit.read(audit.HERE/'evidence.json')
        self.assertFalse(report['acquisition_ready_ids'])
        lamp, desk, cabinet = report['records']
        self.assertEqual(desk['cross_dataset_iou_ge_half'], [
            dict(lvis_id=718876, coco_id=393480, category='dining table', bbox_iou=0.953719)])
        self.assertTrue(cabinet['native_target_nonexhaustive'])
        for row in [lamp, desk, cabinet]:
            _, cid, label, ids = audit.TARGETS[row['coco_image_id']]
            self.assertEqual((row['native_category_id'], row['native_name']), (cid, label))
            self.assertEqual([a['id'] for a in row['target_instances']], ids)
            self.assertFalse(row['active'])
            self.assertIsNone(row['physical_objects_distinct'])


class GeometryTests(unittest.TestCase):
    raw = dict(id=1, bbox=[0, 0, 8, 9], area=36, segmentation=[[0, 0, 8, 0, 0, 9]])

    def test_native_pixel_edges(self):
        geom = audit.target_geometry(self.raw, (8, 9))
        self.assertEqual(geom['extent_discrepancy_pixels'], 0)
        self.assertEqual(geom['polygon_count'], 1)

    def test_bad_polygons_and_extents(self):
        for polygon in [[], [0, 0, 8, 0, 0], [0, 0, 8, 0, 0, 10], [0, 0, 1, 1, 2, 2],
                        [0, 0, 8, 0, 0, 8], [0, 0, 8, 0, 0, float('nan')]]:
            with self.subTest(polygon=polygon), self.assertRaises(ValueError):
                audit.target_geometry(dict(self.raw, segmentation=[polygon]), (8, 9))
        with self.assertRaises(ValueError):
            audit.target_geometry(dict(self.raw, segmentation=[]), (8, 9))

    def test_duplicate_identity_box_or_mask(self):
        geom = audit.target_geometry(self.raw, (8, 9))
        for key in ('id', 'bbox_xywh', 'mask_sha256'):
            other = dict(id=2, bbox_xywh=[1, 1, 3, 3], mask_sha256='other')
            other[key] = geom[key]
            with self.assertRaisesRegex(ValueError, 'Duplicate '+key):
                audit.distinct([geom, other])


if __name__ == '__main__':
    unittest.main()
