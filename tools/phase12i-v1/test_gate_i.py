import unittest
from pilot_i import gate


class Feasibility(unittest.TestCase):
    def setUp(self):
        self.groups = dict(a='A', b='B', c='C', d='C')
        self.keys = [(u, 'chair', 0) for u in self.groups]
        self.old = dict(hits=dict.fromkeys(self.keys[:1]), high=set())
        self.new = dict(hits=dict.fromkeys(self.keys), high=set())
        self.risks = dict(scoped=set(), duplicate=set(), fragment=set(), cross=set())

    def check(self, cap=2):
        return gate(self.old,self.new,self.groups,self.risks,cap)['passed']

    def test_new_in_two_groups_and_no_loss(self):
        self.assertTrue(self.check())
        self.assertFalse(self.check(3))
        del self.new['hits'][self.keys[0]]
        self.assertFalse(self.check())

    def test_two_photos_in_same_group_only_count_once(self):
        del self.new['hits'][self.keys[1]]
        self.assertFalse(self.check())

    def test_strict_alternative(self):
        self.old['hits']=self.new['hits']
        self.new['high'].update(self.keys[1:])
        self.assertFalse(self.check())
        self.new['high'].add(self.keys[0])
        self.assertTrue(self.check())

    def test_scoped_or_systematic_risk(self):
        self.risks['duplicate'].add(self.keys[0])
        self.assertTrue(self.check())
        self.risks['duplicate'].add(self.keys[1])
        self.assertFalse(self.check())
        self.risks['duplicate'].clear()
        self.risks['scoped'].add(self.keys[2])
        self.assertFalse(self.check())
