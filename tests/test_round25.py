import unittest
import numpy as np
from banking77.rule_learning import learn, execute, worlds, OLD, aggregate
from banking77.audit_round25 import masks, mapping


class Rules(unittest.TestCase):
    def test_restoration(self):
        for m in [1001,2002,3003,4004,5005]:
            r=mapping(m)
            for method in ('majority','soft','confidence','hungarian'):
                np.testing.assert_array_equal(learn(np.eye(10),r,method,bijective=True),r)

    def test_missing_conflict(self):
        p=np.eye(10)[[0,0]]
        np.testing.assert_array_equal(learn(p,[1,2]),np.full(10,-1))
        np.testing.assert_array_equal(execute(learn(p,[1,2]),OLD),OLD)
        with self.assertRaises(ValueError):
            learn(p,[1,2],'hungarian')
        self.assertEqual(learn(p,[1,2],'hungarian',bijective=True)[0],-1)
        p[1,:2]=[.6,.4]
        self.assertEqual(learn(p,[1,2],'confidence')[0],1)
        self.assertEqual(learn(p,[1,2],'soft')[1],2)

    def test_worlds(self):
        for k,n in zip(range(0,9,2),[1,28,70,28,1]):
            a=masks(k)
            self.assertEqual(len(np.unique(a,axis=0)),n)
            self.assertTrue(np.all(a.sum(1)==k))
        old=np.tile(OLD,(8,1))
        new=np.tile(mapping(2002),(8,1))
        self.assertTrue(np.all(execute(worlds(old,new,masks(4)),OLD)==OLD))
        self.assertTrue(np.all(worlds(old,new,masks(8))==new[0]))
        new[0,:]=-1
        self.assertTrue(np.all(aggregate(new)==new[1]))

    def test_no_gold(self):
        q=np.array([4,9,2])
        self.assertTrue(np.all(execute(np.full(10,-1),q)==q))

class Inference(unittest.TestCase):
    def test_crossed_bootstrap_preserves_shared_queries(self):
        from banking77.analyze_round25 import weights,interval
        w=weights(np.random.default_rng(25),np.repeat(OLD,3),1000)
        x=np.broadcast_to(np.tile([0.,1.,2.],10),(5,3,30))
        v=interval(x,w)
        self.assertAlmostEqual(v[0],1)
        np.testing.assert_allclose(v[1:3],v[3:])

    def test_tie_does_not_read_target(self):
        a=np.tile(OLD,(8,1))
        b=np.tile(mapping(1001),(8,1))
        for k in [2,4,6]:
            vote=execute(worlds(a,b,masks(k)),OLD)
            self.assertTrue((vote==(OLD if k<=4 else b[0])).all())
