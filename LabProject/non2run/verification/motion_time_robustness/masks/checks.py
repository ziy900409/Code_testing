"""Pure synthetic acceptance and scalar oracles for segmentation diagnostics."""
import importlib
import itertools
from pathlib import Path
import statistics
import sys
import unittest

import numpy as np

HERE = Path(__file__).resolve().parent
UNIT = HERE.parents[2]
sys.path.insert(0, str(UNIT/'tools'))
import motion_time_robustness_masks as m


def scalar_runs(flags):
    result = []
    i = 0
    while i < len(flags):
        j = i+1
        while j < len(flags) and flags[j] == flags[i]:
            j += 1
        result.append((i, j, flags[i]))
        i = j
    return result


def oracle_stage(values, fs, threshold, minimum, gap):
    raw = [float(x) > threshold for x in values]
    after = raw.copy()
    for a,b,state in scalar_runs(raw):
        if not state and a > 0 and b < len(values) and (b-a)/fs < gap-1e-12:
            after[a:b] = [True]*(b-a)
    final = after.copy()
    for a,b,state in scalar_runs(after):
        if state and (b-a)/fs < minimum-1e-12:
            final[a:b] = [False]*(b-a)
    return raw, after, final


def oracle_graph(a, b):
    """All interval pairs, followed by an independent undirected traversal."""
    output = []
    for state in (True, False):
        aa = [(s,e) for s,e,v in scalar_runs(list(a)) if v == state]
        bb = [(s,e) for s,e,v in scalar_runs(list(b)) if v == state]
        edges = [(i,j,max(x[0],y[0]),min(x[1],y[1])) for i,x in enumerate(aa) for j,y in enumerate(bb)
                 if max(x[0],y[0]) < min(x[1],y[1])]
        neighbors = {('a',i):set() for i in range(len(aa))}
        neighbors.update({('b',j):set() for j in range(len(bb))})
        for i,j,_,_ in edges:
            neighbors['a',i].add(('b',j));neighbors['b',j].add(('a',i))
        unseen = set(neighbors)
        while unseen:
            todo = [min(unseen)];found = set()
            while todo:
                node = todo.pop()
                if node in found:continue
                found.add(node);todo.extend(neighbors[node]-found)
            unseen -= found
            na = sum(side == 'a' for side,_ in found);nb = len(found)-na
            typ = ('ONLY_B' if na == 0 else 'ONLY_A' if nb == 0 else 'ONE_TO_ONE' if na == nb == 1
                   else 'SPLIT_IN_B' if na == 1 else 'MERGED_IN_B' if nb == 1 else 'COMPLEX_REPARTITION')
            output.append((state, typ, tuple(sorted(aa[i] for side,i in found if side == 'a')),
                           tuple(sorted(bb[j] for side,j in found if side == 'b')),
                           tuple(sorted((i,j,s,e) for i,j,s,e in edges if ('a',i) in found))))
    return sorted(output)


class StageKnown(unittest.TestCase):
    def test_fraction_median_origin(self):
        z = m.stage_masks([0]*20+[10]*20,100,5,offset=13)
        s = z['stages'][-1]
        self.assertEqual(s['low_speed_fraction'],.5);self.assertEqual(s['moving_speed_median'],10)
        self.assertEqual(s['exposure_s'],.4)
        self.assertEqual([x['raw_interval'] for x in s['segments']],[[13,33],[33,53]])

    def test_order_and_net_counts(self):
        z = m.stage_masks([10]*9+[0]*4+[10]*9,100,5)
        self.assertEqual(z['counts']['added_by_gap'],4)
        self.assertEqual(z['counts']['removed_after_minimum'],0)
        self.assertEqual(z['counts']['net_low_count_delta'],-4)
        self.assertTrue(z['masks']['final'].all())
        z = m.stage_masks([10]*2+[0]*2+[10]*2,100,5)
        self.assertEqual(z['counts']['added_by_gap'],2)
        self.assertEqual(z['counts']['removed_after_minimum'],6)
        self.assertEqual(z['counts']['added_then_removed'],2)
        self.assertEqual(z['counts']['net_low_count_delta'],4)

    def test_equal_rules_and_threshold(self):
        z = m.stage_masks([10]*10+[0]*5+[10]*10,100,5)
        self.assertEqual(int(z['masks']['final'].sum()),20)
        self.assertEqual(z['counts']['added_by_gap'],0)
        self.assertFalse(m.stage_masks([5]*10,100,5)['masks']['final'].any())
        self.assertFalse(m.stage_masks([10]*9,100,5)['masks']['final'].any())

    def test_edge_gaps_and_pooled_median(self):
        z = m.stage_masks([0]*2+[10]*20+[0]*2,100,5)
        self.assertEqual(z['stages'][-1]['low_speed_fraction'],4/24)
        z = m.stage_masks([10]*50+[0]*20+[30]*20,100,5)
        self.assertEqual(z['stages'][-1]['moving_speed_median'],10)


class ComparisonKnown(unittest.TestCase):
    def test_jaccard_disagreement(self):
        z = m.compare_masks([1,1,0,0],[1,0,1,0],100,offset=17)
        self.assertEqual(z['disagreement_intervals'],2)
        self.assertEqual(z['disagreement_s'],.02);self.assertEqual(z['disagreement_fraction'],.5)
        for state in ('moving','low_speed'):
            self.assertEqual(z['states'][state]['jaccard'],1/3)

    def test_absence_and_degeneracy(self):
        z = m.compare_masks([0]*4,[0]*4,100)
        self.assertIsNone(z['states']['moving']['jaccard'])
        self.assertEqual(z['states']['moving']['status'],'ABSENT_IN_BOTH')
        self.assertEqual(z['states']['low_speed']['jaccard'],1)
        self.assertEqual(z['degeneracy']['a'],'ALL_LOW_SPEED')


class ScalarAndGraph(unittest.TestCase):
    def test_scalar_stage_oracle(self):
        rng = np.random.default_rng(731)
        for fs in (50,100,180,200,250):
            for _ in range(8):
                speed = rng.choice([0,5,10,30],200)
                for minimum,gap in ((.1,.05),(0,0),(.05,.025),(.2,.1)):
                    z = m.stage_masks(speed,fs,5,minimum,gap,13)
                    for key,expected in zip(('raw','after_gap','final'),oracle_stage(speed,fs,5,minimum,gap)):
                        np.testing.assert_array_equal(z['masks'][key],expected)
                    for s,key in zip(z['stages'],('raw','after_gap','final')):
                        mask = z['masks'][key];selected = [float(x) for x,v in zip(speed,mask) if v]
                        self.assertEqual(s['moving_speed_median'],statistics.median(selected) if selected else None)
                        self.assertEqual(s['low_speed_fraction'],sum(not bool(v) for v in mask)/len(mask))
                    self.assertEqual(z['counts']['net_low_count_delta'],z['counts']['removed_after_minimum']-z['counts']['added_by_gap'])

    def test_baseline_old_kernel_equivalence(self):
        old = importlib.import_module('motion_time_structure')
        cfg = {'minimum_move_s':.1,'merge_low_gap_s':.05}
        speed = [0]*10+[10]*9+[0]*4+[10]*9+[0]*8
        for fs in (100,200):
            z = m.stage_masks(speed,fs,5,offset=13)
            old_summary = old.summarize(speed,fs,5,cfg,13)
            for key in ('low_speed_fraction','moving_speed_median','exposure_s','segments'):
                self.assertEqual(z['stages'][-1][key],old_summary[key])

    def test_one_to_one_offsets_censoring(self):
        a = np.zeros(50,bool);b=a.copy();a[10:30]=True;b[12:32]=True
        z = m.segment_overlap_graph(a,b,100,offset=17)
        moving = [x for x in z['components'] if x['state']=='moving']
        self.assertEqual(len(moving),1);c=moving[0]
        self.assertEqual(c['type'],'ONE_TO_ONE')
        self.assertEqual(c['a_segments'][0]['raw_interval'],[27,47])
        self.assertEqual(c['start_delta_s'],.02);self.assertEqual(c['end_delta_s'],.02)
        self.assertEqual(c['duration_delta_s'],0)
        a[:10]=True
        z=m.segment_overlap_graph(a,b,100,17)
        c=next(x for x in z['components'] if x['state']=='moving')
        self.assertIsNone(c['start_delta_s']);self.assertTrue(c['censored_start'])

    def test_split_merge_no_forced_pair(self):
        a = np.zeros(50,bool);b=a.copy();a[10:30]=True;b[10:18]=True;b[22:30]=True
        z=m.segment_overlap_graph(a,b,100)
        c=next(x for x in z['components'] if x['state']=='moving')
        self.assertEqual(c['type'],'SPLIT_IN_B');self.assertEqual(len(c['edges']),2)
        self.assertIsNone(c['start_delta_s']);self.assertIsNone(c['duration_delta_s'])
        self.assertEqual(z['counts']['SPLIT_IN_B'],1)
        z=m.segment_overlap_graph(b,a,100)
        self.assertEqual(next(x for x in z['components'] if x['state']=='moving')['type'],'MERGED_IN_B')

    def test_nonzero_duration_and_reversed_direction(self):
        a=np.zeros(50,bool);b=a.copy();a[10:30]=True;b[12:35]=True
        c=next(x for x in m.segment_overlap_graph(a,b,100,17)['components'] if x['state']=='moving')
        self.assertEqual(c['start_delta_s'],.02);self.assertEqual(c['end_delta_s'],.05)
        self.assertEqual(c['duration_delta_s'],.03)
        reverse=next(x for x in m.segment_overlap_graph(b,a,100,17)['components'] if x['state']=='moving')
        self.assertEqual(reverse['start_delta_s'],-.02);self.assertEqual(reverse['end_delta_s'],-.05)
        self.assertEqual(reverse['duration_delta_s'],-.03)

    def test_positive_overlap_not_touch(self):
        a=np.zeros(30,bool);b=a.copy();a[5:10]=True;b[10:15]=True
        moving=[x for x in m.segment_overlap_graph(a,b,100)['components'] if x['state']=='moving']
        self.assertEqual(sorted(x['type'] for x in moving),['ONLY_A','ONLY_B'])
        self.assertTrue(all(not x['edges'] for x in moving))

    def test_complete_graph_oracle(self):
        rng=np.random.default_rng(19)
        for _ in range(25):
            a=rng.choice([False,True],60);b=rng.choice([False,True],60)
            z=m.segment_overlap_graph(a,b,200,17);actual=[]
            for c in z['components']:
                aa=tuple(sorted((x['raw_interval'][0]-17,x['raw_interval'][1]-17) for x in c['a_segments']))
                bb=tuple(sorted((x['raw_interval'][0]-17,x['raw_interval'][1]-17) for x in c['b_segments']))
                ee=tuple(sorted((e['a_index'],e['b_index'],e['raw_interval'][0]-17,e['raw_interval'][1]-17) for e in c['edges']))
                actual.append((c['state']=='moving',c['type'],aa,bb,ee))
            self.assertEqual(sorted(actual),oracle_graph(a,b))
            self.assertEqual(sum(z['counts'].values()),len(z['components']))

    def test_grid_size_and_baseline(self):
        speed=[0]*20+[10]*20
        z=m.rule_grid(speed,100,[1,2,5,10,20,50],[0,.05,.1,.2],[0,.025,.05,.1],offset=13)
        self.assertEqual(len(z['summaries']),96);self.assertEqual(len(z['comparisons']),90)
        self.assertEqual(sum(r['is_baseline'] for r in z['summaries']),6)
        for r in z['summaries']:
            self.assertEqual(r['exposure_s'],.4)
        self.assertTrue(all(r['minimum_move_s'] != .1 or r['merge_low_gap_s'] != .05 for r in z['comparisons']))

    def test_invalid_inputs(self):
        for speed,fs in (([],100),([1,float('nan')],100),([-1],100),([1],0),([1+2j],100)):
            with self.assertRaises(ValueError):m.stage_masks(speed,fs,5)
        for a,b in (([],[]),([1],[1,0]),([2],[1]),([float('nan')],[1])):
            with self.assertRaises(ValueError):m.compare_masks(a,b,100)
            with self.assertRaises(ValueError):m.segment_overlap_graph(a,b,100)
        for offset in (-1,.5,True):
            with self.assertRaises(ValueError):m.stage_masks([1],100,5,offset=offset)
        with self.assertRaises(ValueError):m.rule_grid([1],100,[5],[0],[0])

    def test_inputs_and_stage_arrays_are_independent(self):
        speed=np.array([0]*20+[10]*20,float);saved=speed.copy()
        z=m.stage_masks(speed,100,5)
        z['masks']['final'][:]=False
        np.testing.assert_array_equal(speed,saved)
        self.assertEqual(int(z['masks']['raw'].sum()),20)
        self.assertEqual(int(z['masks']['after_gap'].sum()),20)


if __name__ == '__main__':unittest.main(verbosity=2)
