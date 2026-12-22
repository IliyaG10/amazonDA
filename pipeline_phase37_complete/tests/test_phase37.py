"""Small deterministic Phase 3.7 checks. No trained models or Amazon files needed."""
from types import SimpleNamespace
import unittest

import numpy as np
from scipy.sparse import csr_matrix

from amazon_recs.models.suggest import Suggester
from amazon_recs.workflow import eligible_diagnostics as diag
from amazon_recs.workflow import eligible_validation as ev
from amazon_recs.workflow import matched_validation as mv


class AnchorTests(unittest.TestCase):
    def test_support_includes_unseen_items_and_weights_slots_separately(self):
        support = diag.prior_support(
            [0, 1, 4, 5, 9, 10, 500], [0, 1, 2, 3, 4, 5, 999], [3, 1, 1, 0, 2, 3, 0],
            [0, 2, 4, 6, 8, 10, -999], [2, 0, 0, 0, 4, 6, 0]).set_index('anchor_band')
        self.assertEqual(support['items'].tolist(), [5, 1, 2, 1, 1])
        self.assertEqual(support['candidate_slots'].tolist(), [10, 3, 2, 2, 3])
        self.assertAlmostEqual(support.loc['0', 'slot_share'], .3)
        self.assertAlmostEqual(support.loc['0', 'item_share'], .2)
        self.assertAlmostEqual(support.loc['all', 'prior_centered_correlation'], 1)
        self.assertAlmostEqual(support.loc['all', 'mean_within_item_sd'], 4)
        self.assertTrue(np.isnan(support.loc['1-4', 'mean_within_item_sd']))
        self.assertTrue(np.isnan(support.loc['10+', 'prior_centered_correlation']))

    def test_empty_and_invalid_inputs(self):
        empty = diag.prior_support([0], [0], [0], [0], [0])
        self.assertFalse(empty['items'].any())
        self.assertTrue(empty.slot_share.isna().all())
        with self.assertRaises(ValueError):
            diag.prior_support([1], [], [1], [1], [1])
        with self.assertRaises(ValueError):
            ev.centered_stats(2, [{'cands': np.array([1, 1])}], [np.array([0, 1])])

    def test_centering_removes_query_offsets(self):
        pools = [{'cands': np.array(x, dtype=int)} for x in [[0, 1], [], [0, 2]]]
        scores = [np.array(x) for x in [[3, 1], [], [20, 24]]]
        counts, means, sd = ev.centered_stats(4, pools, scores)
        np.testing.assert_array_equal(counts, [2, 1, 1, 0])
        np.testing.assert_allclose(means, [-.5, -1, 2, 0])
        np.testing.assert_allclose(sd, [1.5, 0, 0, 0])
        shifted = ev.centered_stats(4, pools, [x + 3 * i for i, x in enumerate(scores)])
        np.testing.assert_allclose(shifted[1], means)
        np.testing.assert_allclose(shifted[2], sd)


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        # Item 1 is held out and would take the sole slot of every source.
        # Item 2 is a hub. Item 3 has lower raw score but much lower degree.
        ids = np.arange(6)
        self.eligible = ids != 1
        S = SimpleNamespace(ids=ids, cats=['a', 'b'], catidx=np.array([0, 1, 1, 1, 0, 0]),
                            pop=np.array([1., 10., 9., 2., 1., 1.]), key=lambda q, c: q * 6 + c,
                            E=np.array([[1., 0.], [1., 0.], [.8, .6], [0., 1.], [0., 1.], [0., 1.]]))
        self.env = SimpleNamespace(S=S, node_of_row=ids, row_of_node=ids, ntitle=ids, titles=ids,
                                   hold=~self.eligible)
        self.graph = SimpleNamespace(Wl=csr_matrix(([3., 2.], ([0, 0], [4, 5])), shape=(6, 6)),
                                     B=csr_matrix(([1.] * 4, ([4, 4, 5, 5], [1, 2, 1, 3])), shape=(6, 6)),
                                     emb=S.E, aa_w=np.ones(6), deg=np.array([2, 2, 99, 1, 3, 3]))
        self.sug = Suggester(self.env, self.graph, None, cfg={'n_graph': 1, 'n_pop': 1, 'n_content': 1},
                             lift=np.zeros((2, 2)))

    def test_filter_before_quotas_and_degree_adjustment_only_for_selection(self):
        unmasked = self.sug.retrieve([0])[0]
        self.assertEqual(unmasked['cands'].tolist(), [1])
        standard = self.sug.retrieve([0], eligible=self.eligible)[0]
        self.assertEqual(standard['cands'].tolist(), [2])
        self.assertEqual(standard['src'].tolist(), [1 | 2 | 4])
        adjusted = self.sug.retrieve([0], eligible=self.eligible, degree_adjust=True)[0]
        self.assertEqual(adjusted['cands'].tolist(), [3, 2])
        self.assertEqual(adjusted['src'].tolist(), [1, 2 | 4])
        self.assertEqual(adjusted['g'].tolist(), [2., 0.])  # raw, not degree-normalized
        self.assertEqual(self.sug.retrieve([0])[0]['cands'].tolist(), [1])

    def test_reject_bad_pools_and_retain_misses(self):
        def audit(c):
            r = dict(q=0, cands=np.asarray(c, dtype=int), src=np.ones(len(c), dtype=int), g=np.zeros(len(c)))
            return diag.audit_pools(self.env, self.graph, [0], {0: {3}}, [r], np.array([2]), self.eligible)
        for c in [[1], [2], [3, 3], [0], [5], [-1], [6]]:
            with self.subTest(c=c), self.assertRaises(ValueError):
                audit(c)
        self.assertEqual(audit([]).candidate_hit.tolist(), [0])
        self.assertEqual(audit([3]).candidate_hit.tolist(), [1])

    def test_no_retrievable_targets_keeps_denominator(self):
        pools = self.sug.retrieve([0], eligible=self.eligible, exclude=np.array([2]))
        scores = {k: [np.empty(0)] for k in ('c', 'c2', 'mp', 'mp_corrected', 'mp_prior', 'degree', 'review_count')}
        truth = {0: {3}}
        info = diag.audit_pools(self.env, self.graph, [0], truth, pools, np.array([2]), self.eligible)
        frame, summary, _, _ = mv.evaluate_lists(self.env, self.graph, pools, truth, scores)
        summary = diag.add_ranking_metrics(frame, summary, info)
        self.assertTrue((summary.empty_retrieval == 1).all())
        self.assertTrue((summary['HR@10'] == 0).all())
        self.assertTrue(summary.hr10_given_retrieval.isna().all())
        probes, _ = mv.compare_pairs(self.env, self.graph, [], scores)
        self.assertTrue(probes.empty)
        self.assertFalse(diag.paired(frame, probes, 10).empty)


if __name__ == '__main__':
    unittest.main()
