"""Test the native-raster clustering interface with synthetic ion embeddings."""

import unittest

import numpy as np
from sklearn.metrics import adjusted_rand_score

from msi_workflow.spatial.clustering import (LEGACY_METHODS, METHODS, fit_ssc, gaussian_smooth,
                                            neighbor_voter, shared_neighbor_graph)
from msi_workflow.spatial.benchmark import align_labels, best_model, consensus
from msi_workflow.spatial.advanced_clustering import potts_assignment
from msi_workflow.spatial.sweep import align_strata, measure_sections, realized_peers, select_peers
from msi_workflow.spatial.domains import Model, Slice, Trial, embed, fit_models, spatial_neighbours


class SpatialClusteringTest(unittest.TestCase):
    def test_shared_neighbor_graph_and_noise_votes(self):
        self.assertTrue({"snn","snn_leiden"}.issubset(METHODS))
        training = np.array([[0.],[.1],[.2],[.4]])
        adjacency,search = shared_neighbor_graph(training,neighbors=2)
        np.testing.assert_allclose(adjacency.toarray(),adjacency.toarray().T)
        np.testing.assert_array_equal(adjacency.diagonal(),0.)
        self.assertAlmostEqual(adjacency[0,1],1/3)
        predict = neighbor_voter(search,np.array([-1,0,0,0]),{},neighbors=1)
        labels,confidence = predict(training)
        np.testing.assert_array_equal(labels,[-1,0,0,0])
        np.testing.assert_array_equal(confidence,[0,1,1,1])

    def test_methods_project_independent_sections(self):
        rng = np.random.default_rng(73)
        y, x = np.indices((12, 24)).reshape(2, -1)
        truth = x // 8
        centers = np.array([[-7, 1], [0, 8], [7, -3]])
        slices = []
        projected = []
        for i, split in enumerate(("training", "training", "holdout")):
            values = (centers[truth] + rng.normal(0, .35, (len(x), 2))).astype(np.float32)
            projected.append(values)
            slices.append(Slice(str(i), "", split, x, y, rng.permutation(len(x)),
                                rng.uniform(size=len(x)), values, np.ones_like(values, dtype=bool)))
        fit_index = {i:np.arange(len(x)) for i in range(2)}
        models, failures = fit_models(slices, projected, fit_index, domains=3,
                                      spatial_weight=0, methods=LEGACY_METHODS)
        self.assertFalse(failures)
        self.assertEqual(len(models), len(LEGACY_METHODS))
        selected = best_model(models)
        self.assertTrue(selected.trial.passed)
        self.assertIs(type(selected.trial.min_holdout_silhouette), float)
        self.assertEqual(adjusted_rand_score(truth, selected.labels[-1]), 1)
        self.assertTrue(np.all((selected.margins[-1] >= 0) & (selected.margins[-1] <= 1)))
        for model in models:
            with self.subTest(method=model.trial.method):
                self.assertTrue(model.trial.passed)
                self.assertGreater(model.trial.min_holdout_silhouette, .85)
                self.assertEqual(adjusted_rand_score(truth, model.labels[-1]), 1)

    def test_adaptive_mean_downweights_dissimilar_raster_neighbor(self):
        x = np.arange(5)
        values = np.array([[0.0], [0.02], [0.0], [20.0], [20.02]])
        sl = Slice("fixture", "", "training", x, x*0, x, x, values, values > 0)
        self.assertLess(spatial_neighbours(sl, values, adaptive=True)[2, 0],
                        spatial_neighbours(sl, values)[2, 0])
        self.assertLess(gaussian_smooth(sl,values,1,adaptive=True)[2,0],
                        gaussian_smooth(sl,values,1)[2,0])

    def test_ssc_retains_informative_ions(self):
        rng = np.random.default_rng(31)
        truth = np.repeat(np.arange(3),100)
        values = rng.normal(0,.25,(len(truth),12))
        values[:,0] += 7*truth
        model,scores = fit_ssc(values,3,17,6.)
        labels,posterior = model(values)
        self.assertEqual(adjusted_rand_score(labels,truth),1.)
        np.testing.assert_array_equal(np.any(scores!=0,axis=0),np.arange(12)==0)
        self.assertTrue(np.all((posterior>=1/3)&(posterior<=1)))

    def test_training_only_alignment_and_tie_break(self):
        reference = [np.array([0,0,1,1]),np.array([0,0,1,1])]
        candidate = [np.array([2,2,0,1]),np.array([0,0,2,2])]
        mapping = align_labels(reference,candidate,[0],3)
        self.assertEqual(mapping[2],0)
        self.assertEqual(set(mapping),{0,1,2})
        winner,agreement,entropy,tied = consensus(
            [np.array([1,1,0]),np.array([0,1,0])],0)
        np.testing.assert_array_equal(winner,[1,1,0])
        np.testing.assert_allclose(agreement,[.5,1.,1.])
        np.testing.assert_allclose(entropy,[1.,0.,0.])
        np.testing.assert_array_equal(tied,[True,False,False])

    def test_holdout_does_not_change_fitted_pca(self):
        rng = np.random.default_rng(13)
        def section(i, signal):
            x = np.arange(len(signal))
            split = "training" if i < 2 else "holdout"
            return Slice(str(i), "", split, x, x*0, x, x, signal, signal>0)
        ions = rng.uniform(.1, 20, size=(3,120,25))
        sections = [section(i,z) for i,z in enumerate(ions)]
        altered = [*sections[:2],section(2,ions[2]*100)]
        before = embed(sections,[0,1],np.ones(25,dtype=bool),1,bench=True)
        after = embed(altered,[0,1],np.ones(25,dtype=bool),1,bench=True)
        np.testing.assert_array_equal(before[2].components_,after[2].components_)
        np.testing.assert_allclose(before[0][0],after[0][0])
        self.assertFalse(np.allclose(before[0][-1],after[0][-1]))

    def test_missing_projected_domain_is_reported(self):
        x = np.arange(60)
        values = x[:,None]
        sl = Slice("slice", "", "holdout", x, x*0, x, x, values, values>0)
        rows = list(measure_sections([sl],[x*0],[np.ones(len(x))],np.array([0,1])))
        self.assertEqual(rows[1][1:4],(1,0,0.))

    def test_potts_smoothing_and_density_noise(self):
        unary = np.array([[2.,0.], [0.,.1], [2.,0.]])
        neighbors = np.array([[-1,1],[0,2],[1,-1]])
        labels,margins = potts_assignment(unary,neighbors,np.array([0,1,0]),beta=1.)
        np.testing.assert_array_equal(labels,[0,0,0])
        self.assertTrue(np.all((margins>0)&(margins<=1)))
        winner,agreement,entropy,_=consensus([np.array([-1,0]),np.array([-1,-1])],0)
        np.testing.assert_array_equal(winner,[-1,0])
        np.testing.assert_allclose(agreement,[1.,.5])
        np.testing.assert_allclose(entropy,[0.,1.])

    def test_k_stratum_alignment_does_not_merge_unmatched_methods(self):
        def example(method,k,labels):
            trial = Trial(method,k,0.,.3,.9,k,2,0.,0.,.9,0.,True,target_k=3)
            return Model(trial,[np.array(labels)],[np.ones(len(labels))])
        baseline=example("sa_kmeans",3,[0,0,1,1,2,2,0,1])
        a=example("spatial_leiden",4,[0,0,1,1,2,2,3,3])
        b=example("umap_hdbscan",4,[0,0,1,1,2,2,3,-1])
        methods=("sa_kmeans","spatial_leiden","umap_hdbscan")
        peers=select_peers([baseline,a,b],methods,[3])
        aligned,refs=align_strata([baseline,a,b],peers,baseline,"sa_kmeans",[0])
        self.assertIs(refs[3],baseline)
        self.assertNotEqual(aligned[id(a)][1][-1],aligned[id(b)][1][-1])
        self.assertEqual(aligned[id(b)][0][0][-1],-1)
        exact=realized_peers([baseline,a,b],methods,[3])
        self.assertEqual(set(exact[3]),{"sa_kmeans"})
        self.assertEqual(set(exact[4]),{"spatial_leiden","umap_hdbscan"})


if __name__ == "__main__":
    unittest.main()
