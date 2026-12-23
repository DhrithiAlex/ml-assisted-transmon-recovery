import unittest
import numpy as np
from transmon_recovery.physics import build_transmon_hamiltonian, transmon_f01
from transmon_recovery.spectroscopy import noisy_spectroscopy_features, extract_peak, noisy_feature_vector
from transmon_recovery.data import generate_dataset

class TestModel(unittest.TestCase):
    def test_charge_limit(self):
        self.assertAlmostEqual(transmon_f01(0,.3,0,3),1.2)
        H=build_transmon_hamiltonian(5,.3,.2,4)
        np.testing.assert_allclose(H,H.T)
        self.assertAlmostEqual(H[0,1],-2.5)
    def test_cutoff(self):
        for ej,ec in [(5,.5),(25,.1),(15,.25)]:
            self.assertAlmostEqual(transmon_f01(ej,ec,.25,14),transmon_f01(ej,ec,.25,18),places=7)
    def test_fixed_grid_and_peak(self):
        a,y,f=noisy_spectroscopy_features(5,.1,noise_sigma=0)
        b,z,g=noisy_spectroscopy_features(25,.5,noise_sigma=0)
        np.testing.assert_array_equal(a,b)
        self.assertAlmostEqual(extract_peak(a,y,a[np.argmax(y)]),f,places=5)
        self.assertAlmostEqual(extract_peak(b,z,b[np.argmax(z)]),g,places=5)
    def test_features(self):
        x=noisy_feature_vector(15,.25,.12,rng=np.random.default_rng(42))
        y=noisy_feature_vector(15,.25,.12,rng=np.random.default_rng(42))
        self.assertEqual(x.shape,(8,));self.assertTrue(np.all(np.isfinite(x)))
        np.testing.assert_array_equal(x,y)
    def test_dataset(self):
        X,y=generate_dataset(4,seed=8)
        self.assertEqual(X.shape,(4,8));self.assertEqual(y.shape,(4,3))
        X2,y2=generate_dataset(4,seed=8)
        np.testing.assert_array_equal(X,X2);np.testing.assert_array_equal(y,y2)
