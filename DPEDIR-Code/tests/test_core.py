import unittest
import numpy as np
import torch

from Encryption_algorithm.key_schedule import sample_key, TRAIN_PROFILES, HELDOUT_PROFILE
from Feature_extraction.local_length_sequency import vli_length
from Privacy.dp_mechanism import clip_l2, analytical_gaussian_sigma, gaussian_delta
from Retrieval_model.backbone import DPEDIRVisionTransformer

class CoreTests(unittest.TestCase):
    def test_table12_ranges(self):
        rng = np.random.default_rng(1)
        for _ in range(20):
            k = sample_key(rng, 'train')
            self.assertTrue(0 <= k.permutation_seed <= 899999)
            self.assertTrue(2000000 <= k.sign_seed <= 2899999)
            self.assertIn(k.quality, (75,85,95))
            self.assertIn(k.entropy_profile, TRAIN_PROFILES)
        k = sample_key(rng, 'full_drift')
        self.assertTrue(1000000 <= k.permutation_seed <= 1049999)
        self.assertTrue(3000000 <= k.sign_seed <= 3049999)
        self.assertIn(k.quality, (65,90))
        self.assertEqual(k.entropy_profile, HELDOUT_PROFILE)

    def test_vli(self):
        x = np.array([0,1,2,3,4,7,8,-8])
        np.testing.assert_array_equal(vli_length(x), np.array([0,1,2,2,3,3,4,4], dtype=np.float32))

    def test_clip(self):
        y = clip_l2(np.array([3.0,4.0], dtype=np.float32), 1.0)
        self.assertAlmostEqual(float(np.linalg.norm(y)), 1.0, places=6)

    def test_analytical_sigma(self):
        s = analytical_gaussian_sigma(5.0, 1e-5, 2.0)
        self.assertGreater(s, 0.0)
        self.assertLessEqual(gaussian_delta(5.0, s, 2.0), 1.000001e-5)

    def test_model_output_normalized(self):
        model = DPEDIRVisionTransformer(embedding_dim=64,num_layers=1,num_heads=4,feedforward_dim=128,max_blocks=16)
        v = torch.randn(2,16,128)
        z = torch.randn(2,16,3)
        h = torch.randn(2,522)
        out = model(v,z,h)
        self.assertEqual(tuple(out.shape),(2,64))
        self.assertTrue(torch.allclose(torch.linalg.vector_norm(out,dim=1), torch.ones(2), atol=1e-4))

if __name__ == '__main__':
    unittest.main()
