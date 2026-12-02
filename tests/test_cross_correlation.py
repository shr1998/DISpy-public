import unittest

import numpy as np
import torch

from dispy import utillis_new_gpu as cc
from dispy.h5_auto import migrate_cc_channel_params


class CorrelationBackendTests(unittest.TestCase):
    def test_tensor_backend_matches_numpy_for_both_stack_modes(self):
        device = torch.device('cpu')
        for samples in (64, 65):
            data = np.random.default_rng(14).standard_normal((5, 3, samples))
            valid = np.ones(data.shape[:2])
            valid[2, 1] = 0
            for substack in (False, True):
                with self.subTest(samples=samples, substack=substack):
                    params = dict(b_ch=0, e_ch=5, step=1, c_range=3, delta=0.01,
                                  freqmin=2, freqmax=40, freq_norm='rma',
                                  smooth_N=3, substack=substack)
                    expected = cc._corrs_cor_numpy(data, params, valid, lambda _: None, 0, 100)
                    actual = cc.corrs_cor(data, params, valid, lambda _: None, device=device)
                    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-12)

    def test_migrate_legacy_channel_bounds(self):
        old = dict(b_ch=0, e_ch=122, channel_origin=620, read_channel_range=[220, 342])
        self.assertEqual(migrate_cc_channel_params(old), dict(b_ch=620, e_ch=742))
