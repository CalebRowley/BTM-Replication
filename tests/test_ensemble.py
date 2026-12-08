import numpy as np

from btm.ensemble import ensemble_from_arrays, log_prior_topk, mixture_logprobs


def test_offline_self_ensemble_equals_model():
    lp = np.random.default_rng(0).normal(-3, 1, size=(4, 31))
    lp_ens, _ = ensemble_from_arrays([lp, lp], [0.3, 0.7])
    assert np.allclose(lp_ens, lp, atol=1e-10)


def test_posterior_resets_and_starts_at_prior():
    lp = np.random.default_rng(0).normal(-3, 1, size=(2, 5, 10))
    _, logpost = mixture_logprobs(lp, np.log([0.25, 0.75]))
    assert np.allclose(np.exp(logpost[:, :, 0].numpy()), [[0.25] * 5, [0.75] * 5])


def test_topk_prior():
    assert np.allclose(np.exp(log_prior_topk([0.2, 0.5, 0.3], 1)), [0, 1, 0])
    assert np.allclose(np.exp(log_prior_topk([0.2, 0.5, 0.3], 2)), [0, 0.625, 0.375])
    lp = np.random.default_rng(0).normal(-3, 1, size=(4, 12))
    other = lp - 1.0
    top1, _ = ensemble_from_arrays([other, lp, other], [0.2, 0.5, 0.3], k=1)
    assert np.allclose(top1, lp)
