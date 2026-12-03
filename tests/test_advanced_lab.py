import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'src'))
"""Unit tests verifying all Volumes III & IV algorithms in advanced_behavioral_bayesian_lab.py."""
import numpy as np
from advanced_behavioral_bayesian_lab import (
    rope_hdi_decision,
    sequential_bf_trajectory,
    simulate_simpson_confounder,
    simulate_collider_bias,
    ordinal_probit_probs,
    zip_loglik,
    weibull_censored_loglik,
    gp_posterior_rbf,
    sdt_dprime_criterion,
    simulate_rescorla_wagner,
    rescorla_wagner_loglik,
    simulate_lba,
    bayesian_ab_expected_loss,
)


def test_rope_hdi_and_sequential_bf():
    rng = np.random.default_rng(42)
    eff = rope_hdi_decision(rng.normal(40.0, 5.0, 5000), rope=(-10.0, 10.0))
    assert eff["decision"] == "REJECT_NULL_OUTSIDE_ROPE"
    null = rope_hdi_decision(rng.normal(0.5, 2.0, 5000), rope=(-10.0, 10.0))
    assert null["decision"] == "ACCEPT_PRACTICAL_NULL_INSIDE_ROPE"

    y_eff = rng.normal(0.5, 1.0, 120)
    traj = sequential_bf_trajectory(y_eff, step=20)
    assert traj[-1][1] > 10.0


def test_causal_simpson_and_collider():
    simp = simulate_simpson_confounder()
    # Naive pooled slope flips sign (+), causal adjusted slope recovers negative (-18)
    assert simp["naive_slope"] > 10.0
    assert -24.0 < simp["causal_adjusted_slope"] < -12.0

    col = simulate_collider_bias()
    assert abs(col["r_unselected"]) < 0.08
    assert col["r_after_collider_selection"] < -0.35


def test_ordinal_zip_survival_gp():
    probs = ordinal_probit_probs(0.0, np.array([-1.5, -0.5, 0.5, 1.5]))
    assert len(probs) == 5 and np.isclose(np.sum(probs), 1.0)

    y_counts = np.array([0, 0, 0, 0, 3, 5, 4, 2, 0, 6])
    assert zip_loglik(y_counts, 0.35, 4.0) > zip_loglik(y_counts, 0.01, 4.0)

    ll_c = weibull_censored_loglik(np.array([2.0, 3.5, 6.0, 6.0]), np.array([True, True, False, False]), 1.8, 4.5)
    assert np.isfinite(ll_c) and ll_c < 0.0

    xo = np.array([0.0, 2.0, 4.0]); yo = np.array([0.0, 1.0, 0.0])
    mu, sd = gp_posterior_rbf(xo, yo, np.array([0.0, 2.0, 4.0]), noise_sd=0.05)
    assert np.allclose(mu, yo, atol=0.08) and np.all(sd < 0.1)


def test_sdt_rl_lba_ab():
    sdt = sdt_dprime_criterion(hits=85, n_signal=100, false_alarms=15, n_noise=100)
    assert 1.8 < sdt["d_prime_mean"] < 2.3 and abs(sdt["criterion_mean"]) < 0.15

    actions, rewards = simulate_rescorla_wagner(alpha=0.35, beta=6.0, n_trials=160, seed=42)
    ll_true = rescorla_wagner_loglik(actions, rewards, alpha=0.35, beta=6.0)
    ll_wrong = rescorla_wagner_loglik(actions, rewards, alpha=0.01, beta=0.5)
    assert ll_true > ll_wrong + 5.0

    rts, choices = simulate_lba(v_means=(1.8, 0.8), n_trials=400, seed=42)
    assert np.all(rts > 0.22) and np.mean(choices == 0) > 0.75

    ab = bayesian_ab_expected_loss(120, 3000, 165, 3000)
    assert ab["prob_b_beats_a"] > 0.99 and ab["expected_loss_choose_b"] < 0.0005
