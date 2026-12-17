import unittest
from time import perf_counter
from unittest.mock import patch

import numpy as np
from scipy.stats import norm

from bayesian_estimation import automatic_gpc as gpc


class AutomaticGPCTests(unittest.TestCase):
    def setUp(self):
        self.x = np.linspace(0, 10, 81)
        self.y = 0.2 + np.exp(-0.5*((self.x-4)/0.7)**2) + 0.01*np.sin(self.x*6)
        self.cfg = gpc.GPCConfig(max_k=2, starts=2, max_nfev=100, ar_iterations=5,
                                 replicas=4, sweeps=20, burn=4, thin=1,
                                 budget_seconds=30)

    def test_normalized_ar1_likelihood_matches_conditional_normals(self):
        rng = np.random.default_rng(42)
        res = rng.normal(size=(4, 25))
        rho = np.array([-0.8, -0.2, 0.0, 0.95])
        sigma = np.array([0.3, 0.8, 1.2, 2.0])
        reference = norm.logpdf(res[:, 0], scale=sigma/np.sqrt(1-rho**2))
        reference += norm.logpdf(res[:, 1:], loc=rho[:, None]*res[:, :-1],
                                 scale=sigma[:, None]).sum(axis=1)
        np.testing.assert_allclose(gpc.loglike_from_residual(res, rho, np.log(sigma)), reference)

    def test_profile_likelihood_matches_explicit_maximum(self):
        residual = np.sin(self.x)
        rho = 0.4
        sigma = np.sqrt(np.mean(gpc.whiten(residual, rho)**2))
        actual = gpc.loglike_from_residual(residual, rho, np.log(sigma))
        self.assertAlmostEqual(gpc.profile_nll2(residual, rho), -2*actual)

    def test_swap_log_ratio_and_antisymmetry(self):
        self.assertAlmostEqual(gpc.swap_log_ratio(0.1, 0.9, -4., -1.), -2.4)
        self.assertAlmostEqual(gpc.swap_log_ratio(0.9, 0.1, -4., -1.), 2.4)

    def test_ordered_prior_and_incremental_residual_updates(self):
        states = gpc.draw_prior(self.x, self.y, 3, self.cfg, 20, np.random.default_rng(1))
        self.assertTrue(np.all(np.diff(states[:, 5::4], axis=1) > 0))
        residual = gpc.residuals_for_states(self.x, self.y, states)
        for j in (0, 1, 4, 5, 6, 7, 8, 9, 10, 11):
            trial = states.copy()
            trial[:, j] += 0.001
            if j == 0:
                updated = residual-(trial[:, 0]-states[:, 0])[:, None]
            elif j == 1:
                updated = residual-(trial[:, 1]-states[:, 1])[:, None]*(self.x-self.x.mean())
            else:
                start = 4+4*((j-4)//4)
                updated = residual+gpc.one_peak(self.x, states[:, start:start+4])-gpc.one_peak(self.x, trial[:, start:start+4])
            np.testing.assert_allclose(updated, gpc.residuals_for_states(self.x, self.y, trial), atol=1e-14)

    def test_analytic_jacobian(self):
        p = gpc.draw_prior(self.x, self.y, 2, self.cfg, 1, np.random.default_rng(4))[0]
        jac = gpc._fit_jacobian(self.x, p)
        for i, j in enumerate([0, 1, *range(4, len(p))]):
            plus, minus = p.copy(), p.copy()
            plus[j] += 1e-6
            minus[j] -= 1e-6
            b1, p1 = gpc.components(self.x, plus)
            b2, p2 = gpc.components(self.x, minus)
            np.testing.assert_allclose(jac[:, i], ((b1+p1.sum(axis=1))-(b2+p2.sum(axis=1)))/2e-6,
                                       atol=1e-7, rtol=1e-5)

    def test_exchange_samples_respect_prior_and_order(self):
        betas = np.array([0., 1e-4, 0.1, 1.])
        warm = gpc.draw_prior(self.x, self.y, 3, self.cfg, 1, np.random.default_rng(7))[0]
        for start in (None, warm):
            result = gpc.exchange_mc(self.x, self.y, 3, self.cfg, betas, 12, start)
            self.assertTrue(result['completed'])
            states = result['cold_samples']
            lo, hi = gpc.parameter_bounds(self.x, self.y, 3, self.cfg)
            self.assertTrue(np.all((states >= lo) & (states <= hi)))
            self.assertTrue(np.all(np.diff(states[:, 5::4], axis=1) > 0))
            recomputed = gpc.loglike_from_residual(gpc.residuals_for_states(self.x, self.y, states), states[:, 2], states[:, 3])
            np.testing.assert_allclose(recomputed, result['loglikes'][:, -1], rtol=1e-11, atol=1e-8)
            self.assertTrue(np.all(result['swap_attempts'] > 0))

    def test_candidates_never_include_unconverged_and_retain_two(self):
        fits = {1: {'bic': 1., 'converged': False}, 2: {'bic': 10., 'converged': True},
                3: {'bic': 100., 'converged': True}}
        chosen, warnings = gpc.select_candidates(fits, 3, 2.)
        self.assertEqual(chosen, [2, 3])
        self.assertTrue(any('boundary' in w for w in warnings))
        self.assertTrue(any('unconverged' in w for w in warnings))
        self.assertEqual(gpc.select_candidates({1: fits[1]}, 1)[0], [])

    def test_best_model_neighbors_are_retained_even_with_large_bic_gap(self):
        fits = {k: {'bic': abs(k-8)*100., 'converged': True} for k in range(1, 11)}
        chosen, _ = gpc.select_candidates(fits, 10, 10.)
        self.assertTrue({7, 8, 9}.issubset(chosen))

    def test_incomplete_run_and_short_chains_are_indeterminate(self):
        run = gpc.exchange_mc(self.x, self.y, 1, self.cfg, np.array([0., 0.1, 1.]),
                              1, deadline=perf_counter()-1)
        self.assertFalse(run['completed'])
        diag = gpc.diagnose_runs([run, run], 1, np.array([0., 0.1, 1.]))
        self.assertEqual(diag['status'], 'indeterminate')
        self.assertIsNone(diag['ti_provisional'])
        self.assertFalse(diag['minimum_checks_passed'])
        self.assertTrue(np.isnan(gpc.split_rhat(np.zeros((2, 6, 1)))).all())

    def test_orchestrator_blocks_unconverged_candidates_and_withholds(self):
        def fake_fit(x, y, initial, k, config, deadline):
            return {'state': initial, 'rho': 0., 'nll2': float(k), 'bic': float(k),
                    'aic': float(k), 'converged': k == 1,
                    'solver_success': k == 1, 'rho_success': True}
        with patch.object(gpc, 'fit_one', side_effect=fake_fit):
            result = gpc.analyze_gpc(self.x, self.y, self.cfg)
        self.assertEqual(result['candidates'], [1])
        self.assertEqual(result['status'], 'indeterminate')
        self.assertIsNone(result['selected_k'])
        self.assertIsNone(result['posterior_probabilities'])
        self.assertIsNone(result['bayesian_area_summary'])
        self.assertFalse(result['sensitivity_experiments_performed'])
        self.assertEqual(len(result['runs'][1]), 2)
        self.assertEqual([r['initialization'] for r in result['runs'][1]], ['prior', 'bic_and_prior'])
        for run in result['runs'][1]:
            representative = run['representative']
            np.testing.assert_allclose(representative['curve'], representative['baseline']+representative['peaks'].sum(axis=1))
            np.testing.assert_allclose(representative['residual'], self.y-representative['curve'])

    def test_timeout_and_incomplete_starts_guard(self):
        calls = 0
        def fake_fit(x, y, initial, k, config, deadline):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise gpc._BudgetExpired
            return {'state': initial, 'rho': 0., 'nll2': 1., 'bic': 1., 'aic': 1.,
                    'converged': True, 'solver_success': True, 'rho_success': True}
        with patch.object(gpc, 'fit_one', side_effect=fake_fit):
            result = gpc.analyze_gpc(self.x, self.y, self.cfg)
        self.assertTrue(result['budget_exceeded'])
        self.assertFalse(result['fits'][1]['converged'])
        self.assertEqual(result['candidates'], [])
        self.assertEqual(result['status'], 'indeterminate')

    def test_interruption_is_indeterminate(self):
        with patch.object(gpc, 'fit_one', side_effect=KeyboardInterrupt):
            result = gpc.analyze_gpc(self.x, self.y, self.cfg)
        self.assertTrue(result['interrupted'])
        self.assertFalse(result['budget_exceeded'])
        self.assertEqual(result['status'], 'indeterminate')
        self.assertEqual(result['decision'], 'withheld')

    def test_better_unconverged_fit_prevents_screening(self):
        calls = 0
        def fake_fit(x, y, initial, k, config, deadline):
            nonlocal calls
            calls += 1
            converged = calls % 2 == 1
            value = 2. if converged else 1.
            return {'state': initial, 'rho': 0., 'nll2': value, 'bic': value, 'aic': value,
                    'converged': converged, 'solver_success': converged, 'rho_success': True}
        with patch.object(gpc, 'fit_one', side_effect=fake_fit):
            result = gpc.analyze_gpc(self.x, self.y, self.cfg)
        self.assertTrue(all(f['better_unconverged_attempt'] for f in result['fits'].values()))
        self.assertEqual(result['candidates'], [])
        self.assertEqual(result['status'], 'indeterminate')

    def test_actual_fit_and_full_path(self):
        result = gpc.analyze_gpc(self.x, self.y, self.cfg)
        self.assertFalse(result['budget_exceeded'])
        self.assertEqual(set(result['fits']), {1, 2})
        for fit in result['fits'].values():
            np.testing.assert_allclose(fit['curve']+fit['residual'], self.y)
            self.assertEqual(len(fit['attempts']), 2)
        self.assertIn(result['status'], ('indeterminate', 'needs_review'))
        self.assertEqual(result['decision'], 'withheld')
        self.assertIsNone(result['posterior_probabilities'])

    def test_input_validation(self):
        with self.assertRaises(ValueError):
            gpc.analyze_gpc(self.x[::-1], self.y, self.cfg)
        with self.assertRaises(ValueError):
            gpc.analyze_gpc(self.x, np.full(len(self.x), np.nan), self.cfg)
        with self.assertRaises(ValueError):
            gpc.GPCConfig(seeds=(42, 42))


if __name__ == '__main__':
    unittest.main()
