"""Check acceptance diagnostics against the box-constrained KKT conditions."""

import unittest

import numpy as np

from phase_checks import StepRejected, projected_vi_residual


class ProjectedResidualTests(unittest.TestCase):
    def test_stationary_interior_and_correct_active_bound_signs(self):
        # A minimizer has nonnegative gradient at the lower bound,
        # zero gradient in the interior, and nonpositive gradient at the upper.
        result = projected_vi_residual(
            [0.2, 0.6, 1.0], [3.0, 0.0, -4.0], [2.0, 5.0, 7.0],
            [0.2, 0.1, 0.3], [1.0, 1.0, 1.0],
        )
        self.assertEqual(result, 0.0)

    def test_wrong_bound_sign_and_nonstationary_interior_are_rejected(self):
        for value, gradient in ((0.2, -1.0), (1.0, 1.0), (0.6, 0.1)):
            with self.subTest(value=value, gradient=gradient):
                result = projected_vi_residual([value], [gradient], [2.0], [0.2], [1.0])
                self.assertGreater(result, 1e-5)

    def test_infeasible_damage_cannot_pass_even_with_zero_gradient(self):
        for value in (0.1, 1.1):
            with self.subTest(value=value):
                result = projected_vi_residual([value], [0.0], [2.0], [0.2], [1.0])
                self.assertGreater(result, 1e-5)

    def test_energy_rescaling_does_not_change_acceptance_diagnostic(self):
        values, gradient, diagonal = [0.2, 0.6, 1.0], np.array([-0.1, 0.2, 0.3]), np.array([2., 3., 4.])
        lower, upper = [0.2, 0.1, 0.3], [1., 1., 1.]
        reference = projected_vi_residual(values, gradient, diagonal, lower, upper)
        for scale in (1e-9, 1e9):
            with self.subTest(scale=scale):
                result = projected_vi_residual(values, scale * gradient, scale * diagonal, lower, upper)
                self.assertAlmostEqual(result, reference, places=14)

    def test_nonfinite_or_nonpositive_hessian_cannot_be_accepted(self):
        for diagonal in (0.0, -1.0, np.nan, np.inf):
            with self.subTest(diagonal=diagonal):
                with self.assertRaises(StepRejected):
                    projected_vi_residual([0.5], [0.0], [diagonal], [0.0], [1.0])


if __name__ == "__main__":
    unittest.main()
