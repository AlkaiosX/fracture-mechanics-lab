"""Independent constitutive and equilibrium checks for the lightweight examples."""

import unittest

import numpy as np

import foam
import foam_2d


class HydrostaticFoamTests(unittest.TestCase):
    def test_elastic_limit_and_yield_pressure(self):
        yield_strain = foam.YIELD / foam.BULK
        for strain in (0.0, yield_strain / 2, yield_strain):
            with self.subTest(strain=strain):
                pressure, plastic = foam.response(strain, 0.0)
                self.assertAlmostEqual(pressure, foam.BULK * strain, places=13)
                self.assertAlmostEqual(plastic, 0.0, places=13)

    def test_hardened_cap_and_permanent_unloading_strain(self):
        # Closed-form monotonic hydrostatic response, followed by elastic unloading.
        maximum = 0.04
        expected_plastic = (foam.BULK * maximum - foam.YIELD) / (
            foam.BULK + foam.HARDENING
        )
        pressure, plastic = foam.response(maximum, 0.0)
        self.assertAlmostEqual(plastic, expected_plastic, places=13)
        self.assertAlmostEqual(pressure, foam.YIELD + foam.HARDENING * plastic, places=13)
        for strain in np.linspace(maximum, expected_plastic, 11):
            with self.subTest(strain=strain):
                unloaded_pressure, unloaded_plastic = foam.response(strain, plastic)
                self.assertAlmostEqual(unloaded_plastic, expected_plastic, places=13)
                self.assertAlmostEqual(
                    unloaded_pressure, foam.BULK * (strain - expected_plastic), places=13
                )
        self.assertAlmostEqual(unloaded_pressure, 0.0, places=13)

    def test_loading_increment_refinement_preserves_solution(self):
        # Linear hardening has an exact endpoint independent of monotonic increments.
        direct = foam.response(0.04, 0.0)
        plastic = 0.0
        for strain in np.linspace(0.0, 0.04, 81):
            pressure, next_plastic = foam.response(strain, plastic)
            self.assertGreaterEqual(next_plastic, plastic)
            plastic = next_plastic
        np.testing.assert_allclose((pressure, plastic), direct, rtol=1e-12, atol=1e-13)


class EllipticalMaterialTests(unittest.TestCase):
    @staticmethod
    def virgin(strain, strength=foam_2d.YIELD):
        strain = np.atleast_2d(strain)
        return foam_2d.material(
            strain, np.zeros_like(strain), np.zeros(len(strain)),
            np.full(len(strain), strength),
        )

    def test_small_strain_elastic_tensor(self):
        strain = np.array([[1e-4, -2e-5, 3e-5, 5e-5]])
        mu = foam_2d.E / (2 * (1 + foam_2d.NU))
        lam = foam_2d.E * foam_2d.NU / (
            (1 + foam_2d.NU) * (1 - 2 * foam_2d.NU)
        )
        expected = 2 * mu * strain
        expected[:, :3] += lam * strain[:, :3].sum(axis=1)[:, None]
        stress, tangent, plastic, hardening = self.virgin(strain)
        np.testing.assert_allclose(stress, expected, rtol=1e-12, atol=1e-14)
        np.testing.assert_allclose(plastic, 0.0, atol=1e-14)
        np.testing.assert_allclose(hardening, 0.0, atol=1e-14)
        np.testing.assert_allclose(tangent[0], foam_2d.C, rtol=1e-12)

    def test_returned_stress_lies_on_hardened_ellipse(self):
        strain = np.array([[0.03, -0.01, 0.004, 0.009]])
        stress, _, plastic, hardening = self.virgin(strain)
        elastic = np.linalg.solve(foam_2d.C, stress.T).T
        equivalent = np.sqrt(foam_2d.E * np.sum(stress * elastic, axis=1))
        expected_strength = foam_2d.YIELD + foam_2d.HARDENING * hardening
        self.assertGreater(float(hardening[0]), 0.0)
        np.testing.assert_allclose(equivalent, expected_strength, rtol=1e-12)
        np.testing.assert_allclose(elastic + plastic, strain, rtol=1e-12, atol=1e-14)

    def test_algorithmic_tangent_matches_stress_derivative(self):
        # A directional finite difference checks Newton's tangent independently
        # of its algebra, away from an elastic/plastic switching point.
        strain = np.array([[0.03, -0.008, 0.003, 0.006]])
        previous = np.array([[0.0003, -0.0001, 0.0, 0.0001]])
        previous_k = np.array([0.0004])
        strength = np.array([foam_2d.YIELD])
        _, tangent, _, _ = foam_2d.material(strain, previous, previous_k, strength)
        h = 1e-7
        for direction in np.eye(4):
            with self.subTest(direction=direction.tolist()):
                plus = foam_2d.material(strain + h * direction, previous, previous_k, strength)[0]
                minus = foam_2d.material(strain - h * direction, previous, previous_k, strength)[0]
                finite_difference = (plus - minus) / (2 * h)
                predicted = np.einsum("eij,j->ei", tangent, direction)
                np.testing.assert_allclose(predicted, finite_difference, rtol=2e-7, atol=2e-8)

    def test_stress_reversal_documents_symmetric_yield_limitation(self):
        # This is deliberately a limitation of the illustrative ellipse:
        # equal-magnitude tension and compression give equal yield magnitudes.
        strain = np.array([[0.03, -0.009, 0.004, 0.007]])
        positive = self.virgin(strain)
        negative = self.virgin(-strain)
        np.testing.assert_allclose(negative[0], -positive[0], rtol=1e-12)
        np.testing.assert_allclose(negative[1], positive[1], rtol=1e-12)
        np.testing.assert_allclose(negative[2], -positive[2], rtol=1e-12)
        np.testing.assert_allclose(negative[3], positive[3], rtol=1e-12)


class CompressionEquilibriumTests(unittest.TestCase):
    def test_default_plastic_block_preserves_verified_reference_response(self):
        # A fixed-discretization regression protects the previously equilibrated
        # teaching example; it is not experimental validation or mesh convergence.
        _, frames = foam_2d.compress()
        self.assertEqual(len(frames), 29)
        self.assertAlmostEqual(frames[-1][0], 0.35, places=12)
        self.assertAlmostEqual(frames[-1][1], 6.132950980417018, delta=1e-7)
        self.assertGreater(float(np.max(frames[-1][3])), 0.0)
        self.assertTrue(np.isfinite(frames[-1][2]).all())
        self.assertTrue(np.isfinite(frames[-1][3]).all())

    def test_free_sided_plane_strain_block_matches_analytic_elastic_solution(self):
        cells, frames = foam_2d.compress(nx=4, ny=3, steps=2, stroke=0.01)
        nodes, _, _, _ = foam_2d.geometry(4, 3)
        self.assertEqual(len(frames), 3)
        self.assertEqual(len(cells), 24)
        for travel, reaction, deformed, compaction in frames:
            with self.subTest(travel=travel):
                expected_force = (
                    foam_2d.E / (1 - foam_2d.NU**2)
                    * travel / foam_2d.HEIGHT * foam_2d.WIDTH * foam_2d.THICKNESS
                )
                self.assertAlmostEqual(reaction, expected_force, places=9)
                expected = nodes.copy()
                expected[:, 1] *= 1 - travel / foam_2d.HEIGHT
                expected[:, 0] *= 1 + foam_2d.NU / (1 - foam_2d.NU) * travel / foam_2d.HEIGHT
                np.testing.assert_allclose(deformed, expected, atol=1e-10)
                np.testing.assert_allclose(compaction, 0.0, atol=1e-13)


if __name__ == "__main__":
    unittest.main()
