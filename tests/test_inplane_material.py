"""Homogeneous plane-strain checks for the fracture driving energy."""
import unittest

import numpy as np

from inplane_solver import E, GC, NU, crack_density, seed_profile, tensile_energy_2d


class TensileEnergyTests(unittest.TestCase):
    def test_opening_shear_and_closed_biaxial_states(self):
        mu = E / (2 * (1 + NU))
        lam = E * NU / ((1 + NU) * (1 - 2 * NU))
        strain = 0.001
        # A tensor shear component gamma/2 has principal strains ±gamma/2.
        cases = [
            ((0., strain, 0.), (lam / 2 + mu) * strain**2),
            ((0., 0., strain / 2), mu * strain**2 / 4),
            ((0., 0., -strain / 2), mu * strain**2 / 4),
            ((-strain, -strain, 0.), 0.),
            ((strain, strain, 0.), 2 * (lam + mu) * strain**2),
            ((0., 0., 0.), 0.),
        ]
        for components, expected in cases:
            with self.subTest(components=components):
                self.assertAlmostEqual(tensile_energy_2d(*components), expected, places=12)

    def test_rotated_mixed_strain_matches_principal_value_reference(self):
        strain = np.array([[0.001, -0.0007], [-0.0007, -0.0004]])
        positive = np.maximum(np.linalg.eigvalsh(strain), 0.)
        mu = E / (2 * (1 + NU))
        lam = E * NU / ((1 + NU) * (1 - 2 * NU))
        reference = lam / 2 * max(np.trace(strain), 0.)**2 + mu * (positive @ positive)
        for angle in (0., np.pi / 4, np.pi / 2):
            rotation = np.array([[np.cos(angle), -np.sin(angle)],
                                 [np.sin(angle), np.cos(angle)]])
            rotated = rotation @ strain @ rotation.T
            with self.subTest(angle=angle):
                self.assertAlmostEqual(
                    tensile_energy_2d(rotated[0, 0], rotated[1, 1], rotated[0, 1]),
                    reference, places=12)


class CrackEnergyTests(unittest.TestCase):
    def test_straight_crack_costs_gc_for_both_laws(self):
        # Integrate through both sides of a flat crack. The exact AT1 profile
        # ends at 2 ell; the omitted AT2 tail has energy GC * exp(-48).
        nodes, weights = np.polynomial.legendre.leggauss(40)
        for law in ("AT1", "AT2"):
            for ell in (.015, .04):
                with self.subTest(law=law, ell=ell):
                    stop = (2 if law == "AT1" else 24) * ell
                    r = stop * (nodes + 1) / 2
                    damage = seed_profile(law, r, ell)
                    if law == "AT1":
                        expected = (1 - r / (2 * ell))**2
                        slope = -(1 - r / (2 * ell)) / ell
                        self.assertEqual(seed_profile(law, 3 * ell, ell), 0.)
                    else:
                        expected = np.exp(-r / ell)
                        slope = -expected / ell
                    np.testing.assert_allclose(damage, expected)
                    self.assertAlmostEqual(seed_profile(law, 0., ell), 1.)
                    fracture_energy_per_area = stop * np.dot(weights, crack_density(law, damage, slope**2, ell))
                    self.assertAlmostEqual(fracture_energy_per_area, GC, places=10)
