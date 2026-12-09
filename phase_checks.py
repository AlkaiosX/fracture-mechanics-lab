"""Acceptance checks shared by the serial Firedrake demonstrations.

The projected residual is dimensionless: each damage gradient entry is scaled
by the positive diagonal of its Hessian before projection onto the bounds.
It vanishes exactly at the discrete box-constrained first-order conditions.
"""

import numpy as np


class StepRejected(RuntimeError):
    """A trial state must be rolled back before reducing its increment."""


def projected_vi_residual(values, residual, diagonal, lower, upper):
    """Infinity norm of d - clip(d - F/diag(J), lower, upper).

    All arguments use the same scalar nodal ordering. This pure NumPy helper
    is independently testable without importing Firedrake.
    """
    arrays = [np.asarray(a, dtype=float) for a in
              (values, residual, diagonal, lower, upper)]
    if len({a.shape for a in arrays}) != 1 or arrays[0].size == 0:
        raise ValueError("Projected-residual arrays must have the same nonempty shape")
    if not all(np.isfinite(a).all() for a in arrays):
        raise StepRejected("Nonfinite damage residual or bounds")
    values, residual, diagonal, lower, upper = arrays
    if np.any(diagonal <= 0.) or np.any(lower > upper):
        raise StepRejected("Damage Hessian diagonal or bounds are invalid")
    projected = values - np.clip(values - residual / diagonal, lower, upper)
    return float(np.max(np.abs(projected)))


def damage_residual(residual_form, jacobian_form, damage, lower, upper):
    """Assemble the phase-field KKT diagnostic at the final mechanical state."""
    import firedrake as fd

    residual = fd.assemble(residual_form)
    diagonal = fd.assemble(jacobian_form, diagonal=True)
    return projected_vi_residual(
        damage.dat.data_ro, residual.dat.data_ro, diagonal.dat.data_ro,
        lower.dat.data_ro, upper.dat.data_ro)


def equilibrium_residual(residual_form, bcs):
    """Return scaled and absolute infinity norms on unconstrained DOFs.

    Dirichlet entries are reactions, so they are excluded from equilibrium.
    Scaling uses max(1, ||F_unmodified||_inf) in the model's declared units.
    For a mixed problem this is a solver diagnostic, not a physical norm.
    """
    import firedrake as fd

    residual = fd.assemble(residual_form)
    with residual.dat.vec_ro as vector:
        values = vector.getArray(readonly=True)
        if not np.isfinite(values).all():
            raise StepRejected("Nonfinite equilibrium residual")
        scale = max(1., float(np.max(np.abs(values))))
    for bc in bcs:
        bc.zero(residual)
    with residual.dat.vec_ro as vector:
        absolute = float(np.max(np.abs(vector.getArray(readonly=True))))
    return absolute / scale, absolute
