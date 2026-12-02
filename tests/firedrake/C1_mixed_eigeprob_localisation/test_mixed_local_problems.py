
from firedrake import *
from types import SimpleNamespace
import numpy as np
import pytest
from firedrake.adaptive_c1_eigensolver import _compute_c1_residual_indicators

"""
The test asks the following question: If you give the mixed version of C1 localisation a `manufactured slution' will it recover the right value.
Here, we test each residual seperately. 
"""


CASES = ("cell", "facet_value", "facet_normal")


@pytest.mark.parametrize("case", CASES)
def test_given_residual(case):


    mesh = UnitIntervalMesh(4)
    V = FunctionSpace(mesh, "CG", 1)
    W = V * V
    q1, q2 = TestFunctions(W)

    active = (2.0, -3.0)
    zero = (0.0, 0.0)
    value_term = inner(Constant(2.0), q1) + inner(Constant(-3.0), q2)

    # Manufacture F and specify the exact result of each local solve.
    if case == "cell":
        F = value_term * dx
        expected_cell, expected_normal, expected_value = active, zero, zero
        expected_eta = 1.0

    elif case == "facet_value":
        F = (value_term("+") + value_term("-")) * dS + value_term * ds
        expected_cell, expected_normal, expected_value = zero, zero, active
        expected_eta = 8.0

    elif case == "facet_normal":
        n = FacetNormal(mesh)
        normal_term = (
            inner(Constant(2.0), dot(grad(q1), n))
            + inner(Constant(-3.0), dot(grad(q2), n)))
        F = (normal_term("+") + normal_term("-")) * dS + normal_term * ds
        expected_cell, expected_normal, expected_value = zero, active, zero
        # expected_eta = 0.0
        expected_eta = np.array([4.0, 0.0, 0.0, 4.0])

    else:
        raise ValueError(f"Unknown residual case {case!r}")

    # z_err = Function(W)
    # z_err.sub(0).assign(1.0)
    # z_err.sub(1).assign(2.0)
    x = SpatialCoordinate(mesh)[0]
    z_err = Function(W)
    z_err.sub(0).interpolate(x)
    z_err.sub(1).interpolate(2 * x)

    direct = {"mat_type": "aij", "ksp_type": "preonly", "pc_type": "lu"}
    options = SimpleNamespace(
        cell_residual_extra_degree=(0, 0),
        facet_residual_extra_degree=(0, 0),
        sp_cell=direct,
        sp_facet=direct,)

    eta, Rcell, Rhat1, Rhat0 = _compute_c1_residual_indicators(F, z_err, options, return_fields=True)
    
    
    tol = 1e-9

    # Rcell lives in the cell interiors.
    for i, (component, target) in enumerate(zip(Rcell.subfunctions, expected_cell, strict=True)):
        error = abs(norm(component - Constant(target), norm_type="L2"))
        print(f"{case}: Rcell[{i}] error against {target}: {error:.3e}")
        assert error < tol

    # Rhat1 and Rhat0 are checked on each cell side. In 1D, cones = 1.
    for name, field, targets in (("Rhat1", Rhat1, expected_normal),("Rhat0", Rhat0, expected_value),):
        for i, (component, target) in enumerate(zip(field.subfunctions, targets, strict=True)):
            diff = component - Constant(target)
            sq = inner(diff, diff)
            squared_norm = assemble((sq("+") + sq("-")) * dS + sq * ds)
            error = np.sqrt(abs(squared_norm))
            print(f"{case}: {name}[{i}] error against {target}: {error:.3e}")
            assert error < tol

    np.testing.assert_allclose(eta.dat.data_ro, expected_eta, rtol=0, atol=tol)
    print(f"{case}: DG0 indicators = {eta.dat.data_ro}")


if __name__ == "__main__":
    for case in CASES:
        test_given_residual(case)