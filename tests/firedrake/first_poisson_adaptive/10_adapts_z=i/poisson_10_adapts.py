"""One C1 localisation adaptive loops (10) for folded Dirichlet Poisson on (0, 1)."""

"""
Explaining the test:

- We just want to test inner adaptivity here. 
- So we consider the Folded Dirichlet Laplacian at z=0: (A-zI)^*(A-zI) = A^*A = A^2
- Here, A^2 u = -u''''
- The BC's are u=0 at x=0, 1 (strong), and u''= 0 at x=0, 1 (natural)
- 
- Solving the poisson eigenproblem, the modes are u_k = sin(k pi x) with lambda = k^2pi^2, k=1, 2, ...
- Thus, the eigenvalues of A^2 are k^4pi^4. 
- Since the eigenvalues of the Dirichlet Lapalcian are all positive, we preserve order.
- Thus, the first eigenvalue of A^2 is pi^4, with eigenfunction u_1 = sin(pi x) (carries over)

More (chat):
- The sturm liouville completeness theorem saus that for a regular Sturm-Liouville problem on [a,b],
- -d/dx[ p(x) dy/dx ] + q(x) y = \lmabda w(x) y + seperated bc's,
- its othonormal eigenfunctions form a complete basis of the weighted Hilbert space L^2( [a, b], w(x) dx )
- Thus, we can expand any candidate eigenfunction as u(x) = SUM c_n sin(n pi x)
- Now, suppose A^2 u = \lambda u. Since A^2 sin(n pi x) = (n pi)^4 sin(n pi x), we get
- A^2 (SUM) = \lambda (SUM) -> c1 pi^4 sin(pix) + ... = \lambda c1 sin(pi x) + ... -> (npi)^4 c_n = \lambda c_n
- Thus, ((npi)^4) - \lambda) c_n = 0 for every n and so lambda = (n pi)^4.
"""

import numpy as np
from firedrake import *
import firedrake.adaptive_c1_eigensolver as adaptive
from firedrake.mesh import MeshSequenceGeometry
from firedrake.petsc import PETSc
import matplotlib.pyplot as plt
from firedrake.function import PointEvaluator
from pathlib import Path


def test_one_refinement():

    # Initial setup
    mesh = UnitIntervalMesh(4)
    V = FunctionSpace(mesh, "Hermite", 3)
    u, v = TrialFunction(V), TestFunction(V)

    # Folded operator at z=0
    def L(w):
        return -w.dx(0).dx(0)
    z_val = 1j
    z = Constant(z_val)
    A = inner(L(u) - z * u, L(v) - z * v) * dx
    M = inner(u, v) * dx
    bc = DirichletBC(V, 0, "on_boundary")
    problem = LinearEigenproblem(A, M, bcs=[bc], restrict=False, bc_shift=1e6)

    # Expected smallest eigenvalue (Dirichlet Laplacian eigenvalues)^2
    # In particular, for shift z, pi^2 is mapped to (pi^2-z)^2
    exact = abs(np.pi**2 - z_val)**2 

    # M inner product
    def m_form(a, b):
        return assemble(inner(a, b) * dx)

    parameters = {
        "goal_adaptive": {
            "localisation": "c1",
            "max_it": 11,                      # solve the starting and refined meshes
            "dorfler_alpha": 0.5,              # mark at half the largest indicator
            "primal_extra_degree": (1,),       # cubic -> quartic Hermite
            "cell_residual_extra_degree": (1,), # chat suggested 0
            "facet_residual_extra_degree": (1,),  # chat suggested -3 to get DG1
            "nev": 2,
            "verbose": False,
        },
        "eps_type": "krylovschur",
        "eps_target_magnitude": None, # abide by default target 0.0
        "eps_tol": 1e-10,
        "st_type": "sinvert",
    }

    
    # data-saver after each iteration.
    rows = []
    def record(solver, it): 

        lam, uh = solver.get_eigenpair()
        assert np.isfinite(lam) and abs(lam.imag) < 1e-10, f"Invalid eigenvalue on mesh {it}: {lam}"
        assert np.isfinite(solver.signed_error), f"Invalid DWR estimate on mesh {it}"

        row = {
            "DOFs": uh.function_space().dim(),
            "Eigenvalue": lam.real,
            "True Error": exact - lam.real,
            "Signed DWR": solver.signed_error, 
            }
        row["Effectivity"] = (abs(row["Signed DWR"]) / abs(row['True Error']) if row['True Error'] != 0 else np.nan)
        rows.append(row)
        
        # also save npx file for later inspection
        data = {
        **row,  # DOFs, eigenvalue, true error, signed DWR, Effectivity
        "level": it,
        "mesh_x": uh.function_space().mesh().coordinates.dat.data_ro.copy(),
        "u_h": uh.dat.data_ro.copy(),
        "u_p": solver._u_p.dat.data_ro.copy(),}
        np.savez(f"mesh_{it}.npz", **data)

        # also save a plot
        # Pull the mesh and its vertex coordinates
        mesh = uh.function_space().mesh().unique()
        x_vertices = np.sort(mesh.coordinates.dat.data_ro.real.ravel()) # .ravel() makes the vertex coordinates a flat array
        u_vertices = PointEvaluator(mesh, x_vertices[:, None]).evaluate(uh)
        x = np.linspace(0, 1, 1000)
        u = PointEvaluator(mesh, x[:, None]).evaluate(uh) 

        plt.figure()
        plt.plot(x_vertices, u_vertices.real, marker = "o", label = r"$u(x)$ (real) at vertices")
        plt.plot(x, u.real, label=r"$u(x)$ (real) at 1000 pts")
        plt.plot(x_vertices, np.zeros_like(x_vertices), color="k", marker="|", linestyle="-", markersize=12, label="Mesh vertices")
        plt.title(f"Solution on Mesh Level {it}, effectivity = {row['Effectivity']:.3f}")
        plt.xlabel("x")
        plt.legend()
        plt.savefig(f"mesh_{it}.png", dpi=300)
        plt.close()


    
    # The solve
    solver = adaptive.GoalAdaptiveFoldedEigenSolver(
        problem, m_form=m_form, can_interp=False, target=0.0, diam_cond=0.0, # if eta_h > 0, refine 
        exact_eigenvalue=exact, solver_parameters=parameters,
        post_iteration_callback=record,)
    solver.solve()


    # Final output in a table
    # assert len(rows) == 2, f"Expected two solved meshes, got {len(rows)}"
    # coarse, fine = rows
    # PETSc.Sys.Print(f"{'Quantity':<18} {'Starting mesh':>16} {'Refined mesh':>16}")
    # for name in coarse:
    #     PETSc.Sys.Print(f"{name:<18} {coarse[name]:16.11g} {fine[name]:16.11g}")assert len(rows) == 11, f"Expected 11 solved meshes, got {len(rows)}"
    coarse, fine = rows[0], rows[-1]  # used by your existing checks below
    # Same table layout as for 1 adapt code: one row per quantity, one column per mesh.
    labels = ["Starting mesh"] + [f"Mesh {it}" for it in range(1, len(rows))]
    lines = [
        "| Quantity | " + " | ".join(labels) + " |",
        "|:---------|" + "-----------:|" * len(rows),
    ]
    for name in coarse:
        values = [f"{row[name]:.11g}" for row in rows]
        lines.append(f"| {name} | " + " | ".join(values) + " |")
    table = "\n".join(lines)
    PETSc.Sys.Print(table, comm=mesh.comm)
    if mesh.comm.rank == 0:
        Path("poisson_summary.md").write_text(table + "\n", encoding="utf-8")

    # Apprently 97.4596845288 is chats eigenvalue computed on four intervals with curbic hermite
    # np.testing.assert_allclose(coarse["Eigenvalue"], 97.4596845288, rtol=1e-8, atol=0)
    assert fine["DOFs"] > coarse["DOFs"], "Refinement did not increase the space dimension"
    assert abs(fine["True Error"]) < abs(coarse["True Error"]), "Eigenvalue error did not decrease"


    # Add in a final error and effectivity plot
    if mesh.comm.rank == 0:

        dofs = np.array([row["DOFs"] for row in rows])
        true_error = np.abs([row["True Error"] for row in rows])
        dwr_error = np.abs([row["Signed DWR"] for row in rows])
        effectivity = [row["Effectivity"] for row in rows]

        # Convergence plot
        slope, _ = np.polyfit(np.log10(dofs), np.log10(true_error), 1)

        plt.figure()
        plt.loglog(dofs, true_error, "o-", label="True eigenvalue error")
        plt.loglog(dofs, dwr_error, "x--", label="DWR estimate")
        plt.xlabel("DOFs")
        plt.ylabel("Absolute error")
        plt.title(f"Eigenvalue convergence (slope = {slope:.2f})")
        plt.legend()
        plt.savefig("poisson_convergence.png", dpi=300, bbox_inches="tight")
        plt.close()

        # Effectivity plot
        plt.figure()
        plt.semilogx(dofs, effectivity, "o-")
        plt.axhline(1.0, color="black", linestyle="--")
        plt.xlabel("DOFs")
        plt.ylabel("Effectivity")
        plt.title("Eigenvalue estimator effectivity")
        plt.savefig("poisson_effectivity.png", dpi=300, bbox_inches="tight")
        plt.close()


if __name__ == "__main__":
    test_one_refinement()
