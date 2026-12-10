"""Compare uniform and C1-adapted folded Poisson computed values of phi on a real grid of z values."""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from firedrake import *
from firedrake.adaptive_c1_eigensolver import GoalAdaptiveFoldedEigenSolver
from firedrake.petsc import PETSc
from mpi4py import MPI


Z_GRID = np.linspace(0.0, 30.0, 1000)
N_INITIAL_CELLS = 10 
N_ADAPTS = 10
OUTPUT_DIR = Path("more_z_smaller_mesh_folded_poisson_basic_outerloop_results_pi_interval")


class FixedCountSolver(GoalAdaptiveFoldedEigenSolver):
    def should_refine(self, it, eta_h, eta):
        super().should_refine(it, eta_h, eta)  # computes self.matts_phi using the built-in should_refine
        if it == 0:
            self.initial_matts_phi = self.matts_phi # saves matts phi on the first mesh.
        return True  # Always return True (stopped at max its in step())

def m_form(u, v):
    return assemble(inner(u, v) * dx)

def L(w):
        return -w.dx(0).dx(0)


def solve_at_shift(z_value, phi_exact):

    # mesh = UnitIntervalMesh(N_INITIAL_CELLS)
    mesh = IntervalMesh(N_INITIAL_CELLS, np.pi)
    V = FunctionSpace(mesh, "Hermite", 3)
    u, v = TrialFunction(V), TestFunction(V)
    # Folded A (Poisson - zI)^2
    z = Constant(z_value)
    A = inner(L(u) - z * u, L(v) - z * v) * dx
    # A = inner(-u.dx(0).dx(0) - z*u, -v.dx(0).dx(0) - z*v) * dx
    M = inner(u, v) * dx

    bc = DirichletBC(V, 0, "on_boundary")
    problem = LinearEigenproblem(A, M, bcs=[bc], restrict=False, bc_shift=1e6)

    parameters = {
        "goal_adaptive": {
            "localisation": "c1",
            "max_it": N_ADAPTS + 1,
            "dorfler_alpha": 0.5,
            "primal_extra_degree": (1,),
            "cell_residual_extra_degree": (1,),
            "facet_residual_extra_degree": (1,),
            "nev": 2,
            #"verbose": False,
        },
        "eps_type": "krylovschur",
        "eps_target_magnitude": None,
        "eps_tol": 1e-10,
        "st_type": "sinvert",
    }

    # Set the output directory
    z_dir = OUTPUT_DIR / f"z_{float(z_value)}"
    z_dir.mkdir(parents=True, exist_ok=True)
    exact = phi_exact**2
    rows = []




    def record(solver, it):

        lam, uh = solver.get_eigenpair()
        assert np.isfinite(lam) and abs(lam.imag) < 1e-10 and lam.real >= 0, f"Invalid eigenvalue: {lam}"
        assert np.isfinite(solver.signed_error), f"Invalid DWR estimate on level {it}"

        # phi_exact is the distance to the spectrum. Its square is the folded eigenvalue.
        lambda_exact = solver.goal_exact
        true_error = lambda_exact - lam.real
        row = {
            "DOFs": uh.function_space().dim(),
            "Eigenvalue": lam,
            "phi_h": np.sqrt(lam.real),
            "True Error": true_error,
            "Signed DWR": solver.signed_error,
            "Effectivity": abs(solver.signed_error / true_error) if true_error != 0 else np.nan}

        # Evaluate the current primal solution at the vertices and along the curve.
        mesh = uh.function_space().mesh().unique()
        mesh_x = np.concatenate(mesh.coordinates.dat.data_ro.copy())
        x_vertices = np.unique(mesh_x.real.ravel())
        u_vertices = PointEvaluator(mesh, x_vertices[:, None]).evaluate(uh)

        #x = np.linspace(0, 1, 1000)
        x = np.linspace(0.0, np.pi, 1000)
        u_plot = PointEvaluator(mesh, x[:, None]).evaluate(uh)

        # Collect the Hermite coefficients so there is one NPZ per mesh even in parallel.
        # h_parts = comm.gather(uh.dat.data_ro.copy(), root=0)
        # p_parts = comm.gather(solver._u_p.dat.data_ro.copy(), root=0)
        # if comm.rank != 0:
        #     return

        z_dir = OUTPUT_DIR / f"z_{float(z_value)}"
        z_dir.mkdir(parents=True, exist_ok=True)

        # 1. Save the numbers and the data used in the plot.
        np.savez(
            z_dir / f"mesh_{it}.npz",
            **row, level=it, z=z_value, phi_exact=phi_exact, lambda_exact=lambda_exact,
            mesh_x=mesh_x, u_h=uh.dat.data_ro.copy(), u_p=solver._u_p.dat.data_ro.copy(),
            x_vertices=x_vertices, u_vertices=u_vertices, x=x, u_plot=u_plot)

        # 2. Save the primal solution plot for this mesh.
        plt.figure()
        plt.plot(x_vertices, u_vertices.real, "o-", label=r"$u_h(x)$ (real) at vertices")
        plt.plot(x, u_plot.real, label=r"$u_h(x)$ (real) at 1000 points")
        plt.plot(x_vertices, np.zeros_like(x_vertices), "k-|", markersize=12, label="Mesh vertices")
        plt.title(f"z = {z_value:g}, mesh level {it}, effectivity = {row['Effectivity']:.3f}")
        plt.xlabel("x")
        plt.legend()
        plt.savefig(z_dir / f"mesh_{it}.png", dpi=300, bbox_inches="tight")
        plt.close()

        # 3. Start this z's Markdown table on level 0, then append one row per mesh.
        with (z_dir / "poisson_summary.md").open("w" if it == 0 else "a", encoding="utf-8") as out:
            if it == 0:
                out.write(f"# Folded Poisson at z = {z_value:g}\n\n")
                out.write("| Level | " + " | ".join(row) + " |\n")
                out.write("| " + " | ".join(["---"] * (1 + len(row))) + " |\n")
            out.write(f"| {it} | " + " | ".join(f"{value:.12g}" for value in row.values()) + " |\n")



    solver = FixedCountSolver(
        problem, m_form=m_form, can_interp=False, target=0.0, diam_cond=0.0,
        exact_eigenvalue=phi_exact**2, solver_parameters=parameters,
        post_iteration_callback=record,)
    
    solver.solve()

    # Pull the phi values!
    phi_uniform = solver.initial_matts_phi.real
    phi_adaptive = solver.matts_phi.real

    # The dofs
    dofs = solver.Ndofs_vec

    return phi_uniform, phi_adaptive, dofs[0], dofs[-1]

def exact_distance(z_values, spectrum):
    z = np.asarray(z_values)
    distances = np.abs(z[..., None] - spectrum) # Turns [1, ...]  into [[1], [2], ...] then takes abs difference
    return np.min(distances, axis=-1)


def plot_comparison(grid, spectrum, phi_uniform, phi_adaptive, phi_exact):
    plt.figure()
    plt.plot(grid, phi_uniform, fillstyle="none", label="Uniform mesh")
    plt.plot(grid, phi_adaptive, label=f"After {N_ADAPTS} refinements")
    plt.plot(grid, phi_exact, "--", color="grey", label="Exact distance to spectrum")
    plt.plot(spectrum, np.zeros_like(spectrum), "ko", markersize=5,label="Poisson eigenvalues")
    plt.xlabel(r"$z$")
    #plt.ylabel(r"$\phi(z)$")
    plt.xlim(grid[0], grid[-1])
    plt.legend()
    plt.savefig(OUTPUT_DIR / "phi_comparison.pdf", bbox_inches="tight")
    plt.close()


def main():

    # comm = MPI.COMM_WORLD
    # if comm.rank == 0:
    #     OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Find which mode is <= z_max. 
    # We solve (n pi)^2 <= z_max -> n <= sqrt(z_max) / pi 
    # For example, if z=50 is last grid point, last mode is the third
    # last_mode = int(np.floor(np.sqrt(max(0.0, Z_GRID.max())) / np.pi)) + 1 
    # spectrum = (np.pi * np.arange(1, last_mode + 1))**2  # (n pi)^2 are eigenvalues
    # exact = np.min(np.abs(np.subtract.outer(Z_GRID, spectrum)), axis=1)
    last_mode = int(np.floor(np.sqrt(Z_GRID.max()))) + 1
    spectrum = np.arange(1, last_mode + 1)**2
    exact = np.min(np.abs(np.subtract.outer(Z_GRID, spectrum)), axis=1)
    uniform, adaptive = [], []
    uniform_dofs, adaptive_dofs = [], []

    for i, z in enumerate(Z_GRID):
        print(RED % f"---------------------------------------------- [FOR z = {z}] ----------------------------------------------")
        first, last, n_first, n_last = solve_at_shift(z, exact[i])
        uniform.append(first)
        adaptive.append(last)
        uniform_dofs.append(n_first)
        adaptive_dofs.append(n_last)
        PETSc.Sys.Print(f"z={z:6.2f}  uniform={first:.9g}  adaptive={last:.9g}  exact={exact[i]:.9g}")
        # Keep all completed shifts on disk, even if a later solve fails.
        tmp = OUTPUT_DIR / "phi_grid.tmp.npz"
        np.savez(tmp, z=Z_GRID[:i+1], phi_uniform=uniform, phi_adaptive=adaptive,
                    phi_exact=exact[:i+1], dofs_uniform=uniform_dofs, dofs_adaptive=adaptive_dofs,
                    n_adapts=N_ADAPTS)
        tmp.replace(OUTPUT_DIR / "phi_grid.npz")


    plot_comparison(Z_GRID, spectrum, np.asarray(uniform), np.asarray(adaptive), exact)


if __name__ == "__main__":
    main()
