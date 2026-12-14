# 👾 warn when the iteration runs out of sweeps
import warnings
# 👾 end warn
import numpy as np
from .matrix_solver import SystemLinearEquations
from .fields import InternalScalarField, FaceScalarField, BoundaryConditions, Dirichlet, Neumann

class Diffusion:
    def __init__(self, field:InternalScalarField, coefficient:InternalScalarField):
        # Γ must live on the same cells as φ
        if coefficient.grid is not field.grid:
            raise ValueError("Expected coefficient and field to share the same grid")
        # one Γ per cell, e.g. np.full(grid.shape, 100.0)
        if np.shape(coefficient.values) != field.grid.shape:
            raise ValueError(f"Expected coefficient values with shape {field.grid.shape}, got {np.shape(coefficient.values)}")
        self.field = field
        self.coefficient = coefficient
        self.grid = field.grid

    def face_coefficients(self):
        """Γ on every face: harmonic mean inside, the wall cell's own Γ on the walls.

        Returns:
            FaceScalarField: One array per axis, with N+1 faces along that axis.
        """
        gamma = self.coefficient.values
        face_values = []
        for axis in range(3):
            # Move target axis to the first slot
            gamma_axis = np.moveaxis(gamma, axis, 0)

            # Take the left right values i and i+1
            left, right = gamma_axis[:-1], gamma_axis[1:]

            # Interior faces: harmonic mean (uniform grid, so the face sits halfway)
            interior = 2 * left * right / (left + right)

            # Wall faces: Approximation 1, Γ at the wall is the wall cell's own Γ
            faces = np.concatenate([gamma_axis[:1], interior, gamma_axis[-1:]], axis=0)

            # Put the axis back where it was
            face_values.append(np.moveaxis(faces, 0, axis))

        return FaceScalarField(self.field.grid, face_values)
    
    def face_conductances(self):
        # Store values
        centre_spacing = self.grid.centre_spacing
        face_coeff = self.face_coefficients()
        face_conductance_list = []
        for axis in range(3):
            face_coeff_axis = face_coeff.values[axis]
            shape = [1, 1, 1]
            # Reshape so that the length matches with face_coefficients
            shape[axis] = face_coeff_axis.shape[axis]
            centre_spacing_axis = centre_spacing[axis].reshape(shape)       
            # Run the main formula for face conductance
            face_conductance_list.append(face_coeff_axis/centre_spacing_axis)
        # Return a face scalar field
        return FaceScalarField(self.grid, face_conductance_list)

    def coefficients(self, bcs):
        """👾 Every cell's a_nb, a_P and b, on any number of axes.

        Returns:
            a_low (list[np.ndarray]): Per axis, grid shaped, the coefficient of the
                neighbour at index - 1 (a_W along x, a_S along y). Zero on the low wall cells.
            a_high (list[np.ndarray]): Same for the neighbour at index + 1 (a_E, a_N).
                Zero on the high wall cells.
            a_P (np.ndarray): Grid shaped, Σ a_nb + Σ ã_f.
            b (np.ndarray): Grid shaped, Σ b_f.
        """
        # 👾 outputs: a_P and b start at zero, then every axis adds its faces
        conductances = self.face_conductances().values
        areas = self.grid.areas
        a_P = np.zeros(self.grid.shape)
        b = np.zeros(self.grid.shape)
        a_low, a_high = [], []
        # 👾 end outputs
        for axis in range(3):
            # 👾 face coefficient a_f := D_f Δ_f
            # Move this axis first, so index 0 is the low wall and -1 the high wall.
            # a_P_axis, b_axis are views: writing into them writes into a_P, b.
            a_face = np.moveaxis(conductances[axis] * areas[axis], axis, 0)
            a_P_axis = np.moveaxis(a_P, axis, 0)
            b_axis = np.moveaxis(b, axis, 0)
            gamma_axis = np.moveaxis(self.coefficient.values, axis, 0)
            # 👾 end face coefficient

            # 👾 neighbour coefficients a_W, a_E (a_S, a_N) and a_P = Σ a_nb
            # Cell i has its low face at face i and its high face at face i+1
            low = a_face[:-1].copy()
            high = a_face[1:].copy()
            # Both faces go into a_P for now, the walls are corrected below
            a_P_axis += low + high
            # 👾 end neighbour coefficients

            # 👾 walls: ã_f into a_P, b_f into b
            # (wall cell index, coefficients on that side, sign of the Neumann part)
            for side, coeffs, sign in ((0, low, -1), (-1, high, +1)):
                bc = bcs[axis][0 if side == 0 else 1]
                a_wall = coeffs[side].copy()
                if isinstance(bc, Dirichlet):
                    # ã_f = a_f stays in a_P, b_f = a_f φ_f
                    b_axis[side] += a_wall * bc.value
                else:
                    # ã_f = 0 leaves a_P, b_f = ∓Γ_P φ'_f Δ_f
                    a_P_axis[side] -= a_wall
                    b_axis[side] += sign * gamma_axis[side] * bc.gradient * areas[axis]
                # No neighbour behind the wall
                coeffs[side] = 0.0
            # 👾 end walls

            # 👾 collect: put the axis back where it was
            a_low.append(np.moveaxis(low, 0, axis))
            a_high.append(np.moveaxis(high, 0, axis))
        return a_low, a_high, a_P, b
        # 👾 end collect

    def build_matrix(self, bcs):
        ### 1D only for now: every axis except 0 must have a single cell
        if any(n != 1 for n in self.grid.shape[1:]):
            raise NotImplementedError("assembly is 1D only (axis 0)")

        ### Effective wall conductance D̃: the wall face drops out for Neumann
        def _vanish_if_neumann(value, bc):
            if isinstance(bc, Neumann):
                return 0
            else:
                return value

        ### Pick the first axis, and flatten
        D = self.face_conductances().values[0].ravel()

        ### Diagonal at the two wall rows: A_00 = D̃_{-0.5} + D_{0.5}, A_nn = D_{n-0.5} + D̃_{n+0.5}
        diagonal_ends = [D[1] + _vanish_if_neumann(D[0], bcs[0][0]),
                         D[-2] + _vanish_if_neumann(D[-1], bcs[0][1])]
        # D_{i} + D_{i+1}
        diag_internal = D[1:-2]+D[2:-1]
        diagonal = np.concatenate([[diagonal_ends[0]],diag_internal,[diagonal_ends[1]]])
        # -D{i+1}
        off_diag = -D[1:-1]
        # Create the matrix
        A = np.diag(diagonal)+np.diag(off_diag,1)+np.diag(off_diag,-1)
        return A

    def build_source_vector(self, bcs):
        """ Right hand side b: zero inside, the known wall parts on the two wall rows.

        Dirichlet: b_0 = D_{-0.5} φ_low,      b_n = D_{n+0.5} φ_high
        Neumann:   b_0 = -Γ_0 φ'_low,         b_n = Γ_n φ'_high
        """
        ### 1D only for now: every axis except 0 must have a single cell
        if any(n != 1 for n in self.grid.shape[1:]):
            raise NotImplementedError("assembly is 1D only (axis 0)")

        ### Pick the first axis, and flatten
        D = self.face_conductances().values[0].ravel()
        gamma = self.coefficient.values.ravel()

        ### Interior rows have no known part
        b = np.zeros(len(gamma))

        ### Low wall (row 0)
        low = bcs[0][0]
        if isinstance(low, Dirichlet):
            b[0] = D[0] * low.value
        else:
            b[0] = -gamma[0] * low.gradient

        ### High wall (row n)
        high = bcs[0][1]
        if isinstance(high, Dirichlet):
            b[-1] = D[-1] * high.value
        else:
            b[-1] = gamma[-1] * high.gradient

        return b


class TransportEquation:
    def __init__(self, bcs:BoundaryConditions, diffusion:Diffusion):
        ### The walls must belong to the same grid as the field being solved
        if bcs.grid is not diffusion.grid:
            raise ValueError("Expected bcs and diffusion to share the same grid")
        self.bcs = bcs
        self.diffusion = diffusion

    def solve(self):
        """ Assemble A φ = b from the terms, solve it with TDMA, and write φ into the field.

        Returns:
            InternalScalarField: The solved field (the same object, now filled in).
        """
        ### Assemble: each term builds its own A and b from the walls
        A = self.diffusion.build_matrix(self.bcs)
        b = self.diffusion.build_source_vector(self.bcs)

        ### Solve with TDMA (A is tridiagonal in 1D)
        phi = SystemLinearEquations(A, b).thomas().unknown_vector
        ### Write back in the grid shape, so φ lines up with Γ and the cell centres
        field = self.diffusion.field
        field.values = phi.reshape(field.grid.shape)
        return field

    @staticmethod
    def residual(phi, a_low, a_high, a_P, b):
        """👾 R := a_P φ_P − Σ a_nb φ_nb − b in every cell (zero for the exact discrete solution).

        Takes the four outputs of ``Diffusion.coefficients``, e.g.
        ``TransportEquation.residual(phi, *diffusion.coefficients(bcs))``.
        """
        # 👾 residual R = a_P φ_P − Σ a_nb φ_nb − b
        R = a_P * phi - b
        for axis in range(3):
            # Move this axis first; R_axis is a view, so writing into it writes into R
            R_axis = np.moveaxis(R, axis, 0)
            phi_axis = np.moveaxis(phi, axis, 0)
            low = np.moveaxis(a_low[axis], axis, 0)
            high = np.moveaxis(a_high[axis], axis, 0)
            # Cell i takes its low neighbour i-1 (none for i = 0) and its high neighbour i+1 (none for the last)
            R_axis[1:] -= low[1:] * phi_axis[:-1]
            R_axis[:-1] -= high[:-1] * phi_axis[1:]
        # 👾 end residual
        return R

    def solve_line_by_line(self, tolerance, max_sweeps=10_000):
        """👾 Solve the 2D system with line-by-line TDMA, alternating row and column sweeps.

        Starts from the values stored in the field (zeros if there are none).

        Args:
            tolerance (float): Stop once max|R| < tolerance.
            max_sweeps (int): Give up (with a warning) after this many sweeps.

        Returns:
            InternalScalarField: The solved field (the same object, now filled in).
            list[float]: max|R| after every sweep.
        """
        # 👾 setup: 2D only, coefficients once, φ* = stored values
        field = self.diffusion.field
        grid = field.grid
        if grid.shape[2] != 1:
            raise NotImplementedError("line-by-line TDMA is 2D only (axes 0 and 1)")
        a_low, a_high, a_P, b = self.diffusion.coefficients(self.bcs)
        if field.values is None:
            phi = np.zeros(grid.shape)
        else:
            phi = np.array(field.values, dtype=float).reshape(grid.shape)
        # 👾 end setup

        # 👾 alternate: even sweeps solve rows (lines along x), odd sweeps solve columns (lines along y)
        history = []
        for sweep in range(max_sweeps):
            line_axis = sweep % 2
            cross_axis = 1 - line_axis
            n_lines = grid.shape[cross_axis]

            def line(c):
                # Index of line number c: all cells along line_axis, at position c across it
                return (slice(None), c, 0) if line_axis == 0 else (c, slice(None), 0)
            # 👾 end alternate

            # 👾 row source d = a_N φ*_N + a_S φ*_S + b on rows (a_E φ*_E + a_W φ*_W + b on columns)
            for c in range(n_lines):
                # The cross neighbours are frozen.
                # φ* is whatever is stored: line c-1 was already overwritten this sweep, line c+1 not yet.
                # On a wall line the missing neighbour is skipped; its part already sits in a_P and b.
                d = b[line(c)].copy()
                if c > 0:
                    d += a_low[cross_axis][line(c)] * phi[line(c - 1)]
                if c < n_lines - 1:
                    d += a_high[cross_axis][line(c)] * phi[line(c + 1)]
                # 👾 end row source

                # 👾 row matrix: a_P on the diagonal, −a_E above, −a_W below (−a_N, −a_S on columns), then TDMA
                # Row i couples to i+1 through a_high[i] (above the diagonal) and to i-1 through a_low[i] (below).
                a_P_line = a_P[line(c)]
                upper = -a_high[line_axis][line(c)][:-1]
                lower = -a_low[line_axis][line(c)][1:]
                A_line = np.diag(a_P_line) + np.diag(upper, 1) + np.diag(lower, -1)
                # Overwrite the stored line straight away, so line c+1 reads the new values
                phi[line(c)] = SystemLinearEquations(A_line, d).thomas().unknown_vector
                # 👾 end row matrix

            # 👾 stop when max|R| < tolerance
            R = self.residual(phi, a_low, a_high, a_P, b)
            history.append(np.max(np.abs(R)))
            if history[-1] < tolerance:
                break
        else:
            # for/else: runs only if the loop never hit break
            warnings.warn(f"line-by-line TDMA did not reach max|R| < {tolerance} in {max_sweeps} sweeps (last {history[-1]:.3e})")
        # 👾 end stop

        # 👾 write back into the field
        field.values = phi
        return field, history
        # 👾 end write back
