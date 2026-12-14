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

    def face_fluxes(self, bcs):
        """👾 J := Γ φ' on the N+1 faces, read off the solved field (Darcy: u = -J).

        Interior:  J_{i+0.5} = D_{i+0.5} (φ_{i+1} - φ_i)
        Dirichlet: J_{-0.5} = D_{-0.5} (φ_0 - φ_low),   J_{n+0.5} = D_{n+0.5} (φ_high - φ_n)
        Neumann:   J_{-0.5} = Γ_0 φ'_low,             J_{n+0.5} = Γ_n φ'_high
        """
        # 👾 guard: 1D only, like the assembly
        if any(n != 1 for n in self.grid.shape[1:]):
            raise NotImplementedError("fluxes are 1D only (axis 0)")
        # 👾 end guard

        # 👾 inputs: pick the first axis, and flatten
        D = self.face_conductances().values[0].ravel()
        phi = self.field.values.ravel()
        gamma = self.coefficient.values.ravel()
        J = np.zeros(len(D))
        # 👾 end inputs

        # 👾 interior: face i+0.5 sits between cells i and i+1
        J[1:-1] = D[1:-1] * (phi[1:] - phi[:-1])
        # 👾 end interior

        # 👾 walls: Dirichlet uses the wall value as the outside neighbour, Neumann the given slope
        low, high = bcs[0]
        if isinstance(low, Dirichlet):
            J[0] = D[0] * (phi[0] - low.value)
        else:
            J[0] = gamma[0] * low.gradient
        if isinstance(high, Dirichlet):
            J[-1] = D[-1] * (high.value - phi[-1])
        else:
            J[-1] = gamma[-1] * high.gradient
        # 👾 end walls

        return J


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
