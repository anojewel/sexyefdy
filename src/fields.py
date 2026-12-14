import numpy as np
from .geometry import CellCentredGrid


class InternalScalarField:
    def __init__(self, grid:CellCentredGrid, values=None):
        self.grid = grid
        self.values = values
class FaceScalarField:
    def __init__(self, grid:CellCentredGrid, values):
        ### Coerce each axis into a float array
        values = [np.asarray(axis_values, dtype=float) for axis_values in values]

        ### Check there is one array per axis
        if len(values) != 3:
            raise ValueError(f"expected 3 arrays, one per axis, got {len(values)}")

        ### Check each axis has N+1 faces along it and one value per cell across it
        for axis, axis_values in enumerate(values):
            if axis_values.shape != self.axis_shape(grid, axis):
                raise ValueError(f"expected axis {axis} values with shape {self.axis_shape(grid, axis)}, got {axis_values.shape}")

        self.grid = grid
        self.values = values

    @staticmethod
    def axis_shape(grid:CellCentredGrid, axis):
        """ Shape of the faces normal to ``axis``: the grid shape with one more entry along ``axis``."""
        shape = list(grid.shape)
        shape[axis] += 1
        return tuple(shape)

class Dirichlet:
    def __init__(self, value):
        self.value = value
class Neumann:
    def __init__(self, gradient):
        self.gradient = gradient

class BoundaryConditions:
    def __init__(self, grid:CellCentredGrid, conditions):
        """ One condition on each wall, laid out like ``RectangleSpace`` bounds.

        Args:
            grid (CellCentredGrid): The grid the conditions apply to.
            conditions (list): ``[(x_low, x_high), (y_low, y_high), (z_low, z_high)]``,
                with 1 to 3 rows. Each entry is a ``Dirichlet`` or a ``Neumann``.
                A single pair ``(low, high)`` means 1D. Missing rows are padded
                with ``(Neumann(0.0), Neumann(0.0))``: no flow across a dummy axis.

        Raises:
            ValueError: If ``conditions`` has more than 3 rows, a row is not a pair,
                or a padded axis has more than one cell (a real wall was left out).
            TypeError: If an entry is not a ``Dirichlet`` or a ``Neumann``.
        """
        ### A single pair (low, high) means 1D: wrap it into one row
        if len(conditions) == 2 and isinstance(conditions[0], (Dirichlet, Neumann)):
            conditions = [conditions]

        ### Check there are at most 3 rows, one per axis
        if len(conditions) > 3:
            raise ValueError(f"expected at most 3 rows in conditions, got {len(conditions)}")

        ### Check every row is a (low, high) pair of conditions
        for axis, row in enumerate(conditions):
            if len(row) != 2:
                raise ValueError(f"expected axis {axis} to be a (low, high) pair, got {len(row)} entries")
            for side, condition in zip(("low", "high"), row):
                if not isinstance(condition, (Dirichlet, Neumann)):
                    raise TypeError(f"expected Dirichlet or Neumann at wall ({axis}, '{side}'), got {type(condition).__name__}")

        ### Pad the missing axes with no-flow walls, but only where the axis is a dummy (one cell)
        for axis in range(len(conditions), 3):
            if grid.shape[axis] != 1:
                raise ValueError(f"axis {axis} has {grid.shape[axis]} cells, so it needs its own (low, high) conditions")
        missing_rows = [(Neumann(0.0), Neumann(0.0)) for _ in range(3 - len(conditions))]

        self.grid = grid
        self.conditions = [tuple(row) for row in conditions] + missing_rows

    def __getitem__(self, axis):
        return self.conditions[axis]      # the (low, high) pair for that axis
        
