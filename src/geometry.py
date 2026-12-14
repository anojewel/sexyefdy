import numpy as np
from functools import cached_property


class RectangleSpace:
    def __init__(self, bounds):
        """ Create the domain from its bounds.

        Args:
            bounds (array-like): ``[[x_min, x_max], [y_min, y_max], [z_min, z_max]]``,
                with 1 to 3 rows. A single pair ``[x_min, x_max]`` means 1D.
                Missing rows are padded with ``[0, 1]``.

        Raises:
            ValueError: If ``bounds`` doesn't have 2 columns, has more than 3 rows,
                or has a row where min is not smaller than max.
        """
        ### Coerce bounds into a 2D array (a single pair [min, max] becomes one row)
        bounds = np.atleast_2d(np.asarray(bounds, dtype=float))

        ### Check shape: one row per axis, two columns (low, high)
        if bounds.ndim != 2 or bounds.shape[1] != 2:
            raise ValueError(f"expected bounds with shape (n, 2), got {bounds.shape}")
        if bounds.shape[0] > 3:
            raise ValueError(f"expected at most 3 rows in bounds, got {bounds.shape[0]}")

        ### Check every axis has min < max (otherwise cell widths come out zero or negative)
        if not np.all(bounds[:, 0] < bounds[:, 1]):
            raise ValueError(f"expected bounds[:, 0] < bounds[:, 1] on every axis, got {bounds.tolist()}")

        ### Pad the missing axes with unit length rows [0, 1]
        missing_rows = np.tile([0., 1.], (3 - bounds.shape[0], 1))
        self.bounds = np.vstack([bounds, missing_rows])

        ### Split into the two sides (grid() reads these)
        self.low = self.bounds[:, 0]
        self.high = self.bounds[:, 1]

    def grid(self, cuts):
        """Discretise the domain into a uniform cell-centred grid.

        Faces are placed first and nodes sit midway between them,
        e.g. ``space.grid([10, 4])``.

        Args:
            cuts (int or array-like of int): Number of control volumes per axis,
                1 to 3 entries. A scalar means 1D. Missing axes get 1 cell.

        Returns:
            CellCentredGrid: The grid.

        Raises:
            ValueError: If ``cuts`` has more than 3 entries.
        """
        ### Coerce cuts:
        cuts = np.atleast_1d(np.asarray(cuts, dtype=int))

        ### Check dimensions to be less than 3
        if len(cuts) > 3:
            raise ValueError(f"expected len(cuts) to be less or equal to 3, got {len(cuts)}")

        ### Pad missing dimensions with one cut count only
        cuts = np.pad(cuts, (0,3-len(cuts)), constant_values = 1)

        ### Place N+1 evenly spaced faces on each axis
        face_positions_list = [np.linspace(self.low[axis],self.high[axis],cuts[axis]+1) for axis in range(3)]
        return CellCentredGrid(face_positions=face_positions_list)


class CellCentredGrid:

    def __init__(self, face_positions):
        """ Build the grid geometry from face positions.

        Args:
            face_positions (list[np.ndarray]): Sorted, evenly spaced face positions for
                each axis, including both boundary faces. Even spacing is
                assumed, not checked: ``RectangleSpace.grid()`` guarantees it.
        """
        ### 1. FACES POSITIONS
        self.face_positions = face_positions

    @cached_property
    def centre_positions(self):
        ### 3. CENTRE POSITIONS
        # Centres are in between each face:
        centre_positions_list = []
        for axis in range(3):
            face_positions_1d = self.face_positions[axis]
            centre_positions_1d = (face_positions_1d[:-1] + face_positions_1d[1:])/2
            centre_positions_list.append(centre_positions_1d)
        return centre_positions_list

    @cached_property
    def shape(self):
        ### 4. GRID SHAPE
        return tuple(len(row) for row in self.centre_positions)

    @cached_property
    def centre_spacing(self):
        ### 5. CENTRE SPACING (centre-to-centre; first/last entries are wall-to-centre)
        centre_spacing_list = []
        for axis in range(3):
            centre_positions_1d = self.centre_positions[axis]
            face_positions_1d = self.face_positions[axis]
            centre_spacing_1d = (centre_positions_1d[1:]-centre_positions_1d[:-1])

            # For the first and last centres, we need distance to the space boundaries
            first_dist_1d =  centre_positions_1d[0] - face_positions_1d[0]
            last_dist_1d = face_positions_1d[-1] - centre_positions_1d[-1]

            centre_spacing_1d = np.concatenate(([first_dist_1d],centre_spacing_1d,[last_dist_1d]))

            centre_spacing_list.append(centre_spacing_1d)

        return centre_spacing_list

    @cached_property
    def cell_lengths(self):
        ### 6. CELL LENGTHS (uniform grid: one face-to-face width per axis)
        # Every cell along an axis has the same width, so the first two faces are enough
        return np.array([face_positions_1d[1] - face_positions_1d[0] for face_positions_1d in self.face_positions])

    @cached_property
    def areas(self):
        ### 7. SURFACE AREAS (one per axis: the face normal to an axis spans the other two axes)
        # np.delete drops this axis's length, leaving the two lengths that span the face
        return np.array([np.prod(np.delete(self.cell_lengths, axis)) for axis in range(3)])

    @cached_property
    def volume(self):
        ### 8. VOLUMES (every cell has the same volume on a uniform grid)
        return np.prod(self.cell_lengths)
