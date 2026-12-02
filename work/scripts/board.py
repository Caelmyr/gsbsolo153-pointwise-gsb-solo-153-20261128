"""Shared board layout for the flow-teaching-board sampling-mask job.

Grid: 9x9 holes, (col,row) from 0, original-pixel centre = (12+5*col, 12+5*row).
A real old hole = original support AND original grid centre (201,181,123).
Tracer green = (48,211,78). Sample card = 64x64 PNG.
"""

ORIGIN = 12
STEP = 5
N = 9
SIZE = 64

DRY = (201, 181, 123)      # dry real-hole centre colour
GREEN = (48, 211, 78)      # tracer green left in soaked holes
SURFACE = (190, 150, 105)  # board wood surface
KNOT = (88, 60, 38)        # supported dark knot (not a hole)

A = (0, 2)
B = (0, 6)
X = (8, 2)
Y = (8, 6)

# Cells that are real old holes (support + DRY centre on the original card).
REAL_HOLES = frozenset(
    [(2, 1), (3, 1), (4, 1)]
    + [(0, 2), (1, 2), (2, 2), (4, 2), (5, 2), (6, 2), (7, 2), (8, 2)]
    + [(2, 3), (6, 3)]
    + [(2, 4), (3, 4), (4, 4), (6, 4), (7, 4)]
    + [(4, 5), (5, 5), (6, 5), (7, 5)]
    + [(0, 6), (1, 6), (2, 6), (3, 6), (4, 6), (6, 6), (7, 6), (8, 6)]
)

# Grid cells that look hole-like but are NOT real old holes.
FALSE_HOLE_NO_SUPPORT = (6, 1)   # DRY-coloured disk but outside original support
KNOT_CELL = (1, 4)               # supported but centre colour is a dark knot

# Chosen mask: opened cells per bottle route (all other holes stay covered).
PATH_A = [(0, 2), (1, 2), (2, 2), (2, 1), (3, 1), (4, 1), (4, 2), (5, 2), (6, 2), (7, 2), (8, 2)]
PATH_B = [(0, 6), (1, 6), (2, 6), (3, 6), (4, 6), (4, 5), (5, 5), (6, 5), (6, 6), (7, 6), (8, 6)]

OPENED = set(PATH_A) | set(PATH_B)
COVERED_REAL = sorted(REAL_HOLES - OPENED)


def centre(cell):
    c, r = cell
    return (ORIGIN + STEP * c, ORIGIN + STEP * r)


def disk_pixels(cell):
    """3x3 block of pixel (x, y) positions around the grid centre."""
    cx, cy = centre(cell)
    return [(cx + dx, cy + dy) for dy in (-1, 0, 1) for dx in (-1, 0, 1)]


def all_cells():
    return [(c, r) for r in range(N) for c in range(N)]
