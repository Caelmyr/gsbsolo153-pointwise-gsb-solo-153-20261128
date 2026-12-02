"""Render the original board card, its support mask, the return photo and the mask card."""
import sys
sys.path.insert(0, "/tmp/rb_scripts")

import numpy as np
from PIL import Image

import board as bd

OUT = "/workspace/work"


def base_photo():
    img = np.tile(np.array(bd.SURFACE, dtype=np.uint8), (bd.SIZE, bd.SIZE, 1))
    for cell in bd.REAL_HOLES:
        for x, y in bd.disk_pixels(cell):
            img[y, x] = bd.DRY
    for x, y in bd.disk_pixels(bd.FALSE_HOLE_NO_SUPPORT):
        img[y, x] = bd.DRY
    for x, y in bd.disk_pixels(bd.KNOT_CELL):
        img[y, x] = bd.KNOT
    return img


def support_mask():
    mask = np.full((bd.SIZE, bd.SIZE), 255, dtype=np.uint8)
    for x, y in bd.disk_pixels(bd.FALSE_HOLE_NO_SUPPORT):
        mask[y, x] = 0
    return mask


def save(img, name):
    Image.fromarray(img).save(f"{OUT}/{name}")
    print("wrote", f"{OUT}/{name}")


# 1. Original card + original support mask
save(base_photo(), "board_original.png")
save(support_mask(), "board_original_support.png")

# 2. Return photo (after pressing the mask and running the tracer):
#    every opened hole is soaked -> green centre; covered real holes stay dry.
ret = base_photo()
for cell in bd.OPENED:
    for x, y in bd.disk_pixels(cell):
        ret[y, x] = bd.GREEN
save(ret, "board_return.png")
save(support_mask(), "board_return_support.png")

# 3. The actual sampling mask card (64x64): openings only at the adopted path holes.
mask_img = np.tile(np.array((32, 33, 36), dtype=np.uint8), (bd.SIZE, bd.SIZE, 1))
for cell in bd.OPENED:
    for x, y in bd.disk_pixels(cell):
        mask_img[y, x] = (245, 245, 245)
save(mask_img, "sampling_mask.png")

# 4. Quick self-check of the layout arithmetic.
assert len(bd.REAL_HOLES) == 30, len(bd.REAL_HOLES)
assert len(bd.OPENED) == 22, len(bd.OPENED)
assert len(bd.COVERED_REAL) == 8, bd.COVERED_REAL
assert bd.PATH_A[0] == bd.A and bd.PATH_A[-1] == bd.X
assert bd.PATH_B[0] == bd.B and bd.PATH_B[-1] == bd.Y
print("layout ok: 30 real holes, 22 opened, 8 covered real")
