"""The map pixels a slide's mask keeps in scope
(:class:`soma.evaluation.whole_slide.MaskScope`), read in bands.

``soma predict`` reads a restricting mask one band of map rows at a time, and ``soma
evaluate`` reads an annotation raster in windows. Both read on the map's grid, whose step
is ``step_lv0 / stride_px`` level-0 pixels. A map row must get the same mask row from
every band that holds it.
"""

from __future__ import annotations

import numpy as np
from hs2p import AnnotationLabels, Mask

from soma.evaluation.whole_slide import MaskScope, SlideFrame
from tests.whole_slides import SPACING_UM, write_mask

#: A grid of 453 level-0 pixels per 112 map pixels: map row 112 starts exactly on level-0
#: row 453.
STEP_LV0, TILE_PX, STRIDE_PX = 453, 224, 112


def test_a_map_row_on_a_mask_pixel_boundary_is_in_scope_from_every_band_that_reads_it(tmp_path):
    width, height = 2 * STEP_LV0, 3 * STEP_LV0
    raster = np.zeros((height, width), dtype=np.uint8)
    raster[STEP_LV0:] = 1  # in scope from level-0 row 453 down
    path = write_mask(tmp_path / "mask.tif", raster)
    frame = SlideFrame.from_grid(
        tile_px=TILE_PX, overlap=0.5, step_lv0=STEP_LV0, slide_size=(width, height), level0_spacing_um=SPACING_UM
    )
    assert frame.stride_px == STRIDE_PX
    labels = AnnotationLabels(pixel_mapping={"background": [0], "tissue": [1]})

    with Mask(path=path, labels=labels, backend="tifffile") as mask:
        aligned = mask.align_to(reference_spacing_um=SPACING_UM, reference_dimensions=(width, height))
        scope = MaskScope(aligned, {1}, frame)
        from_the_top = scope.rows(0, 2 * STRIDE_PX)
        from_the_row = scope.rows(STRIDE_PX, STRIDE_PX)

    # hs2p 6.1.2 sampled this grid in float arithmetic: read from row 0, map row 112 took
    # level-0 row 452, out of scope; read from row 112, it took row 453.
    assert from_the_top[STRIDE_PX].all()
    assert not from_the_top[STRIDE_PX - 1].any()
    np.testing.assert_array_equal(from_the_top[STRIDE_PX:], from_the_row)
