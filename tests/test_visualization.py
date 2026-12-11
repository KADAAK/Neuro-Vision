from pathlib import Path

import numpy as np
from PIL import Image

from backend.services.visualization_service import VisualizationService
from processing.connected_components import detect_components


def test_annotated_mask_uses_components_that_are_measured(tmp_path: Path):
    image = np.zeros((32, 40), dtype=np.uint8)
    image[5:15, 7:17] = 180
    mask = np.zeros_like(image, dtype=bool)
    mask[5:15, 7:17] = True
    mask[27, 34] = True  # single-pixel prediction noise is filtered from components
    components = detect_components(mask, min_size=20)

    assets = VisualizationService().generate("visual-test", image, mask, components, tmp_path)

    rendered_mask = np.asarray(Image.open(assets["segmentation"])) > 0
    assert rendered_mask.sum() == 100
    assert rendered_mask[10, 10]
    assert not rendered_mask[27, 34]
    assert Image.open(assets["annotated"]).size == (40, 32)
    assert Image.open(assets["boundary"]).size == (40, 32)
