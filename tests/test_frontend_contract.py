from collections import Counter
from html.parser import HTMLParser
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class IdCollector(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids = []

    def handle_starttag(self, tag, attrs):
        self.ids.extend(value for key, value in attrs if key == "id")


def test_analysis_dashboard_has_unique_result_and_conclusion_targets():
    parser = IdCollector()
    parser.feed((ROOT / "frontend" / "index.html").read_text(encoding="utf-8"))
    counts = Counter(parser.ids)
    assert not [element_id for element_id, count in counts.items() if count > 1]
    required = {
        "xai-original", "annotated", "xai-segmentation", "boundary-image",
        "xai-gradcam", "xai-heatmap", "xai-lime", "xai-shap",
        "xai-counterfactual-note", "segmentation-component-explanations",
        "model-reliability-details", "conclusion-report-content", "xai-overall-status", "docx",
    }
    assert required <= set(parser.ids)


def test_image_grid_is_responsive_and_preserves_aspect_ratio():
    css = (ROOT / "frontend" / "css" / "style.css").read_text(encoding="utf-8")
    assert "grid-template-columns: repeat(4, minmax(0, 1fr))" in css
    assert "@media (max-width: 1000px)" in css
    assert "@media (max-width: 650px)" in css
    assert "object-fit: contain" in css
    assert "aspect-ratio: 4 / 3" in css
