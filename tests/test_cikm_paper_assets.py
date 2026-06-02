import tempfile
import unittest
from pathlib import Path

from scripts.make_cikm_figures import FIGURE_OUTPUTS, make_figures


ROOT = Path(__file__).resolve().parents[1]


class CikmPaperAssetTests(unittest.TestCase):
    def test_generates_required_pdf_figures(self):
        with tempfile.TemporaryDirectory() as tmp:
            output_dir = Path(tmp)
            generated = make_figures(ROOT, output_dir)

            self.assertEqual(set(FIGURE_OUTPUTS), {path.name for path in generated})
            for path in generated:
                self.assertTrue(path.exists(), path)
                self.assertGreater(path.stat().st_size, 1000, path)
                self.assertEqual(b"%PDF-", path.read_bytes()[:5])


if __name__ == "__main__":
    unittest.main()
