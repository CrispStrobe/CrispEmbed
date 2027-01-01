"""The OCR-D processor, with a stand-in for the crispembed program. Needs ocrd and Pillow."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

try:
    from ocrd import Resolver
    from ocrd.processor.base import run_processor
    from ocrd_models.ocrd_page import BorderType, CoordsType, parse, to_xml
    from ocrd_utils import initLogging, polygon_from_points
    from PIL import Image
except ImportError:
    Resolver = None

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "ocrd"))

# Reports one line at a fixed place of the image it is given, and the size and options it saw.
PROGRAM = """#!{python}
import json, os, sys
from PIL import Image
png = sys.argv[sys.argv.index("--ocr-pipeline") + 1]
size = Image.open(png).size
json.dump(dict(size=size, args=sys.argv[1:], columns=os.environ.get("CRISPEMBED_EYNOLLAH_COLUMNS")), open({log!r}, "w"))
print('''<?xml version="1.0" encoding="UTF-8"?>
<PcGts xmlns="http://schema.primaresearch.org/PAGE/gts/pagecontent/2019-07-15"><Metadata><Creator>x</Creator>
<Created>2026-01-01T00:00:00</Created><LastChange>2026-01-01T00:00:00</LastChange></Metadata>
<Page imageFilename="page.png" imageWidth="%d" imageHeight="%d"><TextRegion id="r0">
<Coords points="10,20 110,20 110,40 10,40"/><TextLine id="r0_l0"><Coords points="10,20 110,20 110,40 10,40"/>
<Baseline points="10,36 110,36"/><TextEquiv conf="0.9"><Unicode>A &amp; \\u017f</Unicode></TextEquiv></TextLine>
<TextEquiv><Unicode>A &amp; \\u017f</Unicode></TextEquiv></TextRegion></Page></PcGts>''' % size)
"""


@unittest.skipIf(Resolver is None, "ocrd is not installed")
class OcrdProcessorTest(unittest.TestCase):
    def test_cropped_page_returns_to_original_coordinates(self):
        from ocrd_crispembed.processor import CrispEmbedRecognize

        initLogging()
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            log = root / "log.json"
            program = root / "crispembed"
            program.write_text(PROGRAM.format(python=sys.executable, log=str(log)), encoding="utf-8")
            program.chmod(0o755)
            for name in ("lines.gguf", "ocr.gguf"):
                (root / name).touch()
            space = root / "space"
            workspace = Resolver().workspace_from_nothing(str(space))
            workspace.mets.unique_identifier = "test"
            (space / "IMG").mkdir()
            Image.new("RGB", (400, 300), "white").save(space / "IMG" / "p.png")
            workspace.add_file("IMG", file_id="IMG_1", page_id="P1", mimetype="image/png", local_filename="IMG/p.png")
            workspace.save_mets()
            subprocess.run(["ocrd-dummy", "-I", "IMG", "-O", "SEG"], cwd=space, check=True, capture_output=True)
            page_file = next((space / "SEG").glob("*.xml"))
            pcgts = parse(str(page_file), silence=True)
            pcgts.get_Page().set_Border(BorderType(Coords=CoordsType(points="50,60 350,60 350,260 50,260")))
            page_file.write_text(to_xml(pcgts), encoding="utf-8")

            workspace.reload_mets()
            parameter = {
                "textline_model": str(root / "lines.gguf"),
                "ocr_model": str(root / "ocr.gguf"),
                "executable": str(program),
                "columns": 2,
            }
            run_processor(
                CrispEmbedRecognize,
                workspace=workspace,
                input_file_grp="SEG",
                output_file_grp="OCR",
                parameter=parameter,
            )
            workspace.save_mets()
            page = parse(str(next((space / "OCR").glob("*.xml"))), silence=True).get_Page()

            seen = json.loads(log.read_text(encoding="utf-8"))
            self.assertEqual((seen["columns"], seen["args"][-1]), ("2", "4"))
            self.assertLessEqual(abs(seen["size"][0] - 300) + abs(seen["size"][1] - 200), 2)
            self.assertTrue(page.get_imageFilename().endswith("p.png"))
            region = page.get_TextRegion()[0]
            line = region.get_TextLine()[0]
            self.assertEqual(line.get_TextEquiv()[0].get_Unicode(), "A & \u017f")
            self.assertEqual(polygon_from_points(line.get_Coords().points)[0], [60, 80])
            self.assertEqual(line.get_Baseline().points, "60,96 160,96")
            refs = page.get_ReadingOrder().get_OrderedGroup().get_RegionRefIndexed()
            self.assertEqual([r.get_regionRef() for r in refs], [region.get_id()])


if __name__ == "__main__":
    unittest.main()
