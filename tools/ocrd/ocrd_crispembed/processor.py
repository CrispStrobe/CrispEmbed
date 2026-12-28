"""OCR-D processor: page image in, regions, lines and text out."""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from typing import Optional

import click
from ocrd import OcrdPageResult, Processor
from ocrd.decorators import ocrd_cli_options, ocrd_cli_wrap_processor
from ocrd_models.ocrd_page import (
    BaselineType,
    CoordsType,
    OcrdPage,
    OrderedGroupType,
    ReadingOrderType,
    RegionRefIndexedType,
    parse,
)
from ocrd_utils import coordinates_for_segment, points_from_polygon, polygon_from_points


class CrispEmbedRecognize(Processor):
    @property
    def executable(self):
        return "ocrd-crispembed-recognize"

    def setup(self):
        self.program = shutil.which(self.parameter["executable"])
        if not self.program:
            raise FileNotFoundError(f"crispembed program not found: {self.parameter['executable']}")
        self.program = os.path.abspath(self.program)
        self.models = [
            os.path.abspath(self.resolve_resource(self.parameter[name])) for name in ("textline_model", "ocr_model")
        ]

    def recognize(self, image) -> OcrdPage:
        env = dict(os.environ)
        if self.parameter["columns"]:
            env["CRISPEMBED_EYNOLLAH_COLUMNS"] = str(self.parameter["columns"])
        with tempfile.TemporaryDirectory() as folder:
            png, xml = os.path.join(folder, "page.png"), os.path.join(folder, "page.xml")
            image.convert("RGB").save(png)
            command = [self.program, "--ocr-pipeline", png, "--ocr-engine", "eynollah", "--output-format", "page"]
            command += ["--ocr-det", self.models[0], "--ocr-rec", self.models[1], "-t", str(self.parameter["threads"])]
            with open(xml, "wb") as out:
                run = subprocess.run(command, stdout=out, stderr=subprocess.PIPE, env=env, check=False)
            if run.returncode:
                raise RuntimeError(f"crispembed failed: {run.stderr.decode(errors='replace').strip()[-500:]}")
            return parse(xml, silence=True)

    def process_page_pcgts(self, *input_pcgts: Optional[OcrdPage], page_id: Optional[str] = None) -> OcrdPageResult:
        pcgts = input_pcgts[0]
        page = pcgts.get_Page()
        # Cropped and deskewed if earlier steps say so. The result is moved back to the original image.
        image, coords, _ = self.workspace.image_from_page(page, page_id)

        def moved(points: str) -> str:
            return points_from_polygon(coordinates_for_segment(polygon_from_points(points), image, coords))

        if page.get_TextRegion():
            self.logger.warning("Page '%s' already has text regions; they are replaced", page_id)
        page.set_TextRegion([])
        page.set_ReadingOrder(None)
        regions = self.recognize(image).get_Page().get_TextRegion()
        order = OrderedGroupType(id="ocr_order")
        for index, region in enumerate(regions):
            region.set_id("ocr_" + region.get_id())
            region.set_Coords(CoordsType(points=moved(region.get_Coords().points)))
            for line in region.get_TextLine():
                line.set_id("ocr_" + line.get_id())
                line.set_Coords(CoordsType(points=moved(line.get_Coords().points)))
                if line.get_Baseline():
                    line.set_Baseline(BaselineType(points=moved(line.get_Baseline().points)))
            page.add_TextRegion(region)
            order.add_RegionRefIndexed(RegionRefIndexedType(index=index, regionRef=region.get_id()))
        if regions:
            page.set_ReadingOrder(ReadingOrderType(OrderedGroup=order))
        return OcrdPageResult(pcgts)


@click.command()
@ocrd_cli_options
def cli(*args, **kwargs):
    return ocrd_cli_wrap_processor(CrispEmbedRecognize, *args, **kwargs)
