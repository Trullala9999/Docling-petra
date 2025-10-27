import logging
import os
from collections.abc import Iterable
from pathlib import Path
from typing import Literal, Optional, Type, TypedDict

import numpy
from docling_core.types.doc import BoundingBox, CoordOrigin
from docling_core.types.doc.page import BoundingRectangle, TextCell

from docling.datamodel.accelerator_options import AcceleratorDevice, AcceleratorOptions
from docling.datamodel.base_models import Page
from docling.datamodel.document import ConversionResult
from docling.datamodel.pipeline_options import OcrOptions, SuryaOcrOptions
from docling.datamodel.settings import settings
from docling.models.base_ocr_model import BaseOcrModel
from docling.utils.accelerator_utils import decide_device
from docling.utils.profiling import TimeRecorder
from docling.utils.utils import download_url_with_progress

_log = logging.getLogger(__name__)


class SuryaOcrModel(BaseOcrModel):
    _model_repo_folder = "SuryaOcr"

    def __init__(
        self,
        enabled: bool,
        artifacts_path: Optional[Path],
        options: SuryaOcrOptions,
        accelerator_options: AcceleratorOptions,
    ):
        super().__init__(
            enabled=enabled,
            artifacts_path=artifacts_path,
            options=options,
            accelerator_options=accelerator_options,
        )
        self.options: SuryaOcrOptions

        self.scale = 3  # multiplier for 72 dpi == 216 dpi.

        if self.enabled:
            try:
                local_dir = (
                    settings.cache_dir / "models" / SuryaOcrModel._model_repo_folder
                )
                local_dir.mkdir(parents=True, exist_ok=True)
                os.environ["MODEL_CACHE_DIR"] = str(local_dir)
                from surya.detection import (  # type: ignore[import-untyped]
                    DetectionPredictor,
                )
                from surya.foundation import (  # type: ignore[import-untyped]
                    FoundationPredictor,
                )
                from surya.recognition import (  # type: ignore[import-untyped]
                    RecognitionPredictor,
                )

            except ImportError:
                raise ImportError(
                    "SuryaOcr is not installed. Please install it via `pip install surya-ocr` to use this OCR engine. "
                    "Alternatively, Docling has support for other OCR engines. See the documentation."
                )

            foundation_predictor = FoundationPredictor()
            self.recognition_predictor = RecognitionPredictor(foundation_predictor)
            self.detection_predictor = DetectionPredictor()

    @staticmethod
    def download_models(
        local_dir: Optional[Path] = None,
    ) -> Path:
        if local_dir is None:
            local_dir = settings.cache_dir / "models" / SuryaOcrModel._model_repo_folder

        local_dir.mkdir(parents=True, exist_ok=True)

        # Set the environment variable
        os.environ["MODEL_CACHE_DIR"] = str(local_dir)
        # Download models
        import torch

        if torch.cuda.is_available():
            from surya.models import load_predictors  # type: ignore[import-untyped]

            load_predictors()

        return local_dir

    def __call__(
        self, conv_res: ConversionResult, page_batch: Iterable[Page]
    ) -> Iterable[Page]:
        if not self.enabled:
            yield from page_batch
            return

        for page in page_batch:
            assert page._backend is not None
            if not page._backend.is_valid():
                yield page
            else:
                with TimeRecorder(conv_res, "ocr"):
                    ocr_rects = self.get_ocr_rects(page)

                    all_ocr_cells = []
                    for ocr_rect in ocr_rects:
                        # Skip zero area boxes
                        if ocr_rect.area() == 0:
                            continue
                        high_res_image = page._backend.get_page_image(
                            scale=self.scale, cropbox=ocr_rect
                        )

                        predictions = self.recognition_predictor(
                            [high_res_image], det_predictor=self.detection_predictor
                        )

                        if predictions is None:
                            _log.warning("SuryaOCR returned empty result!")
                            continue

                        result = [
                            (text_line.bbox, text_line.text, text_line.confidence)
                            for ocr_result in predictions
                            for text_line in ocr_result.text_lines
                        ]

                        del high_res_image

                        if result is not None:
                            cells = [
                                TextCell(
                                    index=ix,
                                    text=line[1],
                                    orig=line[1],
                                    confidence=line[2],
                                    from_ocr=True,
                                    rect=BoundingRectangle.from_bounding_box(
                                        BoundingBox.from_tuple(
                                            coord=(
                                                (line[0][0] / self.scale)
                                                + ocr_rect.l,  # x1 (left)
                                                (line[0][1] / self.scale)
                                                + ocr_rect.t,  # y1 (top)
                                                (line[0][2] / self.scale)
                                                + ocr_rect.l,  # x2 (right)
                                                (line[0][3] / self.scale)
                                                + ocr_rect.t,  # y2 (bottom)
                                            ),
                                            origin=CoordOrigin.TOPLEFT,
                                        )
                                    ),
                                )
                                for ix, line in enumerate(result)
                            ]
                            all_ocr_cells.extend(cells)

                    # Post-process the cells
                    self.post_process_cells(all_ocr_cells, page)

                # DEBUG code:
                if settings.debug.visualize_ocr:
                    self.draw_ocr_rects_and_cells(conv_res, page, ocr_rects)

                yield page

    @classmethod
    def get_options_type(cls) -> Type[OcrOptions]:
        return SuryaOcrOptions
