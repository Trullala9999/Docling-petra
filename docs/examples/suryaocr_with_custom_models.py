# %% [markdown]
# Use SuryaOCR with Docling to OCR a PDF page and print Markdown.
#
# What this example does
# - Configures `SuryaOcrOptions` for OCR processing.
# - Runs the PDF pipeline with SuryaOCR and prints Markdown output.
# - Downloads SuryaOCR models from Hugging Face automatically when needed.
#
# Prerequisites
# - Install Docling with OCR dependencies.
# - Ensure your environment can import `docling`.
#
# How to run
# - From the repo root: `python docs/examples/suryaocr_with_custom_models.py`.
# - The script prints the recognized text as Markdown to stdout.
#
# Notes
# - The default `source` points to an EPA PDF URL; replace with a local path if desired.
# - SuryaOCR models are downloaded automatically on first use.
# - Models are cached (typically under `~/.cache/huggingface`); set HF_HOME
#   environment variable or configure a proxy if running in a restricted network environment.

# %%

import os

from docling.datamodel.base_models import InputFormat
from docling.datamodel.document import ConversionResult
from docling.datamodel.pipeline_options import PdfPipelineOptions, SuryaOcrOptions
from docling.document_converter import DocumentConverter, PdfFormatOption


def main():
    # Source document to convert
    source = "https://19january2021snapshot.epa.gov/sites/static/files/2016-02/documents/epa_sample_letter_sent_to_commissioners_dated_february_29_2015.pdf"

    # Configure SuryaOCR options
    print("Configuring SuryaOCR options")

    ocr_options = SuryaOcrOptions()

    pipeline_options = PdfPipelineOptions(
        ocr_options=ocr_options,
    )

    # Enable OCR processing
    pipeline_options.do_ocr = True

    # Convert the document
    converter = DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(
                pipeline_options=pipeline_options,
            ),
            InputFormat.IMAGE: PdfFormatOption(
                pipeline_options=pipeline_options,
            ),
        },
    )

    conversion_result: ConversionResult = converter.convert(source=source)
    doc = conversion_result.document
    md = doc.export_to_markdown()
    print(md)


if __name__ == "__main__":
    main()
