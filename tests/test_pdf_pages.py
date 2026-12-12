import unittest
from unittest.mock import patch

from fetch import OCR_DEPENDENCIES_AVAILABLE, extract_pdf_text


@unittest.skipUnless(OCR_DEPENDENCIES_AVAILABLE, "PDF and OCR dependencies required")
class TestPdfPages(unittest.TestCase):
    def test_full_extraction_preserves_page_numbers_across_a_blank_page(self):
        from fetch import fitz

        first = "The opening page contains the circular number and other source information."
        third = "The third physical page contains the employer verification instructions."
        with fitz.open() as document:
            document.new_page().insert_text((30, 40), first)
            document.new_page()
            document.new_page().insert_text((30, 40), third)
            pdf = document.tobytes()

        with patch("fetch.pytesseract.image_to_string", return_value=""):
            default = extract_pdf_text(pdf)
            full = extract_pdf_text(pdf, max_pages=None)

        self.assertEqual(default["pages_indexed"], 2)
        self.assertEqual(default["ocr_content"], first)
        self.assertEqual(full["pages_indexed"], 3)
        self.assertEqual(
            [(page, full["ocr_content"][start:end]) for page, start, end in full["page_spans"]],
            [(1, first), (3, third)],
        )
