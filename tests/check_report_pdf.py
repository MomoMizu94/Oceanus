import shutil
import subprocess
import unittest
from unittest.mock import patch

from weasyprint.urls import FatalURLFetchingError

from agent_core import report_pdf


class ReportPDFTests(unittest.TestCase):
    def test_returns_pdf_bytes(self):
        result = report_pdf.render_report_pdf("# Findings\n\nA small report.")
        self.assertIsInstance(result, bytes)
        self.assertTrue(result.startswith(b"%PDF-"))
        self.assertTrue(result.rstrip().endswith(b"%%EOF"))

    @unittest.skipUnless(shutil.which("pdftotext"), "pdftotext is not installed")
    def test_real_pdf_contains_report_text(self):
        markdown = "# Findings\n\nCafé results\n\n| Tool | Result |\n| --- | --- |\n| unittest | Pass |"
        result = report_pdf.render_report_pdf(markdown, title="Test report")
        extracted = subprocess.run(
            ["pdftotext", "-", "-"], input=result,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True, timeout=10,
        )
        text = extracted.stdout.decode("utf-8")
        for expected in ["Findings", "Café results", "unittest", "Pass"]:
            self.assertIn(expected, text)

    @unittest.skipUnless(shutil.which("pdfinfo"), "pdfinfo is not installed")
    def test_citation_links_do_not_fetch_their_destinations(self):
        markdown = "[Sources](#sources)\n\n## Sources\n\nhttps://example.org/docs"
        with patch.object(report_pdf.NoResourceFetcher, "fetch", side_effect=AssertionError("Unexpected fetch")) as fetch:
            result = report_pdf.render_report_pdf(markdown)
        fetch.assert_not_called()
        self.assertTrue(result.startswith(b"%PDF-"))
        inspected = subprocess.run(
            ["pdfinfo", "-url", "-"], input=result,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True, timeout=10,
        )
        self.assertIn("https://example.org/docs", inspected.stdout.decode("utf-8"))

    def test_renderer_stops_if_an_embedded_resource_reaches_it(self):
        for url in ["https://example.org/image.png", "file:///tmp/image.png", "data:image/png;base64,AAAA"]:
            with self.subTest(url=url):
                html = f'<html><body><img src="{url}"></body></html>'
                with patch.object(report_pdf, "build_report_document", return_value=html):
                    with self.assertRaises(FatalURLFetchingError):
                        report_pdf.render_report_pdf("Report")

    def test_validation_precedes_rendering(self):
        for markdown, title in [("", "Report"), (None, "Report"), ("Valid", ""), ("a" * 200_001, "Report")]:
            with self.subTest(title=title, markdown_type=type(markdown).__name__):
                with patch.object(report_pdf, "HTML") as renderer:
                    with self.assertRaises(ValueError):
                        report_pdf.render_report_pdf(markdown, title=title)
                    renderer.assert_not_called()

    def test_output_size_boundary(self):
        with patch.object(report_pdf, "MAX_PDF_BYTES", 8):
            with patch.object(report_pdf, "HTML") as renderer:
                renderer.return_value.write_pdf.return_value = b"12345678"
                self.assertEqual(report_pdf.render_report_pdf("Report"), b"12345678")
                renderer.return_value.write_pdf.return_value = b"123456789"
                with self.assertRaises(ValueError):
                    report_pdf.render_report_pdf("Report")

    def test_rendering_errors_are_not_returned_as_success(self):
        with patch.object(report_pdf, "HTML") as renderer:
            renderer.return_value.write_pdf.side_effect = OSError("Renderer failed")
            with self.assertRaises(OSError):
                report_pdf.render_report_pdf("Report")


if __name__ == "__main__":
    unittest.main()
