from html.parser import HTMLParser
import unittest

from agent_core import report_document


class DocumentInspector(HTMLParser):
    def __init__(self, document):
        super().__init__()
        self.tags = []
        self.title_parts = []
        self.in_title = False
        self.feed(document)
        self.close()

    def handle_starttag(self, tag, attributes):
        self.tags.append((tag, dict(attributes)))
        if tag == "title":
            self.in_title = True

    def handle_endtag(self, tag):
        if tag == "title":
            self.in_title = False

    def handle_data(self, data):
        if self.in_title:
            self.title_parts.append(data)


class ReportDocumentTests(unittest.TestCase):
    def test_complete_document_with_default_title(self):
        document = report_document.build_report_document("# Findings\n\nCafé results")
        parsed = DocumentInspector(document)
        names = [tag for tag, attributes in parsed.tags]
        self.assertTrue(document.lower().startswith("<!doctype html>"))
        for tag in ["html", "head", "body", "main", "title", "style"]:
            self.assertEqual(names.count(tag), 1)
        self.assertIn(("meta", {"charset": "utf-8"}), parsed.tags)
        self.assertEqual("".join(parsed.title_parts), "Oceanus report")
        self.assertIn('<h1 id="findings">Findings</h1>', document)
        self.assertIn("Café results", document)

    def test_title_cannot_inject_elements(self):
        title = '</title><script>alert("hello")</script> & café'
        document = report_document.build_report_document("Report", title=title)
        parsed = DocumentInspector(document)
        self.assertEqual("".join(parsed.title_parts), title)
        self.assertFalse(any(tag == "script" for tag, attributes in parsed.tags))

    def test_table_links_and_code_survive_wrapping(self):
        markdown = (
            "| Source | Result |\n| --- | --- |\n"
            "| [Docs](https://example.org/docs) | Pass |\n\n"
            "```python\nif ready:\n    run()\n```\n"
        )
        document = report_document.build_report_document(markdown)
        parsed = DocumentInspector(document)
        self.assertIn(("a", {"href": "https://example.org/docs"}), parsed.tags)
        self.assertIn("<table>", document)
        self.assertIn("if ready:\n    run()\n", document)

    def test_report_cannot_add_styles_or_embedded_resources(self):
        markdown = (
            '<style>body { color: red; }</style>\n\n'
            '<link rel="stylesheet" href="https://example.org/style.css">\n\n'
            '![Chart](https://example.org/chart.png)'
        )
        document = report_document.build_report_document(markdown)
        parsed = DocumentInspector(document)
        names = [tag for tag, attributes in parsed.tags]
        self.assertEqual(names.count("style"), 1)
        self.assertNotIn("link", names)
        self.assertNotIn("img", names)

    def test_invalid_title_and_exact_limit(self):
        for title in [None, 42, "", " \n", "a\x00b", "a" * 201]:
            with self.subTest(title=title):
                with self.assertRaises(ValueError):
                    report_document.build_report_document("Report", title=title)
        title = "ä" * 200
        document = report_document.build_report_document("Report", title=title)
        self.assertEqual("".join(DocumentInspector(document).title_parts), title)

    def test_markdown_validation_still_applies(self):
        for markdown in [None, "", " \n", "a\x00b", "a" * 200_001]:
            with self.subTest(size=len(markdown) if isinstance(markdown, str) else None):
                with self.assertRaises(ValueError):
                    report_document.build_report_document(markdown)


if __name__ == "__main__":
    unittest.main()
