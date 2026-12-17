import unittest
from unittest.mock import patch

from agent_core import report_markdown


class ReportMarkdownTests(unittest.TestCase):
    def render(self, text):
        return report_markdown.render_markdown_html(text)

    def test_headings_lists_and_unicode(self):
        rendered = self.render("# Findings\n\nCafé **results**\n\n- First\n- Second\n")
        self.assertIn('<h1 id="findings">Findings</h1>', rendered)
        self.assertIn("Café <strong>results</strong>", rendered)
        self.assertIn("<li>First</li>", rendered)
        self.assertIn("<li>Second</li>", rendered)

    def test_comparison_table(self):
        rendered = self.render("| Tool | Result |\n| --- | --- |\n| unittest | Pass |\n")
        self.assertIn("<table>", rendered)
        self.assertIn("<th>Tool</th>", rendered)
        self.assertIn("<td>unittest</td>", rendered)
        self.assertIn("<td>Pass</td>", rendered)

    def test_code_preserves_indentation_and_escapes_markup(self):
        rendered = self.render('```python\nif a < b:\n    print("ok")\n```\n')
        self.assertIn('<code class="language-python">', rendered)
        self.assertIn('if a &lt; b:\n    print(&quot;ok&quot;)\n', rendered)

    def test_source_links_are_preserved(self):
        rendered = self.render("[Source](https://example.org/docs?a=1&b=2)")
        self.assertIn('href="https://example.org/docs?a=1&amp;b=2"', rendered)
        self.assertIn(">Source</a>", rendered)

    def test_raw_html_is_text_and_images_are_not_embedded(self):
        rendered = self.render('<script>alert(1)</script>\n\n<img src="file:///tmp/image.png">')
        self.assertNotIn("<script>", rendered)
        self.assertNotIn("<img", rendered)
        self.assertIn("&lt;script&gt;", rendered)
        image = self.render("![Chart](https://example.org/chart.png)")
        self.assertNotIn("<img", image)
        self.assertIn("Chart", image)

    def test_unsafe_link_schemes_do_not_become_links(self):
        for target in ["javascript:alert(1)", "file:///etc/passwd", "data:text/html,hello"]:
            with self.subTest(target=target):
                rendered = self.render(f"[Source]({target})")
                self.assertNotIn("href=", rendered)

    def test_invalid_input(self):
        for text in [None, 42, [], "", " \n\t", "hello\x00world"]:
            with self.subTest(text=text):
                with self.assertRaises(ValueError):
                    self.render(text)

    def test_character_limit_boundary(self):
        with patch.object(report_markdown, "MAX_MARKDOWN_CHARS", 5):
            self.assertIn("äääää", self.render("ä" * 5))
            with self.assertRaises(ValueError):
                self.render("ä" * 6)


if __name__ == "__main__":
    unittest.main()
