from html.parser import HTMLParser
import unittest

from agent_core.report_document import build_report_document


class LinkInspector(HTMLParser):
    def __init__(self, markdown):
        super().__init__()
        self.links = []
        self.headings = []
        self.feed(build_report_document(markdown))
        self.close()

    def handle_starttag(self, tag, attributes):
        attributes = dict(attributes)
        if tag == "a":
            self.links.append(attributes.get("href"))
        if tag in {"h1", "h2", "h3", "h4", "h5", "h6"}:
            self.headings.append(attributes.get("id"))


class ReportLinkTests(unittest.TestCase):
    def test_bare_urls_keep_queries_and_exclude_sentence_punctuation(self):
        parsed = LinkInspector("See https://example.org/docs?a=1&b=2. Also http://example.org/help.")
        self.assertEqual(parsed.links, [
            "https://example.org/docs?a=1&b=2",
            "http://example.org/help",
        ])

    def test_section_links_have_destinations_at_all_heading_levels(self):
        for level in range(1, 7):
            with self.subTest(level=level):
                markdown = "[Sources](#sources)\n\n" + "#" * level + " Sources"
                parsed = LinkInspector(markdown)
                self.assertEqual(parsed.links, ["#sources"])
                self.assertEqual(parsed.headings, ["sources"])

    def test_duplicate_headings_have_unique_ids(self):
        markdown = "## Sources\n\n## Sources\n\n## Sources-1\n\n## Sources"
        parsed = LinkInspector(markdown)
        self.assertEqual(parsed.headings, ["sources", "sources-1", "sources-1-1", "sources-2"])
        self.assertEqual(LinkInspector("## Sources").headings, ["sources"])

    def test_formatted_heading_uses_visible_text(self):
        parsed = LinkInspector("## Café **results** and `code`")
        self.assertEqual(parsed.headings, ["café-results-and-code"])

    def test_code_urls_are_not_linked(self):
        markdown = "`https://example.org/inline`\n\n```text\nhttps://example.org/block\n```"
        self.assertEqual(LinkInspector(markdown).links, [])

    def test_existing_links_are_not_nested_or_duplicated(self):
        markdown = "[https://example.org/label](https://example.org/target)"
        self.assertEqual(LinkInspector(markdown).links, ["https://example.org/target"])

    def test_bare_domains_and_emails_are_not_guessed_as_links(self):
        parsed = LinkInspector("example.org user@example.org")
        self.assertEqual(parsed.links, [])


if __name__ == "__main__":
    unittest.main()
