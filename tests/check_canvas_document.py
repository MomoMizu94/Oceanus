import json
import unittest
from unittest.mock import patch

from agent_core import report_canvas as canvas


def node(identifier="note", kind="text", **fields):
    result = {"id": identifier, "type": kind, "x": 20, "y": 60, "width": 360, "height": 220}
    if kind == "text":
        result["text"] = "# Finding\n\nCafé 🐙 [source](https://example.org/?a=1&b=2#section)"
    result.update(fields)
    return result


def example():
    return {
        "nodes": [
            node("group", "group", x=0, y=0, width=900, height=600, label="Evidence", color="5",
                 background="images/background.png", backgroundStyle="ratio"),
            node("note"),
            node("source", "link", x=460, url="https://example.org/?a=1&b=2#section"),
            node("file", "file", y=340, file="notes/Report.md", subpath="#Sources", color="#aAbBcC"),
        ],
        "edges": [{"id": "supports", "fromNode": "source", "toNode": "note", "label": "supports",
                   "fromSide": "left", "toSide": "right", "fromEnd": "none", "toEnd": "arrow", "color": "2"}],
    }


class CanvasDocumentTests(unittest.TestCase):
    def build(self, document):
        return canvas.build_canvas_document(json.dumps(document))

    def test_all_types_citations_order_and_optional_fields_are_preserved(self):
        document = example()
        source = json.dumps(document)
        with patch("builtins.open", side_effect=AssertionError("Must not open references")):
            output, counts = canvas.build_canvas_document(source)
        self.assertEqual(json.loads(output), document)
        self.assertEqual(counts, {"node_count": 4, "edge_count": 1})
        self.assertIn("Café 🐙", output.decode())
        self.assertEqual(json.dumps(document), source)
        self.assertEqual(canvas.build_canvas_document(source)[0], output)

    def test_optional_arrays_and_empty_canvas(self):
        for document in [{}, {"nodes": []}, {"edges": []}]:
            output, counts = self.build(document)
            self.assertEqual(json.loads(output), {"nodes": [], "edges": []})
            self.assertEqual(counts, {"node_count": 0, "edge_count": 0})

    def test_invalid_root_json_and_duplicate_keys(self):
        for source in ["", " ", "{", "[]", "null", '{"nodes":[],"nodes":[]}',
                       '{"nodes":[{"id":"a","id":"b"}]}', '{"nodes":NaN}',
                       '{"nodes":Infinity}', "[" * 2000 + "]" * 2000, "x" * 200_001]:
            with self.subTest(source=source[:50]), self.assertRaises(ValueError):
                canvas.build_canvas_document(source)
        for document in [{"other": 1}, {"nodes": {}}, {"edges": None}]:
            with self.subTest(document=document), self.assertRaises(ValueError):
                self.build(document)

    def test_required_node_fields_and_types(self):
        for field in ["id", "type", "x", "y", "width", "height", "text"]:
            item = node()
            del item[field]
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.build({"nodes": [item]})
        for item in [None, [], "node", node(type=[]), node(type="unknown"), node(extra=True),
                     node("a", "link"), node("a", "file")]:
            with self.subTest(item=item), self.assertRaises(ValueError):
                self.build({"nodes": [item]})

    def test_coordinates_dimensions_and_booleans(self):
        for field in ["x", "y", "width", "height"]:
            for value in [True, None, 1.5, "10", 1_000_001]:
                with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                    self.build({"nodes": [node(**{field: value})]})
        for value in [0, -1, 100_001]:
            with self.assertRaises(ValueError):
                self.build({"nodes": [node(width=value)]})
        self.build({"nodes": [node(x=-1_000_000, y=1_000_000, width=1, height=100_000)]})

    def test_ids_are_unique_and_edges_must_target_nodes(self):
        for document in [
            {"nodes": [node(), node()]},
            {"nodes": [node()], "edges": [{"id": "note", "fromNode": "note", "toNode": "note"}]},
            {"nodes": [node()], "edges": [{"id": "edge", "fromNode": "note", "toNode": "missing"}]},
            {"nodes": [node()], "edges": [{"id": "edge", "fromNode": "note", "toNode": []}]},
        ]:
            with self.subTest(document=document), self.assertRaises(ValueError):
                self.build(document)
        edge = {"id": "edge", "fromNode": "note", "toNode": "note"}
        with self.assertRaises(ValueError):
            self.build({"nodes": [node()], "edges": [edge, edge]})

    def test_edge_fields_and_enums(self):
        edge = example()["edges"][0]
        for field in ["id", "fromNode", "toNode"]:
            broken = edge.copy()
            del broken[field]
            with self.assertRaises(ValueError):
                self.build({"nodes": example()["nodes"], "edges": [broken]})
        for field, value in [("fromSide", "center"), ("toSide", []), ("fromEnd", "circle"),
                             ("toEnd", None), ("label", 3), ("extra", True)]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.build({"nodes": example()["nodes"], "edges": [{**edge, field: value}]})
        for item in [None, [], "edge"]:
            with self.assertRaises(ValueError):
                self.build({"edges": [item]})

    def test_color_and_group_options(self):
        for color in [1, "0", "7", "#fff", "#gg0000", None]:
            with self.subTest(color=color), self.assertRaises(ValueError):
                self.build({"nodes": [node(color=color)]})
        for style in ["cover", "ratio", "repeat"]:
            self.build({"nodes": [node("g", "group", backgroundStyle=style)]})
        with self.assertRaises(ValueError):
            self.build({"nodes": [node("g", "group", backgroundStyle="stretch")]})

    def test_vault_references_are_relative_and_subpaths_separate(self):
        for path in ["/tmp/note.md", "../note.md", "notes/../note.md", "./note.md", "notes//note.md",
                     "C:/note.md", "notes\\note.md", "https://example.org", "note.md#Title", "note\n.md", ""]:
            for kind, field in [("file", "file"), ("group", "background")]:
                with self.subTest(path=path, kind=kind), self.assertRaises(ValueError):
                    self.build({"nodes": [node("a", kind, **{field: path})]})
        with self.assertRaises(ValueError):
            self.build({"nodes": [node("f", "file", file="notes/a.md", subpath="Heading")]})

    def test_link_nodes_require_http_urls_without_credentials(self):
        for url in ["javascript:alert(1)", "file:///tmp/a", "data:text/plain,hello", "https://",
                    "https://user:password@example.org", "https://example.org/a b", "https://[bad",
                    "https://example.org:99999", "https://example.org:abc", "https://example.org:0"]:
            with self.subTest(url=url), self.assertRaises(ValueError):
                self.build({"nodes": [node("s", "link", url=url)]})

    def test_text_limits_controls_and_unicode(self):
        self.build({"nodes": [node(text="ä" * 16_000)]})
        for text in ["a" * 16_001, "\x00", "\x1b", "\x85", "\ud800", None]:
            with self.subTest(text=str(text)[:30]), self.assertRaises(ValueError):
                self.build({"nodes": [node(text=text)]})
        self.build({"nodes": [node(text=""), node("code", text="a\r\n\tb")]})

    def test_node_edge_and_serialized_size_limits(self):
        nodes = []
        for index in range(200):
            nodes.append(node(str(index), text=""))
        self.build({"nodes": nodes})
        with self.assertRaises(ValueError):
            self.build({"nodes": nodes + [node("overflow")]})
        edges = []
        for index in range(500):
            edges.append({"id": f"edge-{index}", "fromNode": "note", "toNode": "note"})
        self.build({"nodes": [node()], "edges": edges})
        with self.assertRaises(ValueError):
            self.build({"nodes": [node()], "edges": edges + [edges[0]]})
        with patch.object(canvas, "MAX_CANVAS_BYTES", 10):
            with self.assertRaisesRegex(ValueError, "output exceeds"):
                self.build(example())


if __name__ == "__main__":
    unittest.main()
