import json
from pathlib import Path
import re
import unittest

ROOT = Path(__file__).resolve().parents[1]
SEMVER = re.compile(
    r"(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)"
    r"(?:-([0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?"
    r"(?:\+[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*)?"
)


class ComponentVersionsTests(unittest.TestCase):
    def setUp(self):
        self.registry = json.loads((ROOT / "versions.json").read_text(encoding="utf-8"))

    def test_independent_component_registry(self):
        self.assertEqual(self.registry["schema_version"], 1)
        self.assertRegex(self.registry["baseline_source_commit"], r"^[0-9a-f]{40}$")
        components = self.registry["components"]
        self.assertEqual(set(components), {"gtrg", "asmo"})
        self.assertNotEqual(components["gtrg"]["changelog"], components["asmo"]["changelog"])
        for name, record in components.items():
            with self.subTest(component=name):
                self.assertEqual(set(record), {"version", "changelog"})
                match = SEMVER.fullmatch(record["version"])
                self.assertIsNotNone(match)
                for identifier in (match.group(1) or "").split("."):
                    if identifier.isdigit():
                        self.assertFalse(len(identifier) > 1 and identifier.startswith("0"))
                self.assertEqual(record["changelog"], f"CHANGELOG-{name.upper()}.md")

    def test_current_versions_match_latest_changelog_entries(self):
        for name, record in self.registry["components"].items():
            with self.subTest(component=name):
                text = (ROOT / record["changelog"]).read_text(encoding="utf-8")
                headings = re.findall(r"^## (\S+) — \d{4}-\d{2}-\d{2}$", text, flags=re.M)
                self.assertTrue(headings)
                self.assertEqual(headings[0], record["version"])
                self.assertEqual(len(headings), len(set(headings)))


if __name__ == "__main__":
    unittest.main()
