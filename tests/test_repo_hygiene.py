"""Repository hygiene tests: version synchronization and experiment registry validation."""

from __future__ import annotations

import json
import re
import unittest
from pathlib import Path

import sheet2midi

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestRepoHygiene(unittest.TestCase):
    def test_package_version_matches_pyproject(self) -> None:
        pyproject_text = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
        match = re.search(r'^version\s*=\s*"([^"]+)"', pyproject_text, re.MULTILINE)
        self.assertIsNotNone(match, "Could not find project version in pyproject.toml")
        assert match is not None
        self.assertEqual(sheet2midi.__version__, match.group(1))

    def test_experiment_manifests_and_registry(self) -> None:
        exp_dir = REPO_ROOT / "experiments"
        schema_path = exp_dir / "schema.json"
        registry_path = exp_dir / "registry.jsonl"
        self.assertTrue(schema_path.exists(), "experiments/schema.json is missing")
        self.assertTrue(registry_path.exists(), "experiments/registry.jsonl is missing")

        schema = json.loads(schema_path.read_text(encoding="utf-8"))
        required_keys = set(schema["required"])

        manifest_paths = sorted(p for p in exp_dir.glob("*.json") if p.name != "schema.json")
        self.assertGreaterEqual(len(manifest_paths), 1, "Expected at least one experiment manifest")

        seen_ids: dict[str, dict[str, object]] = {}
        for path in manifest_paths:
            data = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(set(data.keys()), required_keys, f"Schema key mismatch in {path.name}")
            self.assertIsInstance(data["seed"], int, f"seed must be int in {path.name}")
            self.assertNotIsInstance(data["seed"], bool, f"seed must not be bool in {path.name}")
            self.assertIsInstance(data["reproduction_command"], str)
            self.assertGreater(len(data["reproduction_command"].strip()), 4)
            self.assertIsInstance(data["splits"], dict)
            self.assertIsInstance(data["metrics"], dict)
            self.assertRegex(data["date"], r"^\d{4}-\d{2}-\d{2}$")
            seen_ids[data["experiment_id"]] = data

        registry_rows = [
            json.loads(line)
            for line in registry_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        registry_ids = {row["experiment_id"] for row in registry_rows}
        self.assertEqual(registry_ids, set(seen_ids.keys()), "registry.jsonl must match manifest files")

        for row in registry_rows:
            manifest_file = REPO_ROOT / row["manifest"]
            self.assertTrue(manifest_file.exists(), f"Missing manifest referenced by registry: {row['manifest']}")
            exp_data = seen_ids[row["experiment_id"]]
            self.assertEqual(row["seed"], exp_data["seed"])
            self.assertEqual(row["model_version"], exp_data["model_version"])


if __name__ == "__main__":
    unittest.main()
