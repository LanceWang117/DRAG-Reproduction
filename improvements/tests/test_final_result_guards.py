"""Final-result exceptions must not unlock original reproduction evidence."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'scripts'))
from check_guards import FINAL_RESULT_PATHS, check_frozen


class FinalResultGuardTests(unittest.TestCase):
    def test_only_the_named_final_additions_are_allowed(self):
        self.assertEqual(len(FINAL_RESULT_PATHS), 4)
        self.assertEqual(check_frozen(sorted(FINAL_RESULT_PATHS)), [])

    def test_original_and_arbitrary_result_paths_remain_frozen(self):
        paths = ['results/paired-200.json', 'results/questions-200.jsonl',
                 'results/retrieval-200.jsonl', 'results/unapproved.json']
        self.assertEqual(len(check_frozen(paths)), len(paths))

    def test_source_snapshots_and_similar_names_are_not_exempt(self):
        paths = ['src/original_drag/main.py',
                 'src/reproduction_changes/model/drag.py',
                 'results/final-summary.json.bak']
        self.assertEqual(len(check_frozen(paths)), len(paths))
