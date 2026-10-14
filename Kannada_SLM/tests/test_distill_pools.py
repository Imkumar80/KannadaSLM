from __future__ import annotations

import json
import random
import sys
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "sft"))
import distill_pools as dp


class DistillationRolloutTests(unittest.TestCase):
    def test_stage_quotas_sum_to_target(self) -> None:
        expected = {
            "3k": {"behavior": 1350, "grounded": 600, "multiturn": 600, "codemixed": 300, "facts": 150},
            "10k": {"behavior": 4000, "grounded": 2500, "multiturn": 2000, "codemixed": 1000, "facts": 500},
            "30k": {"behavior": 10500, "grounded": 7500, "multiturn": 6000, "codemixed": 4500, "facts": 1500},
        }
        for stage, config in dp.STAGE_CONFIG.items():
            quotas = dp.allocate_quotas(config["target"], config["weights"])
            self.assertEqual(quotas, expected[stage])
            self.assertEqual(sum(quotas.values()), config["target"])

    def test_multiturn_prompt_expansion_is_enabled(self) -> None:
        specs = {(kind, pool) for kind, pool, _topics, _extra in dp.EXPAND_SPECS}
        self.assertIn(("mt_followup", "multiturn"), specs)
        self.assertIn(("translate", "behavior"), specs)
        self.assertIn(("code", "codemixed"), specs)

    def test_passages_can_fill_grounded_and_facts_pools(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            passage_path = Path(tmp) / "passages.jsonl"
            text = (
                "ಉದಾಹರಣೆ ವಿಷಯ\n"
                + "ಈ ಕನ್ನಡ ಪಠ್ಯವು ಒಂದು ವಿಷಯದ ಬಗ್ಗೆ ಮಾಹಿತಿ ನೀಡುತ್ತದೆ. "
                "ಇದರಲ್ಲಿ ಸ್ಥಳಗಳು, ಹೆಸರುಗಳು ಮತ್ತು ಕೆಲವು ವಿವರಗಳನ್ನು ಒಳಗೊಂಡಿದೆ. " * 20
            )
            passage_path.write_text(
                json.dumps({"id": "p1", "text": text}, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            args = Namespace(passages_file=str(passage_path), out_dir=tmp)
            pools = dp.build_bank(args, random.Random(42), dp.EvalSet([]))
            self.assertTrue(any(task.passage for task in pools["grounded"]))
            self.assertTrue(any(task.passage for task in pools["facts"]))
            fact_task = next(task for task in pools["facts"] if task.passage)
            self.assertEqual(fact_task.kind, "grounded_qa")

    def test_eval_v1_loads_only_held_out_prompts(self) -> None:
        eval_path = Path(__file__).resolve().parents[1] / "evaluations" / "sft_eval_v1.json"
        evalset = dp.EvalSet.load(str(eval_path))
        self.assertEqual(len(evalset.items), 65)
        self.assertTrue(evalset.near("ಕರ್ನಾಟಕದ ರಾಜಧಾನಿ ಯಾವುದು?"))
        # Metadata and scoring dimensions must not be treated as prompts.
        self.assertFalse(evalset.near("instruction_following conversational_naturalness"))

    def test_multi_round_expansion_options_and_report_are_present(self) -> None:
        script_path = Path(dp.__file__)
        source = script_path.read_text(encoding="utf-8")
        self.assertIn('e.add_argument("--rounds"', source)
        self.assertIn('"rounds_requested": args.rounds', source)
        self.assertIn('"expansion_report.json"', source)
        pattern = r"^\s*(?:[-•*]|[\d೦-೯]+[.)])\s*"
        self.assertEqual(dp.re.sub(pattern, "", "  1. ಒಂದು ಉದಾಹರಣೆ"), "ಒಂದು ಉದಾಹರಣೆ")
        self.assertEqual(dp.re.sub(pattern, "", "- ಇನ್ನೊಂದು ಉದಾಹರಣೆ"), "ಇನ್ನೊಂದು ಉದಾಹರಣೆ")

    def test_load_jsonl_skips_and_reports_malformed_rows(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sample.jsonl"
            path.write_text('{"ok": 1}\n{"broken": }\n{"ok": 2}\n', encoding="utf-8")
            rows = dp.load_jsonl(path)
            self.assertEqual(rows, [{"ok": 1}, {"ok": 2}])


if __name__ == "__main__":
    unittest.main()
