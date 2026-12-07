"""Validate prompt examples and keep evaluation questions out of the examples."""

import json
import unittest
from unittest.mock import Mock

from models.Qwen.llm import LocalLLM, TASK_SYSTEM_PROMPT, TASK_TYPES, TASK_SCHEMA, MAX_TOKENS
from test_router import ROOT, DEFAULT_DATASET, load_dataset
from toolbar.profiler import collect_stage_profiles


class QwenPromptTests(unittest.TestCase):
    def examples(self):
        lines = TASK_SYSTEM_PROMPT.split("Examples (question -> complete JSON):", 1)[1].splitlines()
        return [(lines[i - 1].strip(), json.loads(line)) for i, line in enumerate(lines)
                if line.startswith('{"tasks":')]

    def test_examples_follow_the_real_output_schema_and_cover_all_categories(self):
        examples = self.examples()
        self.assertGreaterEqual(len(examples), 12)
        kinds = set()
        for question, plan in examples:
            self.assertTrue(question)
            normalized = LocalLLM._normalize_plan(plan)
            LocalLLM._validate_plan(normalized)
            self.assertGreaterEqual(len(normalized["tasks"]), 1)
            kinds.update(task["task_type"] for task in normalized["tasks"])
        self.assertEqual(kinds, set(TASK_TYPES))

    def test_examples_do_not_copy_development_or_holdout_questions(self):
        examples = {q.casefold() for q, _ in self.examples()}
        development = load_dataset(DEFAULT_DATASET)["cases"]
        holdout = load_dataset(ROOT / "test/data/router_questions_holdout.json")["cases"]
        self.assertEqual(len(holdout), 36)
        development_questions = {c["question"].casefold() for c in development}
        holdout_questions = {c["question"].casefold() for c in holdout}
        self.assertFalse(examples & development_questions)
        self.assertFalse(examples & holdout_questions)
        self.assertFalse(development_questions & holdout_questions)

    def test_classifier_sends_current_prompt_with_unchanged_generation_settings(self):
        llm = LocalLLM.__new__(LocalLLM)
        expected = {"tasks": [{"task_type": "listing", "target": "image", "attribute": None}]}
        llm.model = Mock()
        llm.model.create_chat_completion.return_value = {
            "choices": [{"message": {"content": json.dumps(expected)}}], "usage": {}}
        with collect_stage_profiles():
            result = llm.understand_task("Give the names of visible items.")
        self.assertEqual(result, expected)
        options = llm.model.create_chat_completion.call_args.kwargs
        self.assertEqual(options["messages"][0], {"role": "system", "content": TASK_SYSTEM_PROMPT})
        self.assertEqual(options["messages"][1]["content"], "Give the names of visible items.")
        self.assertEqual(options["temperature"], 0.0)
        self.assertEqual(options["max_tokens"], MAX_TOKENS)
        self.assertEqual(options["response_format"], {"type": "json_object", "schema": TASK_SCHEMA})


if __name__ == "__main__":
    unittest.main()
