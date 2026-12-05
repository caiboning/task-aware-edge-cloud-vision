import json
import unittest
from unittest.mock import Mock, patch

from baseline import _targeted_question_target
from models.Qwen.llm import LocalLLM
from pipeline_utils.ocr_execution import should_validate_ocr
from toolbar import config
from toolbar.router import route_task


class OCRTargetNormalizationTests(unittest.TestCase):
    def make_plan(self, target, task_type="ocr", attribute="text"):
        return {"tasks": [{
            "task_type": task_type,
            "target": target,
            "attribute": attribute
        }]}

    def test_generic_ocr_targets_become_image(self):
        for target in (
            "text", " TEXT ", "words", "visible text", "readable text",
            "all visible words", "picture", "photo", "scene", "image"
        ):
            with self.subTest(target=target):
                plan = LocalLLM._normalize_plan(self.make_plan(target))
                self.assertEqual(plan, self.make_plan("image"))
                LocalLLM._validate_plan(plan)

    def test_targeted_ocr_is_preserved(self):
        for target in ("bus", "refrigerator", "sign", "text on the bus"):
            with self.subTest(target=target):
                plan = LocalLLM._normalize_plan(self.make_plan(target))
                self.assertEqual(plan, self.make_plan(target))

    def test_non_ocr_targets_are_preserved(self):
        for task_type in ("existence", "counting", "listing", "attribute", "complex"):
            with self.subTest(task_type=task_type):
                original = self.make_plan("text", task_type)
                plan = LocalLLM._normalize_plan(self.make_plan("text", task_type))
                self.assertEqual(plan, original)

    def test_unknown_target_remains_none(self):
        for target in (None, "null", "none", ""):
            with self.subTest(target=target):
                plan = LocalLLM._normalize_plan(self.make_plan(target))
                self.assertIsNone(plan["tasks"][0]["target"])

    def test_classifier_router_and_baseline_use_normalized_target(self):
        llm = LocalLLM.__new__(LocalLLM)
        llm.model = Mock()
        llm.model.create_chat_completion.return_value = {
            "choices": [{"message": {"content": json.dumps(self.make_plan("text"))}}]
        }
        question = "Read text"
        with patch("toolbar.profiler.save_stage_profile"), patch("toolbar.router.save_stage_profile"):
            plan = llm.understand_task(question)
            decision = route_task(plan["tasks"][0], question=question)
        self.assertEqual(plan["tasks"][0]["target"], "image")
        self.assertEqual(decision["route"], "FULL_IMAGE")
        self.assertIsNone(decision["target_class"])
        with patch.object(config, "OCR_VALIDATION_ENABLED", True):
            self.assertTrue(should_validate_ocr(decision, "FULL_IMAGE", 1))
        with patch.object(config, "OCR_VALIDATION_ENABLED", False):
            self.assertFalse(should_validate_ocr(decision, "FULL_IMAGE", 1))
        pipeline_result = {
            "task_plan": plan,
            "task_results": [{"target_class": decision["target_class"]}]
        }
        self.assertIsNone(_targeted_question_target(question, pipeline_result))

    def test_targeted_baseline_is_preserved(self):
        question = "What text is on the bus?"
        plan = LocalLLM._normalize_plan(self.make_plan("bus"))
        with patch("toolbar.router.save_stage_profile"):
            decision = route_task(plan["tasks"][0], question=question)
        pipeline_result = {
            "task_plan": plan,
            "task_results": [{"target_class": decision["target_class"]}]
        }
        self.assertEqual(_targeted_question_target(question, pipeline_result), ("bus", "ocr"))
        with patch.object(config, "OCR_VALIDATION_ENABLED", True):
            self.assertFalse(should_validate_ocr(decision, "FULL_IMAGE", 1))


if __name__ == "__main__":
    unittest.main()