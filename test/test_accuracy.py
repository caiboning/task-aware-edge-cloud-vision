import json
import tempfile
import unittest
from pathlib import Path

from toolbar.accuracy import (
    NO_READABLE_TEXT,
    evaluate_answer,
    normalize_existence,
    normalize_color,
    normalize_ocr,
    normalize_list,
    run_accuracy,
    calculate_ocr_metrics,
    summarize_ocr_metrics,
)


class ListingPluralTests(unittest.TestCase):
    def test_giraffe_calibration_answer_matches_plural_cloud_answer(self):
        pipeline = {"status": "SUCCESS", "question": "What objects are in the image?",
                    "task_results": [{"semantic_type": "listing",
                                      "answer": "YOLO detected the following objects: giraffe: 2."}]}
        reference = {"status": "SUCCESS", "answer": "Two giraffes, trees and foliage."}
        self.assertEqual(evaluate_answer(pipeline, reference), (1.0, {"giraffe"}, {"giraffe"}))

    def test_structured_listing_empty_and_invalid(self):
        self.assertEqual(normalize_list("[]"), set())
        self.assertEqual(normalize_list('```json\n["dog", "dog", "cat"]\n```'), {"dog", "cat"})
        self.assertEqual(normalize_list("No supported objects are visible."), set())
        for answer in ('null', '["tree"]', '["dog", null]', '["dog"', ''):
            self.assertIsNone(normalize_list(answer))

    def test_empty_listing_is_a_valid_score(self):
        pipeline = {"status": "SUCCESS", "task_type": "LIST",
                    "task_results": [{"semantic_type": "listing",
                                      "answer": "YOLO did not detect any supported objects."}]}
        for answer, expected in [('[]', 1.0), ('["dog"]', 0.0), ('null', None)]:
            reference = {"status": "SUCCESS", "answer": answer}
            self.assertEqual(evaluate_answer(pipeline, reference)[0], expected)

    def test_regular_compound_and_irregular_plurals(self):
        self.assertEqual(normalize_list("giraffes, benches, wine glasses, teddy bears, mice, knives"),
                         {"giraffe", "bench", "wine glass", "teddy bear", "mouse", "knife"})
        self.assertIsNone(normalize_list("trees and foliage"))
        self.assertEqual(normalize_list("No objects"), set())


class ExistenceNormalizationTests(unittest.TestCase):
    def test_detects_absence_after_introductory_text(self):
        answer = (
            "Based on the image provided, there is no zebra. "
            "The image shows a baseball game."
        )

        self.assertIs(normalize_existence(answer), False)

    def test_detects_absence_in_detection_response(self):
        self.assertIs(
            normalize_existence("No zebra was detected by YOLO."),
            False
        )

    def test_detects_presence_after_introductory_text(self):
        self.assertIs(
            normalize_existence(
                "Based on the image, there is a zebra."
            ),
            True
        )

    def test_pipeline_and_baseline_absence_answers_agree(self):
        pipeline_result = {
            "status": "SUCCESS",
            "question": "Is there a zebra?",
            "task_results": [{
                "semantic_type": "existence",
                "answer": "No zebra was detected by YOLO."
            }]
        }
        baseline_result = {
            "status": "SUCCESS",
            "answer": (
                "Based on the image provided, there is no zebra."
            )
        }

        accuracy, pipeline_value, baseline_value = evaluate_answer(
            pipeline_result,
            baseline_result
        )

        self.assertEqual(accuracy, 1)
        self.assertIs(pipeline_value, False)
        self.assertIs(baseline_value, False)


class UnavailableAnswerAgreementTests(unittest.TestCase):
    def test_attribute_no_target_answers_agree(self):
        pipeline_result = {
            "status": "SUCCESS",
            "question": "What color is the bus?",
            "task_plan": {"tasks": [{"attribute": "color"}]},
            "task_results": [{
                "semantic_type": "attribute",
                "answer": (
                    "YOLO did not detect any bus, so its color "
                    "cannot be determined."
                )
            }]
        }
        baseline_result = {
            "status": "SUCCESS",
            "answer": "There is no bus in the image."
        }

        accuracy, pipeline_value, baseline_value = evaluate_answer(
            pipeline_result,
            baseline_result
        )

        self.assertEqual(accuracy, 1)
        self.assertEqual(pipeline_value, "__no_target__")
        self.assertEqual(baseline_value, "__no_target__")

    def test_attribute_no_target_does_not_match_a_color(self):
        pipeline_result = {
            "status": "SUCCESS",
            "question": "What color is the bus?",
            "task_plan": {"tasks": [{"attribute": "color"}]},
            "task_results": [{
                "semantic_type": "attribute",
                "answer": "YOLO did not detect any bus."
            }]
        }
        baseline_result = {
            "status": "SUCCESS",
            "answer": "The bus is blue."
        }

        accuracy, _, _ = evaluate_answer(
            pipeline_result,
            baseline_result
        )

        self.assertEqual(accuracy, 0)

    def test_multiple_colors_are_normalized_as_an_order_independent_set(self):
        self.assertEqual(
            normalize_color("The bus is black and white."),
            "black|white"
        )
        self.assertEqual(
            normalize_color("The bus is white and black."),
            "black|white"
        )

    def test_missing_target_and_multiple_colors_are_counted_as_disagreement(self):
        pipeline_result = {
            "status": "SUCCESS",
            "question": "What color is the bus?",
            "task_plan": {"tasks": [{"attribute": "color"}]},
            "task_results": [{
                "semantic_type": "attribute",
                "answer": (
                    "YOLO did not detect any bus, so its color "
                    "cannot be determined."
                )
            }]
        }
        baseline_result = {
            "status": "SUCCESS",
            "answer": (
                "Based on the image, the bus is black and white."
            )
        }

        accuracy, pipeline_value, baseline_value = evaluate_answer(
            pipeline_result,
            baseline_result
        )

        self.assertEqual(accuracy, 0)
        self.assertEqual(pipeline_value, "__no_target__")
        self.assertEqual(baseline_value, "black|white")

    def test_ocr_no_text_answers_normalize_to_same_value(self):
        self.assertEqual(
            normalize_ocr("YOLO did not detect any text."),
            NO_READABLE_TEXT
        )
        self.assertEqual(
            normalize_ocr("No refrigerator is visible."),
            NO_READABLE_TEXT
        )
        self.assertEqual(
            evaluate_answer(
                {
                    "status": "SUCCESS",
                    "task_results": [{
                        "semantic_type": "ocr",
                        "answer": (
                            "YOLO did not detect any refrigerator, "
                            "so its text cannot be read."
                        )
                    }]
                },
                {
                    "status": "SUCCESS",
                    "answer": "No refrigerator is visible."
                }
            )[0],
            1
        )
        self.assertEqual(
            normalize_ocr(
                "YOLO did not detect any refrigerator, "
                "so its text cannot be read."
            ),
            NO_READABLE_TEXT
        )
        self.assertEqual(
            normalize_ocr("There is no readable text in the image."),
            NO_READABLE_TEXT
        )
        self.assertIsNone(
            normalize_ocr(
                "Unable to determine whether the refrigerator is visible; "
                "OCR was skipped."
            )
        )

        pipeline_result = {
            "status": "SUCCESS",
            "task_results": [{
                "semantic_type": "ocr",
                "answer": "YOLO did not detect any text."
            }]
        }
        baseline_result = {
            "status": "SUCCESS",
            "answer": "There is no readable text in the image."
        }

        similarity, _, _ = evaluate_answer(
            pipeline_result,
            baseline_result
        )

        self.assertEqual(similarity, 1.0)

    def test_ocr_answer_matches_text_embedded_in_explanation(self):
        pipeline_result = {
            "status": "SUCCESS",
            "task_results": [{
                "semantic_type": "ocr",
                "answer": "KUHL"
            }]
        }
        baseline_result = {
            "status": "SUCCESS",
            "answer": (
                "Based on the image, the word written on the fridge "
                "is **KUHL**."
            )
        }

        similarity, pipeline_value, baseline_value = evaluate_answer(
            pipeline_result,
            baseline_result
        )

        self.assertEqual(similarity, 1.0)
        self.assertEqual(pipeline_value, "kuhl")
        self.assertEqual(baseline_value, "kuhl")

    def test_explicitly_read_text_is_not_misclassified_as_no_detection(self):
        answer = (
            "There is no fridge visible, but the sign says **EXIT**."
        )

        self.assertEqual(normalize_ocr(answer), "exit")

    def test_ocr_no_detection_uses_exact_agreement_and_detected_text_similarity(self):
        pipeline_results = [
            {
                "image": "no_text_match.jpg",
                "task_type": "ATTRIBUTE",
                "question": (
                    "If a refrigerator is visible, transcribe the text "
                    "written on it."
                ),
                "status": "SUCCESS",
                "task_plan": {
                    "tasks": [{
                        "task_type": "attribute",
                        "target": "refrigerator",
                        "attribute": "visible"
                    }]
                },
                "task_results": [{
                    "semantic_type": "attribute",
                    "answer": (
                        "YOLO did not detect any refrigerator, "
                        "so its text cannot be read."
                    )
                }]
            },
            {
                "image": "no_text_mismatch.jpg",
                "task_type": "ATTRIBUTE",
                "question": (
                    "If a refrigerator is visible, transcribe the text "
                    "written on it."
                ),
                "status": "SUCCESS",
                "task_plan": {
                    "tasks": [{
                        "task_type": "attribute",
                        "target": "refrigerator",
                        "attribute": "visible"
                    }]
                },
                "task_results": [{
                    "semantic_type": "attribute",
                    "answer": (
                        "YOLO did not detect any refrigerator, "
                        "so its text cannot be read."
                    )
                }]
            },
            {
                "image": "read_text.jpg",
                "task_type": "TEXT",
                "status": "SUCCESS",
                "task_results": [{
                    "semantic_type": "ocr",
                    "answer": "KUHL"
                }]
            }
        ]
        baseline_results = [
            {
                "image": "no_text_match.jpg",
                "status": "SUCCESS",
                "answer": "There is no readable text in the image."
            },
            {
                "image": "no_text_mismatch.jpg",
                "status": "SUCCESS",
                "answer": "The word on the fridge is **KUHL**."
            },
            {
                "image": "read_text.jpg",
                "status": "SUCCESS",
                "answer": "Based on the image, the word on the fridge is **KUHL**."
            }
        ]

        with tempfile.TemporaryDirectory() as output_dir:
            output_path = Path(output_dir)
            (output_path / "results.json").write_text(
                json.dumps(pipeline_results),
                encoding="utf-8"
            )
            (output_path / "baseline_results.json").write_text(
                json.dumps(baseline_results),
                encoding="utf-8"
            )

            summary, results = run_accuracy(output_path)

        self.assertEqual(summary["evaluated_images"], 3)
        self.assertEqual(summary["agreement_accuracy_percent"], 66.67)
        self.assertEqual(summary["correct_images"], 2)
        self.assertEqual(summary["ocr_evaluated_images"], 1)
        self.assertEqual(
            results[0]["accuracy"],
            1
        )
        self.assertIsNone(results[0]["similarity"])
        self.assertEqual(results[1]["accuracy"], 0)
        self.assertIsNone(results[1]["similarity"])
        self.assertIsNone(results[2]["accuracy"])
        self.assertEqual(results[2]["similarity"], 1.0)
        self.assertEqual(results[0]["agreement"], 1)
        self.assertEqual(results[1]["agreement"], 0)
        self.assertEqual(results[2]["agreement"], 1)
        ocr_summary = summary["ocr_metrics"]
        self.assertEqual(ocr_summary["evaluated_images"], 3)
        self.assertEqual(ocr_summary["exact_match_percent"], 66.67)
        self.assertEqual(ocr_summary["average_word_precision_percent"], 66.67)
        self.assertEqual(ocr_summary["average_word_recall_percent"], 66.67)
        self.assertEqual(ocr_summary["average_word_f1_percent"], 66.67)
        self.assertEqual(ocr_summary["average_character_error_rate_percent"], 33.33)
        self.assertEqual(ocr_summary["text_presence_agreement_percent"], 66.67)
        self.assertEqual(ocr_summary["text_only_evaluated_images"], 2)
        self.assertEqual(ocr_summary["text_only_word_f1_percent"], 50.0)
        self.assertEqual(ocr_summary["text_only_character_error_rate_percent"], 50.0)
        self.assertEqual(ocr_summary["both_no_text_images"], 1)
        self.assertEqual(ocr_summary["both_have_text_images"], 1)
        self.assertEqual(ocr_summary["pipeline_only_text_images"], 0)
        self.assertEqual(ocr_summary["baseline_only_text_images"], 1)
        self.assertEqual(results[0]["ocr_metrics"]["word_f1"], 1.0)
        self.assertEqual(results[1]["ocr_metrics"]["word_f1"], 0.0)
        self.assertEqual(results[2]["ocr_metrics"]["word_f1"], 1.0)


class OCRNormalizationTests(unittest.TestCase):
    def test_structure_preserving_normalization(self):
        samples = {
            "F-HPJA": "f-hpja",
            "13:21": "13:21",
            "3.14": "3.14",
            "ASUS-PC": "asus-pc",
            "A/B/C": "a/b/c",
            "100%": "100%",
            "O'NEILL": "o'neill",
            "AIRFRANCE": "airfrance",
            "中文文字": "中文文字",
            "日本航空": "日本航空",
        }
        for original, expected in samples.items():
            with self.subTest(original=original):
                self.assertEqual(
                    normalize_ocr(original, preserve_structure=True),
                    expected
                )

    def test_legacy_normalization_remains_unchanged(self):
        samples = {
            "F-HPJA": "f hpja",
            "13:21": "13 21",
            "3.14": "3 14",
            "ASUS-PC": "asus pc",
            "A/B/C": "a b c",
            "100%": "100",
        }
        for original, expected in samples.items():
            with self.subTest(original=original):
                self.assertEqual(normalize_ocr(original), expected)

    def test_existing_whitespace_is_normalized(self):
        self.assertEqual(
            normalize_ocr(
                "  AIRFRANCE\t F-HPJA\n",
                preserve_structure=True
            ),
            "airfrance f-hpja"
        )

    def test_unicode_and_case_normalization(self):
        self.assertEqual(
            normalize_ocr("ＡＳＵＳ", preserve_structure=True),
            "asus"
        )
        self.assertEqual(
            normalize_ocr("ASUS", preserve_structure=True),
            normalize_ocr("asus", preserve_structure=True)
        )

    def test_structure_preserving_no_text_normalization(self):
        self.assertEqual(
            normalize_ocr(
                "No readable text.",
                preserve_structure=True
            ),
            NO_READABLE_TEXT
        )

    def test_structure_preserving_explanatory_answer(self):
        self.assertEqual(
            normalize_ocr(
                "The sign says **F-HPJA**.",
                preserve_structure=True
            ),
            "f-hpja"
        )

    def test_formatted_segments_do_not_introduce_spaces(self):
        self.assertEqual(
            normalize_ocr(
                "**AIR****FRANCE**",
                preserve_structure=True
            ),
            "airfrance"
        )
        self.assertEqual(
            normalize_ocr(
                "**AIRFRANCE** **F-HPJA**",
                preserve_structure=True
            ),
            "airfrance f-hpja"
        )

    def test_internal_punctuation_in_explanatory_answer(self):
        self.assertEqual(
            normalize_ocr(
                "The text reads 3.14",
                preserve_structure=True
            ),
            "3.14"
        )

    def test_empty_and_uncertain_answers_are_not_evaluated(self):
        samples = [
            None,
            "",
            "   ",
            "Unable to determine whether the refrigerator is visible."
        ]
        for answer in samples:
            with self.subTest(answer=answer):
                self.assertIsNone(
                    normalize_ocr(answer, preserve_structure=True)
                )


class OCRMetricsTests(unittest.TestCase):
    def test_partial_word_match(self):
        metrics = calculate_ocr_metrics(
            normalize_ocr("ASUS", preserve_structure=True),
            normalize_ocr(
                "ASUS PC Series ASUS",
                preserve_structure=True
            )
        )
        self.assertEqual(metrics["exact_match"], 0)
        self.assertEqual(metrics["word_precision"], 1.0)
        self.assertEqual(metrics["word_recall"], 0.25)
        self.assertAlmostEqual(metrics["word_f1"], 0.4)
        self.assertEqual(metrics["matched_word_count"], 1)
        self.assertEqual(metrics["pipeline_word_count"], 1)
        self.assertEqual(metrics["baseline_word_count"], 4)
        self.assertEqual(metrics["character_edit_distance"], 15)
        self.assertEqual(metrics["pipeline_character_count"], 4)
        self.assertEqual(metrics["baseline_character_count"], 19)
        self.assertAlmostEqual(
            metrics["character_error_rate"],
            15 / 19
        )

    def test_hyphenated_identifier_remains_one_word(self):
        metrics = calculate_ocr_metrics(
            normalize_ocr("AIRFRANCE", preserve_structure=True),
            normalize_ocr(
                "AIRFRANCE F-HPJA",
                preserve_structure=True
            )
        )
        self.assertEqual(metrics["exact_match"], 0)
        self.assertEqual(metrics["word_precision"], 1.0)
        self.assertEqual(metrics["word_recall"], 0.5)
        self.assertAlmostEqual(metrics["word_f1"], 2 / 3)
        self.assertEqual(metrics["baseline_word_count"], 2)
        self.assertEqual(metrics["character_edit_distance"], 7)
        self.assertEqual(metrics["baseline_character_count"], 16)
        self.assertEqual(metrics["character_error_rate"], 0.4375)

    def test_repeated_words_are_not_overcounted(self):
        metrics = calculate_ocr_metrics(
            "asus asus asus",
            "asus pc"
        )
        self.assertEqual(metrics["matched_word_count"], 1)
        self.assertAlmostEqual(metrics["word_precision"], 1 / 3)
        self.assertEqual(metrics["word_recall"], 0.5)
        self.assertAlmostEqual(metrics["word_f1"], 0.4)

    def test_word_f1_is_order_independent(self):
        metrics = calculate_ocr_metrics(
            "asus pc",
            "pc asus"
        )
        self.assertEqual(metrics["exact_match"], 0)
        self.assertEqual(metrics["word_precision"], 1.0)
        self.assertEqual(metrics["word_recall"], 1.0)
        self.assertEqual(metrics["word_f1"], 1.0)
        self.assertGreater(metrics["character_error_rate"], 0)

    def test_both_answers_have_no_readable_text(self):
        metrics = calculate_ocr_metrics(
            NO_READABLE_TEXT,
            NO_READABLE_TEXT
        )
        self.assertEqual(metrics["exact_match"], 1)
        self.assertEqual(metrics["word_precision"], 1.0)
        self.assertEqual(metrics["word_recall"], 1.0)
        self.assertEqual(metrics["word_f1"], 1.0)
        self.assertEqual(metrics["character_error_rate"], 0.0)
        self.assertTrue(metrics["text_presence_match"])
        self.assertTrue(metrics["both_no_text"])
        self.assertFalse(metrics["pipeline_has_text"])
        self.assertFalse(metrics["baseline_has_text"])

    def test_pipeline_has_no_text_but_baseline_has_text(self):
        metrics = calculate_ocr_metrics(
            NO_READABLE_TEXT,
            "airfrance"
        )
        self.assertEqual(metrics["exact_match"], 0)
        self.assertEqual(metrics["word_precision"], 0.0)
        self.assertEqual(metrics["word_recall"], 0.0)
        self.assertEqual(metrics["word_f1"], 0.0)
        self.assertEqual(metrics["character_error_rate"], 1.0)
        self.assertFalse(metrics["text_presence_match"])
        self.assertFalse(metrics["both_no_text"])
        self.assertFalse(metrics["pipeline_has_text"])
        self.assertTrue(metrics["baseline_has_text"])

    def test_pipeline_has_text_but_baseline_has_no_text(self):
        metrics = calculate_ocr_metrics(
            "airfrance",
            NO_READABLE_TEXT
        )
        self.assertEqual(metrics["exact_match"], 0)
        self.assertEqual(metrics["word_precision"], 0.0)
        self.assertEqual(metrics["word_recall"], 0.0)
        self.assertEqual(metrics["word_f1"], 0.0)
        self.assertIsNone(metrics["character_error_rate"])
        self.assertFalse(metrics["text_presence_match"])
        self.assertFalse(metrics["both_no_text"])
        self.assertTrue(metrics["pipeline_has_text"])
        self.assertFalse(metrics["baseline_has_text"])

    def test_character_error_rate_can_exceed_one(self):
        metrics = calculate_ocr_metrics(
            "aaaa",
            "a"
        )
        self.assertEqual(metrics["character_edit_distance"], 3)
        self.assertEqual(metrics["character_error_rate"], 3.0)

    def test_character_error_rate_for_non_latin_text(self):
        metrics = calculate_ocr_metrics(
            "日本",
            "日本航空"
        )
        self.assertEqual(metrics["character_edit_distance"], 2)
        self.assertEqual(metrics["character_error_rate"], 0.5)

    def test_unparseable_answers_are_not_scored(self):
        self.assertIsNone(calculate_ocr_metrics(None, "asus"))
        self.assertIsNone(calculate_ocr_metrics("asus", None))
        self.assertIsNone(calculate_ocr_metrics(None, None))

    def test_ocr_summary_uses_macro_averages(self):
        results = [
            {
                "ocr_metrics": calculate_ocr_metrics(
                    NO_READABLE_TEXT,
                    NO_READABLE_TEXT
                )
            },
            {
                "ocr_metrics": calculate_ocr_metrics(
                    "asus",
                    "asus pc series asus"
                )
            },
            {
                "ocr_metrics": calculate_ocr_metrics(
                    NO_READABLE_TEXT,
                    "airfrance"
                )
            },
            {
                "ocr_metrics": calculate_ocr_metrics(
                    "kuhl",
                    NO_READABLE_TEXT
                )
            },
            {"ocr_metrics": None},
            {},
        ]
        summary = summarize_ocr_metrics(results)
        self.assertEqual(summary["evaluated_images"], 4)
        self.assertEqual(summary["exact_match_percent"], 25.0)
        self.assertEqual(summary["average_word_precision_percent"], 50.0)
        self.assertEqual(summary["average_word_recall_percent"], 31.25)
        self.assertEqual(summary["average_word_f1_percent"], 35.0)
        self.assertEqual(summary["text_presence_agreement_percent"], 50.0)
        self.assertEqual(summary["text_only_evaluated_images"], 3)
        self.assertEqual(summary["text_only_word_f1_percent"], 13.33)
        self.assertEqual(summary["cer_evaluated_images"], 3)
        self.assertEqual(summary["cer_not_evaluated_images"], 1)
        self.assertEqual(summary["text_only_cer_evaluated_images"], 2)
        self.assertEqual(summary["average_character_error_rate_percent"], 59.65)
        self.assertEqual(summary["text_only_character_error_rate_percent"], 89.47)
        self.assertEqual(summary["both_no_text_images"], 1)
        self.assertEqual(summary["both_have_text_images"], 1)
        self.assertEqual(summary["pipeline_only_text_images"], 1)
        self.assertEqual(summary["baseline_only_text_images"], 1)

    def test_empty_ocr_summary(self):
        summary = summarize_ocr_metrics([
            {"ocr_metrics": None},
            {},
        ])
        self.assertEqual(summary["evaluated_images"], 0)
        self.assertEqual(summary["text_only_evaluated_images"], 0)
        self.assertEqual(summary["cer_evaluated_images"], 0)
        self.assertIsNone(summary["average_word_f1_percent"])
        self.assertIsNone(summary["average_character_error_rate_percent"])
        self.assertIsNone(summary["text_presence_agreement_percent"])

    def test_text_only_summary_excludes_both_no_text_pairs(self):
        summary = summarize_ocr_metrics([{
            "ocr_metrics": calculate_ocr_metrics(
                NO_READABLE_TEXT,
                NO_READABLE_TEXT
            )
        }])
        self.assertEqual(summary["evaluated_images"], 1)
        self.assertEqual(summary["average_word_f1_percent"], 100.0)
        self.assertEqual(summary["text_only_evaluated_images"], 0)
        self.assertIsNone(summary["text_only_word_f1_percent"])
        self.assertIsNone(summary["text_only_character_error_rate_percent"])


class OCRAccuracyIntegrationTests(unittest.TestCase):
    def run_batch(self, pipeline_results, baseline_results):
        with tempfile.TemporaryDirectory() as output_dir:
            output_path = Path(output_dir)
            (output_path / "results.json").write_text(
                json.dumps(pipeline_results),
                encoding="utf-8"
            )
            (output_path / "baseline_results.json").write_text(
                json.dumps(baseline_results),
                encoding="utf-8"
            )
            return run_accuracy(output_path)

    def test_legacy_and_structure_preserving_metrics_are_independent(self):
        pipeline_results = [{
            "image": "identifier.jpg",
            "task_type": "TEXT",
            "question": "Read text",
            "status": "SUCCESS",
            "answer": "F-HPJA",
            "task_results": [{
                "semantic_type": "ocr",
                "answer": "F-HPJA"
            }]
        }]
        baseline_results = [{
            "image": "identifier.jpg",
            "status": "SUCCESS",
            "answer": "F HPJA"
        }]
        summary, results = self.run_batch(
            pipeline_results,
            baseline_results
        )
        result = results[0]
        self.assertEqual(summary["agreement_accuracy_percent"], 100.0)
        self.assertEqual(result["agreement"], 1)
        self.assertEqual(result["pipeline_normalized"], "f hpja")
        self.assertEqual(result["baseline_normalized"], "f hpja")
        metrics = result["ocr_metrics"]
        self.assertEqual(metrics["exact_match"], 0)
        self.assertEqual(metrics["pipeline_normalized"], "f-hpja")
        self.assertEqual(metrics["baseline_normalized"], "f hpja")
        self.assertEqual(metrics["word_f1"], 0.0)
        self.assertEqual(metrics["character_edit_distance"], 1)
        self.assertAlmostEqual(metrics["character_error_rate"], 1 / 6)

    def test_failed_and_unparseable_pairs_are_excluded(self):
        pipeline_results = [
            {
                "image": "pipeline_failed.jpg",
                "task_type": "TEXT",
                "question": "Read text",
                "status": "FAILED",
                "task_results": [{
                    "semantic_type": "ocr",
                    "answer": "ASUS"
                }]
            },
            {
                "image": "baseline_failed.jpg",
                "task_type": "TEXT",
                "question": "Read text",
                "status": "SUCCESS",
                "task_results": [{
                    "semantic_type": "ocr",
                    "answer": "ASUS"
                }]
            },
            {
                "image": "unparseable.jpg",
                "task_type": "TEXT",
                "question": "Read text",
                "status": "SUCCESS",
                "task_results": [{
                    "semantic_type": "ocr",
                    "answer": ""
                }]
            }
        ]
        baseline_results = [
            {
                "image": "pipeline_failed.jpg",
                "status": "SUCCESS",
                "answer": "ASUS"
            },
            {
                "image": "baseline_failed.jpg",
                "status": "FAILED",
                "answer": "ASUS"
            },
            {
                "image": "unparseable.jpg",
                "status": "SUCCESS",
                "answer": "ASUS"
            }
        ]
        summary, results = self.run_batch(
            pipeline_results,
            baseline_results
        )
        self.assertEqual(summary["evaluated_images"], 0)
        self.assertEqual(summary["ocr_metrics"]["evaluated_images"], 0)
        for result in results:
            self.assertIsNone(result["agreement"])
            self.assertIsNone(result["ocr_metrics"])

    def test_ocr_metadata_does_not_affect_answer_evaluation(self):
        pipeline_results = [{
            "image": "airplane.jpg",
            "task_type": "TEXT",
            "question": "Read text",
            "status": "SUCCESS",
            "answer": "AIRFRANCE",
            "additional_note": "Small registration text was unreadable.",
            "manual_review_required": True,
            "ocr_metadata": {
                "status": "PARTIALLY_READABLE",
                "additional_note": "F-HPJA",
                "manual_review_required": True
            },
            "task_results": [{
                "semantic_type": "ocr",
                "answer": "AIRFRANCE",
                "additional_note": "F-HPJA",
                "ocr_metadata": {
                    "status": "PARTIALLY_READABLE",
                    "manual_review_required": True
                }
            }]
        }]
        baseline_results = [{
            "image": "airplane.jpg",
            "status": "SUCCESS",
            "answer": "AIRFRANCE F-HPJA"
        }]
        summary, results = self.run_batch(
            pipeline_results,
            baseline_results
        )
        metrics = results[0]["ocr_metrics"]
        self.assertEqual(summary["agreement_accuracy_percent"], 0.0)
        self.assertEqual(metrics["pipeline_normalized"], "airfrance")
        self.assertEqual(metrics["baseline_normalized"], "airfrance f-hpja")
        self.assertEqual(metrics["pipeline_word_count"], 1)
        self.assertEqual(metrics["matched_word_count"], 1)
        self.assertEqual(metrics["word_recall"], 0.5)
        self.assertAlmostEqual(metrics["word_f1"], 2 / 3)

    def test_non_ocr_tasks_do_not_receive_ocr_scores(self):
        pipeline_results = [{
            "image": "zebra.jpg",
            "task_type": "EXISTENCE",
            "question": "Is there a zebra?",
            "status": "SUCCESS",
            "answer": "Yes",
            "task_results": [{
                "semantic_type": "existence",
                "answer": "Yes"
            }]
        }]
        baseline_results = [{
            "image": "zebra.jpg",
            "status": "SUCCESS",
            "answer": "Yes"
        }]
        summary, results = self.run_batch(
            pipeline_results,
            baseline_results
        )
        self.assertEqual(summary["agreement_accuracy_percent"], 100.0)
        self.assertEqual(summary["evaluated_images"], 1)
        self.assertEqual(summary["ocr_metrics"]["evaluated_images"], 0)
        self.assertEqual(results[0]["agreement"], 1)
        self.assertIsNone(results[0]["ocr_metrics"])


if __name__ == "__main__":
    unittest.main()
