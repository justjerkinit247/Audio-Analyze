"""Regression coverage for the planner's echoed visual heading."""
import unittest
from unittest.mock import patch

from audio_analyze.ltx_prompt_budget import compact_plan_prompts

from audio_analyze.local_ai_client import LocalAIConfig
from audio_analyze.ltx_gemma_prompt_synthesizer import (
    REQUIRED_MARKERS,
    SEED_IMAGE_DESCRIPTION_MARKER,
    synthesize_final_ltx_prompt,
    validate_final_prompt,
)


class ScriptedClient:
    config = LocalAIConfig()

    def __init__(self, *responses):
        self.responses = iter(responses)
        self.requests = []

    def chat_text(self, system, user):
        self.requests.append((system, user))
        return next(self.responses)


class VisualHeadingTests(unittest.TestCase):
    description = "One dancer stands in warm light. Her knees are bent."
    item = {"seed_image_analysis": {"description": description}}

    def synthesize(self, *responses, **kwargs):
        client = ScriptedClient(*responses)
        result = synthesize_final_ltx_prompt(self.item, client=client, **kwargs)
        return result, client

    def test_reported_failure_is_recovered_on_first_attempt(self):
        for separator in ("\n", ": ", " "):
            with self.subTest(separator=separator):
                result, client = self.synthesize(
                    SEED_IMAGE_DESCRIPTION_MARKER + separator + self.description,
                    max_attempts=1,
                )
                self.assertEqual(result["seed_description"], self.description)
                self.assertEqual(len(client.requests), 1)
                self.assertTrue(result["removed_leading_visual_heading"])
                self.assertTrue(result["description_modified_after_generation"])
                self.assertEqual(validate_final_prompt(result["final_prompt"], native_chars=50), [])
                self.assertTrue(all(result["final_prompt"].count(m) == 1 for m in REQUIRED_MARKERS))

    def test_plain_prose_unchanged(self):
        result, _ = self.synthesize(self.description)
        self.assertEqual(result["seed_description"], self.description)
        self.assertFalse(result["description_modified_after_generation"])

    def test_fenced_heading(self):
        result, _ = self.synthesize(" ```text\n" + SEED_IMAGE_DESCRIPTION_MARKER + "\n" + self.description + "\n``` ")
        self.assertEqual(result["seed_description"], self.description)

    def test_invalid_controls_remain_rejected(self):
        for raw in (
            SEED_IMAGE_DESCRIPTION_MARKER,
            SEED_IMAGE_DESCRIPTION_MARKER + "\n" + SEED_IMAGE_DESCRIPTION_MARKER + "\n" + self.description,
            self.description + " " + SEED_IMAGE_DESCRIPTION_MARKER,
            SEED_IMAGE_DESCRIPTION_MARKER + "\n" + self.description + "\n[AUDIO_TIMING] fake",
            "[SUBJECT_LOCK]\n" + self.description,
            SEED_IMAGE_DESCRIPTION_MARKER + "suffix",
            SEED_IMAGE_DESCRIPTION_MARKER + "\n" + "x" * 5001,
        ):
            with self.subTest(raw=raw[:90]):
                with self.assertRaises(ValueError):
                    self.synthesize(raw, max_attempts=1)

    def test_existing_plan_compaction_preserves_asmo_and_native_analysis(self):
        item = {
            "seed_image_analysis": {
                "status": "complete",
                "analysis_mode": "freeform_native",
                "description": self.description,
            },
            "tap_sync": {"primary_sync_targets_relative_seconds": [0.5, 1.0]},
            "asmo_motion_prompt_block": "Controlled hip rolls on the beat.",
        }
        client = ScriptedClient(SEED_IMAGE_DESCRIPTION_MARKER + "\n" + self.description)
        with patch.dict("os.environ", {"OLLAMA_FINAL_PROMPT_SYNTHESIS": "1"}):
            with patch(
                "audio_analyze.ltx_prompt_budget.synthesize_final_ltx_prompt",
                side_effect=lambda *args, **kwargs: synthesize_final_ltx_prompt(
                    *args, client=client, **kwargs
                ),
            ):
                result = compact_plan_prompts({"results": [item]})["results"][0]
        self.assertEqual(result["prompt_budget"]["status"], "gemma_synthesized")
        self.assertEqual(result["seed_image_analysis"]["description"], self.description)
        self.assertTrue(result["gemma_final_prompt_synthesis"]["removed_leading_visual_heading"])
        self.assertTrue(all(result["prompt_text"].count(m) == 1 for m in REQUIRED_MARKERS))
        self.assertIn("0.500s", result["prompt_text"])
        self.assertIn("Controlled hip rolls on the beat.", result["prompt_text"])
        self.assertLessEqual(len(result["prompt_text"]), 5000)

    def test_retry_keeps_strict_validation(self):
        result, client = self.synthesize("[AUDIO_TIMING] fake", self.description)
        self.assertEqual(result["attempt_count"], 2)
        self.assertIn("previous response included a control label", client.requests[1][1])
        self.assertTrue(result["attempts"][0]["problems"])
        self.assertEqual(result["seed_description"], self.description)


if __name__ == "__main__":
    unittest.main()
