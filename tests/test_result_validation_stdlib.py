"""CI checks for the artifact validator that require no research dependencies."""

from pathlib import Path
from unittest import TestCase

from scripts.validate_results import ROOT, build_summary, render_markdown


class PublicResultValidationTests(TestCase):
    def test_expected_saved_counts(self) -> None:
        summary = build_summary(Path(ROOT))
        claims = {claim["id"]: claim for claim in summary["claims"]}
        lens = claims["released_intermediate_recovery"]
        paper_swap = claims["paper_style_coordinate_swap"]
        steering = claims["projection_based_preference_steering"]
        self.assertEqual(
            [suite["jacobian_lens"]["1"]["hits"] for suite in lens["suites"]],
            [22, 77, 289, 97, 17, 94],
        )
        self.assertEqual(
            [suite["logit_lens"]["1"]["hits"] for suite in lens["suites"]],
            [0, 35, 115, 23, 4, 5],
        )
        self.assertEqual(
            [
                variant["target_top1"]["successes"]
                for variant in paper_swap["variants"]
            ],
            [1, 0],
        )
        self.assertEqual(
            [
                variant["loaded_target_top1"]["successes"]
                for variant in paper_swap["variants"]
            ],
            [0, 0],
        )
        self.assertEqual(steering["eligible_items"], 73)
        self.assertEqual(
            [condition["successes"] for condition in steering["conditions"]],
            [61, 22, 10, 6],
        )

    def test_rendering_discloses_missingness_and_status(self) -> None:
        block = render_markdown(build_summary(Path(ROOT)))
        self.assertIn("94/103; 84/93 items", block)
        self.assertIn("104/110", block)
        self.assertIn("low effect in this adaptation", block)
        self.assertIn("not a reproduction", block)
