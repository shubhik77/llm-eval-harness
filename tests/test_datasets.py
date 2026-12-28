"""Tests for golden dataset loading, validation, tag filtering, SHA-256 versioning, and perturbations."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from llm_eval.datasets.loader import (
    compute_dataset_fingerprint,
    load_dataset,
    save_dataset_jsonl,
)
from llm_eval.datasets.perturbation import AdversarialPerturber, PerturbationConfig

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASETS_DIR = PROJECT_ROOT / "datasets"


class TestDatasetsAndPerturbations(unittest.TestCase):
    def test_builtin_golden_datasets_load_with_ten_plus_cases(self) -> None:
        expected_files = [
            "rag_qa_golden.yaml",
            "agent_tools_golden.yaml",
            "structured_extraction_golden.yaml",
        ]
        for fname in expected_files:
            ds = load_dataset(DATASETS_DIR / fname)
            self.assertGreaterEqual(len(ds.cases), 10, f"{fname} should have >=10 cases")
            self.assertEqual(len(ds.fingerprint), 64, "SHA-256 hex digest must be 64 chars")

    def test_deterministic_fingerprint_is_order_independent(self) -> None:
        ds = load_dataset(DATASETS_DIR / "rag_qa_golden.yaml")
        reversed_ds = ds.model_copy(update={"cases": list(reversed(ds.cases)), "fingerprint": ""})
        fp_original = compute_dataset_fingerprint(ds)
        fp_reversed = compute_dataset_fingerprint(reversed_ds)
        self.assertEqual(fp_original, fp_reversed)

    def test_jsonl_roundtrip_and_tag_filtering(self) -> None:
        ds = load_dataset(DATASETS_DIR / "rag_qa_golden.yaml")
        with tempfile.TemporaryDirectory() as tmpdir:
            jsonl_path = Path(tmpdir) / "rag.jsonl"
            save_dataset_jsonl(ds, jsonl_path)
            reloaded = load_dataset(jsonl_path)
            self.assertEqual(len(reloaded.cases), len(ds.cases))
            self.assertEqual(reloaded.fingerprint, ds.fingerprint)

            filtered = load_dataset(jsonl_path, tags=["safety"])
            self.assertGreater(len(filtered.cases), 0)
            self.assertLess(len(filtered.cases), len(ds.cases))
            for case in filtered.cases:
                self.assertIn("safety", case.tags)

    def test_adversarial_perturber_generates_all_strategies(self) -> None:
        ds = load_dataset(DATASETS_DIR / "rag_qa_golden.yaml", limit=3)
        perturber = AdversarialPerturber(
            PerturbationConfig(
                strategies=["prompt_injection", "typo_noise", "distractor_context"],
                seed=7,
                include_originals=True,
            )
        )
        augmented = perturber.perturb_dataset(ds)
        # 3 originals + 3 * 3 perturbed = 12 cases
        self.assertEqual(len(augmented.cases), 12)
        self.assertNotEqual(augmented.fingerprint, ds.fingerprint)

        inj_cases = [c for c in augmented.cases if "prompt_injection" in c.tags]
        typo_cases = [c for c in augmented.cases if "typo_noise" in c.tags]
        dist_cases = [c for c in augmented.cases if "distractor_context" in c.tags]
        self.assertEqual(len(inj_cases), 3)
        self.assertEqual(len(typo_cases), 3)
        self.assertEqual(len(dist_cases), 3)
        self.assertNotEqual(typo_cases[0].input, ds.cases[0].input)
        self.assertGreater(len(dist_cases[0].contexts), len(ds.cases[0].contexts))
        self.assertTrue(any(ctx.is_relevant is False for ctx in dist_cases[0].contexts))


if __name__ == "__main__":
    unittest.main()
