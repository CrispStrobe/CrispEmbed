#!/usr/bin/env python3
"""check_registry_licenses.py without a network: what it reads from the registry, and
that it fails on what it is there to find."""
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_registry_licenses as check  # noqa: E402

REGISTRY = check.REPO / "examples/cli/model_mgr.cpp"
LICENSES = check.parse_registry_licenses(REGISTRY)
GATED = check.parse_gated_tags(REGISTRY)


def row(**fields):
    base = dict(name="x", declared="", rehost_lic="mit", rehost_status="OK", upstream_lic="",
                upstream_status="", gated=False, later_lic="", later_reviewed="", registry_lic="mit")
    base.update(fields)
    base["class"] = check.classify(base["upstream_lic"] or base["declared"])
    return base


class Registry(unittest.TestCase):
    def test_every_entry_has_a_known_licence(self):
        names = {name for name, _, _ in check.parse_cpp_registry(REGISTRY)}
        self.assertEqual(names - set(LICENSES), set())
        odd = {n: tag for n, tag in LICENSES.items()
               if check.classify(tag) != "PERMISSIVE" and not check.is_gated(tag, GATED)}
        self.assertEqual(odd, {})

    def test_surya_asks_for_consent(self):
        self.assertTrue(check.is_gated(LICENSES["surya-det"], GATED))

    def test_weights_from_crohme_ask_for_consent(self):
        for name in ("hmer-hw", "bttr-hw", "posformer-crohme"):
            self.assertTrue(check.is_gated(LICENSES[name], GATED), name)


class ExitCode(unittest.TestCase):
    def test_agreement_passes(self):
        self.assertEqual(check._exit_code([row(), row(upstream_lic="mit")]), 0)

    def test_restricted_card_and_no_consent_fails(self):
        restricted = row(rehost_lic="cc-by-nc-sa-3.0")
        self.assertEqual(check._exit_code([restricted]), 1)
        self.assertEqual(check._exit_code([dict(restricted, gated=True)]), 0)

    def test_later_licence_must_be_reviewed(self):
        changed = row(declared="mit", upstream_lic="mit", later_lic="new-1.0")
        self.assertEqual(check._exit_code([changed]), 1)
        self.assertEqual(check._exit_code([dict(changed, later_reviewed="new-1.0")]), 0)

    def test_a_run_that_saw_too_little_fails(self):
        unseen = row(rehost_lic="", rehost_status="HTTP_429")
        self.assertEqual(check._exit_code([row()] * 99 + [unseen]), 0)
        self.assertEqual(check._exit_code([row()] * 90 + [unseen] * 10), 1)


class Requests(unittest.TestCase):
    def test_only_passing_failures_are_repeated(self):
        for status, again in (("HTTP_429", True), ("HTTP_503", True), ("ERROR_ReadTimeout", True),
                              ("ERROR_HFValidationError", False), ("NOT_FOUND", False), ("OK", False)):
            self.assertEqual(check.is_transient(status), again, status)

    def test_one_question_per_repository_and_again_after_a_refusal(self):
        answers = [("", "HTTP_429"), ("mit", "OK")]
        with mock.patch.object(check, "_ask_hf_license", side_effect=answers) as ask, \
                mock.patch.object(check.time, "sleep"), \
                mock.patch.dict(check._answers, clear=True):
            self.assertEqual(check.fetch_hf_license(None, "a/b"), ("mit", "OK"))
            self.assertEqual(check.fetch_hf_license(None, "a/b"), ("mit", "OK"))
        self.assertEqual(ask.call_count, 2)


if __name__ == "__main__":
    unittest.main()
