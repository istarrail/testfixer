"""Offline regression contracts shared by the five youtube-dl benchmark tasks."""
import json
import socket
import sys
import unittest
from unittest.mock import patch

from real_checks import CASES, format_selection, validate_task_id


class UtilityContracts(unittest.TestCase):
    def test_metadata_string_filter(self):
        from youtube_dl.utils import match_str
        self.assertTrue(match_str("title = example", {"title": "example"}))
        self.assertFalse(match_str("title = other", {"title": "example"}))

    def test_metadata_number_filter(self):
        from youtube_dl.utils import match_str
        self.assertTrue(match_str("duration >= 10", {"duration": 10}))
        self.assertFalse(match_str("duration >= 10", {"duration": 9}))

    def test_metadata_presence(self):
        from youtube_dl.utils import match_str
        self.assertTrue(match_str("title", {"title": ""}))
        self.assertFalse(match_str("title", {}))
        self.assertTrue(match_str("!title", {}))

    def test_numeric_grouping(self):
        from youtube_dl.utils import str_to_int
        self.assertEqual(str_to_int("123,456"), 123456)
        self.assertEqual(str_to_int("123.456"), 123456)
        self.assertEqual(str_to_int("123+456"), 123456)

    def test_numeric_null(self):
        from youtube_dl.utils import str_to_int
        self.assertIsNone(str_to_int(None))

    def test_numeric_sign(self):
        from youtube_dl.utils import str_to_int
        self.assertEqual(str_to_int("-42"), -42)

    def test_js_object_literal(self):
        from youtube_dl.utils import js_to_json
        self.assertEqual(json.loads(js_to_json("{name: 'example', id: 7}")), {"name": "example", "id": 7})

    def test_js_boolean_and_null(self):
        from youtube_dl.utils import js_to_json
        self.assertEqual(json.loads(js_to_json("[true, false, null]")), [True, False, None])

    def test_js_quoted_comment_marker(self):
        from youtube_dl.utils import js_to_json
        self.assertEqual(json.loads(js_to_json("'https://example.invalid/path'")), "https://example.invalid/path")

    def test_relative_url(self):
        from youtube_dl.utils import urljoin
        self.assertEqual(urljoin("https://example.invalid/a/b", "../c"), "https://example.invalid/c")

    def test_absolute_http_url(self):
        from youtube_dl.utils import urljoin
        self.assertEqual(urljoin(None, "http://example.invalid/a"), "http://example.invalid/a")

    def test_protocol_relative_url(self):
        from youtube_dl.utils import urljoin
        self.assertEqual(urljoin("https://example.invalid/a", "//other.invalid/b"), "//other.invalid/b")

    def test_empty_url(self):
        from youtube_dl.utils import urljoin
        self.assertIsNone(urljoin("https://example.invalid/a", ""))

    def test_format_equality(self):
        self.assertEqual(format_selection("[format_id=abc-cba]"), ["abc-cba"])

    def test_format_extension(self):
        self.assertEqual(format_selection("[ext=webm]"), ["zxc-cxz"])

    def test_format_best(self):
        self.assertEqual(len(format_selection("best")), 1)


class JsonResult(unittest.TestResult):
    def __init__(self):
        super().__init__()
        self.passed = []

    def addSuccess(self, test):
        super().addSuccess(test)
        self.passed.append(test.id())


def offline(*args, **kwargs):
    raise RuntimeError("Network access is disabled during offline regression tests")


def main():
    task_id = sys.argv[1]
    validate_task_id(task_id)
    loader = unittest.defaultTestLoader
    contracts = CASES[task_id][1] if task_id in CASES else UtilityContracts
    cases = loader.getTestCaseNames(contracts)
    if task_id == "real-youtube-dl-10-js-to-json":
        # This revision predates urljoin and string equality format filters.
        unavailable = {"test_absolute_http_url", "test_empty_url", "test_protocol_relative_url",
                       "test_relative_url", "test_format_equality"}
        cases = [name for name in cases if name not in unavailable]
    result = JsonResult()
    with patch.object(socket.socket, "connect", offline), patch.object(socket.socket, "connect_ex", offline), patch.object(socket, "getaddrinfo", offline):
        unittest.TestSuite(contracts(name) for name in cases).run(result)
    def ids(entries):
        return [case.id() for case, _ in entries]
    print(json.dumps({
        "executed": result.testsRun,
        "passed_tests": sorted(result.passed),
        "failed_tests": ids(result.failures),
        "error_tests": ids(result.errors),
        "skipped_tests": ids(result.skipped),
        "details": dict((case.id(), detail) for case, detail in result.failures + result.errors),
    }))
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    sys.exit(main())
