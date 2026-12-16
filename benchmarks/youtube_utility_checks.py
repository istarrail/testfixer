"""Local behavior checks for historical youtube-dl utilities."""
import json
import unittest

class UtilityContracts(unittest.TestCase):
    def test_entity(self):
        from youtube_dl import utils
        self.assertEqual(utils.unescapeHTML("&amp;"), "&")

    def test_number(self):
        from youtube_dl import utils
        self.assertEqual(utils.str_to_int("42"), 42)

    def test_date(self):
        from youtube_dl import utils
        self.assertEqual(utils.unified_strdate("1968-12-10"), "19681210")


def equal(symbol, arguments, expected, *, parse_json=False):
    def check():
        from youtube_dl import utils
        actual = getattr(utils, symbol)(*arguments)
        if parse_json:
            actual = json.loads(actual)
        assert actual == expected, repr(actual)
    return check


CASES = {
    3: ("unescapeHTML", ("&a&quot;",), '&a"'),
    5: ("unified_timestamp", ("May 16, 2016 11:15 PM",), 1463440500),
    6: ("parse_dfxp_time_expr", ("",), None),
    15: ("js_to_json", ("{42:4.2e1}",), {"42": 42.0}, True),
    17: ("cli_bool_option", ({}, "--check-certificate", "nocheckcertificate", "false", "true", "="), []),
    20: ("get_element_by_attribute", ("itemprop", "author", '<div itemprop="author" itemscope>foo</div>'), "foo"),
    21: ("urljoin", (b"http://foo.de/", b"/a/b/c.txt"), "http://foo.de/a/b/c.txt"),
    23: ("js_to_json", ("{0: // comment\n1}",), {"0": 1}, True),
    25: ("js_to_json", ('{"duration": "00:01:07"}',), {"duration": "00:01:07"}, True),
    26: ("js_to_json", ('{"foo":101}',), {"foo": 101}, True),
    27: ("parse_dfxp_time_expr", ("00:00:01:100",), 1.1),
    28: ("unescapeHTML", ("&#2013266066;",), "&#2013266066;"),
    29: ("unified_strdate", ("UNKNOWN DATE FORMAT",), None),
    31: ("parse_duration", ("2.5 hours",), 9000),
    32: ("strip_jsonp", ('parseMetadata({"STATUS":"OK"})\n\n\n//epc',), {"STATUS": "OK"}, True),
    33: ("parse_iso8601", ("2014-03-23T22:04:26.1234Z",), 1395612266),
    34: ("js_to_json", ("{'clip':{'provider':'pseudo'}}",), {"clip": {"provider": "pseudo"}}, True),
    35: ("unified_strdate", ("28/01/2014 21:00:00 +0100",), "20140128"),
    37: ("uppercase_escape", (r"\U0001d550",), "\U0001d550"),
    40: ("struct_unpack", ("!B", b"\x00"), (0,)),
    43: ("url_basename", ("http://media.w3.org/2010/05/sintel/trailer.mp4",), "trailer.mp4"),
}


def registered_cases():
    return {
        f"real-youtube-dl-{number}-utility": (equal(*case[:3], parse_json=len(case) == 4), UtilityContracts)
        for number, case in CASES.items()
    }
