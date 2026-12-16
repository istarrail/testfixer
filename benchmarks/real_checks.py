"""Allow-listed semantic checks for the verified BugsInPy tasks.

This module is deliberately keyed by task id; it never evaluates a command from
the manifest. It is run with the checkout as cwd and its source on PYTHONPATH.
"""
from __future__ import annotations

import json
import sys

if __package__:
    from .black_checks import BLACK_CASES
    from .holdout_checks import HOLDOUT_CASES
    from .generalization_checks import GENERALIZATION_CASES
    from .cross_repo_checks import CASES
else:
    from black_checks import BLACK_CASES
    from holdout_checks import HOLDOUT_CASES
    from generalization_checks import GENERALIZATION_CASES
    from cross_repo_checks import CASES

if __package__:
    from .youtube_utility_checks import registered_cases
else:
    from youtube_utility_checks import registered_cases

CASES = {**CASES, **BLACK_CASES, **HOLDOUT_CASES, **GENERALIZATION_CASES, **registered_cases()}

TASK_IDS = {
    "real-youtube-dl-1-match-str-bool",
    "real-youtube-dl-10-js-to-json",
    "real-youtube-dl-11-str-to-int",
    "real-youtube-dl-12-format-negation",
    "real-youtube-dl-13-urljoin-scheme",
} | set(CASES)

def validate_task_id(task_id: str) -> None:
    if task_id not in TASK_IDS:
        raise ValueError(f"No allow-listed semantic check for {task_id}")


def format_selection(spec):
    from youtube_dl import YoutubeDL

    class YDL(YoutubeDL):
        def __init__(self):
            super(YDL, self).__init__({"format": spec, "quiet": True})
            self.selected = []

        def process_info(self, info):
            self.selected.append(info["format_id"])

    ydl = YDL()
    ydl.process_ie_result({
        "id": "testid", "title": "test", "extractor": "test", "extractor_key": "test",
        "formats": [
            {"format_id": "abc-cba", "ext": "mp4", "url": "http://localhost/a"},
            {"format_id": "zxc-cxz", "ext": "webm", "url": "http://localhost/b"},
        ],
    })
    return ydl.selected


def check(task_id: str) -> None:
    validate_task_id(task_id)
    if task_id in CASES:
        CASES[task_id][0]()
    elif task_id.endswith("-1-match-str-bool"):
        from youtube_dl.utils import match_str
        assert not match_str("is_live", {"is_live": False})
    elif task_id.endswith("-10-js-to-json"):
        from youtube_dl.utils import js_to_json
        source = '"Sandia\\u0027s"'
        assert json.loads(js_to_json(source)) == json.loads(source)
    elif task_id.endswith("-11-str-to-int"):
        from youtube_dl.utils import str_to_int
        assert str_to_int(123) == 123
    elif task_id.endswith("-12-format-negation"):
        assert format_selection("[format_id!=abc-cba]") == ["zxc-cxz"]
    elif task_id.endswith("-13-urljoin-scheme"):
        from youtube_dl.utils import urljoin
        assert urljoin(None, "rtmp://foo.de") == "rtmp://foo.de"


if __name__ == "__main__":
    check(sys.argv[1])
