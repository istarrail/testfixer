"""Offline behavior checks for the Black BugsInPy tasks."""
from inspect import signature
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch


def load_black():
    cache = Path.cwd() / ".testfixer-runs" / "black-cache"
    with patch("appdirs.user_cache_dir", return_value=str(cache)):
        import black
    if Path(black.__file__).resolve() != Path.cwd() / "black.py":
        raise RuntimeError("Black must be imported from the benchmark checkout")
    return black


def assert_format(source, expected, *, python2=False):
    black = load_black()
    if python2:
        options = {"mode": black.FileMode(target_versions={black.TargetVersion.PY27})}
    elif "line_length" in signature(black.format_str).parameters:
        options = {"line_length": 88}
    else:
        options = {"mode": black.FileMode()}
    actual = black.format_str(source, **options)
    assert actual.strip() == expected.strip(), repr(actual)
    assert black.format_str(actual, **options) == actual


def beginning_backslash():
    source = "\\\n\n\n\n\n\nprint('hello, world')\n"
    assert_format(source, 'print("hello, world")\n')


def trailing_comma():
    assert_format("def f(a,):\n    ...\n", "def f(a):\n    ...\n")


def tuple_assignment():
    names = ("very_long_first_target_name", "very_long_second_target_name",
             "very_long_third_target_name", "very_long_fourth_target_name")
    source = ", ".join(names) + " = 1, 2, 3, 4\n"
    expected = "(\n" + "".join("    " + name + ",\n" for name in names) + ") = (1, 2, 3, 4)\n"
    assert_format(source, expected)


def import_comment():
    source = """from .config import (
    Any,
    Bool,
    ConfigType,
    ConfigTypeAttributes,
    Int,
    no_comma_here_yet
    #  and some comments,
    #  resolve_to_config_type,
    #  DEFAULT_TYPE_ATTRIBUTES,
)
"""
    assert_format(source, source.replace("    no_comma_here_yet\n", "    no_comma_here_yet,\n"))


def python2_print():
    source = "#!/usr/bin/env python2\nfrom __future__ import print_function\n\nprint('hello')\nprint(u'hello')\nprint(a, file=sys.stderr)\n"
    assert_format(source, source.replace("'hello'", '"hello"'), python2=True)


def tab_comment():
    assert_format("if 1:\n\tif 2:\n\t\tpass\n\t\t# comment\n\tpass\n",
                  "if 1:\n    if 2:\n        pass\n        # comment\n    pass\n")


def async_generator():
    source = "def values():\n    return (x async for x in stream)\n"
    assert_format(source, source)


def future_alias():
    black = load_black()
    node = black.lib2to3_parse("from __future__ import unicode_literals as alias")
    assert black.get_future_imports(node) == {"unicode_literals"}


def empty_file():
    black = load_black()
    assert black.format_str("", line_length=88) == ""


def line_endings():
    black = load_black()
    with TemporaryDirectory() as directory:
        target = Path(directory) / "test.py"
        for newline in (b"\n", b"\r\n"):
            target.write_bytes(newline.join([b"def f(  ):", b"    pass", b""]))
            black.format_file_in_place(target, line_length=88, fast=True, write_back=black.WriteBack.YES)
            assert target.read_bytes() == newline.join([b"def f():", b"    pass", b""])


def decorator_comment():
    source = "@property\n# TODO: X\n@property\n# TODO: Y\n@property\ndef foo():\n    pass\n"
    assert_format(source, source)


def utf8_dump():
    black = load_black()
    with patch("locale.getpreferredencoding", return_value="ascii"):
        target = Path(black.dump_to_file("中文"))
    try:
        assert "中文" in target.read_text(encoding="utf-8")
    finally:
        target.unlink()

class BlackContracts(TestCase):
    def test_assignment(self):
        assert_format("answer=42\n", "answer = 42\n")

    def test_collection(self):
        assert_format("items=[1,2,3]\n", "items = [1, 2, 3]\n")

    def test_inline_comment(self):
        assert_format("value=1 # keep this\n", "value = 1  # keep this\n")

    def test_single_line_import(self):
        assert_format("from os import path\n", "from os import path\n")


BLACK_CASES = {
    "real-black-4-leading-backslash": (beginning_backslash, BlackContracts),
    "real-black-5-single-argument-comma": (trailing_comma, BlackContracts),
    "real-black-7-tuple-assignment": (tuple_assignment, BlackContracts),
    "real-black-8-import-comment": (import_comment, BlackContracts),
    "real-black-9-python2-print": (python2_print, BlackContracts),
    "real-black-10-tab-comment": (tab_comment, BlackContracts),
    "real-black-13-async-generator": (async_generator, BlackContracts),
    "real-black-14-future-alias": (future_alias, BlackContracts),
    "real-black-17-empty-file": (empty_file, BlackContracts),
    "real-black-18-line-endings": (line_endings, BlackContracts),
    "real-black-19-decorator-comment": (decorator_comment, BlackContracts),
    "real-black-21-utf8-dump": (utf8_dump, BlackContracts),
}
