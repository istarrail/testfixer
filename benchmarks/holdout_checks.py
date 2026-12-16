"""Behavior-only targets for the repository holdout."""
from pathlib import Path
import datetime
import tempfile
import unittest
from unittest.mock import patch


def clock_moves_backwards():
    from tornado.ioloop import PeriodicCallback
    timer = PeriodicCallback(lambda: None, 10000)
    now = timer._next_timeout = 1000
    scheduled = []
    for elapsed in (-2, -1, -3, -2, 0):
        timer._update_next(now)
        scheduled.append(timer._next_timeout)
        now = timer._next_timeout + elapsed
    assert scheduled == [1010, 1020, 1030, 1040, 1050]


def url_without_parameters():
    from tornado.httputil import url_concat
    url = "https://example.invalid/path?r=1&t=2"
    assert url_concat(url, None) == url


def force_current_loop():
    from tornado.ioloop import IOLoop
    IOLoop.clear_current()
    loop = IOLoop(make_current=True)
    try:
        assert IOLoop.current() is loop
        with unittest.TestCase().assertRaises(RuntimeError):
            IOLoop(make_current=True)
        assert IOLoop.current() is loop
    finally:
        loop.close()


def temporary_wait_iterator():
    from tornado import gen
    from tornado.ioloop import IOLoop

    @gen.coroutine
    def exercise():
        yield gen.with_timeout(datetime.timedelta(seconds=1), gen.WaitIterator(gen.sleep(0)).next())

    loop = IOLoop()
    try:
        loop.run_sync(exercise, timeout=2)
    finally:
        loop.close()


class TornadoContracts(unittest.TestCase):
    def test_url_query(self):
        from tornado.httputil import url_concat
        self.assertEqual(url_concat("https://example.invalid/", {"x": "a b"}),
                         "https://example.invalid/?x=a+b")

    def test_header_lookup(self):
        from tornado.httputil import HTTPHeaders
        headers = HTTPHeaders({"Content-Type": "text/plain"})
        self.assertEqual(headers["content-type"], "text/plain")

    def test_resolve_completed_future(self):
        from tornado import gen
        from tornado.ioloop import IOLoop

        loop = IOLoop()
        try:
            self.assertIsNone(loop.run_sync(lambda: gen.sleep(0), timeout=2))
        finally:
            loop.close()


def closed_event_loops():
    from tornado.ioloop import IOLoop
    from tornado.platform.asyncio import AsyncIOLoop

    for _ in range(4):
        loop = AsyncIOLoop()
        native_loop = loop.asyncio_loop
        loop.close()
        assert native_loop not in IOLoop._ioloop_for_asyncio


def await_executor_result():
    from tornado.ioloop import IOLoop

    loop = IOLoop()

    async def calculate():
        return await loop.run_in_executor(None, pow, 2, 4)

    try:
        assert loop.run_sync(calculate, timeout=2) == 16
    finally:
        loop.close()


def utf8_context():
    from cookiecutter.generate import generate_context
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "context.json"
        path.write_text('{"name": "éèà"}', encoding="utf-8")
        # Reproduce a non-UTF-8 platform default while keeping explicit encodings.
        def platform_open(file, *args, **kwargs):
            if len(args) < 3:
                kwargs.setdefault("encoding", "ascii")
            return open(file, *args, **kwargs)
        with patch("cookiecutter.generate.open", side_effect=platform_open, create=True):
            assert generate_context(str(path))["context"]["name"] == "éèà"


def multiple_hooks():
    from cookiecutter.hooks import find_hook
    with tempfile.TemporaryDirectory() as directory:
        names = ["pre_gen_project.py", "pre_gen_project.sh"]
        for name in names:
            (Path(directory) / name).touch()
        found = find_hook("pre_gen_project", directory)
        assert isinstance(found, list)
        assert sorted(Path(file).name for file in found) == sorted(names)


class CookiecutterContracts(unittest.TestCase):
    def test_ascii_context(self):
        from cookiecutter.generate import generate_context
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "context.json"
            path.write_text('{"name": "example"}', encoding="ascii")
            self.assertEqual(generate_context(str(path))["context"]["name"], "example")

    def test_absent_hook(self):
        from cookiecutter.hooks import find_hook
        with tempfile.TemporaryDirectory() as directory:
            self.assertIsNone(find_hook("pre_gen_project", directory))

    def test_hook_suffix(self):
        from cookiecutter.hooks import valid_hook
        self.assertTrue(valid_hook("pre_gen_project.py", "pre_gen_project"))
        self.assertFalse(valid_hook("post_gen_project.py", "pre_gen_project"))


def choice_prompt_once():
    from click.testing import CliRunner
    import click
    from cookiecutter.prompt import read_user_choice

    @click.command()
    def choose():
        click.echo(read_user_choice("color", ["red", "blue"]))

    result = CliRunner().invoke(choose, input="2\n")
    assert result.exit_code == 0, result.exception
    assert result.output.rstrip().endswith("blue"), result.output
    assert "[1|2]" not in result.output, result.output


def failed_hook():
    from cookiecutter import hooks

    with tempfile.TemporaryDirectory() as directory:
        script = Path(directory) / "hook.py"
        script.write_text("import sys\nsys.exit(1)\n", encoding="utf-8")
        try:
            hooks.run_script(str(script), directory)
        except Exception as exc:
            assert type(exc).__name__ == "FailedHookException", repr(exc)
            assert "1" in str(exc), str(exc)
        else:
            raise AssertionError("A nonzero exit must raise a hook failure")


class LegacyCookiecutterContracts(unittest.TestCase):
    def test_successful_script(self):
        from cookiecutter import hooks

        with tempfile.TemporaryDirectory() as directory:
            script = Path(directory) / "hook.py"
            script.write_text("with open('done.txt', 'w') as stream:\n    stream.write('done')\n",
                              encoding="utf-8")
            hooks.run_script(str(script), directory)
            self.assertEqual((Path(directory) / "done.txt").read_text(), "done")

    def test_context_without_hook(self):
        from cookiecutter import hooks

        with tempfile.TemporaryDirectory() as directory:
            with patch.object(hooks, "find_hooks", return_value={}):
                hooks.run_hook("pre_gen_project", directory, {})


HOLDOUT_CASES = {
    "holdout-tornado-05": (clock_moves_backwards, TornadoContracts),
    "holdout-tornado-09": (url_without_parameters, TornadoContracts),
    "holdout-tornado-14": (force_current_loop, TornadoContracts),
    "holdout-tornado-16": (temporary_wait_iterator, TornadoContracts),
    "holdout-cookiecutter-01": (utf8_context, CookiecutterContracts),
    "holdout-cookiecutter-02": (multiple_hooks, CookiecutterContracts),
    "holdout-tornado-06": (closed_event_loops, TornadoContracts),
    "holdout-tornado-07": (await_executor_result, TornadoContracts),
    "holdout-cookiecutter-03": (choice_prompt_once, CookiecutterContracts),
    "holdout-cookiecutter-04": (failed_hook, LegacyCookiecutterContracts),
}
