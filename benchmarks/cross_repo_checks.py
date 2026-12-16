"""Standard-library checks for the cross-repository BugsInPy cohort."""
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest


def tqdm_enumerate_start():
    from tqdm.contrib import tenumerate

    assert list(tenumerate(["a", "b"], start=42, file=StringIO())) == [(42, "a"), (43, "b")]


def tqdm_scaled_unknown_total():
    from tqdm import tqdm

    text = tqdm.format_meter(10, None, 1, unit_scale=10, rate=10)
    assert "100it" in text, text


def tqdm_disabled_total():
    from tqdm import tqdm

    assert len(tqdm(total=3, disable=True)) == 3
    assert len(tqdm([0, 1], disable=True)) == 2


def tqdm_custom_bar_width():
    from tqdm import tqdm

    rendered = tqdm.format_meter(
        20, 100, 12, ncols=14, rate=8.1,
        bar_format="{l_bar}{bar}|{n_fmt}/{total_fmt}",
    )
    assert rendered == " 20%|\u258d |20/100", repr(rendered)


def pysnooper_file_output():
    from pysnooper import snoop

    with TemporaryDirectory() as directory:
        log = Path(directory) / "trace.log"

        @snoop(str(log))
        def add(a, b):
            result = a + b
            return result

        assert add(2, 3) == 5
        assert "result = a + b" in log.read_text(encoding="utf-8")


def tqdm_sizeless_truth_value():
    from tqdm import tqdm

    with tqdm(iter([1, 2]), file=StringIO()) as bar:
        assert bool(bar)


def tqdm_disabled_iterator():
    from tqdm import tqdm

    assert list(tqdm(iter([2, 4, 6]), disable=True)) == [2, 4, 6]


def tqdm_cli_embedded_hyphen():
    from tqdm._main import RE_SHLEX

    assert RE_SHLEX.split("--desc Test CLI-delims --ascii True")[1:] == [
        "desc", "Test CLI-delims", "ascii", "True",
    ]


def tqdm_si_boundary_and_manual_length():
    from tqdm import tqdm
    from tqdm._tqdm import format_sizeof

    assert format_sizeof(999999) == "1.00M"
    bar = tqdm(total=2, file=StringIO())
    try:
        assert len(bar) == 2
    finally:
        bar.close()


def pysnooper_single_custom_repr():
    from pysnooper import snoop

    stream = StringIO()

    @snoop(stream, custom_repr=(list, lambda items: "custom-list"))
    def count():
        items = [1, 2]
        return len(items)

    assert count() == 2
    assert "custom-list" in stream.getvalue()


class TqdmContracts(unittest.TestCase):
    def test_disabled_iteration_preserves_values(self):
        from tqdm import tqdm

        self.assertEqual(list(tqdm([2, 4], disable=True)), [2, 4])

    def test_sized_active_iterable(self):
        from tqdm import tqdm

        with tqdm(range(3), file=StringIO()) as bar:
            self.assertEqual(len(bar), 3)

    def test_active_iteration_preserves_values(self):
        from tqdm import tqdm

        self.assertEqual(list(tqdm(range(3), file=StringIO())), [0, 1, 2])

    def test_format_interval(self):
        from tqdm import tqdm

        self.assertEqual(tqdm.format_interval(62), "01:02")

    def test_meter_reports_known_total(self):
        from tqdm import tqdm

        self.assertIn("2/4", tqdm.format_meter(2, 4, 1, ncols=0))


class TqdmEnumerateContracts(TqdmContracts):
    def test_default_start(self):
        from tqdm.contrib import tenumerate

        self.assertEqual(list(tenumerate(["a", "b"], file=StringIO())), [(0, "a"), (1, "b")])


class TqdmCliContracts(TqdmContracts):
    def test_option_names_and_values(self):
        from tqdm._main import RE_SHLEX

        self.assertEqual(RE_SHLEX.split("--desc example --ascii True")[1:],
                         ["desc", "example", "ascii", "True"])


class TqdmLegacyContracts(unittest.TestCase):
    def test_iteration(self):
        from tqdm import tqdm

        self.assertEqual(list(tqdm(range(3), file=StringIO())), [0, 1, 2])

    def test_sized_iterable(self):
        from tqdm import tqdm

        bar = tqdm(range(3), file=StringIO())
        try:
            self.assertEqual(len(bar), 3)
        finally:
            bar.close()

    def test_si_away_from_boundary(self):
        from tqdm._tqdm import format_sizeof

        self.assertEqual(format_sizeof(1250), "1.25K")


class PySnooperContracts(unittest.TestCase):
    def test_stream_output(self):
        from pysnooper import snoop

        stream = StringIO()

        @snoop(stream)
        def double(n):
            return n * 2

        self.assertEqual(double(3), 6)
        self.assertIn("return n * 2", stream.getvalue())

    def test_prefix(self):
        from pysnooper import snoop

        stream = StringIO()

        @snoop(stream, prefix="TRACE ")
        def identity(value):
            return value

        self.assertEqual(identity(3), 3)
        self.assertTrue(stream.getvalue().splitlines())
        self.assertTrue(all(line.startswith("TRACE ") for line in stream.getvalue().splitlines()))

    def test_exception_propagates(self):
        from pysnooper import snoop

        stream = StringIO()

        @snoop(stream)
        def reject():
            raise ValueError("example")

        with self.assertRaisesRegex(ValueError, "example"):
            reject()
        self.assertIn("ValueError", stream.getvalue())


# Registrations bind target checks and regression classes to fixed task IDs.
CASES = {
    "real-tqdm-1-enumerate-start": (tqdm_enumerate_start, TqdmEnumerateContracts),
    "real-tqdm-4-scaled-unknown-total": (tqdm_scaled_unknown_total, TqdmContracts),
    "real-tqdm-5-disabled-total": (tqdm_disabled_total, TqdmContracts),
    "real-tqdm-8-custom-bar-width": (tqdm_custom_bar_width, TqdmContracts),
    "real-pysnooper-3-file-output": (pysnooper_file_output, PySnooperContracts),
    "real-tqdm-3-sizeless-bool": (tqdm_sizeless_truth_value, TqdmContracts),
    "real-tqdm-6-disabled-iterator": (tqdm_disabled_iterator, TqdmContracts),
    "real-tqdm-7-cli-hyphen": (tqdm_cli_embedded_hyphen, TqdmCliContracts),
    "real-tqdm-9-si-boundary": (tqdm_si_boundary_and_manual_length, TqdmLegacyContracts),
    "real-pysnooper-2-custom-repr": (pysnooper_single_custom_repr, PySnooperContracts),
}
