"""The numbers in the README and the report match the result files."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from check_numbers import check  # noqa: E402


def test_texts_match_results():
    assert check() == []
