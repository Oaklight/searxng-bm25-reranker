"""The package must import without SearXNG installed.

SearXNG is deliberately not a dependency; everything SearXNG-specific is
imported lazily at plugin-load time. This test guards that contract in a
fresh interpreter, independent of the stub conftest.py installs for the rest
of the suite.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


def test_package_imports_without_searx() -> None:
    import searxng_bm25_reranker

    src_root = Path(searxng_bm25_reranker.__file__).resolve().parent.parent
    env = {**os.environ, "PYTHONPATH": str(src_root)}
    code = (
        "import sys\n"
        "sys.modules['searx'] = None\n"
        "sys.modules['searx.plugins'] = None\n"
        "import searxng_bm25_reranker\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
