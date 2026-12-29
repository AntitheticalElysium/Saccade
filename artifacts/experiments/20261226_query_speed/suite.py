"""Run the original tests in an isolated process-local configuration."""

import sys, os, tempfile
from base import ARM, AS
from variants import install
import pytest
import test_asking

if __name__ == "__main__":
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    test_asking.A = AS
    with tempfile.TemporaryDirectory(dir="/tmp", prefix="qsuite_") as d, install(sys.argv[1]):
        rc = pytest.main(
            [
                "-q",
                "--tb=short",
                "-c",
                "/dev/null",
                "--rootdir",
                str(ARM),
                "--basetemp",
                str(d) + "/run",
                "-p",
                "no:cacheprovider",
                str(ARM / "test_asking.py"),
                str(ARM / "test_arm.py"),
                *sys.argv[2:],
            ]
        )
    raise SystemExit(rc)
