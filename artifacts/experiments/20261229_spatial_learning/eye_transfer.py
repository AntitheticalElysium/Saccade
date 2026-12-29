"""The same exact released eye. Recompute the entire eye history under each small observer."""

from base29 import GPU
from unittest.mock import patch
import sys
import small29 as L
import evaluate29 as E
import seeing29 as K


if __name__ == "__main__":
    assert GPU
    with patch.object(E, "opened", L.loaded):
        for key in sys.argv[1:]:
            K.run("historical.json", key, ["good", "poor", "clean"])
