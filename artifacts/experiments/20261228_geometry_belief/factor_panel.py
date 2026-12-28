"""Held camera cells for the exposure comparison. Same sampling, different recordings."""

from unittest.mock import patch
import transfer_panel as T

if __name__ == "__main__":
    with patch.object(T, "GROUP", (132, 133)):
        T.run()
