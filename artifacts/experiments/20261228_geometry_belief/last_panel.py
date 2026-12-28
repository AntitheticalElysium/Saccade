"""Separate image-return labels for the two additional sensor checks only."""
from unittest.mock import patch
import transfer_panel as T
if __name__=='__main__':
    with patch.object(T,"GROUP",(136,137)):
        T.run()
