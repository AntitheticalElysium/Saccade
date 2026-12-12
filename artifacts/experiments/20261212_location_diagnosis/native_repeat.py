"""Repeat the archived endpoints through the original evaluator in the current environment."""
from unittest.mock import patch
from .crossed import OUT,PARENT,E
def run(mode,seed,drift):
    root=OUT/f'native-{mode}-{seed}-{int(drift)}';root.mkdir(exist_ok=True)
    (root/'panels.json').write_text((PARENT/'panels.json').read_text())
    original=E.model_for
    def model(*args):
        with patch.object(E,'OUT',PARENT):return original(*args)
    with patch.object(E,'OUT',root),patch.object(E,'model_for',model):
        E.evaluate(mode,seed,'replicate',drift)
if __name__=='__main__':
    import sys
    run(sys.argv[1],int(sys.argv[2]),bool(int(sys.argv[3])))
