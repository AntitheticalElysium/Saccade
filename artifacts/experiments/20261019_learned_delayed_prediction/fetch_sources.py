"""Archive only the closest primary methodological precedents."""
import datetime
import hashlib
import json
from pathlib import Path
import subprocess
import requests

HERE=Path(__file__).resolve().parent
SOURCES={
 'psd2017':'https://proceedings.neurips.cc/paper/2017/file/61b4a64be663682e8cb037d9719ad8cd-Paper.pdf',
 'psrnn2017':'https://proceedings.neurips.cc/paper/2017/file/2bb0502c80b7432eee4c5847a5fd077b-Paper.pdf',
 'noise2noise2018':'https://proceedings.mlr.press/v80/lehtinen18a/lehtinen18a.pdf',
 'noise2self2019':'https://proceedings.mlr.press/v97/batson19a/batson19a.pdf',
 'spectral_hmm2009':'https://www.learningtheory.org/colt2009/papers/011.pdf',
}

if __name__=='__main__':
 out=HERE/'sources';out.mkdir(exist_ok=True);manifest=[]
 for name,url in SOURCES.items():
  p=out/f'{name}.pdf';t=out/f'{name}.txt'
  if not p.exists():
   r=requests.get(url,timeout=45);r.raise_for_status();assert r.content.startswith(b'%PDF')
   p.write_bytes(r.content)
  subprocess.run(['pdftotext','-layout',str(p),str(t)],check=True)
  manifest.append(dict(id=name,url=url,downloaded_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
      pdf_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),text_sha256=hashlib.sha256(t.read_bytes()).hexdigest()))
 (HERE/'source_archive.json').write_text(json.dumps(manifest,indent=2)+'\n')
 print(json.dumps(manifest))
