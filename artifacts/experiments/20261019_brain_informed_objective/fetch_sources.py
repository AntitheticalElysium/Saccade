"""Cache public primary manuscripts for this research; no model/data access."""
from concurrent.futures import ThreadPoolExecutor
import datetime
import hashlib
import json
from pathlib import Path
import subprocess
import xml.etree.ElementTree as ET
import requests

HERE = Path(__file__).resolve().parent
EP = 'https://www.ebi.ac.uk/europepmc/webservices/rest/'
SOURCES = {
    'li2008': ('pdf', 'https://www.cnbc.cmu.edu/braingroup/papers/li_dicarlo_2008.pdf'),
    'li2010': ('pdf', 'https://www.cell.com/article/S0896627310006392/pdf'),
    'niv2015': ('xml', EP + 'PMC4444538/fullTextXML'),
    'leong2017': ('pdf', 'https://ycleong.github.io/files/papers/LeongNeuron2017.pdf'),
    'nassar2019': ('xml', EP + 'PMC6716947/fullTextXML'),
    'horner2015': ('pdf', 'https://www.nature.com/articles/ncomms8462.pdf'),
    'rose2016': ('pdf', 'https://orbi.uliege.be/bitstream/2268/238844/1/nihms838742.pdf'),
    'murray2014': ('pdf', 'https://www.nature.com/articles/nn.3862.pdf'),
    'mattar2018': ('pdf', 'https://www.princeton.edu/~ndaw/md18.pdf'),
    'gillespie2021': ('xml', EP + 'PMC8497431/fullTextXML'),
    'braun2018': ('pdf', 'https://www.nature.com/articles/s41467-018-07280-0.pdf'),
    'liu2019': ('xml', EP + 'PMC6657653/fullTextXML'),
    'schuck2016': ('pdf', 'https://schucklab.gitlab.io/docs/papers/Schuck_etal_2016_Neuron.pdf'),
    'stachenfeld2017': ('pdf', 'https://gershmanlab.com/pubs/Stachenfeld17.pdf'),
    'keller2012': ('pdf', 'https://www.cell.com/article/S0896627312003844/pdf'),
    'hassabis2007': ('xml', EP + 'PMC1773058/fullTextXML'),
    'squire2010': ('xml', EP + 'PMC2973863/fullTextXML'),
    'dabney2020': ('pdf', 'https://www.nature.com/articles/s41586-019-1924-6.pdf'),
    'efficient2025': ('pdf', 'https://www.nature.com/articles/s41467-025-58848-6.pdf'),
    'berkes2011': ('xml', EP + 'PMC3065813/fullTextXML'),
    'gruber2014': ('xml', EP + 'PMC4252494/fullTextXML'),
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch(item):
    key, (kind, url) = item
    folder = HERE / 'sources'
    folder.mkdir(exist_ok=True)
    path = folder / f'{key}.{kind}'
    info = dict(key=key, kind=kind, url=url,
                retrieved_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    try:
        response = requests.get(url, timeout=(10, 30))
        response.raise_for_status()
        text = path.with_suffix('.txt')
        if kind == 'pdf':
            assert response.content.startswith(b'%PDF'), 'Response is not a PDF'
            path.write_bytes(response.content)
            subprocess.run(['pdftotext', '-layout', str(path), str(text)],
                           check=True, capture_output=True)
        else:
            tree = ET.fromstring(response.content)
            assert tree.find('.//body') is not None, 'No manuscript body'
            path.write_bytes(response.content)
            blocks = []
            for el in tree.iter():
                if el.tag in ('article-title', 'title', 'p', 'table', 'caption'):
                    blocks.append(' '.join(' '.join(el.itertext()).split()))
            text.write_text('\n\n'.join(blocks) + '\n')
        assert text.stat().st_size > 3000, 'Text shorter than expected manuscript'
        info.update(complete=True, resolved_url=response.url, bytes=len(response.content),
                    raw_sha256=sha(path), text_sha256=sha(text))
    except Exception as error:
        info.update(complete=False, error=f'{type(error).__name__}: {error}')
    print(json.dumps(info), flush=True)
    return info


if __name__ == '__main__':
    manifest = HERE / 'source_archive.json'
    old = {r['key']: r for r in json.loads(manifest.read_text())} if manifest.exists() else {}
    cached, pending = [], {}
    for key, (kind, url) in SOURCES.items():
        row = old.get(key, {})
        path = HERE / 'sources' / f'{key}.{kind}'
        text = path.with_suffix('.txt')
        if (row.get('complete') and row.get('url') == url and path.exists() and text.exists()
                and sha(path) == row['raw_sha256'] and sha(text) == row['text_sha256']):
            cached.append(row)
        elif key in old:
            cached.append(row)  # Failed fetches are preserved, never hammered automatically.
        else:
            pending[key] = (kind, url)
    with ThreadPoolExecutor(max_workers=3) as pool:
        rows = cached + list(pool.map(fetch, pending.items()))
    manifest.write_text(json.dumps(rows, indent=2) + '\n')
