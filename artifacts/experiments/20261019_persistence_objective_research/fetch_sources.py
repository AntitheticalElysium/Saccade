"""Archive primary sources for this research pass; no model or data access."""
from concurrent.futures import ThreadPoolExecutor
import datetime
import hashlib
import json
from pathlib import Path
import subprocess
import requests

HERE = Path(__file__).resolve().parent
SOURCES = {
    'ni2024': 'https://arxiv.org/pdf/2401.08898v3',
    'psr2001': 'https://proceedings.neurips.cc/paper/2001/file/1e4d36177d71bbb3558e43af9577d70e-Paper.pdf',
    'ais2022': 'https://jmlr.org/papers/volume23/20-1165/20-1165.pdf',
    'dbc2021': 'https://arxiv.org/pdf/2006.10742',
    'causalstate2019': 'https://arxiv.org/pdf/1906.10437',
    'value_equivalence2020': 'https://arxiv.org/pdf/2011.03506',
    'rpc2021': 'https://arxiv.org/pdf/2109.03214',
    'alm2023': 'https://arxiv.org/pdf/2209.08466',
    'vsg2022': 'https://arxiv.org/pdf/2210.11698',
    'planet2019': 'https://arxiv.org/pdf/1811.04551',
    'predictive_identifiability2026': 'https://arxiv.org/pdf/2609.37789v1',
    'splitjepa2026': 'https://arxiv.org/pdf/2610.12349v1',
    'slow_features2026': 'https://arxiv.org/pdf/2605.26379v1',
    'r2dreamer2026': 'https://arxiv.org/pdf/2603.18202v2',
    'pbl2020': 'https://proceedings.mlr.press/v119/guo20g/guo20g.pdf',
    'taco2023': 'https://arxiv.org/pdf/2306.13229',
    'jedi2026': 'https://arxiv.org/pdf/2605.13013v1',
    'policy_confounding2025': 'https://arxiv.org/pdf/2506.11912',
    'mi_sufficiency2021': 'https://proceedings.neurips.cc/paper_files/paper/2021/file/dd45045f8c68db9f54e70c67048d32e8-Paper.pdf',
    'taco_camera_ready2023': 'https://proceedings.neurips.cc/paper_files/paper/2023/file/96d00450ed65531ffe2996daed487536-Paper-Conference.pdf',
}


def fetch(item):
    key, url = item
    folder = HERE / 'sources'
    folder.mkdir(exist_ok=True)
    pdf = folder / f'{key}.pdf'
    info = dict(key=key, url=url, retrieved_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    try:
        response = requests.get(url, timeout=(15, 75))
        response.raise_for_status()
        assert response.content.startswith(b'%PDF'), response.headers.get('Content-Type')
        pdf.write_bytes(response.content)
        txt = pdf.with_suffix('.txt')
        subprocess.run(['pdftotext', '-layout', str(pdf), str(txt)], check=True, capture_output=True)
        info.update(complete=True, resolved_url=response.url, bytes=len(response.content),
                    pdf_sha256=hashlib.sha256(response.content).hexdigest(),
                    text_sha256=hashlib.sha256(txt.read_bytes()).hexdigest())
    except Exception as error:
        info.update(complete=False, error=f'{type(error).__name__}: {error}')
    print(json.dumps(info), flush=True)
    return info


if __name__ == '__main__':
    archive = HERE / 'source_archive.json'
    previous = {row['key']: row for row in json.loads(archive.read_text())} if archive.exists() else {}
    cached = []
    pending = {}
    for key, url in SOURCES.items():
        row = previous.get(key, {})
        pdf = HERE / 'sources' / f'{key}.pdf'
        txt = pdf.with_suffix('.txt')
        if (row.get('complete') and row.get('url') == url and pdf.exists() and txt.exists()
                and hashlib.sha256(pdf.read_bytes()).hexdigest() == row['pdf_sha256']
                and hashlib.sha256(txt.read_bytes()).hexdigest() == row['text_sha256']):
            cached.append(row)
        else:
            pending[key] = url
    with ThreadPoolExecutor(max_workers=3) as pool:
        rows = cached + list(pool.map(fetch, pending.items()))
    archive.write_text(json.dumps(rows, indent=2) + '\n')
