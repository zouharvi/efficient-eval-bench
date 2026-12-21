"""Resumable full-corpus collection and evidence extraction for ICML/ACL 2026.

Public sources and intermediate files live in .cache/eval_full. Parser packages
are shared with .cache/eval_pilot/deps. No credentials or model API are used.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import gzip
import hashlib
import json
from pathlib import Path
import re
import sys
import time
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / '.cache/eval_full'
OLD = ROOT / '.cache/eval_pilot'
sys.path.insert(0, str(OLD / 'deps'))


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    temp.replace(path)


def fetch(url, path):
    if path.exists():
        return path.read_bytes()
    for attempt in range(3):
        try:
            req = Request(url, headers={'User-Agent': 'EvaluationPracticesAudit/1.0 (public academic literature review)'})
            with urlopen(req, timeout=45) as response:
                data = response.read()
            if not data:
                raise ValueError('Empty response')
            path.parent.mkdir(parents=True, exist_ok=True)
            temp = path.with_suffix(path.suffix + '.part')
            temp.write_bytes(data)
            temp.replace(path)
            return data
        except Exception:
            if attempt == 2:
                raise
            time.sleep(2 * (attempt + 1))


def catalogs():
    from bs4 import BeautifulSoup
    papers = {}
    for volume in ['2026.acl-long', '2026.acl-short']:
        url = f'https://aclanthology.org/volumes/{volume}/'
        raw = fetch(url, CACHE / 'sources' / (volume + '.html'))
        soup = BeautifulSoup(raw, 'html.parser')
        for a in soup.find_all('a', href=True):
            match = re.fullmatch(r'/?(' + re.escape(volume) + r'\.\d+)/', a['href'].replace('https://aclanthology.org/', ''))
            if not match or match[1].endswith('.0'):
                continue
            pid = match[1]
            papers[pid] = dict(id=pid, venue='ACL', title=re.sub(r'\s+', ' ', a.get_text()).strip(),
                               url=f'https://aclanthology.org/{pid}/',
                               pdf_url=f'https://aclanthology.org/{pid}.pdf', source_url=url)
    url = 'https://icml.cc/static/virtual/data/icml-2026-orals-posters.json'
    data = json.loads(fetch(url, CACHE / 'sources/icml_catalog.json'))
    items = data.get('results', data.get('papers', [])) if isinstance(data, dict) else data
    for item in items:
        url = item.get('paper_url') or ''
        if not (item.get('decision') or '').lower().startswith('accept') or 'openreview.net/forum?id=' not in url:
            continue
        pid = 'icml2026-' + url.split('id=')[-1]
        papers[pid] = dict(id=pid, venue='ICML', title=item['name'], url=url,
                           pdf_url=url.replace('/forum?', '/pdf?'),
                           source_url='https://icml.cc' + item['virtualsite_url'])
    url = 'https://proceedings.mlr.press/v306/'
    soup = BeautifulSoup(fetch(url, CACHE / 'sources/pmlr306.html'), 'html.parser')
    matched = set()
    for entry in soup.select('.paper'):
        title = entry.select_one('.title')
        links = [a['href'] for a in entry.find_all('a', href=True)]
        forum = next((u for u in links if 'openreview.net/forum?id=' in u), None)
        pdf = next((u for u in links if u.endswith('.pdf')), None)
        abstract = next((u for u in links if u.endswith('.html')), None)
        if title is None or forum is None or pdf is None:
            raise ValueError('Incomplete PMLR catalog entry')
        pid = 'icml2026-' + forum.split('id=')[-1]
        matched.add(pid)
        papers[pid] = dict(id=pid, venue='ICML', title=re.sub(r'\s+', ' ', title.get_text()).strip(),
                           url=forum, pdf_url=pdf, source_url=abstract)
    records = sorted(papers.values(), key=lambda p: (p['venue'], p['id']))
    save_json(CACHE / 'catalog.json', records)
    print(json.dumps({'ACL': sum(p['venue'] == 'ACL' for p in records),
                      'ICML': sum(p['venue'] == 'ICML' for p in records),
                      'ICML_proceedings': len(matched),
                      'ICML_catalog_only': [p['id'] for p in records if p['venue'] == 'ICML' and p['id'] not in matched]}), flush=True)


def download_one(paper):
    import pymupdf
    pymupdf.TOOLS.mupdf_display_errors(False)
    pymupdf.TOOLS.mupdf_display_warnings(False)
    pymupdf.TOOLS.mupdf_warnings(reset=True)
    pid = paper['id']
    meta_path = CACHE / 'documents' / (pid + '.json')
    text_path = CACHE / 'texts' / (pid + '.json.gz')
    if meta_path.exists() and text_path.exists():
        previous = json.loads(meta_path.read_text())
        if previous.get('status') == 'downloaded' and previous.get('extraction_version') == 2:
            return previous
    try:
        old_pdf = OLD / 'pdfs' / (pid + '.pdf')
        pdf_path = old_pdf if old_pdf.exists() else CACHE / 'pdfs' / (pid + '.pdf')
        raw = fetch(paper['pdf_url'], pdf_path)
        if not raw.startswith(b'%PDF'):
            raise ValueError('Source did not return a PDF')
        with pymupdf.open(stream=raw, filetype='pdf') as doc:
            pages = [page.get_text(sort=False) for page in doc]
        if sum(len(page.strip()) for page in pages) < 500:
            raise ValueError('Insufficient extractable text; OCR or visual review required')
        text_path.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(text_path, 'wt', encoding='utf-8') as stream:
            json.dump(pages, stream, ensure_ascii=False)
        result = dict(paper, status='downloaded', extraction_version=2, pages=len(pages),
                      characters=sum(map(len, pages)), sha256=hashlib.sha256(raw).hexdigest(),
                      pdf_path=str(pdf_path.relative_to(ROOT)), text_path=str(text_path.relative_to(ROOT)),
                      extraction_warnings=pymupdf.TOOLS.mupdf_warnings(reset=True))
    except Exception as exc:
        result = dict(paper, status='error', error=str(exc))
    save_json(meta_path, result)
    return result


def download(args):
    records = json.loads((CACHE / 'catalog.json').read_text())
    if args.venue:
        records = [p for p in records if p['venue'].lower() == args.venue]
    if args.limit:
        records = records[:args.limit]
    pending = []
    for paper in records:
        path = CACHE / 'documents' / (paper['id'] + '.json')
        if path.exists():
            previous = json.loads(path.read_text())
            if previous.get('status') == 'downloaded' and previous.get('extraction_version') == 2:
                continue
        pending.append(paper)
    print(f'Documents: {len(records)}; already complete: {len(records) - len(pending)}; remaining: {len(pending)}', flush=True)
    start = time.monotonic()
    errors = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(download_one, paper): paper for paper in pending}
        for i, future in enumerate(as_completed(futures), 1):
            result = future.result()
            if result['status'] != 'downloaded':
                errors += 1
                print('ERROR', result['id'], result['error'], flush=True)
            if i % 25 == 0 or i == len(pending):
                print(f'{i}/{len(pending)} processed; {errors} errors; {time.monotonic() - start:.0f}s elapsed', flush=True)


def load_pages(pid):
    with gzip.open(CACHE / 'texts' / (pid + '.json.gz'), 'rt', encoding='utf-8') as stream:
        return json.load(stream)


def recover():
    catalog = {p['id']: p for p in json.loads((CACHE / 'catalog.json').read_text())}
    alternate = {
        'icml2026-XOEVxte7Nn': 'https://arxiv.org/pdf/2603.06595',
        'icml2026-Pwt0TeGUE6': 'https://arxiv.org/pdf/2607.26064',
    }
    for pid, url in alternate.items():
        paper = dict(catalog[pid], pdf_url=url, source_note='Author preprint used because the accepted ICML entry has no PMLR PDF and OpenReview returned HTTP 403.')
        result = download_one(paper)
        print(pid, result['status'], result.get('error', result.get('pages')), flush=True)
    for pid in ['2026.acl-long.696', '2026.acl-long.879']:
        path = CACHE / (pid + '.ocr.json')
        if not path.exists():
            continue
        pages = json.loads(path.read_text())
        if not pages or min(map(len, pages)) < 20:
            raise ValueError('OCR output contains empty pages: ' + pid)
        pdf_path = CACHE / 'pdfs' / (pid + '.pdf')
        text_path = CACHE / 'texts' / (pid + '.json.gz')
        with gzip.open(text_path, 'wt', encoding='utf-8') as stream:
            json.dump(pages, stream, ensure_ascii=False)
        result = dict(catalog[pid], status='downloaded', extraction_version=2, pages=len(pages),
                      characters=sum(map(len, pages)), sha256=hashlib.sha256(pdf_path.read_bytes()).hexdigest(),
                      pdf_path=str(pdf_path.relative_to(ROOT)), text_path=str(text_path.relative_to(ROOT)),
                      source_note='Image-only official PDF; text recovered with macOS Vision OCR.')
        save_json(CACHE / 'documents' / (pid + '.json'), result)
        print(pid, 'OCR recovered', len(pages), 'pages', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['catalogs', 'download', 'recover'])
    parser.add_argument('--venue', choices=['acl', 'icml'])
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--limit', type=int)
    args = parser.parse_args()
    if args.action == 'catalogs':
        catalogs()
    elif args.action == 'recover':
        recover()
    else:
        download(args)


if __name__ == '__main__':
    main()
