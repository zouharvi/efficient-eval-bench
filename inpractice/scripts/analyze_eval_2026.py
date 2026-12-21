"""Extract paper-level evaluation evidence from the complete downloaded corpus.

This is an automated screen with contextual review of selection evidence.
Under the study convention, empirical papers without an established selection
method default to full set. That assumption is distinguished from reported coverage.
"""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import argparse
import json
from pathlib import Path
import re
import sys
import unicodedata

from scan_eval_2026 import CACHE, ROOT, load_pages, save_json

try:
    import tomllib
except ImportError:
    import toml as tomllib

TAGS = ('efficient eval', 'random', 'full set', 'synsem sampling', 'NA')
FIELDS = ('title', 'url', 'tag', 'methods', 'evidence_note', 'eval_size')
REVIEW_FILE = Path(__file__).resolve().with_name('eval_2026_review.json')
ASSUMED_FULL_PREFIX = ('Full set by assumption under the study convention; '
                       'exhaustive coverage is not explicitly established.')


def pattern(expression):
    return re.compile(expression, re.I)


EVAL = pattern(r'\b(?:evaluat\w*|test(?:ing)?|benchmark\w*|held[- ]out|human (?:assess|judg|prefer)|annotator|annotation|validation)\b')
RANDOM = pattern(r'\b(?:random(?:ly)?|uniform(?:ly)?)\s+(?:(?:and|uniformly|randomly|stratified)\s+){0,2}(?:sampl\w*|select\w*|subsets?|choos\w*|chosen|draw\w*|pick\w*)\b|\b(?:sampl\w*|select\w*|subsets?|chosen|draw\w*|pick\w*)\b[^.;]{0,80}\b(?:at random|randomly|uniformly)\b')
FULL = pattern(r'\b(?:full|entire|complete|whole)\s+(?:(?:original|official|standard|held[- ]out|benchmark|evaluation)\s+){0,3}(?:(?:test|validation|evaluation|dev(?:elopment)?)\s+(?:set|split|partition|suite|dataset|data|samples|examples|instances|questions)|benchmark(?:\s+(?:set|suite|dataset))?)\b|\b(?:evaluate(?:d)?\s+on|using|use)\s+all\s+(?:[\d,]+\s+)?(?:test|evaluation|validation)\s+(?:examples|instances|samples|questions|cases|items)\b')
SUBSET = pattern(r'\b(?:subset|subsample|sub-sample|subsampling|sub-sampling|filter(?:ed|ing)?|selected (?:examples|instances|questions|samples)|sampled (?:examples|instances|questions|samples))\b')
OWN_EVAL = pattern(r'\b(?:we|our work)\s+(?:also\s+|further\s+|empirically\s+|systematically\s+)?(?:evaluat\w*|(?:conduct|perform|run|ran|present)\w*.{0,70}(?:experiment|empirical test|user stud|human stud)|experiment\w*|test\w*|train\w*|measure\w*)\b|\bour\s+(?:experiments|empirical tests|experimental results)\b')
EMPIRICAL = re.compile(r'^\s*(?:(?:\d+(?:\.\d+)*\.?|[A-Z](?:\.\d+)?)\s+)?(?:experiments?|experimental (?:results|evaluation|setup|details|study|studies|analysis)|empirical (?:evaluation|results|verification|study|studies|analysis)|numerical (?:results|experiments|simulation)|simulation (?:results|experiments|study)|evaluation(?: setup| results)?|human evaluation)(?:\s|$)', re.I | re.M)
SIZE = pattern(r'\b(?:[1-9]\d{0,2}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?[kKmM]?|one hundred|two hundred|five hundred|one thousand)\s+(?:(?:randomly\s+)?(?:sampled|selected|held[- ]out|test|evaluation|validation|human|unique|total|annotated|question[- ]answer)\s+){0,3}(?:examples|samples|instances|questions|items|pairs|prompts|participants|annotators|judgments|judgements|documents|sentences|images|videos|tasks|episodes|trajectories)\b')
KNOWN = re.compile(r'\b(?:(?i:tiny\s*benchmarks?|tiny\s*(?:MMLU|GSM8K|HellaSwag|TruthfulQA|ARC|WinoGrande)|FlashEval|Flash[- ]HELM|LiteEval|SparseEval|Arena[- ]Lite|Adaptive[- ]Arena|subset2evaluate|HEART[- ]UCB|CollabEval|Neyman allocation)|CUPID|DiffUse|PULSE|HASE|Scales\+\+|LURE)\b')
EFFICIENT = pattern(r'\b(?:active (?:evaluation|testing)|adaptive (?:evaluation|testing|benchmarking)|computerized adaptive test\w*|item response theory|group sequential test\w*|sequential (?:evaluation|testing|stopping)|confidence[- ]based stopping|evaluation[- ](?:aware|specific) (?:sampl\w*|select\w*)|test[- ](?:set|sample|instance) (?:selection|pruning|reduction)|benchmark (?:compression|pruning|reduction|distillation)|representative (?:evaluation|test) (?:subset|set)|efficient (?:model )?(?:evaluation|benchmarking)|evaluation (?:budget|cost).{0,70}(?:allocat|reduc|sampl|select))\b')
SELECTION = pattern(r'\b(?:coreset|core[- ]set|anchor (?:points|items|examples)|importance sampl\w*|stratified sampl\w*|uncertainty[- ](?:based|guided)|diversity[- ](?:based|guided)|optimal experimental design|matrix completion)\b')
TRAIN_ONLY = pattern(r'\b(?:training (?:set|data|samples|examples|instances)|calibration (?:set|data)|replay buffer|mini[- ]?batch|policy rollout|next[- ]token|decoding temperature|random seed)\b')
EVAL_OBJECT = pattern(r'\b(?:test (?:set|split|data|samples|examples|instances)|evaluation (?:set|data|samples|instances|subset)|validation (?:set|split)|benchmark|human evaluation|human stud|manual evaluation|held[- ]out)\b')


def normalize(text):
    text = unicodedata.normalize('NFKC', text)
    text = re.sub(r'(\w)-\s*\n\s*(\w)', r'\1\2', text)
    return re.sub(r'\s+', ' ', text).strip()


def segments(pages):
    """Keep every page, including appendices after an irregular bibliography.

    Bibliographic mentions are harmless review leads; dropping an appendix can
    silently lose an actual evaluation. Contextual reviewers reject citations.
    """
    result = []
    for number, page in enumerate(pages, 1):
        text = normalize(page)
        # Overlap preserves selection rules spanning adjacent sentences.
        for start in range(0, len(text), 650):
            result.append({'page': number, 'text': text[start:start + 900]})
    return result


def near_matches(regex, text, before=180, after=250):
    return [(match, text[max(0, match.start() - before):min(len(text), match.end() + after)])
            for match in regex.finditer(text)]


def brief_quote(text, match_start=0, limit=20):
    # Keep the exported direct quotation below 25 words per paper.
    words = text.split()
    preceding = len(text[:match_start].split())
    start = max(0, preceding - 3)
    return ' '.join(words[start:start + limit])


def scan_document(meta):
    pages = load_pages(meta['id'])
    pieces = segments(pages)
    full_text = '\n'.join(pages)
    own = [piece for piece in pieces if OWN_EVAL.search(piece['text'])]
    empirical = bool(EMPIRICAL.search(full_text) or own)
    hits = {key: [] for key in ['random', 'full', 'subset', 'efficient', 'size']}
    seen = set()
    for piece in pieces:
        text = piece['text']
        for key, regex in [('random', RANDOM), ('full', FULL), ('subset', SUBSET)]:
            for match, context in near_matches(regex, text):
                if not EVAL.search(context):
                    continue
                if TRAIN_ONLY.search(context) and not EVAL_OBJECT.search(context):
                    continue
                if key == 'random':
                    # Sampling generated responses, initialization or training is not test subsampling.
                    clause = text[max(0, match.start() - 70):min(len(text), match.end() + 180)]
                    before = text[max(0, match.start() - 110):match.start()]
                    after = text[match.start():min(len(text), match.end() + 140)]
                    if pattern(r'\b(?:annotators|participants|volunteers|clients|neurons|parameters)\b').search(before[-55:]):
                        continue
                    if pattern(r"\b(?:not|never|aren.t|isn.t|wasn.t|weren.t)\s+(?:actually\s+)?$").search(before[-35:]):
                        continue
                    if not pattern(r'\bwe\b|\bour\b|human|manual|annotat|for evaluat|evaluation (?:on|of|set|subset)|test (?:set|split|cases)|validation (?:set|split)').search(context):
                        continue
                    if pattern(r'expected correctness|for notational|we (?:define|assume)|in expectation|hypothetical').search(context):
                        continue
                    if pattern(r'training data|training (?:set|subset|samples)|calibration (?:set|samples)|during training|for training').search(before):
                        continue
                    if pattern(r'\b(?:participants|annotators|clients|seeds|weights|parameters|initializ\w*|noise|token|neurons|attention heads)\b').search(after[:100]):
                        continue
                    if not pattern(r'\b(?:questions|prompts|examples|instances|samples|cases|documents|sentences|images|videos|translations|responses|pairs|items|test set|test split|validation set|evaluation set)\b').search(after):
                        continue
                    if not EVAL_OBJECT.search(context) and not pattern(r'\b(?:for|during)\s+(?:the\s+)?evaluat|human|annotat|test').search(clause):
                        continue
                if key == 'full':
                    following = text[match.end():match.end() + 40]
                    if pattern(r'^\s+(?:alignment|prompt|protocol|framework|description|specification|definition)\b').search(following):
                        continue
                    if re.fullmatch(r'(?:complete|whole) benchmark', match.group(), re.I):
                        continue
                sig = (key, piece['page'], match.group().lower())
                if sig not in seen:
                    seen.add(sig)
                    hits[key].append(dict(page=piece['page'], text=context, match=match.group()))
        for regex in [KNOWN, EFFICIENT, SELECTION]:
            for match, context in near_matches(regex, text, 220, 350):
                if regex is SELECTION and not EVAL.search(context):
                    continue
                sig = ('efficient', piece['page'], match.group().lower())
                if sig not in seen:
                    seen.add(sig)
                    hits['efficient'].append(dict(page=piece['page'], text=context, match=match.group()))
        for match, context in near_matches(SIZE, text, 150, 100):
            if EVAL_OBJECT.search(context) and not (TRAIN_ONLY.search(context) and not pattern(r'\btest|held[- ]out|human eval').search(context)):
                sig = ('size', piece['page'], match.group().lower())
                if sig not in seen:
                    seen.add(sig)
                    hits['size'].append(dict(page=piece['page'], text=context, match=match.group()))
    return dict(id=meta['id'], venue=meta['venue'], title=meta['title'], scan_version=6, empirical_signal=empirical,
                empirical_evidence=own[:2], hits=hits)


def screen_one(meta):
    result = scan_document(meta)
    save_json(CACHE / 'screen' / (meta['id'] + '.json'), result)
    return result


def scan(force=False):
    catalog = json.loads((CACHE / 'catalog.json').read_text())
    counts = Counter()
    pending = []
    for paper in catalog:
        path = CACHE / 'documents' / (paper['id'] + '.json')
        out = CACHE / 'screen' / (paper['id'] + '.json')
        if not path.exists():
            counts['not_downloaded'] += 1
            continue
        meta = json.loads(path.read_text())
        if meta['status'] != 'downloaded' or meta.get('extraction_version') != 2:
            counts['download_error'] += 1
            continue
        result = json.loads(out.read_text()) if out.exists() else {}
        if force or result.get('scan_version') != 6:
            pending.append(meta)
            continue
        counts['screened'] += 1
        counts['with_empirical_signal'] += bool(result['empirical_signal'])
        counts['efficient_candidates'] += bool(result['hits']['efficient'])
    print('Pending screens:', len(pending), flush=True)
    with ProcessPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(screen_one, meta) for meta in pending]
        for i, future in enumerate(as_completed(futures), 1):
            result = future.result()
            counts['screened'] += 1
            counts['with_empirical_signal'] += bool(result['empirical_signal'])
            counts['efficient_candidates'] += bool(result['hits']['efficient'])
            if i % 500 == 0:
                print('Screened', i, 'new papers', flush=True)
    print(json.dumps(counts), flush=True)


def automatic_record(meta, screened):
    hits = screened['hits']
    # A phrase match is a review lead, not a confirmed selection protocol.
    # Export checks empirical eligibility before invoking this default.
    tag = 'full set'
    evidence = (screened['empirical_evidence'] or hits['full'] or
                hits['subset'] or [{'page': 1, 'text': ''}])[0]
    explanation = (ASSUMED_FULL_PREFIX + ' Empirical evaluation is identified, but no '
                   'context-verified efficient, random, or syntactic/semantic evaluation-item '
                   'selection has been established. The cited passage is an evaluation review lead.')
    page = evidence['page']
    snippet = evidence['text']
    start = snippet.lower().find(evidence.get('match', '').lower())
    quote = brief_quote(snippet, max(0, start)) if snippet else ''
    note = explanation + (f' Evidence excerpt: “{quote}”.' if quote else '')
    note += f" Source: {meta['pdf_url']}#page={page}."
    if meta.get('source_note'):
        note += ' ' + meta['source_note']
    sizes = []
    for hit in hits['size']:
        value = hit['match']
        # A table score such as "0.7735 test instances" is not an item count.
        if re.match(r'^\d+\.\d+\s', value):
            continue
        if value not in [v.split(' (PDF')[0] for v in sizes]:
            sizes.append(value + ' (PDF p. ' + str(hit['page']) + ')')
        if len(sizes) == 8:
            break
    size_note = ('Automatically extracted size candidates; check their benchmark/protocol association: ' + '; '.join(sizes)
                 if sizes else 'Not established by automated extraction; consult the cited evaluation section.')
    return dict(title=meta['title'], url=meta['url'], tag=tag, methods=[], evidence_note=note, eval_size=size_note)


def empirical_eligibility(meta, screened):
    if not screened['empirical_signal']:
        return False
    # Discussion of evaluation in position/survey papers is not evidence that
    # their authors ran experiments. Demand an explicit original-study signal.
    if re.search(r'^Position:|\ba (?:comprehensive )?survey\b|\bsurvey of\b|\bsurvey on\b', meta['title'], re.I):
        text = normalize('\n'.join(load_pages(meta['id'])))
        own_experiment = pattern(r'\b(?:we|our work)\s+(?:(?:also|further|additionally|empirically)\s+)?(?:conduct|perform|ran|run|present|report|provide|design)\w*\s+(?:(?:a|an|our|new|own|original|additional|small|simple|controlled|extensive|pilot|empirical|systematic|series of|set of|preliminary|toy)\s+){0,5}(?:experiment|empirical stud|user stud|human stud|empirical analys|benchmarking experiment|case stud)')
        original_survey = pattern(r'\b(?:provide|report|collect|conduct|present)\w*\s+(?:new|our|original)\s+(?:survey|experimental|empirical)\s+(?:data|results|evidence)|\bwe (?:surveyed|recruited|interviewed)\b')
        return bool(own_experiment.search(text) or original_survey.search(text))
    return True


def write_records(path, records, kind='papers', summary=None):
    lines = ['# Full-corpus text screen with targeted contextual review; see README.md for limitations.']
    if summary is not None:
        lines += ['', '[summary]']
        for key, value in summary.items():
            lines.append(f'{key} = {json.dumps(value, ensure_ascii=False)}')
    for record in records:
        lines += ['', '[[' + kind + ']]']
        lines += [key + ' = ' + json.dumps(value, ensure_ascii=False) for key, value in record.items()]
    path.write_text('\n'.join(lines) + '\n')


def write_readme(coverage):
    assumed = sum(v['assumed_full_set'] for v in coverage.values())
    total = sum(v['paper_count'] for v in coverage.values())
    pending = sum(v.get('pending', 0) for v in coverage.values())
    lines = [
        '# In practice', '',
        'ICML and ACL 2026 main-conference evaluation practices (snapshot: 2026-12-21). '
        'See [instructions.md](instructions.md) for scope and tagging rules.', '',
        '- [ACL records](acl2026_full.toml) and [ICML records](icml2026_full.toml): paper tags, methods, evidence, and evaluation sizes.',
        '- [scripts/](scripts/): `scan_eval_2026.py` downloads papers; `analyze_eval_2026.py` analyzes them and writes results; `eval_2026_review.json` stores reviewed classifications.', '',
        '| Tag | ACL | ICML | Total |', '|---|---:|---:|---:|',
    ]
    for tag in TAGS:
        key = tag.replace(' ', '_')
        a, i = (coverage[v][key] for v in ['ACL', 'ICML'])
        lines.append(f'| {tag} | {a:,} | {i:,} | {a+i:,} |')
    lines += [f"| **Total** | **{coverage['ACL']['paper_count']:,}** | **{coverage['ICML']['paper_count']:,}** | **{total:,}** |", '',
              f'- **Assumed full-set use:** {assumed:,} papers received `full set` because they contain evaluations '
              'but we did not confirm another sampling method. This follows the default in the tagging instructions; '
              'it does not verify that every test item was used.',
              f'- **Review process:** automated searches covered all {sum(v["catalog"] for v in coverage.values()):,} full texts.',
              '- **Evaluation sizes:** values marked "automatically extracted size candidates" still need checking against the paper.', '',
              'Regenerate results from the repository root:', '',
              '```sh',
              'python3 inpractice/scripts/analyze_eval_2026.py export',
              'python3 inpractice/scripts/analyze_eval_2026.py validate',
              '```']
    if pending:
        lines += ['', f'`pending.toml` contains {pending:,} unresolved eligibility/source-access cases.']
    (ROOT / 'inpractice/README.md').write_text('\n'.join(lines) + '\n')


def export():
    catalog = json.loads((CACHE / 'catalog.json').read_text())
    retained = json.loads(REVIEW_FILE.read_text())
    overrides = retained['papers']
    excluded_reviewed = retained['no_evaluation']
    pending_reviewed = retained.get('pending', {})
    included = {'ACL': [], 'ICML': []}
    pending = []
    coverage = {v: Counter() for v in included}
    for paper in catalog:
        pid, venue = paper['id'], paper['venue']
        coverage[venue]['catalog'] += 1
        meta_path = CACHE / 'documents' / (pid + '.json')
        screen_path = CACHE / 'screen' / (pid + '.json')
        if not meta_path.exists() or not screen_path.exists():
            pending.append(dict(title=paper['title'], url=paper['url'], evidence_note='Full text or screening not yet available.'))
            coverage[venue]['pending'] += 1
            continue
        meta, screened = json.loads(meta_path.read_text()), json.loads(screen_path.read_text())
        coverage[venue]['full_text_screened'] += 1
        if pid in excluded_reviewed:
            old = excluded_reviewed[pid]
            reason = old.get('reason') or old.get('exclusion_reason') or old.get('evidence_note') or 'No original empirical evaluation identified in source review.'
            reason = str(reason)
            if 'https://' not in reason:
                reason += ' Source: ' + meta['pdf_url']
            if meta.get('source_note') and meta['source_note'] not in reason:
                reason += ' ' + meta['source_note']
            included[venue].append(dict(title=paper['title'], url=paper['url'], tag='NA',
                                       methods=[], evidence_note=reason,
                                       eval_size='Not applicable: no original empirical evaluation.'))
            coverage[venue]['reviewed_records'] += 1
        elif pid in pending_reviewed:
            pending.append(dict(title=paper['title'], url=paper['url'], evidence_note=pending_reviewed[pid]))
            coverage[venue]['pending'] += 1
        elif pid in overrides:
            record = dict(overrides[pid])
            if meta.get('source_note') and meta['source_note'] not in record['evidence_note']:
                record['evidence_note'] += ' ' + meta['source_note']
            included[venue].append(record)
            coverage[venue]['reviewed_records'] += 1
        elif empirical_eligibility(meta, screened):
            record = automatic_record(meta, screened)
            record['title'] = paper['title']
            included[venue].append(record)
            coverage[venue]['automatic_records'] += 1
        else:
            pending.append(dict(title=paper['title'], url=paper['url'], evidence_note='Original empirical evaluation not established by the automated screen. Needs contextual eligibility review before inclusion or exclusion; absence of a keyword is not evidence of no experiments. Source: ' + meta['pdf_url']))
            coverage[venue]['pending'] += 1
    for venue, papers in included.items():
        counts = Counter(p['tag'] for p in papers)
        coverage[venue]['assumed_full_set'] = sum(
            p['tag'] == 'full set' and p['evidence_note'].startswith(ASSUMED_FULL_PREFIX) for p in papers)
        summary = {'paper_count': len(papers), 'efficient_eval': counts['efficient eval'], 'random': counts['random'],
                   'full_set': counts['full set'], 'synsem_sampling': counts['synsem sampling'], 'NA': counts['NA']}
        write_records(ROOT / 'inpractice' / (venue.lower() + '2026_full.toml'), papers, summary=summary)
        coverage[venue].update(summary)
    pending_path = ROOT / 'inpractice/pending.toml'
    if pending:
        write_records(pending_path, pending, 'papers')
    else:
        pending_path.unlink(missing_ok=True)
    save_json(CACHE / 'coverage.json', coverage)
    write_readme(coverage)
    print(json.dumps(coverage, indent=2))


def validate():
    catalog = json.loads((CACHE / 'catalog.json').read_text())
    retained = json.loads(REVIEW_FILE.read_text())
    catalog_ids = {p['url']: p['id'] for p in catalog}
    verified_synsem = {pid for pid, record in retained['papers'].items()
                       if record['tag'] == 'synsem sampling'}
    urls = {p['url'] for p in catalog}
    accounted = set()
    for venue in ['acl', 'icml']:
        path = ROOT / 'inpractice' / (venue + '2026_full.toml')
        data = tomllib.loads(path.read_text())
        counts = Counter()
        for paper in data.get('papers', []):
            assert tuple(paper) == FIELDS, (paper['title'], 'Unexpected fields')
            assert paper['url'] in urls and paper['url'] not in accounted
            accounted.add(paper['url'])
            assert paper['tag'] in TAGS
            assert bool(paper['methods']) == (paper['tag'] == 'efficient eval')
            assert paper['evidence_note'] and paper['eval_size']
            if paper['tag'] == 'NA':
                assert paper['eval_size'] == 'Not applicable: no original empirical evaluation.'
            if paper['tag'] == 'synsem sampling':
                assert catalog_ids[paper['url']] in verified_synsem, ('Unverified semantic selection', paper['title'])
            assert 'uncertainty fallback' not in paper['evidence_note'].lower(), paper['title']
            counts[paper['tag']] += 1
        assert data['summary']['paper_count'] == sum(counts.values())
        for tag in TAGS:
            assert data['summary'][tag.replace(' ', '_')] == counts[tag]
        print(venue.upper(), dict(counts))
    for filename in ['pending.toml']:
        path = ROOT / 'inpractice' / filename
        if path.exists():
            for paper in tomllib.loads(path.read_text()).get('papers', []):
                assert paper['url'] in urls and paper['url'] not in accounted
                accounted.add(paper['url'])
    assert accounted == urls, f'Unaccounted catalog entries: {len(urls - accounted)}'
    print('All', len(urls), 'unique catalog entries accounted for; TOML schema and tag totals valid.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['scan', 'export', 'validate'])
    parser.add_argument('--force', action='store_true')
    args = parser.parse_args()
    if args.action == 'export':
        export()
    elif args.action == 'validate':
        validate()
    else:
        scan(args.force)


if __name__ == '__main__':
    main()
