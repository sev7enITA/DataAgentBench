"""Offline paired evaluation of a completed Qwen4 candidate against submission #183.

The scoring process needs the pinned validators and no inference server or credentials.
Do not mount the benchmark checkout or historical answers into the inference environment.
Only numeric trace summaries leave this process. A separate opt-in answer file contains
exact scoreable text if it passes publication screening; review it before publishing.
"""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
from statistics import mean, median
import sys
import tarfile
import tempfile

from analysis.replay import PREFIX, check_benchmark, read_json


HISTORICAL = {
    'catalog.json': '35617833ad39d91c060666128b4ea9f17db93508d0a0c58a4453398cd581f19e',
    'catalog_traces.tar.gz': '70f943e5bd4590d3f34bdbd060ecd83d9e5a8fef5af5b63fb50b5ce1839718af',
    'comparison.json': 'a3dd04cbebd14ee71a2ff985d26f1e0554951d9b2b15c1f50a15657c1b902882',
}
MATCH_FIELDS = ('benchmark_revision', 'catalog_engine', 'model', 'model_repo',
                'model_revision', 'model_weights_sha256', 'reasoning_budget_per_call',
                'official_hints', 'tasks', 'repetitions', 'max_tool_turns', 'lookup_tokens',
                'tool_tokens', 'answer_tokens', 'temperature', 'duckdb_timeout_seconds', 'input_sha256')
METRICS = ('model_calls', 'tool_turns', 'prompt_tokens', 'completion_tokens')
SENSITIVE = re.compile(
    r'/(?:Users|home|private|var/folders|Volumes|root)/|\b[A-Z]:[\\/]|file://|'
    r'\b(?:localhost|127\.0\.0\.1)(?::\d+)?|://[^\s/@:]+:[^\s/@]+@|'
    r'-----BEGIN [^-]+PRIVATE KEY-----|\b(?:Bearer\s+|gh[pousr]_|github_pat_|sk-[A-Za-z0-9])|'
    r'\b(?:api[_ -]?key|authorization|password|access[_ -]?token|client[_ -]?secret)\s*[:=]', re.I)


def check(condition, message):
    if not condition:
        raise ValueError(message)


def key_of(row):
    return row['dataset'], row['query'], row['run']


def episode_name(key):
    dataset, query, run = key
    return f'{dataset}-query{query}-{run}-catalog'


def tool_counters():
    counters = {tool: dict(calls=0, completed=0, errors=0, missing_result=0)
                for tool in ('reference_batch', 'mongo_aggregate_alias')}
    counters['reference_batch'].update(data_queries=0, catalog_queries=0)
    return counters


def count_action(counters, record, content):
    action = record.get('action')
    if action == 'mongo':
        try:
            request = json.loads(json.loads(content)['input'])
        except (ValueError, KeyError, TypeError):
            return
        if not isinstance(request, dict) or set(request) != {'collection', 'aggregate'}:
            return
        counts = counters['mongo_aggregate_alias']
    elif action == 'reference_batch':
        counts = counters['reference_batch']
    else:
        return
    counts['calls'] += 1
    observation = record['observation']
    if isinstance(observation, dict) and 'error' in observation:
        counts['errors'] += 1
        return
    if not (isinstance(observation, dict) and isinstance(observation.get('result_key'), str)
            and observation['result_key'] and type(observation.get('rows_retained')) is int
            and observation['rows_retained'] >= 0):
        counts['missing_result'] += 1
        return
    counts['completed'] += 1
    if action == 'reference_batch':
        for field in ('data_queries', 'catalog_queries'):
            value = observation.get(field)
            check(type(value) is int and value >= 0, 'Completed batch lacks an internal query count')
            counts[field] += value


def inspect_trace(stream, key, answer, cfg, receipt_lookups=None):
    """Check every request and response, and export only fixed numeric fields."""
    last_turn = cfg['max_tool_turns']
    calls = responses = tool_turns = prompt_tokens = completion_tokens = 0
    counters = tool_counters()
    final_seen = False
    lookups = 0
    final_parse_error = False
    last_kind = None
    for line in stream:
        record = json.loads(line)
        kind = record['event']
        check(not final_seen, f'{key}: event follows final answer')
        if kind == 'request':
            turn = record['turn']
            params = record['parameters']
            check(last_kind in (None, 'tool') and turn == calls <= last_turn,
                  f'{key}: unexpected request sequence or turn limit')
            actions = params['response_format']['json_schema']['schema']['properties']['action']['enum']
            limit = cfg['tool_tokens']
            if turn == last_turn:
                check(actions == ['answer'], f'{key}: final slot admits tool actions')
                limit = cfg['answer_tokens']
            elif not lookups:
                check(actions == ['catalog'], f'{key}: initial catalog lookup not enforced')
                limit = cfg['lookup_tokens']
            expected = {'max_tokens': limit, 'temperature': cfg['temperature'],
                        'model': cfg['model'], 'seed': 20261222 + (last_turn + 1) * key[2] + turn}
            check(all(params.get(k) == v for k, v in expected.items()),
                  f'{key} turn {turn}: model, seed, temperature or token limit differs')
            calls += 1
        elif kind == 'response':
            check(last_kind == 'request' and record['turn'] == responses, f'{key}: unmatched response')
            response = record['response']
            check(response['model'] == cfg['model'], f'{key}: served model alias differs')
            content = response['choices'][0]['message']['content']
            usage = response['usage']
            usage_counts = [usage.get(k) for k in ('prompt_tokens', 'completion_tokens', 'total_tokens')]
            check(all(type(n) is int and n >= 0 for n in usage_counts), f'{key}: missing token usage')
            n_prompt, n_completion, n_total = usage_counts
            check(n_prompt + n_completion == n_total and n_completion <= limit, f'{key}: invalid usage')
            prompt_tokens += n_prompt
            completion_tokens += n_completion
            responses += 1
        elif kind == 'tool':
            check(last_kind == 'response' and record['turn'] == tool_turns, f'{key}: unmatched tool action')
            observation = record['observation']
            if record['turn'] == last_turn:
                # A malformed final-only response is logged as a local parse error, then an empty answer.
                check(isinstance(observation, dict) and observation.get('error'), f'{key}: extra tool call')
                final_parse_error = True
            else:
                tool_turns += 1
                count_action(counters, record, content)
                if record.get('action') == 'catalog' and 'error' not in observation:
                    check(observation['catalog']['definitions'] and not lookups, f'{key}: invalid catalog evidence')
                    lookups += 1
        elif kind == 'answer':
            check((last_kind == 'response' or final_parse_error) and record['answer'] == answer,
                  f'{key}: final answer mismatch')
            if answer:
                parsed = json.loads(content)
                check(not final_parse_error and parsed.get('action') == 'answer' and parsed['input'].strip() == answer,
                      f'{key}: answer differs from recorded model output')
            else:
                check(calls == last_turn + 1, f'{key}: trace stopped early without an answer')
            final_seen = True
        else:
            raise ValueError(f'{key}: unknown event type')
        last_kind = kind
    check(final_seen and calls == responses and tool_turns > 0, f'{key}: incomplete trace')
    if receipt_lookups is not None:
        check(lookups == receipt_lookups, f'{key}: trace and receipt catalog counts differ')
    return dict(model_calls=calls, tool_turns=tool_turns, prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens, actions=counters)


def historical_episodes(artifacts, expected, cfg):
    rows = read_json(artifacts / f'{PREFIX}catalog.json')
    answers = {key_of(row): row['answer'] for row in rows}
    check(set(answers) == expected and len(rows) == len(expected), 'Historical answer coverage mismatch')
    members = {episode_name(key) + '/trace.jsonl': key for key in expected}
    metrics = {}
    with tarfile.open(artifacts / f'{PREFIX}catalog_traces.tar.gz', 'r|gz') as archive:
        for member in archive:
            if member.isdir():
                continue
            check(member.isfile() and member.name in members, 'Unexpected or duplicate historical trace')
            key = members.pop(member.name)
            with archive.extractfile(member) as stream:
                metrics[key] = inspect_trace(stream, key, answers[key], cfg)
    check(not members, 'Missing historical traces')
    return answers, metrics


def candidate_episodes(episodes, expected, cfg):
    names = {episode_name(key) for key in expected}
    found = {p.name for p in episodes.glob('*-catalog') if p.is_dir()}
    check(found == names, f'Candidate coverage: {len(names-found)} missing, {len(found-names)} extra')
    answers, metrics = {}, {}
    incomplete_attempts = 0
    for key in sorted(expected):
        folder = episodes / episode_name(key)
        record = read_json(folder / 'result.json')
        check(key_of(record) == key and record['arm'] == 'catalog' and isinstance(record['answer'], str),
              f'{key}: receipt identity mismatch')
        selected = record['attempt']
        check(isinstance(selected, str) and re.fullmatch(r'attempt-\d+', selected), f'{key}: invalid attempt')
        for attempt in folder.glob('attempt-*'):
            if attempt.name == selected:
                continue
            other = attempt / 'trace.jsonl'
            if other.exists():
                with other.open('rb') as extra:
                    check(not any(json.loads(line).get('event') == 'answer' for line in extra),
                          f'{key}: multiple completed attempts')
            incomplete_attempts += 1
        answers[key] = record['answer']
        with (folder / selected / 'trace.jsonl').open('rb') as stream:
            metrics[key] = inspect_trace(stream, key, answers[key], cfg, record['catalog_lookups'])
    return answers, metrics, incomplete_attempts


def summarize(rows):
    historical = sum(r['historical_pass'] for r in rows)
    candidate = sum(r['candidate_pass'] for r in rows)
    return {'trials': len(rows), 'historical_passed': historical, 'candidate_passed': candidate,
            'historical_pass_at_1': historical / len(rows), 'candidate_pass_at_1': candidate / len(rows),
            'gains': sum(r['candidate_pass'] and not r['historical_pass'] for r in rows),
            'losses': sum(r['historical_pass'] and not r['candidate_pass'] for r in rows)}


def action_totals(rows, arm):
    totals = tool_counters()
    for name, counts in totals.items():
        for field in counts:
            counts[field] = sum(row[arm]['actions'][name][field] for row in rows)
        counts['trials_with_calls'] = sum(row[arm]['actions'][name]['calls'] > 0 for row in rows)
        counts['trials_with_completions'] = sum(row[arm]['actions'][name]['completed'] > 0 for row in rows)
    return totals


def markdown(report):
    aggregate, macro = report['overall'], report['macro']
    lines = ['# Paired comparison with the historical Qwen4 catalog arm', '',
             f"Historical macro Pass@1 **{macro['historical']:.2%}**. Candidate **{macro['candidate']:.2%}**. "
             f"Difference **{macro['delta_pp']:+.2f} percentage points**.", '',
             f"Of 270 matched trials, the candidate gained {aggregate['gains']} and lost {aggregate['losses']}. "
             f"It passed {aggregate['candidate_passed']}/270, compared with {aggregate['historical_passed']}/270.", '',
             '| Dataset | Historical | Candidate | Gains | Losses | Macro contribution (pp) |',
             '|---|---:|---:|---:|---:|---:|']
    for ds, row in report['datasets'].items():
        lines.append(f"| {ds} | {row['historical_pass_at_1']:.2%} | {row['candidate_pass_at_1']:.2%} | "
                     f"{row['gains']} | {row['losses']} | {row['delta_macro_pp']:+.2f} |")
    lines.extend(['', '| Completed-attempt resource | Historical total | Candidate total | Historical median | Candidate median |',
                  '|---|---:|---:|---:|---:|'])
    for metric in METRICS:
        hist, cand = [report['usage'][arm][metric] for arm in ('historical', 'candidate')]
        lines.append(f"| {metric.replace('_', ' ')} | {hist['sum']} | {cand['sum']} | {hist['median']} | {cand['median']} |")
    lines.extend(['', '| Arm and tool | Trials with calls | Calls | Completed | Error | Missing result | Trials with completions | Data queries | Catalog queries |',
                  '|---|---:|---:|---:|---:|---:|---:|---:|---:|'])
    for arm, totals in report['actions'].items():
        for tool, c in totals.items():
            lines.append(f"| {arm} / {tool} | {c['trials_with_calls']} | {c['calls']} | {c['completed']} | "
                         f"{c['errors']} | {c['missing_result']} | {c['trials_with_completions']} | "
                         f"{c.get('data_queries', '–')} | {c.get('catalog_queries', '–')} |")
    lines.extend(['', 'A completed tool call returned a result key and a nonnegative retained-row count with no error. '
                  'Empty result sets count as completed. Mongo counts cover the exact collection/aggregate wrapper. '
                  'Internal data and catalog query counts come from completed batch receipts. '
                  'Tool completion and answer correctness are measured separately.'])
    lines.extend(['', 'Both arms used the same recorded request budgets, model alias, temperature and seed schedule. '
                  'Weight hashes and server-side reasoning limits are compared as declared in the manifests. '
                  'Usage includes prompt tokens reported as cached by the server. '
                  f"The candidate had {report['candidate_incomplete_attempts']} incomplete attempts outside the usage totals.",
                  '', 'This is a local score using the pinned official validators.'])
    return '\n'.join(lines) + '\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('episodes', 'benchmark', 'artifacts', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--export-answers', action='store_true',
                        help='Also write the exact answers after screening common host paths and credential patterns')
    args = parser.parse_args()
    for suffix, digest in HISTORICAL.items():
        check(sha256((args.artifacts / (PREFIX + suffix)).read_bytes()).hexdigest() == digest,
              f'Historical {suffix} digest does not match submission #183')
    published = read_json(args.artifacts / (PREFIX + 'comparison.json'))
    cfg = published['configuration']
    candidate = read_json(args.episodes / 'configuration.json')
    for field in MATCH_FIELDS:
        check(candidate.get(field) == cfg[field], f'Candidate configuration differs in {field}')
    variant = candidate.get('variant', 'historical-replay')
    check(variant in ('historical-replay', 'control', 'mongo', 'batch', 'combined'),
          'Unrecognized candidate variant')
    candidate_sources = candidate.get('candidate_source_sha256', {})
    check(all(name in ('run_candidate.py', 'reference_batch.py', 'mongo_alias.py')
              and re.fullmatch(r'[0-9a-f]{64}', digest) for name, digest in candidate_sources.items()),
          'Invalid candidate source manifest')
    benchmark = args.benchmark.resolve()
    expected = check_benchmark(benchmark, cfg)
    old_answers, old_cost = historical_episodes(args.artifacts, expected, cfg)
    new_answers, new_cost, retries = candidate_episodes(args.episodes, expected, cfg)
    sys.path.insert(0, str(benchmark))
    from common_scaffold.validate.validate import validate

    rows, by_dataset, by_query = [], defaultdict(list), defaultdict(list)
    exports = []
    for key in sorted(expected):
        ds, query, run = key
        directory = benchmark / ('query_' + ds) / ('query' + query)
        hist_pass = bool(validate(directory, old_answers[key])['is_valid'])
        cand_pass = hist_pass if new_answers[key] == old_answers[key] else bool(validate(directory, new_answers[key])['is_valid'])
        row = dict(dataset=ds, query=query, run=run, historical_pass=hist_pass, candidate_pass=cand_pass,
                   historical=old_cost[key], candidate=new_cost[key])
        rows.append(row)
        by_dataset[ds].append(row)
        by_query[f'{ds}/query{query}'].append(row)
        if args.export_answers:
            check(not SENSITIVE.search(new_answers[key]), f'{key}: answer flagged for private review; rerun without --export-answers')
            exports.append(dict(dataset=ds, query=query, run=run, answer=new_answers[key]))
    datasets = {ds: summarize(group) for ds, group in by_dataset.items()}
    old_macro, new_macro = [mean(d[arm + '_pass_at_1'] for d in datasets.values()) for arm in ('historical', 'candidate')]
    check(abs(old_macro - published['macro_pass_at_1']['catalog']) < 1e-12, 'Historical macro score failed to reproduce')
    for ds in datasets.values():
        ds['delta_macro_pp'] = (ds['candidate_pass_at_1'] - ds['historical_pass_at_1']) * 100 / len(datasets)
    usage = {}
    for arm in ('historical', 'candidate'):
        usage[arm] = {}
        for metric in METRICS:
            values = [r[arm][metric] for r in rows]
            usage[arm][metric] = {'sum': sum(values), 'median': median(values)}
    report = dict(benchmark_revision=cfg['benchmark_revision'], cohort={'datasets': len(datasets), 'questions': len(by_query), 'trials': len(rows)},
                  historical_artifacts=HISTORICAL, candidate_variant=variant, candidate_source_sha256=candidate_sources,
                  candidate_manifest_sha256=sha256((args.episodes / 'configuration.json').read_bytes()).hexdigest(),
                  matched_configuration_fields=list(MATCH_FIELDS),
                  candidate_incomplete_attempts=retries, macro=dict(historical=old_macro, candidate=new_macro, delta_pp=(new_macro-old_macro)*100),
                  overall=summarize(rows), datasets=datasets, questions={q: summarize(group) for q, group in by_query.items()},
                  usage=usage, actions={arm: action_totals(rows, arm) for arm in ('historical', 'candidate')})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    check(not args.out.exists() or (args.out.is_dir() and not any(args.out.iterdir())), 'Output directory must be new or empty')
    with tempfile.TemporaryDirectory(dir=args.out.parent) as temp:
        staged = Path(temp) / 'report'
        staged.mkdir()
        for name, value in [('comparison', report), ('trial-metrics', rows)] + ([('candidate-answers', exports)] if args.export_answers else []):
            (staged / (name + '.json')).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
        (staged / 'comparison.md').write_text(markdown(report), encoding='utf-8')
        staged.replace(args.out)
    print(f"Macro Pass@1: {old_macro:.4%} -> {new_macro:.4%}, {(new_macro-old_macro)*100:+.4f} pp")


if __name__ == '__main__':
    main()
