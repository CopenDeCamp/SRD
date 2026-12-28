#!/usr/bin/env python3
"""Build lightweight local PTQ corpora from three repositories. Place in tools/."""
import argparse
import collections
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import tempfile
import unicodedata

# This file lives in <repository>/tools/.
ROOT = Path(__file__).resolve().parents[1]
# Percentages are token quotas, not document counts.
SPECS = {
    'mimo_general': (15, 'mimo-rl/general/train.parquet', ('prompt', 'messages')),
    'mimo_code': (10, 'mimo-rl/code.parquet', ('prompt', 'messages')),
    'mimo_webdev': (5, 'mimo-rl/webdev.parquet', ('prompt', 'messages')),
    'openthoughts': (40, 'openthoughts/data/train-00000-of-00006.parquet', ('system', 'conversations')),
    'ja_magpie': (30, 'ja-magpie/**/*.parquet', ('conversations', 'messages')),
}
#: Role order matters: the seeded hash buckets are assigned in this order, so a
#: document belongs to exactly one role and the roles are disjoint by construction.
SPLITS = ('calibration', 'train', 'validation', 'test')
ROLES = {'human': 'user', 'gpt': 'assistant', 'bot': 'assistant', 'user': 'user',
         'assistant': 'assistant', 'system': 'system'}


def digest(value):
    return hashlib.sha256(value.encode('utf-8')).hexdigest()


def hash_file(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for buf in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(buf)
    return h.hexdigest()


def canonical(value):
    return ' '.join(unicodedata.normalize('NFKC', value).split()).casefold()


def split_of(key, seed, thresholds):
    """Assign a document to one role using seeded hash buckets.

    ``thresholds`` is a list of ``(role, cumulative_fraction)`` in role order, so
    proportional budgets reproduce the old 80/10/10 split exactly while a fourth
    role (``train``) only costs a different hash range.  Every document lands in
    exactly one role, which is why the roles cannot overlap.
    """
    v = int(digest(f'{seed}:{key}')[:16], 16) % 1_000_000
    for role, upto in thresholds:
        if v < upto:
            return role
    return thresholds[-1][0]


def text_content(value):
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, list):
        parts = []
        for item in value:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get('type') in ('text', 'input_text') and isinstance(item.get('text'), str):
                parts.append(item['text'])
            else:
                return None  # image/audio/tool data are not text corpus
        return '\n'.join(parts).strip()
    return None


def messages_from(value):
    if isinstance(value, str):
        try:
            decoded = json.loads(value)
        except (ValueError, TypeError):
            decoded = value
        if isinstance(decoded, list):
            value = decoded
        else:
            return [{'role': 'user', 'content': value.strip()}] if value.strip() else None
    if not isinstance(value, list) or not value:
        return None
    result = []
    for msg in value:
        if not isinstance(msg, dict):
            return None
        role = ROLES.get(msg.get('role', msg.get('from')))
        content = text_content(msg.get('content', msg.get('value')))
        if not role or content is None or not content:
            return None
        result.append({'role': role, 'content': content})
    return result if any(m['role'] == 'user' for m in result) else None


def thinking_response(reason, answer):
    return '<think>\n' + reason.strip() + '\n</think>\n\n' + answer.strip()


def extract(source, row):
    # Return (messages or None, raw document or None, dedup identity, response origin).
    if source.startswith('mimo_'):
        messages = messages_from(row.get('prompt') or row.get('messages'))
        p = None
    elif source == 'openthoughts':
        p = None
        messages = messages_from(row.get('conversations'))
        if messages:
            # The source-specific formatting instruction is replaced by the target model's format.
            system = text_content(row.get('system'))
            if system and 'begin_of_thought' not in system and messages[0]['role'] != 'system':
                messages.insert(0, {'role': 'system', 'content': system})
            for msg in messages:
                if msg['role'] != 'assistant':
                    continue
                c = msg['content']
                r = re.search(r'<\|?begin_of_thought\|?>(.*?)<\|?end_of_thought\|?>', c, re.S)
                a = re.search(r'<\|?begin_of_solution\|?>(.*?)<\|?end_of_solution\|?>', c, re.S)
                if r and a:
                    msg['content'] = thinking_response(r.group(1), a.group(1))
                elif 'begin_of_thought' in c or 'begin_of_solution' in c:
                    return None  # incomplete source-specific trace
    else:
        p = None
        messages = messages_from(row.get('conversations') or row.get('messages'))
    if not messages:
        return None
    if not p:
        p = '\n'.join(m['content'] for m in messages if m['role'] == 'user')
    if not p:
        return None
    if source.startswith('mimo_'):
        # Do not add a fabricated answer or execute any task/tool.
        if messages[-1]['role'] != 'user':
            return None
        origin = 'prompt_only'
    else:
        if messages[-1]['role'] != 'assistant':
            return None
        origin = 'dataset_response'
    return messages, None, p, origin


def choose_files(data, source):
    paths = sorted(p for p in data.glob(SPECS[source][1]) if p.is_file())
    if source == 'ja_magpie':
        # Use the same first sorted shard as get_datasets.py, even if the full
        # repository has already been downloaded.
        paths = paths[:1]
    if not paths:
        raise RuntimeError(f'No parquet files for {source}: {data / SPECS[source][1]}')
    return paths


def iter_rows(pq, paths, columns, seed):
    rng = random.Random(seed)
    # Mix row groups across all files. Never read all parquet files into RAM.
    groups = []
    for path in paths:
        pf = pq.ParquetFile(path)
        available = [c for c in columns if c in pf.schema_arrow.names]
        if not available:
            raise RuntimeError(f'Unexpected schema: {path}: {pf.schema_arrow.names}')
        groups.extend((path, i, available) for i in range(pf.num_row_groups))
    rng.shuffle(groups)
    for path, group, available in groups:
        pf = pq.ParquetFile(path)
        offset = 0
        for batch in pf.iter_batches(batch_size=64, row_groups=[group], columns=available):
            rows = batch.to_pylist()
            order = list(range(len(rows)))
            rng.shuffle(order)
            for i in order:
                yield path, group, offset + i, rows[i]
            offset += len(rows)


def closest_subset(pool, target):
    """Find the nearest attainable positive token sum for a small quota."""
    if not pool or target <= 0:
        return []
    lengths = [r['token_count'] for r in pool]
    limit = min(sum(lengths), target + max(lengths))
    mask = (1 << (limit + 1)) - 1
    reachable = 1
    history = []
    for i, n in enumerate(lengths):
        new = reachable | ((reachable << n) & mask)
        if new != reachable:
            history.append((i, reachable))
            reachable = new
        if (reachable >> target) & 1:
            break
    lower = (reachable & ((1 << (min(target, limit) + 1)) - 1)).bit_length() - 1
    above = reachable >> target
    upper = target + (above & -above).bit_length() - 1 if above else None
    choices = [n for n in (lower, upper) if n is not None and n > 0]
    if not choices:
        return []
    best = min(choices, key=lambda n: (abs(n - target), n > target, n))
    selected = []
    for i, before in reversed(history):
        if not ((before >> best) & 1):
            selected.append(pool[i])
            best -= lengths[i]
        if best == 0:
            break
    if best != 0:
        raise RuntimeError('Subset-sum reconstruction failed')
    return list(reversed(selected))


def pack_more(pool, chosen, target, *, label='quota'):
    # Preferred tolerance, not a hard condition on indivisible documents.
    # Never remove records from an earlier calibration stage.
    tolerance = max(64, math.ceil(target * 0.03))
    initial = list(chosen)
    base_total = sum(x['token_count'] for x in initial)
    used = {x['id'] for x in initial}
    available = [x for x in pool if x['id'] not in used]
    capacity = base_total + sum(x['token_count'] for x in available)
    if target > 0 and (capacity == 0 or capacity < target * 0.8):
        raise RuntimeError(f'{label}: insufficient usable pool: {capacity}/{target} tokens. '
                           'Increase --pool-factor/--scan-limit or reduce the corpus budget.')
    selection = list(initial)
    total = base_total
    remaining = list(available)
    while total < target - tolerance:
        gap = target - total
        fitting = [i for i, x in enumerate(remaining) if x['token_count'] <= gap + tolerance]
        if not fitting:
            break
        i = fitting[0] if gap > 8192 else min(fitting, key=lambda j: abs(gap - remaining[j]['token_count']))
        x = remaining.pop(i)
        selection.append(x)
        total += x['token_count']
    if abs(total - target) > tolerance or (target > 0 and not selection):
        # Retry from the immutable earlier stage, not a poor greedy choice.
        gap = target - base_total
        if 0 < gap <= 65536:
            extra = closest_subset(available, gap)
            alternative = initial + extra
            alt_total = base_total + sum(x['token_count'] for x in extra)
            if alternative and (not selection or abs(alt_total - target) < abs(total - target)):
                selection, total = alternative, alt_total
        # For large quotas, also consider one additional whole record.
        selected_ids = {x['id'] for x in selection}
        left = [x for x in available if x['id'] not in selected_ids]
        if left and total < target:
            x = min(left, key=lambda r: abs(target - total - r['token_count']))
            proposed = total + x['token_count']
            if not selection or abs(proposed - target) < abs(total - target):
                selection.append(x)
                total = proposed
    if target > 0 and not selection:
        raise RuntimeError(f'{label}: no usable sample selected')
    if abs(total - target) > tolerance:
        print(f'  WARNING {label}: selected {total}/{target} tokens '
              f'(delta {total-target:+d}); keeping complete records.', flush=True)
    else:
        print(f'  {label}: selected {total}/{target} tokens (delta {total-target:+d})', flush=True)
    chosen[:] = selection
    return list(chosen)


def write_jsonl(path, records):
    with path.open('w', encoding='utf-8') as f:
        for row in records:
            f.write(json.dumps(row, ensure_ascii=False, separators=(',', ':')) + '\n')


def report_rows(rows):
    sources = collections.defaultdict(lambda: {'samples': 0, 'tokens': 0})
    lengths = collections.Counter()
    origins = collections.Counter()
    for r in rows:
        n = r['token_count']
        sources[r['source']]['samples'] += 1
        sources[r['source']]['tokens'] += n
        bound = next((b for b in (512, 1024, 2048, 4096, 8192) if n <= b), 'over8192')
        lengths[str(bound)] += n
        origins[r['response_origin']] += n
    return {'samples': len(rows), 'tokens': sum(r['token_count'] for r in rows),
            'sources': dict(sources), 'length_bin_tokens': dict(lengths), 'origin_tokens': dict(origins)}


def main():
    # Keep the shell version's offline behavior, before importing HF libraries.
    os.environ.update({
        'HF_HUB_OFFLINE': '1',
        'HF_DATASETS_OFFLINE': '1',
        'TRANSFORMERS_OFFLINE': '1',
        'TOKENIZERS_PARALLELISM': 'false',
    })
    p = argparse.ArgumentParser(description='Build lightweight offline text PTQ corpora from local parquet files.')
    p.add_argument('--model', type=Path, help='Local original BF16 model directory (tokenizer only)')
    p.add_argument('--datasets', type=Path, default=ROOT / 'datasets')
    p.add_argument('--output', type=Path, default=ROOT / 'datasets' / 'corpus_lite')
    p.add_argument('--calibration-tokens', type=int, default=64000)
    p.add_argument('--validation-tokens', type=int, default=16000)
    p.add_argument('--test-tokens', type=int, default=16000)
    p.add_argument('--train-tokens', type=int, default=0,
                   help='Fourth role, disjoint from calibration/validation/test. Use it for '
                        'anything that must not see the calibration documents (RCO training, '
                        'a second quantiser fit, ...). 0 disables it and keeps the 3-role output.')
    p.add_argument('--min-length', type=int, default=32)
    p.add_argument('--max-length', type=int, default=8192)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--exclude-corpus', type=Path, action='append', default=[],
                   help='Existing corpus directory whose documents must NOT be selected again '
                        '(repeatable). A different --seed alone does not guarantee disjointness: '
                        'the same parquet pool is scanned, so rows can repeat.')
    p.add_argument('--pool-factor', type=float, default=3.0)
    p.add_argument('--scan-limit', type=int, default=50000, help='Maximum inspected rows per source; 0=unlimited')
    p.add_argument('--inspect', action='store_true', help='Show local schemas and file counts; no tokenizer needed')
    p.add_argument('--hash-inputs', action='store_true', help='Compute SHA256 of all used parquet files')
    p.add_argument('--trust-local-code', action='store_true', help='Allow explicitly trusted tokenizer code from local model directory')
    args = p.parse_args()
    try:
        import pyarrow.parquet as pq
        import pyarrow
    except ImportError:
        p.error('pyarrow is missing in the active Python environment')
    if not args.datasets.is_dir():
        p.error(f'Datasets not found: {args.datasets}')
    data = args.datasets.resolve()
    files = {s: choose_files(data, s) for s in SPECS}
    for s, paths in files.items():
        pf = pq.ParquetFile(paths[0])
        print(f'{s}: {len(paths)} parquet, {sum(x.stat().st_size for x in paths)/1e6:.1f} MB, '
              f'columns={pf.schema_arrow.names}', flush=True)
    print(f'Total selected Parquet: {sum(x.stat().st_size for paths in files.values() for x in paths)/1e6:.1f} MB', flush=True)
    if args.inspect:
        return
    if args.model is None or not args.model.is_dir():
        p.error('--model must specify a local original model directory')
    if min(args.calibration_tokens, args.validation_tokens, args.test_tokens) < 1000:
        p.error('Each token budget must be at least 1000')
    if not 1 <= args.min_length <= args.max_length or args.pool_factor < 1.5 or args.scan_limit < 0:
        p.error('Invalid length/pool/scan settings')
    output = args.output.resolve()
    if output.exists():
        p.error(f'Output already exists: {output} (use a new --output directory)')
    import transformers
    from transformers import AutoTokenizer
    model = args.model.resolve()
    tok = AutoTokenizer.from_pretrained(str(model), local_files_only=True,
                                       trust_remote_code=args.trust_local_code)
    if not tok.chat_template:
        raise RuntimeError('Target tokenizer has no chat_template; do not silently invent one.')
    limit = getattr(tok, 'model_max_length', None)
    if isinstance(limit, int) and 0 < limit < 10**9 and args.max_length > limit:
        p.error(f'--max-length exceeds tokenizer model_max_length={limit}')
    budgets = {'calibration': args.calibration_tokens, 'train': args.train_tokens,
               'validation': args.validation_tokens, 'test': args.test_tokens}
    active = tuple(s for s in SPLITS if budgets[s] > 0)
    total_budget = sum(budgets[s] for s in active)
    if total_budget <= 0:
        raise RuntimeError('every role has a zero token budget')
    # One role per document: cumulative hash thresholds proportional to the budgets.
    thresholds, cumulative = [], 0.0
    for role in active:
        cumulative += budgets[role] / total_budget
        thresholds.append((role, round(cumulative * 1_000_000)))
    thresholds[-1] = (thresholds[-1][0], 1_000_000)
    # Documents already used by another corpus, matched on the same key the corpus
    # writer uses (normalised rendered text).  Without this, a new --seed can still
    # select the same rows: the source parquet pool is unchanged.
    excluded = set()
    for corpus in args.exclude_corpus:
        corpus = Path(corpus)
        for split in SPLITS:
            path = corpus / f'{split}.jsonl'
            if not path.is_file():
                continue
            with path.open(encoding='utf-8') as handle:
                for line in handle:
                    if line.strip():
                        excluded.add(digest(canonical(json.loads(line)['text'])))
        print(f'excluding documents from {corpus}: {len(excluded)} hashes so far', flush=True)
    def staged(total):
        out = [n for n in (64000, 128000, 256000, 512000, 1024000) if n < total]
        out.append(total)
        return out

    stages = staged(args.calibration_tokens)
    train_stages = staged(args.train_tokens) if args.train_tokens else []
    manifest = {'schema_version': 1, 'seed': args.seed, 'model': str(model),
                'excluded_corpora': [str(Path(x).resolve()) for x in args.exclude_corpus],
                'transformers_version': transformers.__version__, 'pyarrow_version': pyarrow.__version__,
                'tokenizer_class': type(tok).__name__, 'chat_template_sha256': digest(json.dumps(tok.chat_template, sort_keys=True)),
                'tokenizer_files': {}, 'budgets': budgets, 'calibration_stages': stages,
                'max_length': args.max_length, 'min_length': args.min_length,
                'weights_percent': {s: v[0] for s, v in SPECS.items()},
                'split_policy': 'normalized exact question/document hash, seeded buckets '
                                'proportional to the role budgets (one role per document, '
                                'so roles are disjoint by construction)',
                'tokenization': 'chat template once; encode(text, add_special_tokens=False); input_ids authoritative',
                'mimo_policy': 'prompt only; teacher generation not performed',
                'vision_policy': 'text only; no image calibration',
                'profile': 'lite_3_repos',
                'quota_policy': '3% preferred (min 64 tokens); nearest whole-record subset fallback; '
                                'warn on remaining deviation; reject pools below 80% of quota',
                'sources': {}, 'outputs': {}}
    for path in sorted(model.glob('*')):
        if path.is_file() and (path.name.startswith(('tokenizer', 'chat_template', 'special_tokens', 'vocab', 'merges', 'added_tokens')) or path.name in ('config.json', 'generation_config.json')):
            manifest['tokenizer_files'][path.name] = hash_file(path)
    all_selected = {name: [] for name in active}
    stage_rows = {n: [] for n in stages}
    train_stage_rows = {n: [] for n in train_stages}
    seen = set()
    for source, (percent, _, cols) in SPECS.items():
        targets = {s: round(budgets[s] * percent / 100) for s in active}
        # Extra short records help fill small validation/test and nested quotas.
        pool_goals = {s: math.ceil(max(targets[s] * args.pool_factor, targets[s] + 2 * args.max_length)) for s in active}
        pools = {s: [] for s in active}
        totals = dict.fromkeys(active, 0)
        skips = collections.Counter()
        scanned = 0
        print(f'Collecting {source}: {targets}', flush=True)
        for path, group, offset, row in iter_rows(pq, files[source], cols, int(digest(f'{args.seed}:{source}')[:16], 16)):
            if all(totals[s] >= pool_goals[s] for s in active):
                break
            if args.scan_limit and scanned >= args.scan_limit:
                break
            scanned += 1
            extracted = extract(source, row)
            if not extracted:
                skips['invalid_or_nontext'] += 1
                continue
            messages, document, identity, origin = extracted
            key = digest(canonical(identity))
            split = split_of(key, args.seed, thresholds)
            if totals[split] >= pool_goals[split]:
                continue
            if key in seen:
                skips['duplicate'] += 1
                continue
            if len(identity) > 2_000_000 or (messages and sum(len(m['content']) for m in messages) > 2_000_000):
                skips['too_large'] += 1
                continue
            if messages:
                rendered = tok.apply_chat_template(messages, tokenize=False,
                    add_generation_prompt=(origin == 'prompt_only'))
                if not isinstance(rendered, str):
                    raise RuntimeError('Expected text from apply_chat_template')
                # Prevent a template from silently discarding known reasoning content.
                for m in messages:
                    if m['role'] == 'assistant':
                        c = m['content']
                        r = re.search(r'<think>(.*?)</think>', c, re.S)
                        if r and r.group(1).strip() and canonical(r.group(1)) not in canonical(rendered):
                            raise RuntimeError(f'{source}: target chat template discarded reasoning. Inspect tokenizer template.')
            else:
                rendered = document
            if excluded and digest(canonical(rendered)) in excluded:
                skips['already_in_excluded_corpus'] += 1
                continue
            ids = tok.encode(rendered, add_special_tokens=False, truncation=False, verbose=False)
            n = len(ids)
            if not args.min_length <= n <= args.max_length:
                skips['length'] += 1
                continue  # keep whole conversations/documents, no silent truncation
            record = {'id': key, 'source': source, 'split': split, 'text': rendered,
                      'input_ids': ids, 'token_count': n, 'response_origin': origin,
                      'source_file': str(path.relative_to(data)), 'row_group': group, 'row_in_group': offset}
            if messages:
                record['messages'] = messages
            pools[split].append(record)
            totals[split] += n
            seen.add(key)
        print(f'  scanned={scanned} pool_tokens={totals} skipped={dict(skips)}', flush=True)
        for split in active:
            if split in ('calibration', 'train'):
                chosen = []
                split_stages = stages if split == 'calibration' else train_stages
                split_rows = stage_rows if split == 'calibration' else train_stage_rows
                for budget in split_stages:
                    records = pack_more(pools[split], chosen, round(budget * percent / 100),
                                        label=f'{source}/{split}/{budget}')
                    split_rows[budget].extend(records)
                all_selected[split].extend(chosen)
            else:
                all_selected[split].extend(pack_more(pools[split], [], targets[split],
                                                     label=f'{source}/{split}'))
        manifest['sources'][source] = {'files': [{'path': str(f.relative_to(data)), 'bytes': f.stat().st_size,
                    **({'sha256': hash_file(f)} if args.hash_inputs else {})} for f in files[source]],
                    'scanned_rows': scanned, 'pool_tokens': totals, 'skipped': dict(skips)}
    # Shuffle consistently by identity; subsets are nested by ID, not file prefix.
    def order(rows):
        return sorted(rows, key=lambda r: digest(f"{args.seed}:order:{r['id']}"))
    ids_by_split = {s: {r['id'] for r in rows} for s, rows in all_selected.items()}
    for s, rows in all_selected.items():
        if len(ids_by_split[s]) != len(rows):
            raise RuntimeError(f'Duplicate within {s}')
    for i, s in enumerate(active):
        for t in active[i+1:]:
            if ids_by_split[s] & ids_by_split[t]:
                raise RuntimeError(f'Split leakage: {s}/{t}')
    for a, b in zip(stages, stages[1:]):
        if not {r['id'] for r in stage_rows[a]} <= {r['id'] for r in stage_rows[b]}:
            raise RuntimeError('Calibration subsets are not nested')
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix='.corpus-build-', dir=output.parent))
    try:
        def emit(name, rows, target):
            path = tmp / name
            write_jsonl(path, order(rows))
            report = report_rows(rows)
            report['target_tokens'] = target
            report['delta_tokens'] = report['tokens'] - target
            for source, (percent, _, _) in SPECS.items():
                actual = report['sources'].setdefault(source, {'samples': 0, 'tokens': 0})
                actual['target_tokens'] = round(target * percent / 100)
                actual['delta_tokens'] = actual['tokens'] - actual['target_tokens']
            manifest['outputs'][name] = {**report, 'sha256': hash_file(path)}
            print(f"{name}: {len(rows)} samples, {manifest['outputs'][name]['tokens']} tokens", flush=True)
        for n in stages:
            suffix = f'{n//1000}k' if n % 1000 == 0 else str(n)
            emit(f'calibration_{suffix}.jsonl', stage_rows[n], n)
        for n in train_stages:
            suffix = f'{n//1000}k' if n % 1000 == 0 else str(n)
            emit(f'train_{suffix}.jsonl', train_stage_rows[n], n)
        for s in active:
            emit(s + '.jsonl', all_selected[s], budgets[s])
        requests = [{'id': r['id'], 'source': r['source'], 'split': r['split'],
                     'messages': r['messages'], 'text': r['text'], 'input_ids': r['input_ids'],
                     'token_count': r['token_count']} for s in active for r in all_selected[s]
                    if r['response_origin'] == 'prompt_only']
        write_jsonl(tmp / 'mimo_teacher_requests.jsonl', order(requests))
        manifest['mimo_teacher_requests'] = {'samples': len(requests),
                                             'sha256': hash_file(tmp / 'mimo_teacher_requests.jsonl')}
        (tmp / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        if output.exists():
            raise RuntimeError(f'Output appeared during build: {output}')
        tmp.rename(output)
    finally:
        if tmp.exists():
            shutil.rmtree(tmp)
    print(f'OK: {output}', flush=True)


if __name__ == '__main__':
    main()
