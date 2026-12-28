#!/usr/bin/env python3
"""Download the three lightweight PTQ datasets (Parquet files only)."""

import argparse
from fnmatch import fnmatchcase
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# (repository, revision, allowed Parquet paths, local directory, max files)
# None means keep all explicitly listed files; 1 means the first sorted shard.
SOURCES = (
    (
        'XiaomiMiMo/MiMo-V2.6-RL-oss',
        'main',
        ('general/train.parquet', 'code.parquet', 'webdev.parquet'),
        'mimo-rl',
        None,
    ),
    (
        'open-thoughts/OpenThoughts-114k',
        'main',
        ('data/train-00000-of-00006.parquet',),
        'openthoughts',
        1,
    ),
    (
        'llm-jp/magpie-sft-v1.0',
        'refs/convert/parquet',
        ('*.parquet',),
        'ja-magpie',
        1,
    ),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--datasets', type=Path, default=ROOT / 'datasets',
                        help='Download root (default: repository/datasets)')
    parser.add_argument('--dry-run', action='store_true',
                        help='Resolve remote Parquet filenames and sizes without downloading')
    parser.add_argument('--max-workers', type=int, default=8,
                        help='Maximum parallel download workers (default: 8)')
    args = parser.parse_args()
    if args.max_workers < 1:
        parser.error('--max-workers must be positive')

    try:
        from huggingface_hub import HfApi, snapshot_download
    except ImportError:
        parser.error('huggingface_hub is missing in the active Python environment')

    data = args.datasets.resolve()
    api = HfApi()
    jobs = []
    total_bytes = 0
    # Resolve every pattern before downloading anything, and pin each revision.
    for repo, revision, patterns, subdir, max_files in SOURCES:
        info = api.dataset_info(repo, revision=revision, files_metadata=True)
        if not info.sha or info.siblings is None:
            raise RuntimeError(f'Cannot resolve repository files: {repo}@{revision}')
        available = {f.rfilename: f for f in info.siblings
                     if f.rfilename.endswith('.parquet')}
        selected = set()
        for pattern in patterns:
            matched = {name for name in available if fnmatchcase(name, pattern)}
            if not matched:
                raise RuntimeError(f'No Parquet matches {repo}@{revision}: {pattern}')
            selected.update(matched)
        files = sorted(selected)
        if max_files is not None:
            files = files[:max_files]
        sizes = [available[name].size for name in files]
        if all(size is not None for size in sizes):
            size_bytes = sum(sizes)
            total_bytes += size_bytes
            size_text = f'{size_bytes / 1e9:.3f} GB'
        else:
            size_bytes = None
            size_text = 'unknown size'
        print(f'{repo}@{info.sha}: {len(files)} Parquet, {size_text}', flush=True)
        for name in files:
            print(f'  {name}', flush=True)
        jobs.append((repo, info.sha, files, data / subdir, size_bytes))

    prefix = 'Known total' if any(job[4] is None for job in jobs) else 'Total'
    print(f'{prefix}: {total_bytes / 1e9:.3f} GB (remote payload, before cache reuse)', flush=True)
    if args.dry_run:
        return

    data.mkdir(parents=True, exist_ok=True)
    for repo, revision, files, dest, _ in jobs:
        print(f'Downloading {repo} -> {dest}', flush=True)
        snapshot_download(
            repo_id=repo,
            repo_type='dataset',
            revision=revision,
            allow_patterns=files,
            local_dir=dest,
            max_workers=args.max_workers,
        )
        missing = [name for name in files if not (dest / name).is_file()]
        if missing:
            raise RuntimeError(f'Missing downloaded files in {dest}: {missing}')
    print(f'OK: {data}', flush=True)


if __name__ == '__main__':
    main()
