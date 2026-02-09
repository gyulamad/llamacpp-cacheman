#!/usr/bin/env python3
"""
llama-cache-manager.py - Manage llama.cpp cache folder

Usage:
    python llama_cache_manager.py [-l | --list] [-v | --verbose]
                                  [--clean-complete] [--force] [--dry-run]

Features:
  - List models with completion status, shards, size, partial counts
  - Clean partials only for complete models (--clean-complete)
  - Clean all partials (--force)
  - Dry-run to preview deletions

Default: list models
"""

import sys
import os
from pathlib import Path
from collections import defaultdict
import re
import argparse

PARTIAL_SUFFIXES = {"incomplete", "part", "tmp", "downloadInProgress", "partial", "etag"}


def human_size(bytes_size: int) -> str:
    """Pure-Python human-readable size"""
    for unit, div in [("GiB", 1 << 30), ("MiB", 1 << 20), ("KiB", 1 << 10)]:
        if bytes_size >= div:
            return f"{bytes_size / div:.1f} {unit}"
    return f"{bytes_size} B"


def collect_gguf_files(cache_dir: Path) -> list:
    """Collect all .gguf files, handle empty dir"""
    return list(cache_dir.rglob("*.gguf")) if cache_dir.exists() else []


def group_models(gguf_files: list) -> dict:
    """Group .gguf files into models, handle malformed names"""
    model_data = defaultdict(lambda: {"files": [], "expected": 0, "found": 0, "size": 0})

    shard_pattern = re.compile(r"^(.*)-(\d+)-of-(\d+)\.gguf$")
    single_pattern = re.compile(r"^(.*)\.gguf$")

    for path in gguf_files:
        name = path.name
        size = path.stat().st_size if path.exists() else 0

        m_shard = shard_pattern.match(name)
        if m_shard:
            base, _, total = m_shard.groups()
            model_data[base]["files"].append(path)
            model_data[base]["expected"] = int(total)
            model_data[base]["found"] += 1
            model_data[base]["size"] += size
            continue

        m_single = single_pattern.match(name)
        if m_single:
            base = m_single.group(1)
            model_data[base]["files"].append(path)
            model_data[base]["expected"] = 1
            model_data[base]["found"] = 1
            model_data[base]["size"] = size

    return model_data


def collect_partials(cache_dir: Path, model_data: dict = None, only_complete: bool = False, verbose: bool = False) -> list:
    """Collect partial files, with option for only complete models"""
    partials = []
    if only_complete:
        for base, data in model_data.items():
            if data["found"] == data["expected"] and data["expected"] > 0:
                if verbose:
                    print(f"Scanning partials for complete model: {base}")
                for suf in PARTIAL_SUFFIXES:
                    partials.extend(cache_dir.rglob(f"*{base}*.{suf}"))
                    partials.extend(cache_dir.rglob(f"*{base}*.*.{suf}"))
    else:
        if verbose:
            print("Scanning all partials")
        for suf in PARTIAL_SUFFIXES:
            partials.extend(cache_dir.rglob(f"*.{suf}"))

    # Filter out manifest files (these are legitimate metadata, not partials)
    partials = [p for p in partials if not (p.name.startswith("manifest=") and p.suffix == ".json")]
    
    return sorted(set(partials))  # dedup


def list_models(cache_dir: Path, model_data: dict, verbose: bool = False):
    """Print the list of models"""
    if not model_data:
        print("No models found.")
        return

    print("\nCached models:")
    print("-" * 80)

    for base, data in sorted(model_data.items()):
        complete = data["found"] == data["expected"] and data["expected"] > 0
        color = "\033[1;32m" if complete else "\033[1;31m"
        status = "COMPLETE" if complete else f"INCOMPLETE ({data['found']}/{data['expected']})"

        print(f"{color}{base} {status}\033[0m")
        print(f"  Shards: {data['found']} / {data['expected'] or '?'}")
        print(f"  Size:   {human_size(data['size'])}")

        # Partial count (fast per-model)
        partial_count = len(collect_partials(cache_dir, {base: data}, only_complete=False))
        if partial_count:
            print(f"  + {partial_count} partial/temp file(s)")

        print()


def cleanup(cache_dir: Path, dry_run: bool = False, only_complete: bool = False, verbose: bool = False):
    gguf_files = collect_gguf_files(cache_dir)
    model_data = group_models(gguf_files)
    partials = collect_partials(cache_dir, model_data, only_complete=only_complete, verbose=verbose)

    if not partials:
        print("No partial/temp files found to delete.")
        return

    print(f"Found {len(partials)} partial/temp files:")
    for p in partials:
        size = p.stat().st_size if p.exists() else 0
        print(f"  {p}  ({human_size(size)})")

    if dry_run:
        print("\nDry-run: nothing deleted.")
        return

    confirm = input("\nReally delete these files? (y/N): ").strip().lower()
    if confirm not in ("y", "yes"):
        print("Aborted — no changes made.")
        return

    deleted = 0
    failed = 0
    for p in partials:
        try:
            p.unlink(missing_ok=True)
            deleted += 1
            print(f"Deleted: {p}")
        except PermissionError:
            print(f"Permission denied: {p}")
            failed += 1
        except Exception as e:
            print(f"Failed to delete {p}: {e}")
            failed += 1

    print(f"\nCleanup finished. Deleted {deleted} files. Failed {failed}.")


def main():
    parser = argparse.ArgumentParser(
        description="Manage llama.cpp GGUF cache",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  ./llama_cache_manager.py -l -v                  # list with verbose
  ./llama_cache_manager.py                        # default list
  ./llama_cache_manager.py --force                # delete all partials (confirm)
  ./llama_cache_manager.py --clean-complete       # delete partials for complete models (confirm)
  ./llama_cache_manager.py --force --dry-run      # preview all deletions
"""
    )
    parser.add_argument("-l", "--list", action="store_true", help="List models (default)")
    parser.add_argument("-v", "--verbose", action="store_true", help="Show debug info")
    parser.add_argument("--clean-complete", action="store_true", help="Clean partials for complete models")
    parser.add_argument("--force", action="store_true", help="Clean all partials")
    parser.add_argument("--dry-run", action="store_true", help="Preview deletions")

    args = parser.parse_args()

    cache_dir = Path(os.environ.get("LLAMA_CACHE", Path.home() / ".cache" / "llama.cpp"))
    if not cache_dir.exists() or not cache_dir.is_dir():
        print(f"Cache directory not found or not a directory: {cache_dir}")
        return 1

    if args.verbose:
        print(f"Cache directory: {cache_dir}")

    # Default to list if no action
    if not (args.force or args.clean_complete or args.list):
        args.list = True

    # Collect data once for efficiency
    gguf_files = collect_gguf_files(cache_dir)
    model_data = group_models(gguf_files)

    if args.list:
        list_models(cache_dir, model_data, args.verbose)

    if args.force or args.clean_complete:
        cleanup(cache_dir, args.dry_run, only_complete=args.clean_complete, verbose=args.verbose)

    return 0


if __name__ == "__main__":
    sys.exit(main())