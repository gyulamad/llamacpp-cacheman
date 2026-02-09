# llama-cache-manager

A Python tool to manage llama.cpp GGUF cache files.

## Features

- List cached models with completion status, shards, and sizes
- Clean partial/temp files for complete models only (`--clean-complete`)
- Clean all partial/temp files (`--force`)
- Dry-run mode to preview deletions (`--dry-run`)
- **Preserves manifest files** - JSON metadata files are kept as they're legitimate

### What Files Are Cleaned?

**Partial/temporary files** (deleted based on flags):
- `.partial`, `.tmp`, `.part` - Download in progress
- `.downloadInProgress` - Active download marker
- `.incomplete` - Incomplete download marker
- `.etag` - HTTP ETag cache

**Legitimate files** (always preserved):
- `.gguf` - Model files
- `manifest=*.json` - Model metadata files
- Any file without a partial suffix

## Installation

```bash
# Install dependencies
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Usage

```bash
# List models (default)
./llama_cache_manager.py
./llama_cache_manager.py -l -v  # verbose

# Clean partials for complete models
./llama_cache_manager.py --clean-complete

# Clean all partials (with confirmation)
./llama_cache_manager.py --force

# Preview deletions (dry-run)
./llama_cache_manager.py --force --dry-run
```

## Environment Variables

- `LLAMA_CACHE` - Override default cache directory (default: `~/.cache/llama.cpp`)

## Testing

Run tests with coverage:

```bash
# Run tests with coverage report
./run-tests.sh -v

# Run tests without coverage
./run-tests.sh --no-cov -v

# Run specific test
./run-tests.sh test_llama_cache_manager.py::test_human_size -v
```

Coverage reports are generated in:
- Terminal output (shows missing lines)
- `htmlcov/index.html` (detailed HTML report)

## Coverage

Current test coverage:

```bash
./run-tests.sh -v
```

This will show:
- Line-by-line coverage percentages
- Missing lines that need test coverage
- HTML report in `htmlcov/` directory

## Development

```bash
# Run all tests with verbose output
./run-tests.sh -v

# Run specific test file
./run-tests.sh test_llama_cache_manager.py -v

# View HTML coverage report
open htmlcov/index.html  # macOS
xdg-open htmlcov/index.html  # Linux
```