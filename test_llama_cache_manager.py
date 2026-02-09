#!/usr/bin/env python3
"""
Unit tests for llama-cache-manager.py
Run with: pytest test_llama_cache_manager.py -v
"""

import pytest
from pathlib import Path
from collections import defaultdict
import re
from unittest.mock import patch

# Import functions from your script
# (adjust path if needed — assuming same directory)
from llama_cache_manager import (
    human_size,
    collect_gguf_files,
    group_models,
    collect_partials,
    PARTIAL_SUFFIXES,
)


# ── Fixtures ────────────────────────────────────────────────────────────────

@pytest.fixture
def temp_cache(tmp_path: Path):
    """Create temporary cache directory with fake GGUF files"""
    cache = tmp_path / "llama.cpp"
    cache.mkdir()

    # Single file model
    (cache / "modelA.Q4_K_M.gguf").write_bytes(b"\x00" * 1024 * 1024)     # ~1 MiB

    # Sharded model (3 parts)
    (cache / "modelB-Q5_K-00001-of-00003.gguf").write_bytes(b"\x00" * 2 * 1024 * 1024)
    (cache / "modelB-Q5_K-00002-of-00003.gguf").write_bytes(b"\x00" * 2 * 1024 * 1024)
    (cache / "modelB-Q5_K-00003-of-00003.gguf").write_bytes(b"\x00" * 2 * 1024 * 1024)

    # Incomplete shard (missing last part)
    (cache / "modelC-Q4_0-00001-of-00004.gguf").write_bytes(b"\x00" * 1024 * 1024)

    # Partial files
    (cache / "modelA.Q4_K_M.gguf.etag").write_text("fake-etag")
    (cache / "modelB-Q5_K-00001-of-00003.gguf.partial").write_text("partial")
    (cache / "random.tmp").write_text("junk")

    return cache


# ── Tests ───────────────────────────────────────────────────────────────────

def test_human_size():
    assert human_size(0) == "0 B"
    assert human_size(512) == "512 B"
    assert human_size(1024) == "1.0 KiB"
    assert human_size(1536) == "1.5 KiB"
    assert human_size(2**20) == "1.0 MiB"
    assert human_size(3 * 2**20) == "3.0 MiB"
    assert human_size(2**30) == "1.0 GiB"
    assert human_size(5 * 2**30) == "5.0 GiB"


def test_collect_gguf_files(temp_cache):
    files = collect_gguf_files(temp_cache)
    assert len(files) == 5
    names = {f.name for f in files}
    assert "modelA.Q4_K_M.gguf" in names
    assert "modelB-Q5_K-00003-of-00003.gguf" in names
    assert "random.tmp" not in names


def test_group_models(temp_cache):
    files = collect_gguf_files(temp_cache)
    models = group_models(files)

    assert len(models) == 3

    # Complete single-file model
    a = models["modelA.Q4_K_M"]
    assert a["found"] == 1
    assert a["expected"] == 1
    assert a["size"] == 1024 * 1024

    # Complete sharded model
    b = models["modelB-Q5_K"]
    assert b["found"] == 3
    assert b["expected"] == 3
    assert b["size"] == 6 * 1024 * 1024

    # Incomplete sharded model
    c = models["modelC-Q4_0"]
    assert c["found"] == 1
    assert c["expected"] == 4


@pytest.mark.parametrize("only_complete", [False, True])
def test_collect_partials(temp_cache, only_complete):
    files = collect_gguf_files(temp_cache)
    models = group_models(files)

    partials = collect_partials(temp_cache, models, only_complete=only_complete)

    if only_complete:
        # Should find partials only for complete models (modelA + modelB)
        expected = 2
        assert len(partials) == expected, f"Expected {expected}, got {len(partials)}"
        names = {p.name for p in partials}
        assert "modelA.Q4_K_M.gguf.etag" in names
        assert "modelB-Q5_K-00001-of-00003.gguf.partial" in names
        assert "random.tmp" not in names
    else:
        # All partials
        assert len(partials) >= 3
        names = {p.name for p in partials}
        assert "modelA.Q4_K_M.gguf.etag" in names
        assert "modelB-Q5_K-00001-of-00003.gguf.partial" in names
        assert "random.tmp" in names


def test_regex_edge_cases():
    """Test that regex handles various naming patterns"""
    test_names = [
        "llama-7b.Q4_K_M.gguf",                             # single
        "Mistral-7B-Instruct-v0.3-Q5_K_M-00001-of-00002.gguf",  # sharded
        "very-long-name-with-dashes-and_numbers-12345-Q8_0.gguf",  # single long
        "model-with-dot.in.name.Q4_0.gguf",                  # dot in base
        "shard-with-leading-zero-00001-of-00010.gguf",       # leading zeros
        "no-number.gguf",                                    # single
    ]

    for name in test_names:
        if "-of-" in name and re.search(r"-\d+-of-\d+\.gguf$", name):
            m = re.match(r"^(.*)-(\d+)-of-(\d+)\.gguf$", name)
            assert m is not None, f"Sharded pattern failed: {name}"
        else:
            m = re.match(r"^(.*)\.gguf$", name)
            assert m is not None, f"Single pattern failed: {name}"


def test_empty_cache(tmp_path):
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    files = collect_gguf_files(empty_dir)
    assert len(files) == 0
    models = group_models(files)
    assert len(models) == 0


def test_nonexistent_cache():
    nonexistent = Path("/does/not/exist/llama.cpp")
    files = collect_gguf_files(nonexistent)
    assert len(files) == 0


# ── Integration Tests ───────────────────────────────────────────────────────

def test_list_models_with_complete_and_incomplete(temp_cache, capsys):
    """Test listing models shows correct status"""
    from llama_cache_manager import list_models
    
    files = collect_gguf_files(temp_cache)
    models = group_models(files)
    
    list_models(temp_cache, models)
    
    captured = capsys.readouterr()
    assert "COMPLETE" in captured.out
    assert "INCOMPLETE" in captured.out
    assert "modelA.Q4_K_M" in captured.out
    assert "modelB-Q5_K" in captured.out
    assert "modelC-Q4_0" in captured.out


def test_list_models_empty_cache(capsys):
    """Test listing when no models exist"""
    from llama_cache_manager import list_models
    
    list_models(Path("/tmp/empty"), {})
    
    captured = capsys.readouterr()
    assert "No models found" in captured.out


def test_list_models_verbose(temp_cache, capsys):
    """Test verbose listing"""
    from llama_cache_manager import list_models
    
    files = collect_gguf_files(temp_cache)
    models = group_models(files)
    
    list_models(temp_cache, models, verbose=True)
    
    captured = capsys.readouterr()
    assert "modelA" in captured.out


def test_cleanup_dry_run(temp_cache, capsys):
    """Test cleanup in dry-run mode (no actual deletions)"""
    from llama_cache_manager import cleanup
    
    cleanup(temp_cache, dry_run=True, only_complete=False)
    
    captured = capsys.readouterr()
    assert "Found 3 partial/temp files" in captured.out
    assert "Dry-run: nothing deleted" in captured.out
    
    # Verify files still exist
    assert (temp_cache / "modelA.Q4_K_M.gguf.etag").exists()
    assert (temp_cache / "random.tmp").exists()


def test_cleanup_only_complete_dry_run(temp_cache, capsys):
    """Test cleanup of only complete models in dry-run"""
    from llama_cache_manager import cleanup
    
    cleanup(temp_cache, dry_run=True, only_complete=True)
    
    captured = capsys.readouterr()
    assert "Found 2 partial/temp files" in captured.out
    assert "Dry-run: nothing deleted" in captured.out


def test_cleanup_no_partials(tmp_path, capsys):
    """Test cleanup when no partials exist"""
    from llama_cache_manager import cleanup
    
    cache = tmp_path / "clean"
    cache.mkdir()
    (cache / "model.gguf").write_bytes(b"\x00" * 1024)
    
    cleanup(cache, dry_run=False, only_complete=False)
    
    captured = capsys.readouterr()
    assert "No partial/temp files found" in captured.out


def test_cleanup_with_confirmation_yes(temp_cache, monkeypatch, capsys):
    """Test cleanup with user confirmation (yes)"""
    from llama_cache_manager import cleanup
    
    # Simulate user typing 'y'
    monkeypatch.setattr('builtins.input', lambda _: 'y')
    
    cleanup(temp_cache, dry_run=False, only_complete=False)
    
    captured = capsys.readouterr()
    assert "Deleted 3 files" in captured.out
    
    # Verify files are deleted
    assert not (temp_cache / "modelA.Q4_K_M.gguf.etag").exists()
    assert not (temp_cache / "random.tmp").exists()
    assert not (temp_cache / "modelB-Q5_K-00001-of-00003.gguf.partial").exists()


def test_cleanup_with_confirmation_no(temp_cache, monkeypatch, capsys):
    """Test cleanup with user confirmation (no)"""
    from llama_cache_manager import cleanup
    
    # Simulate user typing 'n'
    monkeypatch.setattr('builtins.input', lambda _: 'n')
    
    cleanup(temp_cache, dry_run=False, only_complete=False)
    
    captured = capsys.readouterr()
    assert "Aborted" in captured.out
    
    # Verify files still exist
    assert (temp_cache / "modelA.Q4_K_M.gguf.etag").exists()
    assert (temp_cache / "random.tmp").exists()


def test_cleanup_only_complete_preserves_incomplete_partials(temp_cache, monkeypatch, capsys):
    """CRITICAL: Verify incomplete model partials are preserved"""
    from llama_cache_manager import cleanup
    
    # Add partial for incomplete model
    (temp_cache / "modelC-Q4_0-00001-of-00004.gguf.partial").write_text("partial-incomplete")
    
    # Simulate user typing 'y'
    monkeypatch.setattr('builtins.input', lambda _: 'y')
    
    cleanup(temp_cache, dry_run=False, only_complete=True)
    
    captured = capsys.readouterr()
    
    # Should only delete partials for complete models (modelA + modelB)
    assert not (temp_cache / "modelA.Q4_K_M.gguf.etag").exists()
    assert not (temp_cache / "modelB-Q5_K-00001-of-00003.gguf.partial").exists()
    
    # CRITICAL: Incomplete model's partial should still exist
    assert (temp_cache / "modelC-Q4_0-00001-of-00004.gguf.partial").exists()
    
    # random.tmp should also be preserved (not associated with complete model)
    assert (temp_cache / "random.tmp").exists()


def test_cleanup_force_deletes_all_partials(temp_cache, monkeypatch, capsys):
    """Test --force deletes ALL partials including incomplete"""
    from llama_cache_manager import cleanup
    
    # Add partial for incomplete model
    (temp_cache / "modelC-Q4_0-00001-of-00004.gguf.partial").write_text("partial-incomplete")
    
    # Simulate user typing 'yes'
    monkeypatch.setattr('builtins.input', lambda _: 'yes')
    
    cleanup(temp_cache, dry_run=False, only_complete=False)
    
    captured = capsys.readouterr()
    
    # ALL partials should be deleted
    assert not (temp_cache / "modelA.Q4_K_M.gguf.etag").exists()
    assert not (temp_cache / "modelB-Q5_K-00001-of-00003.gguf.partial").exists()
    assert not (temp_cache / "modelC-Q4_0-00001-of-00004.gguf.partial").exists()
    assert not (temp_cache / "random.tmp").exists()


def test_cleanup_permission_error(temp_cache, monkeypatch, capsys):
    """Test cleanup handles permission errors gracefully"""
    from llama_cache_manager import cleanup
    
    # Simulate user typing 'y'
    monkeypatch.setattr('builtins.input', lambda _: 'y')
    
    # Make one file raise PermissionError
    original_unlink = Path.unlink
    def mock_unlink(self, missing_ok=False):
        if "etag" in str(self):
            raise PermissionError("Access denied")
        original_unlink(self, missing_ok=missing_ok)
    
    monkeypatch.setattr(Path, 'unlink', mock_unlink)
    
    cleanup(temp_cache, dry_run=False, only_complete=False)
    
    captured = capsys.readouterr()
    assert "Permission denied" in captured.out
    assert "Failed 1" in captured.out


def test_main_default_list(temp_cache, monkeypatch, capsys):
    """Test main() defaults to listing models"""
    from llama_cache_manager import main
    
    monkeypatch.setenv("LLAMA_CACHE", str(temp_cache))
    monkeypatch.setattr('sys.argv', ['llama_cache_manager.py'])
    
    result = main()
    
    assert result == 0
    captured = capsys.readouterr()
    assert "Cached models:" in captured.out
    assert "modelA" in captured.out


def test_main_list_flag(temp_cache, monkeypatch, capsys):
    """Test main() with --list flag"""
    from llama_cache_manager import main
    
    monkeypatch.setenv("LLAMA_CACHE", str(temp_cache))
    monkeypatch.setattr('sys.argv', ['llama_cache_manager.py', '--list'])
    
    result = main()
    
    assert result == 0
    captured = capsys.readouterr()
    assert "Cached models:" in captured.out


def test_main_verbose(temp_cache, monkeypatch, capsys):
    """Test main() with verbose flag"""
    from llama_cache_manager import main
    
    monkeypatch.setenv("LLAMA_CACHE", str(temp_cache))
    monkeypatch.setattr('sys.argv', ['llama_cache_manager.py', '-v'])
    
    result = main()
    
    assert result == 0
    captured = capsys.readouterr()
    assert f"Cache directory: {temp_cache}" in captured.out


def test_main_dry_run(temp_cache, monkeypatch, capsys):
    """Test main() with --dry-run"""
    from llama_cache_manager import main
    
    monkeypatch.setenv("LLAMA_CACHE", str(temp_cache))
    monkeypatch.setattr('sys.argv', ['llama_cache_manager.py', '--force', '--dry-run'])
    
    result = main()
    
    assert result == 0
    captured = capsys.readouterr()
    assert "Dry-run: nothing deleted" in captured.out


def test_main_clean_complete(temp_cache, monkeypatch, capsys):
    """Test main() with --clean-complete"""
    from llama_cache_manager import main
    
    monkeypatch.setenv("LLAMA_CACHE", str(temp_cache))
    monkeypatch.setattr('sys.argv', ['llama_cache_manager.py', '--clean-complete', '--dry-run'])
    
    result = main()
    
    assert result == 0
    captured = capsys.readouterr()
    assert "Found 2 partial/temp files" in captured.out


def test_main_force(temp_cache, monkeypatch, capsys):
    """Test main() with --force"""
    from llama_cache_manager import main
    
    monkeypatch.setenv("LLAMA_CACHE", str(temp_cache))
    monkeypatch.setattr('sys.argv', ['llama_cache_manager.py', '--force', '--dry-run'])
    
    result = main()
    
    assert result == 0
    captured = capsys.readouterr()
    assert "Found 3 partial/temp files" in captured.out


def test_main_cache_not_found(tmp_path, monkeypatch, capsys):
    """Test main() when cache directory doesn't exist"""
    from llama_cache_manager import main
    
    fake_cache = tmp_path / "nonexistent"
    monkeypatch.setenv("LLAMA_CACHE", str(fake_cache))
    monkeypatch.setattr('sys.argv', ['llama_cache_manager.py'])
    
    result = main()
    
    assert result == 1
    captured = capsys.readouterr()
    assert "Cache directory not found" in captured.out


def test_main_list_and_cleanup_combined(temp_cache, monkeypatch, capsys):
    """Test main() can both list and cleanup in one run"""
    from llama_cache_manager import main
    
    monkeypatch.setenv("LLAMA_CACHE", str(temp_cache))
    monkeypatch.setattr('sys.argv', ['llama_cache_manager.py', '--list', '--force', '--dry-run'])
    
    result = main()
    
    assert result == 0
    captured = capsys.readouterr()
    # Should show both listing and cleanup
    assert "Cached models:" in captured.out
    assert "Found 3 partial/temp files" in captured.out


# ── Edge Cases and Special Scenarios ────────────────────────────────────────

def test_collect_partials_with_multiple_suffix_patterns(tmp_path):
    """Test that all partial suffix types are detected"""
    cache = tmp_path / "test"
    cache.mkdir()
    
    # Create model file
    (cache / "model.gguf").write_bytes(b"\x00" * 1024)
    
    # Create various partial types
    for suffix in PARTIAL_SUFFIXES:
        (cache / f"model.gguf.{suffix}").write_text("partial")
    
    files = collect_gguf_files(cache)
    models = group_models(files)
    partials = collect_partials(cache, models, only_complete=False)
    
    # Should find all partial suffixes
    assert len(partials) == len(PARTIAL_SUFFIXES)


def test_collect_partials_nested_suffix(tmp_path):
    """Test detection of nested suffix patterns like .gguf.tmp.partial"""
    cache = tmp_path / "test"
    cache.mkdir()
    
    (cache / "model.gguf").write_bytes(b"\x00" * 1024)
    (cache / "model.gguf.tmp.partial").write_text("nested")
    
    files = collect_gguf_files(cache)
    models = group_models(files)
    partials = collect_partials(cache, models, only_complete=True)
    
    assert len(partials) >= 1


def test_sharded_model_with_gap(tmp_path):
    """Test sharded model with missing middle shard"""
    cache = tmp_path / "test"
    cache.mkdir()
    
    # Missing shard 00002
    (cache / "model-00001-of-00003.gguf").write_bytes(b"\x00" * 1024)
    (cache / "model-00003-of-00003.gguf").write_bytes(b"\x00" * 1024)
    
    files = collect_gguf_files(cache)
    models = group_models(files)
    
    assert models["model"]["found"] == 2
    assert models["model"]["expected"] == 3
    assert models["model"]["found"] != models["model"]["expected"]


def test_verbose_output_in_collect_partials(temp_cache, capsys):
    """Test verbose output when collecting partials"""
    files = collect_gguf_files(temp_cache)
    models = group_models(files)
    
    partials = collect_partials(temp_cache, models, only_complete=True, verbose=True)
    
    captured = capsys.readouterr()
    assert "Scanning partials for complete model:" in captured.out


def test_cleanup_with_generic_exception(temp_cache, monkeypatch, capsys):
    """Test cleanup handles generic exceptions during deletion"""
    from llama_cache_manager import cleanup
    
    monkeypatch.setattr('builtins.input', lambda _: 'y')
    
    # Make one file raise generic exception
    original_unlink = Path.unlink
    def mock_unlink(self, missing_ok=False):
        if "random.tmp" in str(self):
            raise RuntimeError("Unexpected error")
        original_unlink(self, missing_ok=missing_ok)
    
    monkeypatch.setattr(Path, 'unlink', mock_unlink)
    
    cleanup(temp_cache, dry_run=False, only_complete=False)
    
    captured = capsys.readouterr()
    assert "Failed to delete" in captured.out
    assert "Unexpected error" in captured.out


def test_manifest_files_are_preserved(tmp_path, capsys):
    """Test that manifest JSON files are NOT treated as partials"""
    cache = tmp_path / "test"
    cache.mkdir()
    
    # Create complete model
    (cache / "model.gguf").write_bytes(b"\x00" * 1024)
    
    # Create manifest file (legitimate metadata)
    (cache / "manifest=vendor=model-name=Q4_K.json").write_text('{"version": "1.0"}')
    
    # Create actual partial
    (cache / "model.gguf.partial").write_text("partial")
    
    files = collect_gguf_files(cache)
    models = group_models(files)
    partials = collect_partials(cache, models, only_complete=False)
    
    # Manifest should NOT be in partials
    manifest_in_partials = any("manifest=" in str(p) for p in partials)
    assert not manifest_in_partials, "Manifest files should not be treated as partials"
    
    # But actual partial should be there
    assert any("partial" in str(p) for p in partials)


def test_collect_partials_excludes_all_manifests(tmp_path):
    """Test that all manifest= files with .json extension are excluded"""
    cache = tmp_path / "test"
    cache.mkdir()
    
    # Create model
    (cache / "model.gguf").write_bytes(b"\x00" * 1024)
    
    # Create multiple manifest files
    (cache / "manifest=bartowski=model-GGUF=Q4_K.json").write_text("{}")
    (cache / "manifest=unsloth=another-model-GGUF=IQ3_XS.json").write_text("{}")
    
    # Create real partial
    (cache / "model.gguf.tmp").write_text("temp")
    
    files = collect_gguf_files(cache)
    models = group_models(files)
    partials = collect_partials(cache, models, only_complete=False)
    
    # No manifests should be in partials
    assert len(partials) == 1
    assert partials[0].name == "model.gguf.tmp"