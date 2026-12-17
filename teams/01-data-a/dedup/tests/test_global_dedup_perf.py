"""Parity, edge-case, fallback, and performance tests for dedup_rs."""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

DEDUP = Path(__file__).resolve().parents[1]
if str(DEDUP) not in sys.path:
    sys.path.insert(0, str(DEDUP))

import h1_sha256
import jaccard_matrix
import minhash_overlap
import part_signature

TEXT_SAMPLES = [
    "",
    "   \t\n  ",
    "Hello,   World!\r\nThis is a TEST.",
    "Fish &amp; chips &#2361; &lt;tag&gt;",
    "Caf\u00e9\u200b\ufeff\u00ad \u202aBidi\u202c",
    "ﬁle \uff21\uff22\uff23 \u00bd 100",
    "Straße ΣΤΡΑΣΣΕ",
    "\u0d23\u0d4d\u200d \u09a4\u09cd\u200d नमस्ते తెలుగు",
    "Price: +12.50, -3.14e-2, −42, 1,000.5, १ २ ३",
]


def test_h1_key_parity(monkeypatch):
    for text in TEXT_SAMPLES:
        rs = h1_sha256.h1_key(text)
        monkeypatch.setenv("DEDUP_NO_RUST", "1")
        py = h1_sha256.h1_key(text)
        monkeypatch.delenv("DEDUP_NO_RUST")
        assert rs == py, f"h1_key mismatch for {text!r}: {rs!r} vs {py!r}"


def test_numbers_digest_parity(monkeypatch):
    for text in TEXT_SAMPLES:
        key = h1_sha256.h1_key(text)
        rs = part_signature.numbers_digest(key)
        monkeypatch.setenv("DEDUP_NO_RUST", "1")
        py = part_signature.numbers_digest(key)
        monkeypatch.delenv("DEDUP_NO_RUST")
        assert rs == py, f"numbers_digest mismatch for {key!r}"


def test_signature_parity(monkeypatch):
    a, b = minhash_overlap.hash_params(128, 20261122)
    rng = np.random.default_rng(7)
    for n in (0, 1, 50, 25000):
        s = rng.integers(0, (1 << 63) - 1, size=n, dtype=np.uint64)
        rs = minhash_overlap.signature(s, a, b)
        monkeypatch.setenv("DEDUP_NO_RUST", "1")
        py = minhash_overlap.signature(s, a, b)
        monkeypatch.delenv("DEDUP_NO_RUST")
        assert np.array_equal(rs, py)


def test_gram_hashes_and_shingles():
    assert jaccard_matrix.gram_hashes(["a", "b"], 5) == b""
    b1, w1 = jaccard_matrix.shingles("one two", 5)
    assert w1 == 2 and len(b1) == 8
    b2, w2 = jaccard_matrix.shingles("one two three four five six one two three four five", 5)
    assert w2 == 11
    # Window 0..5 and window 6..11 are identical ("one two three four five"), so 6 unique 5-grams (7 - 1 = 6)
    assert len(b2) == 6 * 8


def test_part_signer_add_vs_add_batch(tmp_path):
    docs = [
        (0, "en-a", "d0", "The quick brown fox jumps over the lazy dog 123."),
        (1, "en-a", "d1", "Another document with 45.67 and some words here for testing."),
        (2, "en-b", "d2", "Fish &amp; chips at 10.50 dollars!"),
    ]
    s1 = part_signature.PartSigner(spool_dir=tmp_path / "s1")
    for r, p, d, t in docs:
        s1.add(r, p, d, t)
    s1.write(tmp_path / "out1", "train/p0.parquet", "train", "en-a", "0" * 64)

    s2 = part_signature.PartSigner(spool_dir=tmp_path / "s2")
    s2.add_batch([d[0] for d in docs], [d[1] for d in docs], [d[2] for d in docs], [d[3] for d in docs])
    s2.write(tmp_path / "out2", "train/p0.parquet", "train", "en-a", "0" * 64)

    for suffix in (".sig.npy", ".wsh.npy", ".numd.npy", ".url.npy"):
        b1 = (tmp_path / "out1" / f"train/p0{suffix}").read_bytes()
        b2 = (tmp_path / "out2" / f"train/p0{suffix}").read_bytes()
        assert b1 == b2, f"mismatch in {suffix}"


@pytest.mark.skipif(h1_sha256._dedup_rs is None, reason="dedup_rs not built")
def test_ffi_validation_rejects_bad_k_and_mismatched_params():
    with pytest.raises(ValueError, match="1\\.\\.=8"):
        jaccard_matrix.gram_hashes(["a", "b"], 0)
    with pytest.raises(ValueError, match="1\\.\\.=8"):
        jaccard_matrix.shingles("a b c", 9)
    with pytest.raises(ValueError, match="same length"):
        minhash_overlap.signature(np.array([1, 2], dtype=np.uint64), np.ones(4, dtype=np.uint64), np.ones(3, dtype=np.uint64))


def test_namespace_package_falls_back_to_python(tmp_path):
    ns_dir = tmp_path / "dedup_rs"
    ns_dir.mkdir()
    (ns_dir / "__init__.py").write_text("", encoding="utf-8")
    script = (
        f"import sys; sys.path.insert(0, {str(tmp_path)!r}); "
        f"sys.path.insert(0, {str(DEDUP)!r}); "
        "import numpy as np, h1_sha256, jaccard_matrix, minhash_overlap, part_signature; "
        "assert h1_sha256._dedup_rs is None and jaccard_matrix._dedup_rs is None; "
        "assert minhash_overlap._dedup_rs is None and part_signature._dedup_rs is None; "
        "k = h1_sha256.h1_key('Hello   WORLD'); "
        "assert k == 'hello world'; "
        "assert len(part_signature.numbers_digest('1 2 3')) == 16; "
        "a, b = minhash_overlap.hash_params(8, 1); "
        "assert minhash_overlap.signature(np.array([1, 2], dtype=np.uint64), a, b).shape == (8,)"
    )
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


@pytest.mark.skipif(h1_sha256._dedup_rs is None, reason="dedup_rs not built")
def test_benchmark_speedup(monkeypatch):
    a, b = minhash_overlap.hash_params(128, 20261122)
    docs = [f"Document {i} with numbers {i}.5 and {i*2} in a realistic paragraph of text for dedup." * 5 for i in range(200)]
    rng = np.random.default_rng(1)
    sh = rng.integers(0, 1 << 62, size=2000, dtype=np.uint64)

    t0 = time.perf_counter()
    for d in docs:
        k = h1_sha256.h1_key(d)
        part_signature.numbers_digest(k)
    for _ in range(50):
        minhash_overlap.signature(sh, a, b)
    t_rs = time.perf_counter() - t0

    monkeypatch.setenv("DEDUP_NO_RUST", "1")
    t1 = time.perf_counter()
    for d in docs:
        k = h1_sha256.h1_key(d)
        part_signature.numbers_digest(k)
    for _ in range(50):
        minhash_overlap.signature(sh, a, b)
    t_py = time.perf_counter() - t1

    print(f"\ndedup_rs benchmark: Rust={t_rs:.4f}s Python={t_py:.4f}s speedup={t_py/t_rs:.1f}x")
