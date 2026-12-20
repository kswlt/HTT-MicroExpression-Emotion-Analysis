import hashlib
import io

import pytest

from scripts.bootstrap_v3_models import fetch, verify


def spec_for(data):
    return {"size": len(data), "sha256": hashlib.sha256(data).hexdigest(), "url": "https://example.invalid/asset"}


def test_verify_pinned_asset(tmp_path):
    data = b"model-test"
    path = tmp_path / "asset.bin"
    path.write_bytes(data)
    assert verify(path, spec_for(data))["verified"]
    with pytest.raises(ValueError, match="verification failed"):
        verify(path, spec_for(b"different"))


def test_fetch_verifies_before_atomic_install(tmp_path, monkeypatch):
    data = b"verified-model-content"
    spec = spec_for(data)

    class Response(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *_):
            self.close()

    monkeypatch.setattr("scripts.bootstrap_v3_models.urllib.request.urlopen", lambda *_a, **_k: Response(data))
    target = tmp_path / "nested" / "asset.bin"
    record = fetch(target, spec)
    assert target.read_bytes() == data
    assert record["verified"] and record["sha256"] == spec["sha256"]
    assert not target.with_name(target.name + ".download-part").exists()


def test_existing_mismatched_asset_is_never_overwritten(tmp_path):
    target = tmp_path / "asset.bin"
    target.write_bytes(b"local-original")
    with pytest.raises(ValueError, match="verification failed"):
        fetch(target, spec_for(b"replacement"))
    assert target.read_bytes() == b"local-original"
