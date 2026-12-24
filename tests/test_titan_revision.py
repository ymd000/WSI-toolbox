"""The commit of the TITAN model is known whether or not transformers reports it. No downloads."""

from types import SimpleNamespace

import pytest

from wsi_toolbox.presets.slide import titan


@pytest.mark.parametrize(
    ("reported", "cached", "expected"),
    [
        ("abc", "/hub/snapshots/other/config.json", "abc"),
        (None, "/hub/snapshots/def/config.json", "def"),
        (None, None, None),
    ],
)
def test_commit_hash(monkeypatch, reported, cached, expected):
    model = SimpleNamespace(config=SimpleNamespace(_commit_hash=reported))
    monkeypatch.setattr(titan, "_apply_compat_patches", lambda: None)
    monkeypatch.setattr(titan.AutoModel, "from_pretrained", lambda *args, **kwargs: model)
    monkeypatch.setattr(titan, "try_to_load_from_cache", lambda *args: cached)
    assert titan.create_titan_model().config._commit_hash == expected
