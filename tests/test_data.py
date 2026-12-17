from zipfile import ZipFile
import pytest
from holo_challenge.download import safe_members, verify


def test_path_traversal_rejected(tmp_path):
    p = tmp_path / "bad.zip"
    with ZipFile(p, "w") as z:
        z.writestr("Extracted/../../outside.tif", b"x")
    with ZipFile(p) as z:
        with pytest.raises(ValueError):
            safe_members(z)


def test_corrupt_download_rejected(tmp_path):
    p = tmp_path / "Extracted.zip"
    p.write_bytes(b"bad")
    with pytest.raises(ValueError):
        verify(p)
