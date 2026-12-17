"""Download the pinned CC BY 4.0 HoloDenoiser vacuum TIFF archive."""

import argparse
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import re
import stat
import tempfile
from urllib.request import Request, urlopen
from zipfile import ZipFile
import numpy as np
from PIL import Image

URL = "https://zenodo.org/api/records/22226804/files/Extracted.zip/content"
SIZE = 81701665
MD5 = "ed00d823c67b175900d57e94dfe75abc"
RECORD = "https://zenodo.org/records/22226804"


def verify(path):
    path = Path(path)
    if path.stat().st_size != SIZE:
        raise ValueError(f"Expected {SIZE} bytes for Extracted.zip")
    digest = hashlib.md5()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != MD5:
        raise ValueError("Archive MD5 mismatch; do not bypass verification")


def safe_members(archive):
    members = archive.infolist()
    if len(members) > 200 or sum(m.file_size for m in members) > 150_000_000:
        raise ValueError("Archive exceeds expected extraction limits")
    seen = set()
    for member in members:
        path = PurePosixPath(member.filename)
        mode = member.external_attr >> 16
        if (
            path.is_absolute()
            or ".." in path.parts
            or "\\" in member.filename
            or stat.S_ISLNK(mode)
            or member.filename in seen
        ):
            raise ValueError("Unsafe or duplicate archive member")
        seen.add(member.filename)
        if not member.is_dir() and (
            not path.parts
            or path.parts[0] != "Extracted"
            or path.suffix.lower() != ".tif"
        ):
            raise ValueError("Unexpected member in TIFF archive")
    return members


def prepare(archive_path, output):
    """Verify, decode, pair filename labels, and write an auditable manifest.

    Missing object/reference partners are reported, never silently invented.
    A filename match is not proof of temporal alignment or identical conditions.
    """
    verify(archive_path)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    records, pairs = [], {}
    pattern = re.compile(
        r"exp([0-9.]+)[_-](obj|ref|ob|re) Extracted ROI(?:_512)?\.tif$"
    )
    with ZipFile(archive_path) as archive:
        members = safe_members(archive)
        for member in members:
            if member.is_dir():
                continue
            raw = archive.read(member)  # zip CRC checked here
            with Image.open(io.BytesIO(raw)) as image:
                pixels = np.asarray(image).copy()  # full LZW TIFF decode
            if (
                pixels.ndim != 2
                or pixels.shape != (512, 512)
                or not np.isfinite(pixels).all()
            ):
                raise ValueError(f"Unexpected image shape/content: {member.filename}")
            path = PurePosixPath(member.filename)
            match = pattern.fullmatch(path.name)
            if not match:
                raise ValueError(f"Unrecognized filename: {member.filename}")
            exposure, role = match.groups()
            role = "object" if role in ("obj", "ob") else "reference"
            key = (path.parts[1], float(exposure))
            if role in pairs.setdefault(key, {}):
                raise ValueError(f"Duplicate pairing key: {key}")
            pairs[key][role] = member.filename
            target = output.joinpath(*path.parts)
            if any(part.is_symlink() for part in (target, *target.parents)):
                raise ValueError("Refusing to write through a symbolic link")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(raw)
            records.append(
                {
                    "path": member.filename,
                    "sha256": hashlib.sha256(raw).hexdigest(),
                    "shape": list(pixels.shape),
                    "dtype": str(pixels.dtype),
                    "group": key[0],
                    "exposure_label": key[1],
                    "role": role,
                }
            )
    paired = [
        {"group": group, "exposure_label": exposure, **paths}
        for (group, exposure), paths in sorted(pairs.items())
    ]
    manifest = {
        "source": RECORD,
        "license": "CC BY 4.0",
        "archive_md5": MD5,
        "files": records,
        "pairs": [p for p in paired if "object" in p and "reference" in p],
        "unpaired": [p for p in paired if "object" not in p or "reference" not in p],
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def download(destination):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        verify(destination)
        return destination
    with tempfile.NamedTemporaryFile(
        dir=destination.parent, suffix=".partial", delete=False
    ) as stream:
        temp = Path(stream.name)
        try:
            with urlopen(
                Request(
                    URL, headers={"User-Agent": "michack3-trustworthy-holography/0.1"}
                ),
                timeout=60,
            ) as response:
                total = 0
                while block := response.read(1024 * 1024):
                    total += len(block)
                    if total > SIZE:
                        raise ValueError("Server returned more bytes than expected")
                    stream.write(block)
            stream.close()
            verify(temp)
            temp.replace(destination)
        finally:
            temp.unlink(missing_ok=True)
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archive",
        type=Path,
        help="Use this local official archive instead of downloading",
    )
    parser.add_argument("--output", type=Path, default=Path("data/public"))
    args = parser.parse_args()
    archive = args.archive or download(Path("data/raw/Extracted.zip"))
    result = prepare(archive, args.output)
    print(
        f"Decoded {len(result['files'])} TIFFs; {len(result['pairs'])} pairs; {len(result['unpaired'])} unpaired labels"
    )
    print(f"Manifest: {args.output / 'manifest.json'}")


if __name__ == "__main__":
    main()
