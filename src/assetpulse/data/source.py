"""Verified FD001 files from the NASA Open Data Portal.

Source: https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data
SHA-256 values were calculated from the original archive and unmodified members.
"""

from hashlib import sha256
from io import BytesIO
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen
from zipfile import ZipFile

URL = "https://data.nasa.gov/docs/legacy/CMAPSSData.zip"
ARCHIVE_SHA256 = "74bef434a34db25c7bf72e668ea4cd52afe5f2cf8e44367c55a82bfd91a5a34f"
TRAIN = Path("train_FD001.txt")
TEST = Path("official/test_FD001.txt")
LABELS = Path("official/RUL_FD001.txt")
FILE_SHA256 = {
    TRAIN: "963b5e22825b34d8b21c69e1aeb4af3e647050eb672ee8834ba4b5d91d2de0f8",
    TEST: "3cda7109ce17bafb5443f2ac926cfcf88154b941b8c4cf95eb55d1ddd6f52851",
    LABELS: "a19c8ec94931949d0485bdc35118206e9c81c4547b422efb9cf86f4ceddbceca",
}


def _verify(data: bytes, expected: str, name: str) -> None:
    if sha256(data).hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch for {name}")


def read_verified(directory: Path, member: Path) -> bytes:
    data = (directory / member).read_bytes()
    _verify(data, FILE_SHA256[member], member.name)
    return data


def _download_archive() -> bytes:
    """Retry a connection timeout once. The pinned ZIP is approximately 12 MiB."""
    request = Request(URL, headers={"User-Agent": "AssetPulse/0.1.0"})
    for _ in range(2):
        try:
            with urlopen(request, timeout=15) as response:
                return response.read(16 * 1024 * 1024)
        except (URLError, TimeoutError) as error:
            if isinstance(error, URLError) and not isinstance(error.reason, TimeoutError):
                raise
    raise TimeoutError("NASA connection timed out. Retry or use --archive.")


def fetch_fd001(directory: Path, archive_path: Path | None = None) -> None:
    """Reuse verified files offline. Never replace a mismatched local file."""
    missing = []
    for member in FILE_SHA256:
        if (directory / member).exists():
            read_verified(directory, member)
        else:
            missing.append(member)
    if not missing:
        return

    archive = _download_archive() if archive_path is None else archive_path.read_bytes()
    _verify(archive, ARCHIVE_SHA256, "CMAPSSData.zip")
    with ZipFile(BytesIO(archive)) as dataset:
        files = {member: dataset.read(member.name) for member in missing}
    for member, data in files.items():
        _verify(data, FILE_SHA256[member], member.name)
    for member, data in files.items():
        path = directory / member
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as output:
            output.write(data)
