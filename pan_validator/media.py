"""Indexed, uncompressed JPEG container. Byte offsets are relative to media.pack."""
import hashlib
import mmap
import re
import stat

MAX_JPEG = 4 * 1024 * 1024
PACK = "media.pack"
INDEX = "media_index_v1"
PATH = re.compile(r"media/(photos|signatures)/([A-Za-z0-9_-]+)\.(?i:jpe?g)")
PAN_STEM = re.compile(r"[A-Za-z]{5}[0-9]{4}[A-Za-z]_[PS]", re.I)


class MediaError(Exception):
    pass


class MediaWriter:
    """Write the same assets directly to folders or a single packed stream."""

    def __init__(self, root, packed):
        self.root = root
        self.packed = packed
        self.index = {}
        self.digests = {}

    def __enter__(self):
        if self.packed:
            self.stream = (self.root / PACK).open("xb")
        else:
            for folder in ("photos", "signatures"):
                (self.root / "media" / folder).mkdir(parents=True)
        return self

    def add(self, name, raw):
        if name in self.digests or not PATH.fullmatch(name) or not 0 < len(raw) <= MAX_JPEG:
            raise ValueError("Duplicate or invalid media entry")
        if self.packed:
            self.index[name] = [self.stream.tell(), len(raw)]
            self.stream.write(raw)
        else:
            (self.root / name).write_bytes(raw)
        digest = hashlib.sha256(raw).hexdigest()
        self.digests[name] = digest
        return digest

    def __exit__(self, *_):
        if self.packed:
            self.stream.close()


def load_index(root, manifest):
    if INDEX not in manifest:
        return None
    path = root / PACK
    if path.resolve() != path or not path.is_file():
        raise MediaError("ERR_INVALID_MEDIA_INDEX")
    index = manifest[INDEX]
    hashes = manifest.get("media_sha256")
    if not isinstance(index, dict) or not isinstance(hashes, dict):
        raise MediaError("ERR_INVALID_MEDIA_INDEX")
    ranges = []
    for name, entry in index.items():
        if (not PATH.fullmatch(name) or not isinstance(entry, list) or len(entry) != 2
                or any(type(v) is not int for v in entry) or not 0 < entry[1] <= MAX_JPEG
                or not isinstance(hashes.get(name), str)):
            raise MediaError("ERR_INVALID_MEDIA_INDEX")
        ranges.append(entry)
    cursor = 0
    for offset, length in sorted(ranges):
        if offset != cursor:
            raise MediaError("ERR_INVALID_MEDIA_INDEX")
        cursor += length
    if cursor != path.stat().st_size:
        raise MediaError("ERR_INVALID_MEDIA_INDEX")
    return index


def map_pack(path):
    with path.open("rb") as stream:
        return mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ)


def read_file(path):
    try:
        info = path.lstat()
        reparse = getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
        if not stat.S_ISREG(info.st_mode) or (reparse and path.resolve() != path):
            raise MediaError("ERR_INVALID_MEDIA_PATH")
        if info.st_size > MAX_JPEG:
            raise MediaError("ERR_INVALID_MEDIA")
        with path.open("rb") as stream:
            raw = stream.read(info.st_size + 1)
    except FileNotFoundError:
        raise MediaError("ERR_MISSING_MEDIA") from None
    if len(raw) != info.st_size:
        raise MediaError("ERR_INVALID_MEDIA")
    return raw


def read_asset(root, relative, folder, pan, suffix, mapping=None, entry=None):
    normalized = relative.replace("\\", "/")
    match = PATH.fullmatch(normalized)
    if not match or match[1] != folder:
        raise MediaError("ERR_INVALID_MEDIA_PATH")
    if PAN_STEM.fullmatch(match[2]) and match[2] != f"{pan}_{suffix}":
        raise MediaError("ERR_MEDIA_MISMATCH")
    if mapping is None:
        raw = read_file(root / normalized)
    else:
        if entry is None:
            raise MediaError("ERR_MISSING_MEDIA")
        offset, length = entry
        raw = mapping[offset:offset + length]
    if not raw:
        raise MediaError("ERR_MISSING_MEDIA")
    if not raw.startswith(b"\xff\xd8") or b"\xff\xd9" not in raw:
        raise MediaError("ERR_INVALID_MEDIA")
    return raw
