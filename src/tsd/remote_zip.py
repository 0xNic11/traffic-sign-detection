"""Read selected members of a large remote zip using HTTP range requests."""

import http.client
import io
import struct
import time
import urllib.error
import urllib.request
import zipfile
import zlib

USER_AGENT = "traffic-sign-detection-dataset-fetcher"
LOCAL_HEADER = struct.Struct("<4s5H3I2H")


def fetch_range(url: str, start: int, end: int, retries: int = 6) -> bytes:
    """Return bytes [start, end], backing off when the server asks us to slow down."""
    request = urllib.request.Request(
        url, headers={"Range": f"bytes={start}-{end}", "User-Agent": USER_AGENT}
    )
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                if response.status != 206:
                    raise RuntimeError("server ignored the range request")
                data = response.read()
            if len(data) != end - start + 1:
                raise OSError("short read")
            return data
        except urllib.error.HTTPError as error:
            if error.code != 429 and error.code < 500:
                raise
            retry_after = error.headers.get("Retry-After", "")
            delay = int(retry_after) if retry_after.isdigit() else 5 * 2**attempt
        except (OSError, http.client.HTTPException):  # includes connections cut mid-body
            delay = 2 * 2**attempt
        if attempt < retries - 1:
            time.sleep(min(delay, 120))
    raise OSError(f"giving up on bytes {start}-{end}")


class RemoteFile(io.RawIOBase):
    """Minimal seekable view of a remote file, enough for ``zipfile`` to read its index."""

    def __init__(self, url: str, size: int):
        self.url, self.size, self.position = url, size, 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.position

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.position, io.SEEK_END: self.size}[whence]
        self.position = base + offset
        return self.position

    def readinto(self, buffer) -> int:
        if self.position >= self.size:
            return 0
        end = min(self.position + len(buffer), self.size) - 1
        data = fetch_range(self.url, self.position, end)
        buffer[: len(data)] = data
        self.position += len(data)
        return len(data)


def open_remote_zip(url: str, size: int) -> zipfile.ZipFile:
    return zipfile.ZipFile(io.BufferedReader(RemoteFile(url, size), buffer_size=4 << 20))


def extract_member(blob: bytes, offset: int, compressed_size: int, crc: int) -> bytes:
    """Extract one member whose local header starts at ``offset`` in ``blob``; verify its CRC."""
    header = LOCAL_HEADER.unpack_from(blob, offset)
    if header[0] != b"PK\x03\x04":
        raise ValueError("not a zip local header")
    method, name_length, extra_length = header[3], header[9], header[10]
    start = offset + LOCAL_HEADER.size + name_length + extra_length
    payload = blob[start : start + compressed_size]
    if method == zipfile.ZIP_DEFLATED:
        payload = zlib.decompress(payload, -zlib.MAX_WBITS)
    elif method != zipfile.ZIP_STORED:
        raise ValueError(f"unsupported compression method {method}")
    if zlib.crc32(payload) != crc:
        raise ValueError("CRC mismatch")
    return payload
