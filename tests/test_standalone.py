import socket

from desktop import HOST, listening_socket
from scripts.archive_release import release_files


def test_occupied_preferred_port_uses_a_free_port():
    with listening_socket(0) as occupied:
        preferred = occupied.getsockname()[1]
        with listening_socket(preferred) as fallback:
            host, port = fallback.getsockname()
            assert host == HOST
            assert port != preferred
            with socket.create_connection((host, port), timeout=2):
                pass


def test_release_parts_preserve_exact_archive_bytes(tmp_path):
    archive = tmp_path / "package.tar.gz"
    original = bytes(range(35))
    archive.write_bytes(original)
    parts = release_files(archive, 12)
    assert [part.suffix for part in parts] == [".part001", ".part002", ".part003"]
    assert [part.stat().st_size for part in parts] == [12, 12, 11]
    assert b"".join(part.read_bytes() for part in parts) == original
    assert not archive.exists()
