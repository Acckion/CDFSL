"""Check that sparse tar search finds exact members and rejects false headers."""

import io
from pathlib import Path
import sys
import tarfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from fetch_conditional_override_images import headers, locate


class BufferReader:
    def __init__(self, value):
        self.value = value

    def read(self, archive, start, stop):
        return self.value[start:stop]


class SparseTarSearchTest(unittest.TestCase):
    def test_exact_first_middle_last_members_with_pax_headers(self):
        stream = io.BytesIO()
        with tarfile.open(fileobj=stream, mode="w", format=tarfile.PAX_FORMAT) as archive:
            for i in range(30):
                value = bytes([i]) * (20_000 + i * 531)
                info = tarfile.TarInfo(f"images/{i:06d}_0.png")
                info.size = len(value)
                info.mtime = 1.25
                archive.addfile(info, io.BytesIO(value))
        value = stream.getvalue()
        for i in (0, 15, 29):
            target = f"images/{i:06d}_0.png"
            entry = locate(BufferReader(value), "test.tar", len(value), target)
            self.assertEqual(entry["name"], target)
            self.assertEqual(value[entry["data_offset"]:entry["data_offset"]+entry["size"]], bytes([i]) * (20_000 + i * 531))

    def test_bad_tar_checksum_is_not_treated_as_an_image_header(self):
        info = tarfile.TarInfo("images/000000_0.png")
        info.size = 100
        value = bytearray(info.tobuf(format=tarfile.USTAR_FORMAT))
        self.assertEqual(len(headers(value, 0)), 1)
        value[0] = ord("z")
        self.assertEqual(headers(value, 0), [])


if __name__ == "__main__":
    unittest.main()
