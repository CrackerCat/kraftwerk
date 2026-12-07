"""Writes a one-file Microsoft cabinet with MSZIP blocks (a symbol server's
compressed name.pd_), for tests: makecab.py IN OUT [NAME]."""
import struct
import sys
import zlib

src, dst = sys.argv[1], sys.argv[2]
name = (sys.argv[3] if len(sys.argv) > 3 else src.replace('\\', '/').split('/')[-1]).encode() + b'\0'
data = open(src, 'rb').read()

# MSZIP: each block of up to 32 KiB is "CK" + a raw deflate stream whose
# window starts with the previous block's output.
blocks, prev = [], b''
for i in range(0, max(len(data), 1), 0x8000):
    chunk = data[i:i + 0x8000]
    c = zlib.compressobj(9, zlib.DEFLATED, -15, zdict=prev[-0x8000:]) if prev else \
        zlib.compressobj(9, zlib.DEFLATED, -15)
    blocks.append((b'CK' + c.compress(chunk) + c.flush(), len(chunk)))
    prev += chunk

header_size, folder_size = 36, 8
file_entry = struct.pack('<IIHHHH', len(data), 0, 0, 0, 0, 0x20) + name
coff_files = header_size + folder_size
coff_data = coff_files + len(file_entry)
body = b''.join(struct.pack('<IHH', 0, len(b), n) + b for b, n in blocks)
total = coff_data + len(body)
header = struct.pack('<4sIIIIIBBHHHHH', b'MSCF', 0, total, 0, coff_files, 0, 3, 1,
                     1, 1, 0, 0x1234, 0)
folder = struct.pack('<IHH', coff_data, len(blocks), 1)  # MSZIP
open(dst, 'wb').write(header + folder + file_entry + body)
