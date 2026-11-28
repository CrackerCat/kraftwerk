#!/usr/bin/env python3
# Writes a small x86-64 PE whose entry point is a loader stub, for
# --emulate-loader (test/Lift/loader.test):
#
#   .text (entry): VirtualProtect(SLOTS, 0x100, PAGE_READWRITE, &old)
#                  h = LoadLibraryA("user32.dll")
#                  SLOTS[0] = GetProcAddress(h, "MessageBoxA")
#                  k = LoadLibraryA("kernel32.dll")
#                  SLOTS[1] = GetProcAddress(k, "GetCurrentProcessId")
#                  SLOTS[2] = ENC ^ KEY            (a "decrypted" constant)
#                  jmp main
#   .main:         return GetCurrentProcessId() + SLOTS[2], through SLOTS[1]
#                  (a function the difftest can run in its environment)
#   .main+0x40:    rcx = SLOTS[2]; call SLOTS[0] (MessageBoxA); ret
#   .rdata:        imports (kernel32: VirtualProtect, LoadLibraryA,
#                  GetProcAddress), strings, SLOTS at +0x800 (read-only on
#                  disk, zero).
import struct
import sys

BASE = 0x140000000
TEXT, MAIN, RDATA = 0x1000, 0x2000, 0x3000
IAT = RDATA + 0x60
IAT_VP, IAT_LL, IAT_GPA = IAT, IAT + 8, IAT + 16
STR_K32, STR_USER32 = RDATA + 0x80, RDATA + 0x100
STR_MBOX, STR_GETPID = RDATA + 0x110, RDATA + 0x120
STR_K32_LOWER = RDATA + 0x140
SLOTS = RDATA + 0x800
ENC, KEY = 0x1122334455667788, 0x1122334455667788 ^ 42


def va(rva):
    return BASE + rva


def imm64(v):
    return struct.pack("<Q", v)


def mov_rax(v): return b"\x48\xb8" + imm64(v)
def mov_rcx(v): return b"\x48\xb9" + imm64(v)
def mov_rdx(v): return b"\x48\xba" + imm64(v)
def mov_r9(v): return b"\x49\xb9" + imm64(v)


CALL_RAX_MEM = b"\xff\x10"

entry = b"".join([
    b"\x48\x83\xec\x28",                         # sub rsp, 0x28
    mov_rcx(va(SLOTS)),
    b"\xba\x00\x01\x00\x00",                     # mov edx, 0x100
    b"\x41\xb8\x04\x00\x00\x00",                 # mov r8d, 4
    mov_r9(va(SLOTS + 0x100)),                   # &old
    mov_rax(va(IAT_VP)), CALL_RAX_MEM,
    mov_rcx(va(STR_USER32)),
    mov_rax(va(IAT_LL)), CALL_RAX_MEM,
    b"\x48\x89\xc3",                             # mov rbx, rax
    b"\x48\x89\xd9", mov_rdx(va(STR_MBOX)),      # mov rcx, rbx
    mov_rax(va(IAT_GPA)), CALL_RAX_MEM,
    mov_rcx(va(SLOTS)), b"\x48\x89\x01",         # mov [rcx], rax
    mov_rcx(va(STR_K32_LOWER)),
    mov_rax(va(IAT_LL)), CALL_RAX_MEM,
    b"\x48\x89\xc1", mov_rdx(va(STR_GETPID)),   # mov rcx, rax
    mov_rax(va(IAT_GPA)), CALL_RAX_MEM,
    mov_rcx(va(SLOTS)), b"\x48\x89\x41\x08",     # mov [rcx+8], rax
    mov_rax(ENC), mov_rdx(KEY), b"\x48\x31\xd0", # xor rax, rdx
    mov_rcx(va(SLOTS)), b"\x48\x89\x41\x10",     # mov [rcx+0x10], rax
    b"\x48\x83\xc4\x28",                         # add rsp, 0x28
    mov_rax(va(MAIN)), b"\xff\xe0",              # jmp rax
])

main = b"".join([
    b"\x48\x83\xec\x28",
    mov_rax(va(SLOTS)),
    b"\xff\x50\x08",                             # call [rax+8]
    mov_rcx(va(SLOTS)),
    b"\x48\x03\x41\x10",                         # add rax, [rcx+0x10]
    b"\x48\x83\xc4\x28",
    b"\xc3",
])
main += b"\xcc" * (0x40 - len(main))
main += b"".join([
    b"\x48\x83\xec\x28",
    mov_rax(va(SLOTS)),
    b"\x48\x8b\x48\x10",                         # mov rcx, [rax+0x10]
    CALL_RAX_MEM,                                # call [rax]
    b"\x48\x83\xc4\x28",
    b"\xc3",
])

rdata = bytearray(0x200)


def put(off, data):
    rdata[off:off + len(data)] = data


def hint_name(name):
    return b"\x00\x00" + name.encode() + b"\x00"


names = [("VirtualProtect", 0xA0), ("LoadLibraryA", 0xC0),
         ("GetProcAddress", 0xE0)]
# Import descriptor: ILT, timestamp, forwarder, name, IAT; then a null one.
put(0x00, struct.pack("<IIIII", RDATA + 0x40, 0, 0, STR_K32, IAT))
for i, (n, off) in enumerate(names):
    put(0x40 + 8 * i, struct.pack("<Q", RDATA + off))  # ILT
    put(0x60 + 8 * i, struct.pack("<Q", RDATA + off))  # IAT (on disk)
    put(off, hint_name(n))
put(0x80, b"KERNEL32.dll\x00")
put(0x100, b"user32.dll\x00")
put(0x110, b"MessageBoxA\x00")
put(0x120, b"GetCurrentProcessId\x00")
put(0x140, b"kernel32.dll\x00")

sections = [
    (b".text", TEXT, 0x1000, entry, 0x60000020),
    (b".main", MAIN, 0x1000, main, 0x60000020),
    (b".rdata", RDATA, 0x1000, bytes(rdata), 0x40000040),
]

FILE_ALIGN = 0x200
headers = bytearray(0x200)
headers[0:2] = b"MZ"
struct.pack_into("<I", headers, 0x3C, 0x80)
headers[0x80:0x84] = b"PE\x00\x00"
struct.pack_into("<HHIIIHH", headers, 0x84, 0x8664, len(sections), 0, 0, 0,
                 240, 0x22)
opt = 0x98
dirs = [(0, 0)] * 16
dirs[1] = (RDATA, 40)        # import table
dirs[12] = (IAT, 32)         # import address table
struct.pack_into("<HBBIIIIIQIIHHHHHHIIIIHHQQQQII", headers, opt,
                 0x20B, 14, 0, 0x200, 0x200, 0, TEXT, TEXT, BASE,
                 0x1000, FILE_ALIGN, 6, 0, 0, 0, 6, 0, 0, 0x4000, 0x200,
                 0, 3, 0, 0x100000, 0x1000, 0x100000, 0x1000, 0, 16)
for i, (rva, size) in enumerate(dirs):
    struct.pack_into("<II", headers, opt + 112 + 8 * i, rva, size)
sh = opt + 240
raw = 0x200
body = bytearray()
for i, (name, rva, vsize, data, ch) in enumerate(sections):
    size = (len(data) + FILE_ALIGN - 1) // FILE_ALIGN * FILE_ALIGN
    struct.pack_into("<8sIIIIIIHHI", headers, sh + 40 * i, name, vsize, rva,
                     size, raw, 0, 0, 0, 0, ch)
    body += data + b"\x00" * (size - len(data))
    raw += size

with open(sys.argv[1], "wb") as f:
    f.write(headers + body)
