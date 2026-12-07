//===- Cab.cpp - Compressed symbol server files (.pd_) ---------------------===//
//
// Symbol servers store a compressed PDB as `name.pd_`: a Microsoft cabinet
// (CAB) holding the one file. MSZIP folders are read here (each data block
// is "CK" and a raw deflate stream whose window starts with the previous
// block's output); LZX and Quantum go through an installed extractor
// (cabextract, 7z, bsdtar) when there is one.
//
//===----------------------------------------------------------------------===//

#include "kraftwerk/Service/DebugInfo.h"

#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Program.h"
#include "llvm/Support/raw_ostream.h"

#include <zlib.h>

using namespace llvm;
using namespace kraftwerk::service;

namespace {
struct Reader {
  ArrayRef<uint8_t> b;
  size_t at = 0;
  bool ok = true;
  uint32_t u(unsigned n) {
    if (at + n > b.size()) {
      ok = false;
      return 0;
    }
    uint32_t v = 0;
    for (unsigned i = 0; i < n; ++i)
      v |= uint32_t(b[at + i]) << (8 * i);
    at += n;
    return v;
  }
  void skip(size_t n) {
    if (at + n > b.size())
      ok = false;
    else
      at += n;
  }
  std::string cstr() {
    std::string s;
    while (at < b.size() && b[at])
      s += char(b[at++]);
    if (at >= b.size())
      ok = false;
    else
      ++at;
    return s;
  }
};

/// One MSZIP block into `out` (appended), with the last 32 KiB of `out` as
/// the window.
bool inflateBlock(ArrayRef<uint8_t> in, unsigned expect, std::vector<uint8_t> &out,
                  std::string &err) {
  if (in.size() < 2 || in[0] != 'C' || in[1] != 'K') {
    err = "MSZIP block without its CK signature";
    return false;
  }
  z_stream z{};
  if (inflateInit2(&z, -MAX_WBITS) != Z_OK) {
    err = "zlib";
    return false;
  }
  size_t dict = std::min<size_t>(out.size(), 32768);
  if (dict && inflateSetDictionary(&z, out.data() + out.size() - dict, uInt(dict)) != Z_OK) {
    inflateEnd(&z);
    err = "zlib dictionary";
    return false;
  }
  size_t start = out.size();
  out.resize(start + expect);
  z.next_in = const_cast<Bytef *>(in.data() + 2);
  z.avail_in = uInt(in.size() - 2);
  z.next_out = out.data() + start;
  z.avail_out = expect;
  int r = inflate(&z, Z_FINISH);
  inflateEnd(&z);
  if ((r != Z_STREAM_END && r != Z_OK && r != Z_BUF_ERROR) || z.avail_out != 0) {
    err = "corrupt MSZIP block";
    return false;
  }
  return true;
}

/// LZX / Quantum: an installed extractor writes the (single) file to
/// stdout.
bool externalExtract(StringRef cab, StringRef outPath, std::string &err) {
  struct Tool {
    const char *name;
    std::vector<std::string> args;
  };
  std::vector<Tool> tools = {{"cabextract", {"-q", "-p", cab.str()}},
                             {"7z", {"e", "-so", cab.str()}},
                             {"bsdtar", {"-xOf", cab.str()}}};
  for (const Tool &t : tools) {
    auto prog = sys::findProgramByName(t.name);
    if (!prog)
      continue;
    std::vector<StringRef> argv{*prog};
    for (const std::string &a : t.args)
      argv.push_back(a);
    std::optional<StringRef> redirects[] = {StringRef(""), outPath, StringRef("")};
    std::string msg;
    int rc = sys::ExecuteAndWait(*prog, argv, std::nullopt, redirects, 600, 0, &msg);
    uint64_t size = 0;
    if (rc == 0 && !sys::fs::file_size(outPath, size) && size)
      return true;
    err = std::string(t.name) + " failed" + (msg.empty() ? "" : ": " + msg);
  }
  if (err.empty())
    err = "LZX-compressed cabinet: install cabextract (or 7z, bsdtar) to unpack it";
  return false;
}
} // namespace

bool kraftwerk::service::extractCab(StringRef cabPath, StringRef outPath, std::string &err) {
  auto buf = MemoryBuffer::getFile(cabPath, /*IsText=*/false, /*RequiresNullTerminator=*/false);
  if (!buf) {
    err = "cannot read " + cabPath.str();
    return false;
  }
  Reader r{arrayRefFromStringRef((*buf)->getBuffer())};
  if (r.u(4) != 0x4643534d) { // "MSCF"
    err = "not a cabinet";
    return false;
  }
  r.skip(4);                    // reserved
  r.skip(4);                    // cbCabinet
  r.skip(4);                    // reserved
  uint32_t coffFiles = r.u(4);
  r.skip(4);                    // reserved
  r.skip(2);                    // version
  unsigned cFolders = r.u(2), cFiles = r.u(2), flags = r.u(2);
  r.skip(4);                    // setID, iCabinet
  unsigned cbFolderRes = 0, cbDataRes = 0;
  if (flags & 4) {
    unsigned cbHeaderRes = r.u(2);
    cbFolderRes = r.u(1);
    cbDataRes = r.u(1);
    r.skip(cbHeaderRes);
  }
  if (flags & 3) {
    err = "multi-part cabinets are not supported";
    return false;
  }
  struct Folder {
    uint32_t start;
    unsigned blocks, type;
  };
  std::vector<Folder> folders;
  for (unsigned i = 0; i < cFolders && r.ok; ++i) {
    Folder f{r.u(4), r.u(2), r.u(2)};
    r.skip(cbFolderRes);
    folders.push_back(f);
  }
  r.at = coffFiles;
  struct File {
    uint32_t size, offset;
    unsigned folder;
    std::string name;
  };
  std::vector<File> files;
  for (unsigned i = 0; i < cFiles && r.ok; ++i) {
    File f;
    f.size = r.u(4);
    f.offset = r.u(4);
    f.folder = r.u(2);
    r.skip(6); // date, time, attributes
    f.name = r.cstr();
    files.push_back(f);
  }
  if (!r.ok || files.empty() || files[0].folder >= folders.size()) {
    err = "corrupt cabinet";
    return false;
  }
  const File &file = files[0];
  const Folder &folder = folders[file.folder];
  unsigned type = folder.type & 0xf;
  if (type == 2 || type == 3)
    return externalExtract(cabPath, outPath, err);
  if (type != 0 && type != 1) {
    err = "unknown cabinet compression " + std::to_string(type);
    return false;
  }
  std::vector<uint8_t> data;
  r.at = folder.start;
  for (unsigned i = 0; i < folder.blocks && r.ok; ++i) {
    r.skip(4); // checksum
    unsigned cb = r.u(2), cbUncomp = r.u(2);
    r.skip(cbDataRes);
    if (!r.ok || r.at + cb > r.b.size())
      break;
    ArrayRef<uint8_t> in = r.b.slice(r.at, cb);
    r.at += cb;
    if (type == 0)
      data.insert(data.end(), in.begin(), in.end());
    else if (!inflateBlock(in, cbUncomp, data, err))
      return false;
    if (data.size() >= uint64_t(file.offset) + file.size)
      break;
  }
  if (!r.ok || data.size() < uint64_t(file.offset) + file.size) {
    err = "truncated cabinet";
    return false;
  }
  std::error_code ec;
  raw_fd_ostream os(outPath, ec, sys::fs::OF_None);
  if (ec) {
    err = "cannot write " + outPath.str() + ": " + ec.message();
    return false;
  }
  os.write(reinterpret_cast<const char *>(data.data() + file.offset), file.size);
  return true;
}
