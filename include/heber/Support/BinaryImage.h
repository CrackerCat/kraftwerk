//===- BinaryImage.h - Loaded executable image -----------------*- C++ -*-===//

#ifndef HEBER_SUPPORT_BINARYIMAGE_H
#define HEBER_SUPPORT_BINARYIMAGE_H

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/Support/Error.h"

#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace llvm::object {
class COFFObjectFile;
}

namespace heber {

/// A flat view of an executable's mapped segments and symbols. Works for
/// ELF, PE/COFF and Mach-O through llvm::object.
class BinaryImage {
public:
  enum class Arch { X86_64, AArch64, Unknown };

  struct Segment {
    uint64_t addr = 0;
    std::vector<uint8_t> bytes; // size == mapped size (zero-filled bss)
    bool executable = false;
    bool writable = false;
  };

  static llvm::Expected<BinaryImage> load(llvm::StringRef path);
  /// A single executable segment of raw x86-64 code (tests, shellcode).
  static BinaryImage fromBytes(uint64_t addr, std::vector<uint8_t> bytes,
                               Arch arch = Arch::X86_64);

  Arch arch() const { return archKind; }
  const std::vector<Segment> &segments() const { return segs; }

  /// Bytes from `addr` to the end of its segment, or empty if unmapped.
  llvm::ArrayRef<uint8_t> bytesAt(uint64_t addr) const;
  bool isExecutable(uint64_t addr) const;
  /// Name of the imported function whose pointer slot is at `addr` (PE
  /// import address table: "dll!name"; ELF GOT/PLT relocations: "name").
  std::optional<std::string> importAt(uint64_t addr) const;
  /// `size` bytes at `addr` if they lie in one segment that is not
  /// writable (constant data the program cannot change), else empty.
  llvm::ArrayRef<uint8_t> readOnlyBytes(uint64_t addr, size_t size) const;

  std::optional<uint64_t> symbolAddress(llvm::StringRef name) const;
  std::optional<std::string> symbolAt(uint64_t addr) const;
  uint64_t entryPoint() const { return entry; }
  /// Known function starts in executable sections, sorted and unique: ELF
  /// static and dynamic function symbols; PE exports, non-chained .pdata
  /// entries and the entry point.
  const std::vector<uint64_t> &functions() const { return funcs; }

private:
  Arch archKind = Arch::Unknown;
  std::vector<Segment> segs;
  llvm::StringMap<uint64_t> symbols;
  std::vector<std::pair<uint64_t, std::string>> byAddr;
  std::vector<uint64_t> funcs;
  std::map<uint64_t, std::string> imports; // pointer slot -> name
  uint64_t entry = 0;

  const Segment *segmentFor(uint64_t addr) const;
  static void addPEFunctions(BinaryImage &img,
                             const llvm::object::COFFObjectFile &coff);
};

} // namespace heber

#endif
