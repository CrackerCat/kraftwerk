//===- LoaderEmulator.h - Run a PE's loader stub ---------------*- C++ -*-===//
//
// Protected executables often run a stub before the program proper: it
// resolves imports into its own pointer table (LoadLibrary/GetProcAddress),
// decrypts data, changes page protections. emulateLoader runs the image from
// its entry point in Unicorn with a minimal Windows environment until that
// stub hands over, and reports what it did, so static lifting can start from
// the state the program actually runs in.
//
//===----------------------------------------------------------------------===//

#ifndef KRAFTWERK_EMU_LOADEREMULATOR_H
#define KRAFTWERK_EMU_LOADEREMULATOR_H

#include "llvm/Support/Error.h"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace kraftwerk {
class BinaryImage;

struct EmulateOptions {
  /// Stop when execution reaches this address (0: automatic).
  uint64_t stopAt = 0;
  /// Automatic stop: the first time execution enters a section it has not
  /// run in before, after at least one API call (the stub handing over).
  bool stopOnNewSection = true;
  uint64_t maxInstructions = 50'000'000;
};

struct LoaderRun {
  /// Why emulation stopped, and where.
  std::string stopReason;
  uint64_t stoppedAt = 0;
  /// True if it stopped at the requested or automatic hand-over point
  /// (not at an unknown API, a fault or the instruction limit).
  bool handedOver = false;
  /// API calls in order, e.g. "kernel32.dll!LoadLibraryA(user32.dll)".
  std::vector<std::string> apiLog;
  /// Pointer slots in the image that hold an API address afterwards (not
  /// counting the import address table), as "dll!name".
  std::map<uint64_t, std::string> resolvedSlots;
  /// Ranges made writable by VirtualProtect.
  std::vector<std::pair<uint64_t, uint64_t>> writable;
  /// The image's mapped bytes when emulation stopped.
  std::vector<std::pair<uint64_t, std::vector<uint8_t>>> memory;
};

llvm::Expected<LoaderRun> emulateLoader(const BinaryImage &image,
                                        const EmulateOptions &options = {});

/// Applies a run to the image: the memory snapshot, the resolved slots as
/// imports, the writable ranges.
void applyLoaderRun(BinaryImage &image, const LoaderRun &run);

} // namespace kraftwerk

#endif
