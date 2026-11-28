//===- LoaderEmulator.cpp - Run a PE's loader stub in Unicorn -------------===//
//
// The environment is just enough for import-resolving and unpacking stubs:
//
// - the image's sections mapped at their addresses (read/write/execute);
// - a stack, and a TEB/PEB through the gs base (BeingDebugged = 0,
//   ImageBaseAddress set, no loader module list);
// - every import slot, and every address GetProcAddress hands out, points
//   at a one-byte `ret` thunk; a code hook on the thunks implements the API
//   (LoadLibrary/GetModuleHandle/GetProcAddress, VirtualProtect/
//   VirtualAlloc/VirtualFree, and trivial queries) before the `ret` runs.
//   Any other API stops emulation, as do unmapped accesses.
//
//===----------------------------------------------------------------------===//

#include "kraftwerk/Emu/LoaderEmulator.h"
#include "kraftwerk/Support/BinaryImage.h"

#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/Format.h"
#include "llvm/Support/FormatVariadic.h"

#include <unicorn/unicorn.h>

#include <algorithm>
#include <set>

using namespace llvm;
using namespace kraftwerk;

namespace {

constexpr uint64_t kPage = 0x1000;
constexpr uint64_t kStackBase = 0x0000700000000000ull;
constexpr uint64_t kStackSize = 0x100000;
constexpr uint64_t kTeb = 0x0000700000200000ull;
constexpr uint64_t kPeb = kTeb + kPage;
constexpr uint64_t kThunkBase = 0x0000710000000000ull;
constexpr uint64_t kThunkSize = 0x100000;
constexpr uint64_t kExitThunk = kThunkBase + kThunkSize - 16;
constexpr uint64_t kHeapBase = 0x0000720000000000ull;
constexpr uint64_t kModuleBase = 0x0000730000000000ull;

struct Emulator {
  const BinaryImage &image;
  const EmulateOptions &opts;
  uc_engine *uc = nullptr;
  LoaderRun run;

  std::map<uint64_t, std::string> thunkNames; // thunk -> "dll!name"
  std::map<std::string, uint64_t> thunkByName;
  std::map<std::string, uint64_t> modules;    // lower-case name -> handle
  std::map<uint64_t, std::string> moduleNames;
  uint64_t nextThunk = kThunkBase;
  uint64_t heapTop = kHeapBase;
  unsigned apiCalls = 0;
  std::set<unsigned> executedSegments;
  std::map<uint64_t, uint32_t> pageProtection; // VirtualProtect results

  Emulator(const BinaryImage &img, const EmulateOptions &o)
      : image(img), opts(o) {}
  ~Emulator() {
    if (uc)
      uc_close(uc);
  }

  uint64_t reg(int r) {
    uint64_t v = 0;
    uc_reg_read(uc, r, &v);
    return v;
  }
  void setReg(int r, uint64_t v) { uc_reg_write(uc, r, &v); }
  bool write64(uint64_t a, uint64_t v) {
    return uc_mem_write(uc, a, &v, 8) == UC_ERR_OK;
  }
  std::string readString(uint64_t a, bool wide) {
    std::string s;
    for (unsigned i = 0; i < 512; ++i) {
      uint16_t c = 0;
      if (uc_mem_read(uc, a + i * (wide ? 2 : 1), &c, wide ? 2 : 1) !=
          UC_ERR_OK)
        break;
      if (!c)
        break;
      s.push_back(char(c));
    }
    return s;
  }

  void stop(const std::string &why, bool handedOver = false) {
    if (run.stopReason.empty()) {
      run.stopReason = why;
      run.handedOver = handedOver;
      run.stoppedAt = reg(UC_X86_REG_RIP);
    }
    uc_emu_stop(uc);
  }

  uint64_t thunkFor(const std::string &name) {
    auto it = thunkByName.find(name);
    if (it != thunkByName.end())
      return it->second;
    uint64_t t = nextThunk;
    nextThunk += 16;
    thunkByName[name] = t;
    thunkNames[t] = name;
    return t;
  }

  uint64_t moduleHandle(std::string name) {
    name = StringRef(name).lower();
    if (!StringRef(name).contains('.'))
      name += ".dll";
    auto it = modules.find(name);
    if (it != modules.end())
      return it->second;
    uint64_t h = kModuleBase + modules.size() * 0x100000;
    modules[name] = h;
    moduleNames[h] = name;
    return h;
  }

  Error setup() {
    if (uc_open(UC_ARCH_X86, UC_MODE_64, &uc) != UC_ERR_OK)
      return createStringError("unicorn init failed");
    // Image sections, merged into page-aligned regions.
    std::vector<std::pair<uint64_t, uint64_t>> regions;
    for (const auto &seg : image.segments()) {
      uint64_t lo = seg.addr & ~(kPage - 1);
      uint64_t hi = (seg.addr + seg.bytes.size() + kPage - 1) & ~(kPage - 1);
      if (!regions.empty() && lo <= regions.back().second)
        regions.back().second = std::max(regions.back().second, hi);
      else
        regions.push_back({lo, hi});
    }
    for (auto [lo, hi] : regions)
      if (uc_mem_map(uc, lo, hi - lo, UC_PROT_ALL) != UC_ERR_OK)
        return createStringError(
            formatv("cannot map the image at {0:x}", lo).str());
    // Headers (the DOS/PE header page at the image base) are not sections;
    // map an empty page so code that reads its own headers does not fault.
    uint64_t base = image.segments().empty()
                        ? 0
                        : image.segments().front().addr & ~(0xFFFFull);
    if (base && (regions.empty() || base < regions.front().first))
      uc_mem_map(uc, base, kPage, UC_PROT_READ);
    for (const auto &seg : image.segments())
      uc_mem_write(uc, seg.addr, seg.bytes.data(), seg.bytes.size());

    uc_mem_map(uc, kStackBase, kStackSize, UC_PROT_READ | UC_PROT_WRITE);
    uc_mem_map(uc, kTeb, 2 * kPage, UC_PROT_READ | UC_PROT_WRITE);
    write64(kTeb + 0x30, kTeb);
    write64(kTeb + 0x60, kPeb);
    write64(kPeb + 0x10, base);
    setReg(UC_X86_REG_GS_BASE, kTeb);

    // API thunks: `ret`, the hook runs first.
    uc_mem_map(uc, kThunkBase, kThunkSize, UC_PROT_READ | UC_PROT_EXEC);
    std::vector<uint8_t> rets(kThunkSize, 0xC3);
    uc_mem_write(uc, kThunkBase, rets.data(), rets.size());
    for (const auto &[slot, name] : image.importSlots())
      write64(slot, thunkFor(name));

    uc_hook h;
    uc_hook_add(uc, &h, UC_HOOK_CODE, (void *)&Emulator::onThunk, this,
                kThunkBase, kThunkBase + kThunkSize - 1);
    uc_hook_add(uc, &h, UC_HOOK_BLOCK, (void *)&Emulator::onBlock, this, 1,
                0);
    uc_hook_add(uc, &h,
                UC_HOOK_MEM_READ_UNMAPPED | UC_HOOK_MEM_WRITE_UNMAPPED |
                    UC_HOOK_MEM_FETCH_UNMAPPED,
                (void *)&Emulator::onUnmapped, this, 1, 0);

    // Entry as after `call`: rsp = 8 mod 16, returning to the exit thunk.
    uint64_t sp = kStackBase + kStackSize - 0x1000 - 8;
    write64(sp, kExitThunk);
    setReg(UC_X86_REG_RSP, sp);
    return Error::success();
  }

  static bool onUnmapped(uc_engine *, uc_mem_type type, uint64_t addr, int,
                         int64_t, void *self) {
    auto *e = static_cast<Emulator *>(self);
    const char *kind = type == UC_MEM_FETCH_UNMAPPED  ? "fetch"
                       : type == UC_MEM_WRITE_UNMAPPED ? "write"
                                                       : "read";
    e->stop(formatv("unmapped {0} at {1:x}", kind, addr).str());
    return false;
  }

  int segmentIndex(uint64_t addr) {
    const auto &segs = image.segments();
    for (unsigned i = 0; i < segs.size(); ++i)
      if (addr >= segs[i].addr && addr < segs[i].addr + segs[i].bytes.size())
        return int(i);
    return -1;
  }

  static void onBlock(uc_engine *, uint64_t addr, uint32_t, void *self) {
    auto *e = static_cast<Emulator *>(self);
    int seg = e->segmentIndex(addr);
    if (seg < 0)
      return;
    if (e->opts.stopOnNewSection && !e->opts.stopAt && e->apiCalls > 0 &&
        !e->executedSegments.count(unsigned(seg))) {
      e->stop(formatv("entered a new section at {0:x}", addr).str(), true);
      return;
    }
    e->executedSegments.insert(unsigned(seg));
  }

  static void onThunk(uc_engine *, uint64_t addr, uint32_t, void *self) {
    static_cast<Emulator *>(self)->api(addr);
  }

  void api(uint64_t addr) {
    if (addr == kExitThunk) {
      stop("the entry point returned");
      return;
    }
    auto it = thunkNames.find(addr);
    if (it == thunkNames.end()) {
      stop(formatv("call into an unassigned thunk at {0:x}", addr).str());
      return;
    }
    ++apiCalls;
    const std::string &full = it->second;
    StringRef fn = StringRef(full).rsplit('!').second;
    if (fn.empty())
      fn = full;
    uint64_t a1 = reg(UC_X86_REG_RCX), a2 = reg(UC_X86_REG_RDX),
             a3 = reg(UC_X86_REG_R8), a4 = reg(UC_X86_REG_R9);
    std::string log = full;
    uint64_t ret = 0;

    if (fn == "LoadLibraryA" || fn == "LoadLibraryW" ||
        fn == "LoadLibraryExA" || fn == "LoadLibraryExW" ||
        fn == "GetModuleHandleA" || fn == "GetModuleHandleW") {
      bool wide = fn.ends_with("W");
      if (!a1) {
        ret = image.segments().front().addr & ~(0xFFFFull);
        log += "(NULL)";
      } else {
        std::string name = readString(a1, wide);
        ret = moduleHandle(name);
        log += "(" + name + ")";
      }
    } else if (fn == "GetProcAddress") {
      auto mod = moduleNames.find(a1);
      std::string dll = mod != moduleNames.end() ? mod->second : "?";
      std::string name = a2 < 0x10000 ? "#" + std::to_string(a2)
                                      : readString(a2, false);
      ret = thunkFor(dll + "!" + name);
      log += "(" + dll + ", " + name + ")";
    } else if (fn == "VirtualProtect") {
      for (uint64_t p = a1 & ~(kPage - 1); p < a1 + a2; p += kPage)
        pageProtection[p] = uint32_t(a3);
      if (a4)
        write64(a4, 0x20); // old: PAGE_EXECUTE_READ (4 bytes used)
      ret = 1;
      log += formatv("({0:x}, {1:x}, {2:x})", a1, a2, a3).str();
    } else if (fn == "VirtualAlloc") {
      uint64_t size = (a2 + kPage - 1) & ~(kPage - 1);
      uint64_t at = a1 ? (a1 & ~(kPage - 1)) : heapTop;
      if (uc_mem_map(uc, at, size, UC_PROT_ALL) != UC_ERR_OK && !a1) {
        stop("VirtualAlloc failed");
        return;
      }
      if (!a1)
        heapTop += size + kPage;
      ret = at;
      log += formatv("({0:x}, {1:x}) = {2:x}", a1, a2, at).str();
    } else if (fn == "VirtualFree" || fn == "CloseHandle" ||
               fn == "FlushInstructionCache") {
      ret = 1;
    } else if (fn == "IsDebuggerPresent" || fn == "GetLastError") {
      ret = 0;
    } else if (fn == "SetLastError" || fn == "Sleep") {
      ret = 0;
    } else if (fn == "CheckRemoteDebuggerPresent") {
      if (a2)
        uc_mem_write(uc, a2, "\0\0\0\0", 4);
      ret = 1;
    } else if (fn == "GetCurrentProcess") {
      ret = ~0ull;
    } else if (fn == "GetCurrentThread") {
      ret = ~1ull;
    } else if (fn == "GetCurrentProcessId") {
      ret = 0x1000;
    } else if (fn == "GetCurrentThreadId") {
      ret = 0x1004;
    } else if (fn == "GetTickCount" || fn == "GetTickCount64") {
      ret = 0x100000;
    } else if (fn == "QueryPerformanceCounter" ||
               fn == "QueryPerformanceFrequency") {
      if (a1)
        write64(a1, 1000000);
      ret = 1;
    } else if (fn == "GetSystemTimeAsFileTime") {
      if (a1)
        write64(a1, 0);
    } else if (fn == "ExitProcess" || fn == "TerminateProcess") {
      run.apiLog.push_back(log);
      stop("the program exited (" + fn.str() + ")");
      return;
    } else {
      run.apiLog.push_back(log);
      stop("unknown API " + full);
      return;
    }
    run.apiLog.push_back(log);
    setReg(UC_X86_REG_RAX, ret);
  }

  void collect() {
    // Memory, and slots holding an API address.
    std::set<uint64_t> iat;
    for (const auto &[slot, name] : image.importSlots())
      iat.insert(slot);
    for (const auto &seg : image.segments()) {
      std::vector<uint8_t> bytes(seg.bytes.size());
      uc_mem_read(uc, seg.addr, bytes.data(), bytes.size());
      for (uint64_t off = (8 - seg.addr % 8) % 8; off + 8 <= bytes.size();
           off += 8) {
        uint64_t v = 0;
        std::memcpy(&v, bytes.data() + off, 8);
        auto t = thunkNames.find(v);
        if (t != thunkNames.end() && !iat.count(seg.addr + off))
          run.resolvedSlots[seg.addr + off] = t->second;
      }
      run.memory.push_back({seg.addr, std::move(bytes)});
    }
    // Pages left writable by VirtualProtect, merged into ranges.
    for (auto [page, prot] : pageProtection) {
      bool w = prot & (0x04 | 0x08 | 0x40 | 0x80);
      if (!w)
        continue;
      if (!run.writable.empty() &&
          run.writable.back().first + run.writable.back().second == page)
        run.writable.back().second += kPage;
      else
        run.writable.push_back({page, kPage});
    }
  }
};

} // namespace

Expected<LoaderRun> kraftwerk::emulateLoader(const BinaryImage &image,
                                             const EmulateOptions &opts) {
  if (!image.entryPoint())
    return createStringError("the image has no entry point");
  Emulator e(image, opts);
  if (Error err = e.setup())
    return std::move(err);
  uc_err err = uc_emu_start(e.uc, image.entryPoint(), opts.stopAt, 0,
                            opts.maxInstructions);
  if (e.run.stopReason.empty()) {
    if (opts.stopAt && e.reg(UC_X86_REG_RIP) == opts.stopAt) {
      e.run.stopReason = formatv("reached {0:x}", opts.stopAt).str();
      e.run.handedOver = true;
    } else if (err != UC_ERR_OK) {
      e.run.stopReason = std::string("unicorn: ") + uc_strerror(err);
    } else {
      e.run.stopReason = "instruction limit";
    }
    e.run.stoppedAt = e.reg(UC_X86_REG_RIP);
  }
  e.collect();
  return std::move(e.run);
}

void kraftwerk::applyLoaderRun(BinaryImage &image, const LoaderRun &run) {
  for (const auto &[addr, bytes] : run.memory)
    image.writeBytes(addr, bytes);
  for (const auto &[slot, name] : run.resolvedSlots)
    image.addImport(slot, name);
  for (const auto &[addr, size] : run.writable)
    image.markWritable(addr, size);
  // What the loader changed is known now; later protection changes by the
  // program itself are not modelled.
  image.setProtectionsMayChange(false);
}
