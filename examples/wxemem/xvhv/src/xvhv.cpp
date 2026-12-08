//
// xvhv - Xbox console hypervisor (Console XHV) stand-in for Razor Linux, on Windows 11.
//
// xvhv runs an unmodified Xbox console VBI (lnxnub + the Razor Linux kernel, built with l2p.exe and
// makevbi.exe) in a Windows Hypervisor Platform (WHP) partition. It plays the parts of the console that
// the guest talks to: the hypervisor (CPUID, synthetic MSRs, hypercalls, code integrity), the Host OS
// services behind XVIO (storage, network, GPU driver handshake) and the System OS (SRA) socket service.
//
// ====================================================================================================
// USAGE
// ====================================================================================================
//
//   xvhv.exe --vbi <file.vbi> [--disk <file>] [options]       Boot a console VBI (lnxnub + Razor kernel)
//   xvhv.exe --elf <vmlinux.bin> [--initrd <file>] [options]  Boot a Razor ELF kernel directly (no lnxnub)
//
//   --vbi <file>          Console VBI from makevbi.exe. VP0 starts at the VBI entry point with the VBI's
//                         CR3/GDT/IDT/stack, as the console VM loader does.
//   --elf <file>          Stripped Razor vmlinux.bin. xvhv builds page tables, boot_params, e820 and the
//                         command line itself, then enters startup_64 with the lnxnub calling convention.
//   --initrd <file>       initramfs for --elf.
//   --cmdline "<text>"    Kernel command line for --elf. (For --vbi, the command line is built into lnxnub;
//                         makevbi-razor.exe --cmdline sets it.)
//   --disk <file>         Disk shown to the guest as sda (XVIO storage, SCSI over storvsc):
//                           - a raw disk image (read-write), or
//                           - an XVD: fixed or dynamic, unencrypted, without data integrity (for example
//                             Razor.xvd). The XVD file is opened read-only. Guest writes go to an in-memory
//                             copy and are lost when xvhv exits. Encrypted or hashed XVDs are refused.
//   --xvd-overlay <file>  Pages loaded into the XVD's in-memory copy before boot. File format: repeated
//                         { uint64 drive page number, 4096 bytes }. Used to change a file on a read-only
//                         XVD without touching it (for example a root password in /etc/shadow).
//   --cpus <N>            Virtual processors (default 6). Razor delivers XVIO messages on VP 5, so use 6
//                         or more.
//   --mem <MB>            Guest RAM (default 2048 for --vbi, 1024 for --elf).
//   --guest-ip <a.b.c.d>  IPv4 address given to the Linux VM at start (default 11.0.2.15). The first
//                         number must be odd (see "Boot hand-off" below).
//   --gateway <a.b.c.d>   Default gateway given to the VM, and the address of xvhv's stand-in host
//                         (default 11.0.2.2).
//   --strict-xci          Enforce the rules of a green-signed retail console (see "Code integrity" and
//                         "Strict checks"). Without it, xvhv behaves like a red-signed devkit.
//   --pause-kdb           Stop at the kernel's first kdb prompt instead of sending "go".
//   --no-xgpu-init        Do not answer the GPU driver's start-up message.
//   --alias1              Map the Alias-1 (unencrypted) mirror of RAM at GPA + 128 GB.
//   --verbose             Log every MSR, hypercall, CPUID and XVIO message.
//
//   Console: guest text appears in the Windows console; keyboard input goes to the guest console (ttyX0).
//   Ctrl+] ends the VM. "poweroff -ff" or "reboot -ff" in the guest also ends it.
//
//   Exit codes: 0 = guest shut down or rebooted, 42 = code-integrity violation (--strict-xci),
//               43 = guest crash: triple fault, access to unmapped memory, or an unknown exit.
//
//   Example (Razor 6.18 with Hoi's Razor.xvd, full systemd, login root / razor):
//     xvhv.exe --vbi gamecore-6.18-xvd.vbi --disk Razor.xvd --xvd-overlay root-password-razor.ovl
//              --cpus 6 --mem 2048 --strict-xci
//
// ====================================================================================================
// WHAT XVHV SIMULATES (what a real console provides, and how xvhv stands in for it)
// ====================================================================================================
//
// CPU identity (CPUID)
//   - Vendor AuthenticAMD, family 0x17, model 0x71 (Zen 2), even on an Intel host. Brand string
//     "AMD Zen 2 (Xbox console, emulated by xvhv)".
//   - The same feature masks as Console XHV (vpcpuid.c): leaf 1 hides DTES64, MONITOR, DS-CPL, VMX,
//     SMX, EST, TM2, CNXT-ID, xTPR, PDCM, DCA, TSC-deadline, MTRR, PSN, DS, ACPI, TM, PBE and sets
//     X2APIC and "hypervisor present". Leaf 7 hides SMEP, SMAP, UMIP and FSGSBASE. Leaf 0x80000001
//     hides SVM, ExtApicSpace, SKINIT, IBS, WDT, LWP, NodeId, MTRR and 1 GB pages.
//   - Topology as a console guest sees it: N cores in one package, one thread per core
//     (0x80000008, 0x8000001E with no SMT). Intel topology leaves 0xB and 0x1F return 0.
//   - Hypervisor leaves 0x40000000-0x4000000A: "Microsoft Xb" vendor, "Hv#1" interface, feature bits.
//
// Synthetic MSRs (0x400000xx, the Console XHV interface)
//   - Guest OS ID, VP index, VP count, OS flavor (GameCore/Linux), boot ID, reset (ends the VM),
//     kernel-config-done, crash registers.
//   - Time: reference counter (100 ns), TSC frequency, APIC timer frequency (10 MHz), UTC time.
//   - SynIC: SCONTROL, SVERSION, SIMP/SIEFP pages, SINT0-15, EOM, EOI.
//   - Timers: per-VP and per-VM timer control MSRs. xvhv runs them on a host thread and raises the
//     programmed vector on the VP when they expire.
//   - TLB flush: TBFLUSH (range), TBFLUSH_ALL and FLUSHTB_CURRENT. As in Console XHV (SvmExec.c), the
//     CPU set in the control word chooses the target VPs (0 = all). Each target VP flushes its TLB
//     (CR3 reload; CR4.PGE toggle for global flushes) before it runs again, and the caller waits.
//   - Cache: WBINVD and FLUSHWB MSRs are accepted.
//   - AP start-up: XV_X64_MSR_STARTUP_AP starts a VP directly in 64-bit mode from the state block the
//     kernel fills (no INIT/SIPI).
//   - Debugger transport (KDVM, 0x400000F1-F6): carries the kernel console. Guest text goes to the
//     Windows console; typed keys go back to the guest. The first kdb break-in at boot is continued
//     automatically.
//   - An unknown synthetic MSR gets #GP(0) with --strict-xci, as on the console.
//
// Hypercalls (vmmcall)
//   - On an AMD host WHP reports vmmcall directly. On an Intel host vmmcall is an invalid instruction,
//     so xvhv catches the #UD, decodes the hypercall and returns to the next instruction.
//   - Handled: GET_PARTITION_ID (answers ERA), CREATE/DELETE/CONNECT/DISCONNECT_PORT, POST_MESSAGE,
//     SIGNAL_EVENT, FLUSH_VA_LIST, the code-page calls below, MAKE_DATA_PAGE_*, LOCK_VP_REGISTERS,
//     VERIFY_SIGNATURE_PAGE and READ_CODE_BYTES. Unknown calls return INVALID_HYPERCALL_CODE.
//
// Code integrity (XCI)
//   - VERIFY_AND_MAP_CODE_PAGE, COPY_CODE_PAGE and UNMAP_CODE_PAGE manage executable code pages, as
//     lnxnub and the kernel use them. Code pages live in the bit-38 executable alias of RAM.
//   - With --strict-xci: every VBI code page and every mapped code page is read-only in the WHP
//     second-level page tables. A guest write to one stops the VM with exit code 42.
//     MAKE_CODE_PAGE_WRITEABLE is refused. This is the green-signed rule.
//   - Without --strict-xci: code pages may be made writable, as on a red-signed devkit (kdb breakpoints).
//
// Memory
//   - RAM at the base the VBI asks for (4 GB for Razor), sized by --mem. xvhv grows the VBI's memory
//     descriptor to match, as the console loader does.
//   - Overlay region at 0x1FFFF80000 (512 KB) for the per-CPU SynIC and assist pages.
//   - Bit-38 executable alias of RAM (code pages) and optional Alias-1 mirror (--alias1).
//
// Interrupts and timers
//   - WHP's X2APIC in x2APIC mode. Console XHV acknowledges high vectors itself (Razor sends no EOI for
//     timer and IPI vectors), so xvhv clears those in-service bits for the guest.
//   - The APIC timer runs at the console's 10 MHz rate.
//
// Boot hand-off (VBI)
//   - RDX at the VBI entry = gateway (high 32 bits) : IPv4 address (low 32 bits), network byte order,
//     as the console passes them. lnxnub copies them into boot_params (alt_mem_k / scratch). Razor's
//     DHCP code answers the guest's DHCP with them. Bit 0 of RDX also makes lnxnub add
//     "earlyprintk=xhvc console=ttyX0 xkgdboc kgdbwait" to the command line, so the IP's first byte
//     must be odd.
//
// XVIO (Host OS and SRA services over SynIC messages and shared ring buffers)
//   - Internal service: INIT_CONFIG, INIT_VERSION and SETUP_RING_BUFFER, answered as the Host OS does.
//   - Storage (storvsc): SCSI INQUIRY, READ CAPACITY, READ/WRITE, MODE SENSE, SYNCHRONIZE CACHE and
//     others on the --disk file. An XVD is read through its block table: the drive offset plus the
//     metadata pages is looked up in the BAT (blocks of 170 pages); blocks that are not stored read as
//     zeros (rules from the Xbox storage driver, xvdd/xstream.c).
//   - Network (netvsc): NVSP v1 set-up, receive and send buffers, RNDIS INIT/QUERY/SET (MAC
//     00:15:5D:58:42:01, link up, MTU 1500, no offloads) and data frames. A stand-in host at the
//     gateway address answers ARP and ICMP echo. There is no route to a real network.
//   - Sockets (xvsocket to the SRA): the ring handshake and the Razor constants service on port 17003,
//     which sends a test console ID ("XVHV-EMULATED-CONSOLE-0001") and SRA version.
//   - GPU (XGS): answers the GPU driver's ERA_INIT with the hardware configuration and maps one page
//     of register space and three read-only pages at 0x1F0000000, so the driver starts. No GPU
//     commands run.
//
// Strict checks (--strict-xci)
//   - Write to a locked code page: exit 42. MAKE_CODE_PAGE_WRITEABLE: refused.
//   - Any I/O port access: #UD (a console guest has no legacy PC ports). Without --strict-xci, reads
//     return 0xFF and COM1 (0x3F8) writes go to the console.
//   - Unknown synthetic MSR, or an AMD MSR the console does not expose (for example HWCR, LS_CFG): #GP(0).
//
// ====================================================================================================
// WHAT XVHV DOES NOT SIMULATE
// ====================================================================================================
//   - Architectural MSRs that Windows Hyper-V handles itself never reach xvhv, so xvhv cannot check them.
//   - Hypercall error paths: most calls succeed; queue-full and other console errors are not produced.
//   - Exact SynIC and timer timing, and execute rights on ordinary RAM (xvhv lets RAM execute; only
//     locked code pages are enforced).
//   - Real GPU work, a real network, encrypted or integrity-protected XVDs, signature checks, and
//     console speed.
//
// Build: cl /nologo /std:c++20 /O2 /W4 /WX /EHsc /D_CRT_SECURE_NO_WARNINGS xvhv.cpp /link WinHvPlatform.lib
//

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <WinHvPlatform.h>
#include <intrin.h>
#include <io.h>
#include <fcntl.h>

#include <atomic>
#include <chrono>
#include <cinttypes>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_set>
#include <unordered_map>
#include <vector>

#include "xvhv_abi.h"

#pragma comment(lib, "WinHvPlatform.lib")

namespace {

constexpr uint64_t ONE_MB = 1024ULL * 1024ULL;
constexpr uint64_t ONE_GB = 1024ULL * 1024ULL * 1024ULL;
constexpr uint64_t ALIAS1_OFFSET = 128ULL * ONE_GB; // 0x20_0000_0000

// Standard Linux x86_64 virtual address constants
constexpr uint64_t LINUX_START_KERNEL_MAP = 0xFFFFFFFF80000000ULL;
constexpr uint64_t LINUX_PAGE_OFFSET_L4 = 0xFFFF888000000000ULL;

// Physical layout for direct Razor ELF boot
constexpr uint64_t ELF_BOOT_PARAMS_GPA = 0x00010000ULL;
constexpr uint64_t ELF_CMDLINE_GPA     = 0x00020000ULL;
constexpr uint64_t ELF_PGT_BASE_GPA    = 0x00100000ULL; // Temporary 64-bit page tables (1 MB)
constexpr uint64_t ELF_GDT_GPA         = 0x00009000ULL;
constexpr uint64_t ELF_TSS_GPA         = 0x0000A000ULL;
constexpr uint64_t ELF_PERCPU_BASE_GPA = 0x04000000ULL; // 64 MB
constexpr uint64_t ELF_INITRD_BASE_GPA = 0x08000000ULL; // 128 MB

// Control register bits
constexpr uint64_t CR0_PE = 1ULL << 0;
constexpr uint64_t CR0_MP = 1ULL << 1;
constexpr uint64_t CR0_ET = 1ULL << 4;
constexpr uint64_t CR0_NE = 1ULL << 5;
constexpr uint64_t CR0_WP = 1ULL << 16;
constexpr uint64_t CR0_PG = 1ULL << 31;

constexpr uint64_t CR4_PSE = 1ULL << 4;
constexpr uint64_t CR4_PAE = 1ULL << 5;
constexpr uint64_t CR4_MCE = 1ULL << 6;
constexpr uint64_t CR4_PGE = 1ULL << 7;
constexpr uint64_t CR4_OSFXSR = 1ULL << 9;
constexpr uint64_t CR4_OSXMMEXCPT = 1ULL << 10;
constexpr uint64_t CR4_OSXSAVE = 1ULL << 18;

constexpr uint64_t EFER_SCE = 1ULL << 0;
constexpr uint64_t EFER_LME = 1ULL << 8;
constexpr uint64_t EFER_LMA = 1ULL << 10;
constexpr uint64_t EFER_NXE = 1ULL << 11;

constexpr uint64_t APIC_BASE_ADDR = 0xFEE00000ULL;
constexpr uint64_t APIC_BASE_BSP = 1ULL << 8;
constexpr uint64_t APIC_BASE_X2APIC = 1ULL << 10;
constexpr uint64_t APIC_BASE_ENABLE = 1ULL << 11;

constexpr uint64_t XBOX_DEFAULT_PAT = 0x0007010600070106ULL;

struct VmConfig {
    std::string vbiPath;
    std::string elfPath;
    std::string initrdPath;
    std::string diskPath;
    std::string cmdline = "earlyprintk=xhvc console=ttyX0 rdinit=/init nokaslr";
    uint32_t vpCount = 6;
    uint64_t memoryMb = 0; // 0 = auto (1024 ELF, 5120 VBI)
    bool mapAlias1 = true; // Alias-1 mirror at GPA + 128 GB (used by Razor gpucore.c GPU PTs & GameCore)
    bool strictXci = false; // Green-signed Console XHV hardware EPT/NPT Read+Execute (NO-WRITE) code-page enforcement!
    bool pauseKdb = false; // Stop at initial [0]kdb> kgdbwait prompt instead of auto-sending 'go'
    bool verbose = false;
    bool noXgpuInit = false;
    std::string xvdOverlayPath;   // optional pages preloaded into the XVD write overlay (testing)
    uint8_t guestIp[4] = {11, 0, 2, 15};   // passed to the Linux VM in RDX (first byte must be odd)
    uint8_t gatewayIp[4] = {11, 0, 2, 2};  // xvhv's stand-in host / gateway
};

struct XvioRingState {
    bool active = false;
    uint32_t serviceId = 0;
    uint64_t targetPartId = 0;
    uint64_t c2sGpa = 0;
    uint32_t c2sDataBytes = 0;
    uint64_t s2cGpa = 0;
    uint32_t s2cDataBytes = 0;
    uint16_t flagNumber = 0;
    uint16_t flagBase = 0;
    uint32_t targetVp = 0;
    uint32_t sint = 2;  // XVIO_HOST_GUEST_SINT; socket ring to SRA uses XVIO_GUEST_GUEST_SINT (3)
};

struct SynicSintState {
    uint8_t vector = 0;
    bool masked = true;
    bool autoEoi = false;
    std::deque<XvMessage> queue;
};

struct VpState {
    uint32_t vpIndex = 0;
    std::atomic<bool> started{false};
    std::atomic<bool> synicEnabled{false};
    uint64_t apicBase = APIC_BASE_ADDR | APIC_BASE_ENABLE | APIC_BASE_X2APIC;
    uint64_t tscAux = 0;
    uint64_t vpTimerControl1 = 0;
    uint64_t vpTimerDeadline100ns = 0;
    std::mutex synicLock;
    SynicSintState sints[XV_SYNIC_SINT_COUNT];
    std::thread worker;
    std::atomic<uint32_t> flushPending{0};   // 1 = flush, 2 = flush including global entries
    std::atomic<uint64_t> flushSeq{0};       // bumps when this VP has done a requested flush
};

struct KdvmState {
    std::mutex lock;
    uint64_t sendGpa = 0;
    uint64_t recvGpa = 0;
    uint64_t pendingGpa = 0;
    uint64_t lastStatus = 0;
    bool ackPending = false;
    uint32_t ackPacketId = 0;
    bool getStringPending = false;
    uint32_t getStringMaxLen = 0;
    uint32_t hostPacketId = 0x80800000U;
    std::deque<char> stdinQueue;
};

struct VmContext {
    VmConfig cfg;
    WHV_PARTITION_HANDLE partition = nullptr;

    // Guest main RAM (mapped at ramGpaBase .. ramGpaBase + ramSize)
    uint8_t* ramHost = nullptr;
    uint64_t ramGpaBase = 0;
    uint64_t ramSize = 0;

    // Optional Alias-1 view backed by same pagefile section
    HANDLE ramSection = nullptr;
    uint8_t* alias1Host = nullptr;
    uint8_t* execAliasHost = nullptr; // Bit-38 executable code alias (GPA + 256 GB, used by VBI/lnxnub)
    static constexpr uint64_t EXEC_ALIAS_BIT = (1ULL << 38); // 0x40_0000_0000 (256 GB)

    // Console Overlay Region (128 pages at XV_OVERLAY_ADDRESS_BASE)
    uint8_t* overlayHost = nullptr;

    // Mock XGPU MMIO + ReadOnly MMIO pages (mapped at GPA 0x1F0000000 for drivers/xgpu)
    uint8_t* xgpuMmioHost = nullptr;
    static constexpr uint64_t XGPU_MMIO_GPA = 0x1F0000000ULL;
    static constexpr uint64_t XGPU_ROMMIO_GPA = 0x1F0001000ULL;
    static constexpr uint32_t XGPU_MMIO_PAGES = 1;
    static constexpr uint32_t XGPU_ROMMIO_PAGES = 3;

    // Optional host backing disk image for XVIO_SERVICE_STORAGE (--disk)
    HANDLE diskHandle = INVALID_HANDLE_VALUE;
    uint64_t diskSizeBytes = 0;

    // XVD disk (unencrypted, no data integrity): read-only file + in-memory write overlay
    bool diskIsXvd = false;
    bool xvdDynamic = false;
    uint32_t xvdMetaPages = 0;
    uint32_t xvdFirstDynPage = 0;
    uint64_t xvdDataBase = 0;
    std::vector<uint32_t> xvdBat;
    std::mutex xvdOverlayLock;
    std::unordered_map<uint64_t, std::vector<uint8_t>> xvdOverlay;   // 4 KB guest page -> data

    // Active Host XVIO ring buffers
    XvioRingState storRing;
    XvioRingState sockRing;          // XVIO_SERVICE_XVSOCKET, guest <-> SRA (emulated)
    XvioRingState netRing;           // XVIO_SERVICE_NETWORK, guest <-> host (emulated)
    std::vector<uint64_t> netRecvPfns;   // guest receive buffer pages (from the MDL)
    std::vector<uint64_t> netSendPfns;   // guest send buffer pages
    uint32_t netRecvBytes = 0, netSendBytes = 0;
    uint32_t netRecvNext = 0;            // next free receive section
    static constexpr uint32_t NET_RECV_SECTION = 1728;
    static constexpr uint32_t NET_SEND_SECTION = 6144;
    uint64_t netTxFrames = 0, netRxFrames = 0;
    uint64_t sockNextAcceptCtx = 0x5000;

    // Host/guest platform state
    uint64_t guestOsId = 0;
    uint64_t tscFrequencyHz = 0;
    uint64_t qpcFreq = 0;
    uint64_t startQpc = 0;
    uint64_t kcfgDone = 0;
    bool isIntelHost = false;

    std::atomic<bool> shutdownRequested{false};
    std::vector<std::unique_ptr<VpState>> vps;
    KdvmState kdvm;

    std::mutex logLock;
    std::mutex xvioLock;
    std::mutex xciLock;
    std::unordered_set<uint64_t> xciCodePages; // Canonical GPAs currently locked Read+Execute (NO WRITE) in hardware EPT/NPT
    uint64_t xciLockCount = 0;
    uint64_t xciCopyCount = 0;
    uint64_t xciUnmapCount = 0;
    uint64_t xciMakeWritableRejected = 0;
    bool xciViolationHit = false;
    bool unexpectedExit = false;  // guest crash / unmapped access: never report success
    std::thread timerThread;
    std::thread stdinThread;

    // Hardware EPT/NPT per-page protection update for --strict-xci
    // Tracks exact GPAs (canonical vs Bit-38 exec alias separately!) just like real Console XHV!
    // When a canonical page is locked RO+Exec, its Alias-1 mirror is also made RO (no write via any alias).
    bool XciSetGpaCodeLock(uint64_t exactGpa, uint64_t pageCount, bool lockReadOnlyExec) {
        if (!cfg.strictXci || pageCount == 0) return true;
        bool isBit38 = (exactGpa & EXEC_ALIAS_BIT) != 0;
        uint64_t canonStart = exactGpa & ~EXEC_ALIAS_BIT;
        if (canonStart < ramGpaBase || (canonStart + pageCount * XV_PAGE_SIZE) > (ramGpaBase + ramSize)) {
            return false;
        }
        uint64_t offset = canonStart - ramGpaBase;
        uint64_t bytes = pageCount * XV_PAGE_SIZE;
        WHV_MAP_GPA_RANGE_FLAGS flags = lockReadOnlyExec
            ? (WHvMapGpaRangeFlagRead | WHvMapGpaRangeFlagExecute)
            : (WHvMapGpaRangeFlagRead | WHvMapGpaRangeFlagWrite | WHvMapGpaRangeFlagExecute);

        if (isBit38) {
            if (execAliasHost) {
                HRESULT hr = WHvMapGpaRange(partition, execAliasHost + offset, exactGpa, bytes, flags);
                if (FAILED(hr)) return false;
            }
        } else {
            HRESULT hr = WHvMapGpaRange(partition, ramHost + offset, canonStart, bytes, flags);
            if (FAILED(hr)) return false;
            if (alias1Host) {
                WHV_MAP_GPA_RANGE_FLAGS a1 = lockReadOnlyExec
                    ? WHvMapGpaRangeFlagRead
                    : (WHvMapGpaRangeFlagRead | WHvMapGpaRangeFlagWrite);
                hr = WHvMapGpaRange(partition, alias1Host + offset, canonStart + ALIAS1_OFFSET, bytes, a1);
                if (FAILED(hr)) return false;
            }
        }

        std::lock_guard<std::mutex> guard(xciLock);
        for (uint64_t i = 0; i < pageCount; ++i) {
            uint64_t pg = exactGpa + i * XV_PAGE_SIZE;
            if (lockReadOnlyExec) {
                if (xciCodePages.insert(pg).second) ++xciLockCount;
            } else {
                xciCodePages.erase(pg);
            }
        }
        return true;
    }

    // Convenience: lock both canonical and Bit-38 views for ELF/VBI initial setup
    bool XciSetRangeProtection(uint64_t gpaStart, uint64_t pageCount, bool lockReadOnlyExec) {
        bool ok = XciSetGpaCodeLock(gpaStart & ~EXEC_ALIAS_BIT, pageCount, lockReadOnlyExec);
        if (ok && execAliasHost) {
            ok = XciSetGpaCodeLock((gpaStart & ~EXEC_ALIAS_BIT) | EXEC_ALIAS_BIT, pageCount, lockReadOnlyExec);
        }
        return ok;
    }

    bool XciIsLockedCodePage(uint64_t gpa) {
        uint64_t page = gpa & ~0xFFFULL;
        std::lock_guard<std::mutex> guard(xciLock);
        if (xciCodePages.find(page) != xciCodePages.end()) return true;
        if (cfg.mapAlias1 && page >= (ramGpaBase + ALIAS1_OFFSET) && page < (ramGpaBase + ALIAS1_OFFSET + ramSize)) {
            if (xciCodePages.find(page - ALIAS1_OFFSET) != xciCodePages.end()) return true;
        }
        return false;
    }

    void Log(const char* fmt, ...) {
        std::lock_guard<std::mutex> guard(logLock);
        va_list ap;
        va_start(ap, fmt);
        std::vfprintf(stderr, fmt, ap);
        std::fprintf(stderr, "\n");
        std::fflush(stderr);
        va_end(ap);
    }

    void LogV(const char* fmt, ...) {
        if (!cfg.verbose) return;
        std::lock_guard<std::mutex> guard(logLock);
        va_list ap;
        va_start(ap, fmt);
        std::fprintf(stderr, "[xvhv] ");
        std::vfprintf(stderr, fmt, ap);
        std::fprintf(stderr, "\n");
        std::fflush(stderr);
        va_end(ap);
    }

    uint64_t Now100ns() const {
        LARGE_INTEGER now{};
        QueryPerformanceCounter(&now);
        uint64_t delta = static_cast<uint64_t>(now.QuadPart) - startQpc;
        // Avoid overflow for long uptimes
        uint64_t sec = delta / qpcFreq;
        uint64_t rem = delta % qpcFreq;
        return sec * 10000000ULL + (rem * 10000000ULL) / qpcFreq;
    }

    // Translate GPA -> host pointer (main RAM or Overlay)
    uint8_t* GpaToHost(uint64_t gpa, uint64_t len = 1) const {
        if (gpa >= ramGpaBase && (gpa + len) <= (ramGpaBase + ramSize) && (gpa + len) >= gpa) {
            return ramHost + (gpa - ramGpaBase);
        }
        if (gpa >= XV_OVERLAY_ADDRESS_BASE &&
            (gpa + len) <= XV_OVERLAY_ADDRESS_TOP &&
            (gpa + len) >= gpa) {
            return overlayHost + (gpa - XV_OVERLAY_ADDRESS_BASE);
        }
        if (cfg.mapAlias1 && gpa >= (ramGpaBase + ALIAS1_OFFSET)) {
            uint64_t baseGpa = gpa - ALIAS1_OFFSET;
            if (baseGpa >= ramGpaBase && (baseGpa + len) <= (ramGpaBase + ramSize)) {
                return ramHost + (baseGpa - ramGpaBase);
            }
        }
        if (execAliasHost && (gpa & EXEC_ALIAS_BIT) != 0) {
            uint64_t baseGpa = gpa & ~EXEC_ALIAS_BIT;
            if (baseGpa >= ramGpaBase && (baseGpa + len) <= (ramGpaBase + ramSize)) {
                return ramHost + (baseGpa - ramGpaBase);
            }
        }
        return nullptr;
    }

    // Overlay page helpers (exact formula from Razor-5.15/arch/x86/kernel/cpu/mshyperv.c:75-100)
    uint8_t* OverlayPage(uint32_t vpIndex, uint32_t subOffset) const {
        uint32_t off = vpIndex * 3 + subOffset;
        if (vpIndex >= XV_MAX_LEGACY_VPS_PER_VM) {
            off += XV_OVERLAY_SMT_VPS_BIAS;
        }
        return overlayHost + (static_cast<uint64_t>(off) * XV_PAGE_SIZE);
    }

    XvMessagePage* SimPage(uint32_t vpIndex) const {
        return reinterpret_cast<XvMessagePage*>(OverlayPage(vpIndex, 2));
    }

    uint8_t* SiefPage(uint32_t vpIndex) const {
        return OverlayPage(vpIndex, 1);
    }

    // Walk 4-level x86_64 guest page tables (for reading guest instructions / GVA buffers)
    bool TranslateGva(uint64_t cr3, uint64_t gva, uint64_t* outGpa) const {
        uint64_t pml4Gpa = cr3 & 0x000FFFFFFFFFF000ULL;
        auto readU64 = [this](uint64_t pa, uint64_t* val) -> bool {
            uint8_t* p = GpaToHost(pa, 8);
            if (!p) return false;
            std::memcpy(val, p, 8);
            return true;
        };

        uint64_t pml4e = 0, pdpte = 0, pde = 0, pte = 0;
        if (!readU64(pml4Gpa + (((gva >> 39) & 0x1FF) * 8), &pml4e) || !(pml4e & 1)) return false;
        uint64_t pdptGpa = pml4e & 0x000FFFFFFFFFF000ULL;
        if (!readU64(pdptGpa + (((gva >> 30) & 0x1FF) * 8), &pdpte) || !(pdpte & 1)) return false;
        if (pdpte & (1ULL << 7)) { // 1 GB page
            *outGpa = (pdpte & 0x000FFFFFC0000000ULL) | (gva & 0x3FFFFFFFULL);
            return true;
        }
        uint64_t pdGpa = pdpte & 0x000FFFFFFFFFF000ULL;
        if (!readU64(pdGpa + (((gva >> 21) & 0x1FF) * 8), &pde) || !(pde & 1)) return false;
        if (pde & (1ULL << 7)) { // 2 MB page
            *outGpa = (pde & 0x000FFFFFFFE00000ULL) | (gva & 0x1FFFFFULL);
            return true;
        }
        uint64_t ptGpa = pde & 0x000FFFFFFFFFF000ULL;
        if (!readU64(ptGpa + (((gva >> 12) & 0x1FF) * 8), &pte) || !(pte & 1)) return false;
        *outGpa = (pte & 0x000FFFFFFFFFF000ULL) | (gva & 0xFFFULL);
        return true;
    }

    bool InjectInterrupt(uint32_t vpIndex, uint8_t vector) {
        if (vector < 16) return false;
        WHV_INTERRUPT_CONTROL ctrl{};
        ctrl.Type = WHvX64InterruptTypeFixed;
        ctrl.DestinationMode = WHvX64InterruptDestinationModePhysical;
        ctrl.TriggerMode = WHvX64InterruptTriggerModeEdge;
        ctrl.Destination = vpIndex;
        ctrl.Vector = vector;
        HRESULT hr = WHvRequestInterrupt(partition, &ctrl, sizeof(ctrl));
        if (FAILED(hr)) {
            LogV("WHvRequestInterrupt(vp=%u, vec=0x%02x) failed: 0x%08X", vpIndex, vector, (unsigned)hr);
            return false;
        }
        return true;
    }

    void DeliverNextSynicMessageLocked(uint32_t vpIndex, uint32_t sintIndex) {
        auto& vp = vps[vpIndex];
        auto& sint = vp->sints[sintIndex];
        if (!vp->synicEnabled.load() || sint.queue.empty()) return;

        XvMessagePage* sim = SimPage(vpIndex);
        volatile uint32_t* msgTypePtr = &sim->SintMessage[sintIndex].Header.MessageType;
        if (*msgTypePtr != 0) {
            // Slot busy; mark MessagePending so guest writes EOM when done
            sim->SintMessage[sintIndex].Header.MessageFlags |= 1;
            return;
        }

        XvMessage msg = sint.queue.front();
        sint.queue.pop_front();
        if (!sint.queue.empty()) {
            msg.Header.MessageFlags |= 1;
        }

        // Write payload first, then publish MessageType with release fence
        std::memcpy(&sim->SintMessage[sintIndex].Payload[0], msg.Payload, XV_MESSAGE_PAYLOAD_BYTE_COUNT);
        sim->SintMessage[sintIndex].Header.PayloadSize = msg.Header.PayloadSize;
        sim->SintMessage[sintIndex].Header.MessageFlags = msg.Header.MessageFlags;
        sim->SintMessage[sintIndex].Header.Sender = msg.Header.Sender;
        MemoryBarrier();
        sim->SintMessage[sintIndex].Header.MessageType = msg.Header.MessageType;
        MemoryBarrier();

        if (!sint.masked && sint.vector >= 16) {
            InjectInterrupt(vpIndex, sint.vector);
        }
    }

    void PostSynicMessageToGuest(uint32_t vpIndex, uint32_t sintIndex, uint64_t senderPartId,
                                 const void* payload, uint8_t payloadSize) {
        if (vpIndex >= vps.size()) vpIndex = 0;
        if (sintIndex >= XV_SYNIC_SINT_COUNT) return;

        XvMessage msg{};
        msg.Header.MessageType = 1; // Non-zero HV message type
        msg.Header.PayloadSize = payloadSize;
        msg.Header.MessageFlags = 0;
        msg.Header.Sender = senderPartId;
        if (payload && payloadSize > 0) {
            std::memcpy(msg.Payload, payload, payloadSize);
        }

        auto& vp = vps[vpIndex];
        std::lock_guard<std::mutex> guard(vp->synicLock);
        vp->sints[sintIndex].queue.push_back(msg);
        DeliverNextSynicMessageLocked(vpIndex, sintIndex);
    }

    void SignalSynicEventToGuest(uint32_t vpIndex, uint32_t sintIndex, uint16_t flagNumber) {
        if (vpIndex >= vps.size()) vpIndex = 0;
        if (sintIndex >= XV_SYNIC_SINT_COUNT || flagNumber >= 2048) return;

        uint8_t* sief = SiefPage(vpIndex);
        uint8_t* sintFlags = sief + (sintIndex * 256);
        volatile LONG* dword = reinterpret_cast<volatile LONG*>(sintFlags + ((flagNumber / 32) * 4));
        InterlockedOr(dword, 1L << (flagNumber % 32));

        auto& vp = vps[vpIndex];
        std::lock_guard<std::mutex> guard(vp->synicLock);
        auto& sint = vp->sints[sintIndex];
        if (vp->synicEnabled.load() && !sint.masked && sint.vector >= 16) {
            InjectInterrupt(vpIndex, sint.vector);
        }
    }
};

// ============================================================================
// Helper Utilities
// ============================================================================

bool ReadEntireFile(const std::string& path, std::vector<uint8_t>& out) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return false;
    auto size = f.tellg();
    if (size <= 0) return false;
    out.resize(static_cast<size_t>(size));
    f.seekg(0, std::ios::beg);
    return static_cast<bool>(f.read(reinterpret_cast<char*>(out.data()), size));
}

WHV_X64_SEGMENT_REGISTER MakeSeg(uint16_t sel, uint64_t base, uint32_t limit, uint16_t attr) {
    WHV_X64_SEGMENT_REGISTER r{};
    r.Base = base;
    r.Limit = limit;
    r.Selector = sel;
    r.Attributes = attr;
    return r;
}

uint32_t ComputeKdChecksum(const uint8_t* data, uint32_t len) {
    uint32_t sum = 0;
    for (uint32_t i = 0; i < len; ++i) sum += data[i];
    return sum;
}

// ============================================================================
// XVIO Packetlib Ring Engine + StorVSC (XVIO_SERVICE_STORAGE) Backend
// ============================================================================

void RingReadWrap(const uint8_t* ringData, uint32_t ringSize, uint32_t offset, void* dst, uint32_t len) {
    uint32_t first = std::min(len, ringSize - offset);
    std::memcpy(dst, ringData + offset, first);
    if (len > first) {
        std::memcpy(static_cast<uint8_t*>(dst) + first, ringData, len - first);
    }
}

void RingWriteWrap(uint8_t* ringData, uint32_t ringSize, uint32_t offset, const void* src, uint32_t len) {
    uint32_t first = std::min(len, ringSize - offset);
    std::memcpy(ringData + offset, src, first);
    if (len > first) {
        std::memcpy(ringData, static_cast<const uint8_t*>(src) + first, len - first);
    }
}

bool XvioRingWriteInBand(VmContext& vm, XvioRingState& ring, const void* payload, uint32_t payloadSize) {
    if (!ring.active || ring.s2cDataBytes == 0) return false;
    uint8_t* ringBase = vm.GpaToHost(ring.s2cGpa, XV_PAGE_SIZE + ring.s2cDataBytes);
    if (!ringBase) return false;

    auto* ctrl = reinterpret_cast<XvioVmRingControl*>(ringBase);
    uint8_t* data = ringBase + XV_PAGE_SIZE;

    uint32_t inOff = ctrl->In;
    uint32_t outOff = ctrl->Out;
    MemoryBarrier();

    uint32_t msgLen = sizeof(XvioPacketHeader) + payloadSize;
    uint32_t totalBytes = (msgLen + 7U) & ~7U;
    uint32_t used = (inOff >= outOff) ? (inOff - outOff) : (ring.s2cDataBytes - (outOff - inOff));
    if (totalBytes + 8 > ring.s2cDataBytes - used) {
        return false; // ring full
    }

    XvioPacketHeader hdr{};
    hdr.Type = XVIO_PKT_DATA_INBAND;
    hdr.Length8 = static_cast<uint16_t>(totalBytes / 8);
    hdr.DataOffset8 = sizeof(XvioPacketHeader) / 8;

    RingWriteWrap(data, ring.s2cDataBytes, inOff, &hdr, sizeof(hdr));
    inOff = (inOff + sizeof(hdr)) % ring.s2cDataBytes;
    RingWriteWrap(data, ring.s2cDataBytes, inOff, payload, payloadSize);
    inOff = (inOff + payloadSize) % ring.s2cDataBytes;
    uint32_t padLen = totalBytes - msgLen;
    if (padLen > 0) {
        uint64_t zero = 0;
        RingWriteWrap(data, ring.s2cDataBytes, inOff, &zero, padLen);
        inOff = (inOff + padLen) % ring.s2cDataBytes;
    }

    MemoryBarrier();
    ctrl->In = inOff;
    MemoryBarrier();

    // Signal guest on SINT2 (Host->Guest) on the service's target VP with its reserved event flag!
    vm.SignalSynicEventToGuest(ring.targetVp, ring.sint, static_cast<uint16_t>(ring.flagBase + ring.flagNumber));
    return true;
}

bool TransferGpaList(VmContext& vm, const uint8_t* gpaListBuf, uint32_t gpaListBufSize,
                     uint8_t* hostBuf, uint32_t len, bool toGuest) {
    if (gpaListBufSize < sizeof(XvmmGpaListHeader)) return false;
    XvmmGpaListHeader hdr{};
    std::memcpy(&hdr, gpaListBuf, sizeof(hdr));
    uint32_t pfnCount = (gpaListBufSize - sizeof(XvmmGpaListHeader)) / sizeof(uint64_t);
    const auto* pfns = reinterpret_cast<const uint64_t*>(gpaListBuf + sizeof(XvmmGpaListHeader));

    uint32_t remaining = std::min(len, hdr.ByteCount);
    uint32_t pageOffset = hdr.ByteOffset & 0xFFFU;
    uint32_t pfnIdx = hdr.ByteOffset >> 12;
    uint32_t bufPos = 0;

    while (remaining > 0 && pfnIdx < pfnCount) {
        // Mask off XVIO_MEMORY_CACHE_ATTRIBUTE_BITS in bits [63:48] (hyperv-tlfs.h:905)!
        uint64_t pfn = pfns[pfnIdx++] & 0x0000FFFFFFFFFFFFULL;
        uint32_t chunk = std::min(remaining, static_cast<uint32_t>(XV_PAGE_SIZE - pageOffset));
        uint8_t* guestPtr = vm.GpaToHost((pfn << XV_PAGE_SHIFT) + pageOffset, chunk);
        if (!guestPtr) return false;
        if (toGuest) {
            std::memcpy(guestPtr, hostBuf + bufPos, chunk);
        } else {
            std::memcpy(hostBuf + bufPos, guestPtr, chunk);
        }
        bufPos += chunk;
        remaining -= chunk;
        pageOffset = 0;
    }
    return remaining == 0;
}


// ============================================================================
// Disk backend: raw image, or XVD (dynamic or fixed, unencrypted, no data integrity)
// ============================================================================

static constexpr uint64_t XVD_PG = 0x1000;
static constexpr uint64_t XVD_PPB = XVD_PG / 24;          // 170 pages per block
static constexpr uint64_t XVD_BLK = XVD_PPB * XVD_PG;     // 0xAA000

static bool FileReadAt(HANDLE h, uint64_t off, void* buf, uint32_t len) {
    OVERLAPPED ov{};
    ov.Offset = static_cast<DWORD>(off);
    ov.OffsetHigh = static_cast<DWORD>(off >> 32);
    DWORD got = 0;
    if (!ReadFile(h, buf, len, &got, &ov)) return false;
    if (got < len) std::memset(static_cast<uint8_t*>(buf) + got, 0, len - got);
    return true;
}

// Read one span that stays inside one 4 KB guest page, from the XVD file (no overlay).
static void XvdReadFromFile(VmContext& vm, uint64_t driveOff, uint8_t* dst, uint32_t len) {
    uint64_t lba = driveOff + static_cast<uint64_t>(vm.xvdMetaPages) * XVD_PG;
    if (vm.xvdDynamic && lba / XVD_PG >= vm.xvdFirstDynPage) {
        uint64_t dynOff = lba - static_cast<uint64_t>(vm.xvdFirstDynPage) * XVD_PG;
        uint64_t blk = dynOff / XVD_BLK;
        if (blk >= vm.xvdBat.size() || vm.xvdBat[blk] == 0xFFFFFFFFu) {
            std::memset(dst, 0, len);
            return;
        }
        lba = static_cast<uint64_t>(vm.xvdBat[blk] & 0x7FFFFFFFu) * XVD_PG + (dynOff % XVD_BLK);
    }
    if (!FileReadAt(vm.diskHandle, lba + vm.xvdDataBase, dst, len)) std::memset(dst, 0, len);
}

// Guest-visible disk read/write. Raw images use the file directly. XVDs are read-only on disk
// and keep guest writes in memory.
static bool DiskIo(VmContext& vm, uint64_t off, uint8_t* buf, uint32_t len, bool write, uint32_t& done) {
    done = 0;
    if (!vm.diskIsXvd) {
        LARGE_INTEGER li{};
        li.QuadPart = static_cast<LONGLONG>(off);
        SetFilePointerEx(vm.diskHandle, li, nullptr, FILE_BEGIN);
        DWORD n = 0;
        BOOL ok = write ? WriteFile(vm.diskHandle, buf, len, &n, nullptr) : ReadFile(vm.diskHandle, buf, len, &n, nullptr);
        done = n;
        return ok != FALSE;
    }
    while (done < len) {
        uint64_t cur = off + done;
        uint64_t page = cur / XVD_PG;
        uint32_t inPage = static_cast<uint32_t>(cur % XVD_PG);
        uint32_t n = std::min<uint32_t>(len - done, static_cast<uint32_t>(XVD_PG) - inPage);
        std::lock_guard<std::mutex> g(vm.xvdOverlayLock);
        auto it = vm.xvdOverlay.find(page);
        if (write) {
            if (it == vm.xvdOverlay.end()) {
                std::vector<uint8_t> pg(XVD_PG);
                XvdReadFromFile(vm, page * XVD_PG, pg.data(), static_cast<uint32_t>(XVD_PG));
                it = vm.xvdOverlay.emplace(page, std::move(pg)).first;
            }
            std::memcpy(it->second.data() + inPage, buf + done, n);
        } else if (it != vm.xvdOverlay.end()) {
            std::memcpy(buf + done, it->second.data() + inPage, n);
        } else {
            XvdReadFromFile(vm, cur, buf + done, n);
        }
        done += n;
    }
    return true;
}

// Detect and set up an XVD disk. Returns false if the file is an XVD this code cannot read.
static bool XvdOpen(VmContext& vm) {
    uint8_t hdr[0x1000]{};
    if (!FileReadAt(vm.diskHandle, 0x200, hdr, sizeof(hdr))) return true;
    if (std::memcmp(hdr, "msft-xvd", 8) != 0) return true;          // not an XVD: raw image
    auto u32 = [&](size_t o) { uint32_t v; std::memcpy(&v, hdr + o, 4); return v; };
    auto u64 = [&](size_t o) { uint64_t v; std::memcpy(&v, hdr + o, 8); return v; };
    uint32_t feat = u32(8);
    uint64_t driveSize = u64(24);
    uint32_t type = u32(128), contentType = u32(132), exvd = u32(136), ud = u32(140), xvc = u32(144), dyn = u32(148), blk = u32(152);
    const size_t offPkg = 128 + 4 * 7 + 4 * 24 + 16 + 32 + 16 + 16 + 32 + 32 + 16 + 16 + 16;
    uint32_t mutablePages = hdr[offPkg + 8 + 32 + 128 + 12];
    bool encDisabled = (feat >> 1) & 1, diDisabled = (feat >> 2) & 1;
    vm.Log("[xvd] %s: type=%s content=%u size=%llu MB features=0x%x", vm.cfg.diskPath.c_str(),
           type == 1 ? "dynamic" : "fixed", contentType, (unsigned long long)(driveSize >> 20), feat);
    if (!encDisabled || !diDisabled) {
        vm.Log("[xvd] Encrypted or integrity-protected XVDs are not supported (EncryptionDisabled=%u DataIntegrityDisabled=%u).",
               encDisabled ? 1u : 0u, diDisabled ? 1u : 0u);
        return false;
    }
    auto pages = [](uint64_t b) { return static_cast<uint32_t>((b + XVD_PG - 1) / XVD_PG); };
    vm.diskIsXvd = true;
    vm.xvdDynamic = (type == 1);
    vm.xvdMetaPages = pages(ud) + pages(xvc) + pages(dyn);
    vm.xvdFirstDynPage = static_cast<uint32_t>((vm.xvdMetaPages + XVD_PPB - 1) / XVD_PPB * XVD_PPB);
    vm.xvdDataBase = 0x3000 + static_cast<uint64_t>(pages(exvd)) * XVD_PG + static_cast<uint64_t>(mutablePages) * XVD_PG;
    vm.diskSizeBytes = driveSize;
    if (vm.xvdDynamic) {
        if (blk != XVD_BLK) { vm.Log("[xvd] Unexpected block size 0x%x", blk); return false; }
        vm.xvdBat.resize(dyn / 4);
        uint64_t batOff = vm.xvdDataBase + (static_cast<uint64_t>(pages(ud)) + pages(xvc)) * XVD_PG;
        if (!FileReadAt(vm.diskHandle, batOff, vm.xvdBat.data(), dyn)) { vm.Log("[xvd] Cannot read the block table"); return false; }
        size_t used = 0;
        for (uint32_t e : vm.xvdBat) used += (e != 0xFFFFFFFFu);
        vm.Log("[xvd] block table: %zu entries, %zu stored (%llu MB)", vm.xvdBat.size(), used,
               (unsigned long long)(used * XVD_BLK >> 20));
    }
    vm.Log("[xvd] Opened read-only. Guest writes stay in memory and are discarded at exit.");
    if (!vm.cfg.xvdOverlayPath.empty()) {
        std::vector<uint8_t> ov;
        if (!ReadEntireFile(vm.cfg.xvdOverlayPath, ov) || ov.size() % (8 + XVD_PG) != 0) {
            vm.Log("[xvd] Bad --xvd-overlay file %s", vm.cfg.xvdOverlayPath.c_str());
            return false;
        }
        for (size_t off = 0; off < ov.size(); off += 8 + XVD_PG) {
            uint64_t page = 0;
            std::memcpy(&page, ov.data() + off, 8);
            vm.xvdOverlay[page] = std::vector<uint8_t>(ov.begin() + off + 8, ov.begin() + off + 8 + XVD_PG);
        }
        vm.Log("[xvd] Preloaded %zu page(s) from %s into the in-memory overlay", ov.size() / (8 + XVD_PG),
               vm.cfg.xvdOverlayPath.c_str());
    }
    return true;
}

void HandleStorvscPacket(VmContext& vm, const uint8_t* rawPkt, uint32_t rawLen, uint8_t pktType, uint32_t dataOffset) {
    if (rawLen < dataOffset + 20) return;
    VstorPacket req{};
    uint32_t copyLen = std::min<uint32_t>(rawLen - dataOffset, sizeof(req));
    std::memcpy(&req, rawPkt + dataOffset, copyLen);

    VstorPacket resp = req;
    resp.operation = VSTOR_OP_COMPLETE_IO;
    resp.flags = 0;
    resp.status = 0;

    switch (req.operation) {
    case VSTOR_OP_BEGIN_INITIALIZATION:
        vm.Log("[storvsc] BEGIN_INITIALIZATION -> COMPLETE_IO");
        break;

    case VSTOR_OP_QUERY_PROTOCOL_VERSION:
        vm.Log("[storvsc] QUERY_PROTOCOL_VERSION 0x%04x -> OK", req.version.major_minor);
        resp.status = 0;
        break;

    case VSTOR_OP_QUERY_PROPERTIES:
        vm.Log("[storvsc] QUERY_PROPERTIES -> max_transfer=256KB");
        resp.storage_channel_properties.protocol_version = 0x0001;
        resp.storage_channel_properties.path_id = 0;
        resp.storage_channel_properties.target_id = 0;
        resp.storage_channel_properties.port_number = 0;
        resp.storage_channel_properties.flags = 0;
        resp.storage_channel_properties.max_transfer_bytes = 256 * 1024;
        break;

    case VSTOR_OP_END_INITIALIZATION:
        vm.Log("[storvsc] END_INITIALIZATION -> COMPLETE_IO (storage channel READY!)");
        break;

    case VSTOR_OP_EXECUTE_SRB: {
        bool hasDisk = (vm.diskHandle != INVALID_HANDLE_VALUE && vm.diskSizeBytes >= 512);
        uint8_t target = req.vm_srb.target_id;
        uint8_t lun = req.vm_srb.lun;
        uint8_t opcode = req.vm_srb.cdb[0];

        // Extract GPA-direct buffer descriptor if present (offset 16 inside packet: header(8) + rsvd(4) + rangeCount(4))
        const uint8_t* gpaListBuf = (pktType == XVIO_PKT_DATA_GPA_DIRECT && dataOffset > 16) ? (rawPkt + 16) : nullptr;
        uint32_t gpaListSize = (gpaListBuf) ? (dataOffset - 16) : 0;
        vm.LogV("storvsc SRB op=0x%02x tgt=%u lun=%u xfer=%u pktType=%u dataOff=%u gpaListSz=%u",
                opcode, target, lun, req.vm_srb.data_transfer_length, pktType, dataOffset, gpaListSize);

        if (!hasDisk || target != 0 || lun != 0) {
            if (opcode == 0xA0 /* REPORT_LUNS */ && target == 0 && lun == 0) {
                std::vector<uint8_t> buf(std::max<uint32_t>(16, req.vm_srb.data_transfer_length), 0);
                // 0 LUNs if no disk, 1 LUN (LUN 0) if disk attached
                buf[3] = hasDisk ? 8 : 0;
                if (gpaListBuf) TransferGpaList(vm, gpaListBuf, gpaListSize, buf.data(), req.vm_srb.data_transfer_length, true);
                resp.vm_srb.srb_status = SRB_STATUS_SUCCESS;
                resp.vm_srb.scsi_status = 0;
            } else {
                resp.vm_srb.srb_status = SRB_STATUS_INVALID_LUN;
                resp.vm_srb.scsi_status = 0;
                resp.vm_srb.data_transfer_length = 0;
            }
            break;
        }

        uint64_t totalSectors = vm.diskSizeBytes / 512ULL;
        resp.vm_srb.srb_status = SRB_STATUS_SUCCESS;
        resp.vm_srb.scsi_status = 0;

        switch (opcode) {
        case 0x00: // TEST_UNIT_READY
            resp.vm_srb.data_transfer_length = 0;
            break;

        case 0x12: { // INQUIRY
            uint8_t evpd = req.vm_srb.cdb[1] & 1;
            uint8_t page = req.vm_srb.cdb[2];
            uint32_t allocLen = req.vm_srb.data_transfer_length;
            std::vector<uint8_t> inq(std::max<uint32_t>(96, allocLen), 0);
            if (!evpd) {
                inq[0] = 0x00; // Direct-access block device
                inq[2] = 0x05; // SPC-3
                inq[3] = 0x02; // Response data format 2
                inq[4] = 31;   // Additional length
                std::memcpy(&inq[8],  "XVHV    ", 8);
                std::memcpy(&inq[16], "XBOX VIRTUAL DSK", 16);
                std::memcpy(&inq[32], "1.0 ", 4);
            } else if (page == 0x00) {
                inq[1] = 0x00; inq[3] = 1; inq[4] = 0x00;
            } else {
                resp.vm_srb.srb_status = SRB_STATUS_ERROR | SRB_STATUS_AUTOSENSE_VALID;
                resp.vm_srb.scsi_status = 0x02; // CHECK_CONDITION
                resp.vm_srb.sense_info_length = 18;
                std::memset(resp.vm_srb.sense_data, 0, sizeof(resp.vm_srb.sense_data));
                resp.vm_srb.sense_data[0] = 0x70;
                resp.vm_srb.sense_data[2] = 0x05; // ILLEGAL_REQUEST
                resp.vm_srb.sense_data[12] = 0x24; // INVALID FIELD IN CDB
                resp.vm_srb.data_transfer_length = 0;
                break;
            }
            if (gpaListBuf) TransferGpaList(vm, gpaListBuf, gpaListSize, inq.data(), allocLen, true);
            break;
        }

        case 0xA0: { // REPORT_LUNS
            uint32_t allocLen = req.vm_srb.data_transfer_length;
            std::vector<uint8_t> luns(std::max<uint32_t>(16, allocLen), 0);
            luns[3] = 8; // 1 LUN (LUN 0)
            if (gpaListBuf) TransferGpaList(vm, gpaListBuf, gpaListSize, luns.data(), allocLen, true);
            break;
        }

        case 0x25: { // READ_CAPACITY(10)
            uint8_t cap[8]{};
            uint32_t lastLba = (totalSectors - 1 > 0xFFFFFFFFULL) ? 0xFFFFFFFFU : static_cast<uint32_t>(totalSectors - 1);
            cap[0] = (lastLba >> 24) & 0xFF; cap[1] = (lastLba >> 16) & 0xFF;
            cap[2] = (lastLba >> 8) & 0xFF;  cap[3] = lastLba & 0xFF;
            cap[6] = 0x02; cap[7] = 0x00; // 512 bytes/sector
            if (gpaListBuf) TransferGpaList(vm, gpaListBuf, gpaListSize, cap, std::min<uint32_t>(8, req.vm_srb.data_transfer_length), true);
            break;
        }

        case 0x9E: { // READ_CAPACITY(16)
            uint8_t cap[32]{};
            uint64_t lastLba = totalSectors - 1;
            for (int b = 0; b < 8; ++b) cap[b] = static_cast<uint8_t>((lastLba >> (56 - b * 8)) & 0xFF);
            cap[10] = 0x02; cap[11] = 0x00; // 512 bytes/sector
            if (gpaListBuf) TransferGpaList(vm, gpaListBuf, gpaListSize, cap, std::min<uint32_t>(32, req.vm_srb.data_transfer_length), true);
            break;
        }

        case 0x1A: // MODE_SENSE(6)
        case 0x5A: { // MODE_SENSE(10)
            uint32_t allocLen = req.vm_srb.data_transfer_length;
            std::vector<uint8_t> ms(std::max<uint32_t>(16, allocLen), 0);
            if (opcode == 0x1A) ms[0] = 3;
            else ms[1] = 6;
            if (gpaListBuf) TransferGpaList(vm, gpaListBuf, gpaListSize, ms.data(), allocLen, true);
            break;
        }

        case 0x28: // READ(10)
        case 0x88: // READ(16)
        case 0x2A: // WRITE(10)
        case 0x8A: { // WRITE(16)
            bool isWrite = (opcode == 0x2A || opcode == 0x8A);
            uint64_t lba = 0;
            if (opcode == 0x28 || opcode == 0x2A) {
                lba = (static_cast<uint64_t>(req.vm_srb.cdb[2]) << 24) |
                      (static_cast<uint64_t>(req.vm_srb.cdb[3]) << 16) |
                      (static_cast<uint64_t>(req.vm_srb.cdb[4]) << 8) |
                       static_cast<uint64_t>(req.vm_srb.cdb[5]);
            } else {
                for (int b = 0; b < 8; ++b) lba = (lba << 8) | req.vm_srb.cdb[2 + b];
            }
            uint32_t xferLen = req.vm_srb.data_transfer_length;
            uint64_t byteOff = lba * 512ULL;
            if (byteOff + xferLen > vm.diskSizeBytes || !gpaListBuf) {
                resp.vm_srb.srb_status = SRB_STATUS_ERROR;
                resp.vm_srb.scsi_status = 0x02;
                resp.vm_srb.data_transfer_length = 0;
                break;
            }
            std::vector<uint8_t> ioBuf(xferLen);
            uint32_t done = 0;
            if (isWrite) {
                TransferGpaList(vm, gpaListBuf, gpaListSize, ioBuf.data(), xferLen, false);
                DiskIo(vm, byteOff, ioBuf.data(), xferLen, true, done);
            } else {
                DiskIo(vm, byteOff, ioBuf.data(), xferLen, false, done);
                TransferGpaList(vm, gpaListBuf, gpaListSize, ioBuf.data(), done, true);
            }
            resp.vm_srb.data_transfer_length = done;
            break;
        }

        case 0x35: // SYNCHRONIZE_CACHE(10)
            if (!vm.diskIsXvd) FlushFileBuffers(vm.diskHandle);
            resp.vm_srb.data_transfer_length = 0;
            break;

        default:
            resp.vm_srb.srb_status = SRB_STATUS_ERROR | SRB_STATUS_AUTOSENSE_VALID;
            resp.vm_srb.scsi_status = 0x02;
            resp.vm_srb.sense_info_length = 18;
            std::memset(resp.vm_srb.sense_data, 0, sizeof(resp.vm_srb.sense_data));
            resp.vm_srb.sense_data[0] = 0x70;
            resp.vm_srb.sense_data[2] = 0x05; // ILLEGAL_REQUEST
            resp.vm_srb.sense_data[12] = 0x20; // INVALID COMMAND
            resp.vm_srb.data_transfer_length = 0;
            break;
        }
        break;
    }

    default:
        vm.LogV("storvsc op=%u -> COMPLETE_IO", req.operation);
        break;
    }

    XvioRingWriteInBand(vm, vm.storRing, &resp, sizeof(resp));
}

void DrainStorvscRing(VmContext& vm) {
    std::lock_guard<std::mutex> guard(vm.xvioLock);
    if (!vm.storRing.active || vm.storRing.c2sDataBytes == 0) return;

    uint8_t* ringBase = vm.GpaToHost(vm.storRing.c2sGpa, XV_PAGE_SIZE + vm.storRing.c2sDataBytes);
    if (!ringBase) return;

    auto* ctrl = reinterpret_cast<XvioVmRingControl*>(ringBase);
    const uint8_t* data = ringBase + XV_PAGE_SIZE;

    while (true) {
        uint32_t inOff = ctrl->In;
        uint32_t outOff = ctrl->Out;
        MemoryBarrier();
        if (inOff == outOff) break;

        uint32_t avail = (inOff >= outOff) ? (inOff - outOff) : (vm.storRing.c2sDataBytes - (outOff - inOff));
        if (avail < sizeof(XvioPacketHeader)) break;

        XvioPacketHeader hdr{};
        RingReadWrap(data, vm.storRing.c2sDataBytes, outOff, &hdr, sizeof(hdr));
        uint32_t pktBytes = static_cast<uint32_t>(hdr.Length8) * 8U;
        if (pktBytes < sizeof(XvioPacketHeader) || pktBytes > avail) break;

        std::vector<uint8_t> pkt(pktBytes);
        RingReadWrap(data, vm.storRing.c2sDataBytes, outOff, pkt.data(), pktBytes);

        outOff = (outOff + pktBytes) % vm.storRing.c2sDataBytes;
        MemoryBarrier();
        ctrl->Out = outOff;
        MemoryBarrier();

        HandleStorvscPacket(vm, pkt.data(), pktBytes, hdr.Type, static_cast<uint32_t>(hdr.DataOffset8) * 8U);
    }
}



// ============================================================================
// Emulated network device (XVIO_SERVICE_NETWORK) for hv_netvsc_xvio (Razor NVSP v1 + RNDIS)
// ============================================================================

#pragma pack(push, 1)
struct NvspHdr { uint64_t tx_id; uint32_t msg_type; uint8_t flags; uint8_t init_flags; uint16_t reserved1; };
struct NvspMsg { NvspHdr hdr; uint8_t body[36]; };   // == sizeof(struct nvsp_message) (52) on Razor
#pragma pack(pop)
static_assert(sizeof(NvspHdr) == 16, "nvsp header");
static_assert(sizeof(NvspMsg) == 52, "nvsp_message size");

static constexpr uint32_t NVSP_INIT = 1, NVSP_INIT_COMPLETE = 2, NVSP1_SEND_NDIS_VER = 100,
    NVSP1_SEND_RECV_BUF = 101, NVSP1_SEND_RECV_BUF_COMPLETE = 102, NVSP1_SEND_SEND_BUF = 104,
    NVSP1_SEND_SEND_BUF_COMPLETE = 105, NVSP1_SEND_RNDIS_PKT = 107, NVSP1_SEND_RNDIS_PKT_COMPLETE = 108;
static constexpr uint8_t NVSP_FLAG_REQUEST_COMPLETION = 1, NVSP_FLAG_COMPLETION = 2;
static constexpr uint32_t NETVSC_RECEIVE_BUFFER_ID = 0x1971;

static constexpr uint32_t RNDIS_MSG_PACKET = 1, RNDIS_MSG_INIT = 2, RNDIS_MSG_QUERY = 4, RNDIS_MSG_SET = 5,
    RNDIS_MSG_KEEPALIVE = 8, RNDIS_MSG_COMPLETION = 0x80000000U;
static constexpr uint32_t RNDIS_STATUS_SUCCESS = 0, RNDIS_STATUS_NOT_SUPPORTED = 0xC00000BBU;

static const uint8_t kGuestMac[6] = {0x00, 0x15, 0x5D, 0x58, 0x42, 0x01};
static const uint8_t kHostMac[6]  = {0x00, 0x15, 0x5D, 0x58, 0x42, 0xFE};
static uint8_t kHostIp[4]         = {11, 0, 2, 2};   // set from --gateway at start

// The MDL that follows a GPA-direct packet: header, then XVMM_GPA_LIST {ByteCount, ByteOffset, Pfns[]}.
static bool NetParseMdl(const uint8_t* gpaList, uint32_t gpaListSize, std::vector<uint64_t>& pfns, uint32_t& bytes) {
    if (gpaListSize < sizeof(XvmmGpaListHeader)) return false;
    XvmmGpaListHeader h{};
    std::memcpy(&h, gpaList, sizeof(h));
    uint32_t n = (gpaListSize - sizeof(XvmmGpaListHeader)) / 8;
    const auto* pf = reinterpret_cast<const uint64_t*>(gpaList + sizeof(XvmmGpaListHeader));
    pfns.clear();
    for (uint32_t i = 0; i < n; ++i) pfns.push_back(pf[i] & 0x0000FFFFFFFFFFFFULL);
    bytes = h.ByteCount;
    return h.ByteOffset == 0 && bytes != 0;
}

// Copy into / out of a guest buffer described by page numbers.
static bool NetBufCopy(VmContext& vm, const std::vector<uint64_t>& pfns, uint32_t limit, uint32_t off, void* hostBuf, uint32_t len, bool toGuest) {
    if (off > limit || len > limit - off) return false;
    auto* hb = static_cast<uint8_t*>(hostBuf);
    while (len) {
        uint32_t pi = off >> XV_PAGE_SHIFT, po = off & (XV_PAGE_SIZE - 1);
        if (pi >= pfns.size()) return false;
        uint32_t chunk = std::min<uint32_t>(len, XV_PAGE_SIZE - po);
        uint8_t* g = vm.GpaToHost((pfns[pi] << XV_PAGE_SHIFT) + po, chunk);
        if (!g) return false;
        if (toGuest) std::memcpy(g, hb, chunk); else std::memcpy(hb, g, chunk);
        hb += chunk; off += chunk; len -= chunk;
    }
    return true;
}

static void NetSendNvsp(VmContext& vm, const NvspMsg& m) {
    XvioRingWriteInBand(vm, vm.netRing, &m, sizeof(m));
}

// Put one RNDIS message into a receive section and tell the guest (SEND_RNDIS_PKT + one xfer range).
static void NetDeliverRndis(VmContext& vm, const void* rndis, uint32_t len) {
    if (vm.netRecvBytes == 0 || len > VmContext::NET_RECV_SECTION) return;
    uint32_t sections = vm.netRecvBytes / VmContext::NET_RECV_SECTION;
    uint32_t off = (vm.netRecvNext % sections) * VmContext::NET_RECV_SECTION;
    vm.netRecvNext++;
    std::vector<uint8_t> tmp(static_cast<const uint8_t*>(rndis), static_cast<const uint8_t*>(rndis) + len);
    if (!NetBufCopy(vm, vm.netRecvPfns, vm.netRecvBytes, off, tmp.data(), len, true)) return;

    // xvdp_message (header + union + reserved) followed by {xfer_pageset_id, range_cnt, ranges[1]}.
    // Razor: transfer-page info follows sizeof(struct xvdp_message) == 44 bytes.
    struct RecvPkt { NvspHdr hdr; uint8_t body[28]; uint32_t pageset; uint32_t cnt; uint32_t byte_count; uint32_t byte_offset; };
    static_assert(offsetof(RecvPkt, pageset) == 44, "xvdp_message size");
    RecvPkt pkt{};
    pkt.hdr.msg_type = NVSP1_SEND_RNDIS_PKT;
    pkt.hdr.tx_id = 0x7000 + vm.netRecvNext;
    pkt.hdr.flags = NVSP_FLAG_REQUEST_COMPLETION;
    pkt.pageset = NETVSC_RECEIVE_BUFFER_ID;
    pkt.cnt = 1;
    pkt.byte_count = len;
    pkt.byte_offset = off;
    XvioRingWriteInBand(vm, vm.netRing, &pkt, sizeof(pkt));
}

static void NetRndisReply(VmContext& vm, const uint8_t* rq, uint32_t rqLen) {
    if (rqLen < 12) return;
    uint32_t type, reqId;
    std::memcpy(&type, rq, 4);
    std::memcpy(&reqId, rq + 8, 4);
    std::vector<uint8_t> out;
    auto put32 = [&](uint32_t v) { uint8_t b[4]; std::memcpy(b, &v, 4); out.insert(out.end(), b, b + 4); };

    if (type == RNDIS_MSG_INIT) {
        put32(RNDIS_MSG_INIT | RNDIS_MSG_COMPLETION); put32(0);
        put32(reqId); put32(RNDIS_STATUS_SUCCESS); put32(1); put32(0); put32(1 /*connectionless*/);
        put32(0 /*802.3*/); put32(1 /*max pkts per msg*/); put32(16384 /*max xfer*/); put32(3 /*8-byte align*/);
        put32(0); put32(0);
    } else if (type == RNDIS_MSG_QUERY) {
        uint32_t oid; std::memcpy(&oid, rq + 12, 4);
        std::vector<uint8_t> info;
        auto i32 = [&](uint32_t v) { uint8_t b[4]; std::memcpy(b, &v, 4); info.insert(info.end(), b, b + 4); };
        uint32_t status = RNDIS_STATUS_SUCCESS;
        switch (oid) {
        case 0x01010101: info.assign(kGuestMac, kGuestMac + 6); break;          // 802_3_PERMANENT_ADDRESS
        case 0x00010106: i32(1500); break;                                       // MAXIMUM_FRAME_SIZE
        case 0x00010114: i32(1); break;                                          // MEDIA_CONNECT_STATUS: Razor 1 = connected, 2 = disconnected
        case 0x00010107: i32(100000); break;                                     // LINK_SPEED (100 bps units = 10 Mbps)
        case 0x00020216: {                                                       // FRIENDLY_NAME (UTF-16)
            const char* n = "xvhv network";
            for (const char* c = n; *c; ++c) { info.push_back(static_cast<uint8_t>(*c)); info.push_back(0); }
            info.push_back(0); info.push_back(0);
            break;
        }
        case 0xFC01020D: {                                                       // TCP_OFFLOAD_HARDWARE_CAPABILITIES
            // struct ndis_offload (156 bytes on Razor), header {type 0xA7, revision 1, size 156}, no offloads.
            info.assign(156, 0); info[0] = 0xA7; info[1] = 1; info[2] = 156; info[3] = 0;
            break;
        }
        default: status = RNDIS_STATUS_NOT_SUPPORTED; break;                     // RSS caps etc.: not supported
        }
        put32(RNDIS_MSG_QUERY | RNDIS_MSG_COMPLETION); put32(0);
        put32(reqId); put32(status); put32(static_cast<uint32_t>(info.size())); put32(info.empty() ? 0 : 16);
        out.insert(out.end(), info.begin(), info.end());
        vm.LogV("[netvsc] RNDIS QUERY oid=0x%08x -> status=0x%x len=%zu", oid, status, info.size());
    } else if (type == RNDIS_MSG_SET) {
        uint32_t oid; std::memcpy(&oid, rq + 12, 4);
        bool ok = (oid == 0x0001010E /*CURRENT_PACKET_FILTER*/ || oid == 0x0001021B /*CONFIG_PARAMETER*/ ||
                   oid == 0xFC01020C /*TCP_OFFLOAD_PARAMETERS*/);
        put32(RNDIS_MSG_SET | RNDIS_MSG_COMPLETION); put32(0);
        put32(reqId); put32(ok ? RNDIS_STATUS_SUCCESS : RNDIS_STATUS_NOT_SUPPORTED);
        vm.LogV("[netvsc] RNDIS SET oid=0x%08x -> %s", oid, ok ? "ok" : "not supported");
    } else if (type == RNDIS_MSG_KEEPALIVE) {
        put32(RNDIS_MSG_KEEPALIVE | RNDIS_MSG_COMPLETION); put32(0); put32(reqId); put32(RNDIS_STATUS_SUCCESS);
    } else {
        return;
    }
    uint32_t len = static_cast<uint32_t>(out.size());
    std::memcpy(out.data() + 4, &len, 4);
    NetDeliverRndis(vm, out.data(), len);
}

// Wrap an Ethernet frame as an RNDIS data packet and deliver it to the guest.
static void NetDeliverFrame(VmContext& vm, const uint8_t* frame, uint32_t len) {
    // Razor rndis_packet is 24 bytes (no OOB fields): frame starts at 8 + 24 = 32.
    std::vector<uint8_t> m(32 + len, 0);
    uint32_t v;
    v = RNDIS_MSG_PACKET; std::memcpy(&m[0], &v, 4);
    v = 32 + len;         std::memcpy(&m[4], &v, 4);
    v = 24;               std::memcpy(&m[8], &v, 4);   // data_offset = sizeof(Razor rndis_packet)
    v = len;              std::memcpy(&m[12], &v, 4);  // data_len
    std::memcpy(&m[32], frame, len);
    NetDeliverRndis(vm, m.data(), static_cast<uint32_t>(m.size()));
    vm.netRxFrames++;
}

static uint16_t IpChecksum(const uint8_t* d, size_t n) {
    uint32_t s = 0;
    for (size_t i = 0; i + 1 < n; i += 2) s += (d[i] << 8) | d[i + 1];
    if (n & 1) s += d[n - 1] << 8;
    while (s >> 16) s = (s & 0xFFFF) + (s >> 16);
    return static_cast<uint16_t>(~s);
}

// Host stand-in at 10.0.2.2: answers ARP and ICMP echo.
static void NetHostStack(VmContext& vm, const uint8_t* f, uint32_t len) {
    if (len < 14) return;
    uint16_t et = (f[12] << 8) | f[13];
    if (et == 0x0806 && len >= 42 && f[20] == 0 && f[21] == 1 && std::memcmp(f + 38, kHostIp, 4) == 0) {
        uint8_t r[42];
        std::memcpy(r, f + 6, 6); std::memcpy(r + 6, kHostMac, 6); r[12] = 0x08; r[13] = 0x06;
        std::memcpy(r + 14, f + 14, 6); r[20] = 0; r[21] = 2;
        std::memcpy(r + 22, kHostMac, 6); std::memcpy(r + 28, kHostIp, 4);
        std::memcpy(r + 32, f + 22, 6); std::memcpy(r + 38, f + 28, 4);
        NetDeliverFrame(vm, r, sizeof(r));
        vm.LogV("[netvsc] ARP reply for 10.0.2.2");
        return;
    }
    if (et == 0x0800 && len >= 34 && f[23] == 1 && std::memcmp(f + 30, kHostIp, 4) == 0) {
        uint32_t ihl = (f[14] & 0xF) * 4;
        uint32_t ipLen = (f[16] << 8) | f[17];
        if (14 + ipLen > len || ihl < 20) return;
        if (f[14 + ihl] != 8) return;                       // echo request only
        std::vector<uint8_t> r(f, f + 14 + ipLen);
        std::memcpy(&r[0], f + 6, 6); std::memcpy(&r[6], kHostMac, 6);
        std::memcpy(&r[26], f + 30, 4); std::memcpy(&r[30], f + 26, 4);
        r[22] = 64; r[24] = r[25] = 0;
        uint16_t c = IpChecksum(&r[14], ihl); r[24] = c >> 8; r[25] = c & 0xFF;
        uint8_t* icmp = &r[14 + ihl];
        icmp[0] = 0; icmp[2] = icmp[3] = 0;
        c = IpChecksum(icmp, ipLen - ihl); icmp[2] = c >> 8; icmp[3] = c & 0xFF;
        NetDeliverFrame(vm, r.data(), static_cast<uint32_t>(r.size()));
        vm.LogV("[netvsc] ICMP echo reply from 10.0.2.2");
    }
}

static void NetHandlePacket(VmContext& vm, const uint8_t* raw, uint32_t rawLen, uint8_t pktType, uint32_t dataOffset) {
    if (dataOffset + sizeof(NvspHdr) > rawLen) return;
    NvspMsg in{};
    std::memcpy(&in, raw + dataOffset, std::min<uint32_t>(sizeof(in), rawLen - dataOffset));
    const uint8_t* gpaList = (pktType == XVIO_PKT_DATA_GPA_DIRECT && dataOffset > 16) ? (raw + 16) : nullptr;
    uint32_t gpaListSize = gpaList ? (dataOffset - 16) : 0;

    if (in.hdr.flags & NVSP_FLAG_COMPLETION) return;   // guest completing our receive delivery

    NvspMsg out{};
    out.hdr.tx_id = in.hdr.tx_id;
    out.hdr.flags = NVSP_FLAG_COMPLETION;
    switch (in.hdr.msg_type) {
    case NVSP_INIT: {
        uint32_t ver; std::memcpy(&ver, in.body, 4);
        out.hdr.msg_type = NVSP_INIT_COMPLETE;
        std::memcpy(out.body, &ver, 4);                 // negotiated_protocol_ver
        uint32_t st = 1; std::memcpy(out.body + 4, &st, 4);  // NVSP_STAT_SUCCESS (=1); Razor: status before max_mdl_chain_len
        uint32_t mdl = 34; std::memcpy(out.body + 8, &mdl, 4);
        NetSendNvsp(vm, out);
        vm.Log("[netvsc] NVSP INIT ver=0x%x -> INIT_COMPLETE", ver);
        return;
    }
    case NVSP1_SEND_NDIS_VER:
        vm.LogV("[netvsc] NDIS version noted");
        return;
    case NVSP1_SEND_RECV_BUF: {
        bool ok = gpaList && NetParseMdl(gpaList, gpaListSize, vm.netRecvPfns, vm.netRecvBytes);
        out.hdr.msg_type = NVSP1_SEND_RECV_BUF_COMPLETE;
        uint32_t f[6] = { ok ? 1u : 2u, 1, 0, VmContext::NET_RECV_SECTION, vm.netRecvBytes / VmContext::NET_RECV_SECTION, vm.netRecvBytes };
        std::memcpy(out.body, f, sizeof(f));
        NetSendNvsp(vm, out);
        vm.Log("[netvsc] receive buffer %u bytes (%zu pages) -> %s", vm.netRecvBytes, vm.netRecvPfns.size(), ok ? "ok" : "FAIL");
        return;
    }
    case NVSP1_SEND_SEND_BUF: {
        bool ok = gpaList && NetParseMdl(gpaList, gpaListSize, vm.netSendPfns, vm.netSendBytes);
        out.hdr.msg_type = NVSP1_SEND_SEND_BUF_COMPLETE;
        uint32_t f[2] = { ok ? 1u : 2u, VmContext::NET_SEND_SECTION };
        std::memcpy(out.body, f, sizeof(f));
        NetSendNvsp(vm, out);
        vm.Log("[netvsc] send buffer %u bytes -> %s", vm.netSendBytes, ok ? "ok" : "FAIL");
        return;
    }
    case NVSP1_SEND_RNDIS_PKT: {
        uint32_t chan, idx, size;
        std::memcpy(&chan, in.body, 4); std::memcpy(&idx, in.body + 4, 4); std::memcpy(&size, in.body + 8, 4);
        std::vector<uint8_t> msg;
        if (idx != 0xFFFFFFFFU) {
            msg.resize(size);
            if (!NetBufCopy(vm, vm.netSendPfns, vm.netSendBytes, idx * VmContext::NET_SEND_SECTION, msg.data(), size, false)) msg.clear();
        } else if (gpaList) {
            std::vector<uint64_t> pf; uint32_t n = 0;
            XvmmGpaListHeader h{}; std::memcpy(&h, gpaList, sizeof(h));
            if (NetParseMdl(gpaList, gpaListSize, pf, n) || h.ByteCount) {
                msg.resize(h.ByteCount);
                TransferGpaList(vm, gpaList, gpaListSize, msg.data(), h.ByteCount, false);
            }
        }
        // Complete the guest's send first.
        out.hdr.msg_type = NVSP1_SEND_RNDIS_PKT_COMPLETE;
        uint32_t st = 1; std::memcpy(out.body, &st, 4);   // NVSP_STAT_SUCCESS
        NetSendNvsp(vm, out);
        if (msg.size() >= 8) {
            uint32_t rtype; std::memcpy(&rtype, msg.data(), 4);
            if (rtype == RNDIS_MSG_PACKET && msg.size() >= 32) {
                uint32_t dOff, dLen; std::memcpy(&dOff, &msg[8], 4); std::memcpy(&dLen, &msg[12], 4);
                if (8 + dOff + dLen <= msg.size()) {
                    vm.netTxFrames++;
                    NetHostStack(vm, msg.data() + 8 + dOff, dLen);
                }
            } else {
                NetRndisReply(vm, msg.data(), static_cast<uint32_t>(msg.size()));
            }
        }
        return;
    }
    default:
        vm.LogV("[netvsc] NVSP type %u ignored", in.hdr.msg_type);
        return;
    }
}

void DrainNetRing(VmContext& vm) {
    std::lock_guard<std::mutex> guard(vm.xvioLock);
    if (!vm.netRing.active || vm.netRing.c2sDataBytes == 0) return;
    uint8_t* ringBase = vm.GpaToHost(vm.netRing.c2sGpa, XV_PAGE_SIZE + vm.netRing.c2sDataBytes);
    if (!ringBase) return;
    auto* ctrl = reinterpret_cast<XvioVmRingControl*>(ringBase);
    const uint8_t* data = ringBase + XV_PAGE_SIZE;
    while (true) {
        uint32_t inOff = ctrl->In, outOff = ctrl->Out;
        MemoryBarrier();
        if (inOff == outOff) break;
        uint32_t avail = (inOff >= outOff) ? (inOff - outOff) : (vm.netRing.c2sDataBytes - (outOff - inOff));
        if (avail < sizeof(XvioPacketHeader)) break;
        XvioPacketHeader hdr{};
        RingReadWrap(data, vm.netRing.c2sDataBytes, outOff, &hdr, sizeof(hdr));
        uint32_t pktBytes = static_cast<uint32_t>(hdr.Length8) * 8U;
        if (pktBytes < sizeof(XvioPacketHeader) || pktBytes > avail) break;
        std::vector<uint8_t> pkt(pktBytes);
        RingReadWrap(data, vm.netRing.c2sDataBytes, outOff, pkt.data(), pktBytes);
        outOff = (outOff + pktBytes) % vm.netRing.c2sDataBytes;
        MemoryBarrier();
        ctrl->Out = outOff;
        MemoryBarrier();
        NetHandlePacket(vm, pkt.data(), pktBytes, hdr.Type, static_cast<uint32_t>(hdr.DataOffset8) * 8U);
    }
}

// ============================================================================
// Emulated SRA side of XVIO_SERVICE_XVSOCKET (guest vsock -> SRA services)
// Protocol: net/vmw_vsock/xvio_transport.h (packed structs, u32 type first).
// ============================================================================

#pragma pack(push, 1)
struct XvSockGuid { uint8_t b[16]; };
struct XvSockOfferAccept {
    uint32_t Type;
    XvSockGuid EndpointId, VmId, LocalServiceId, RemoteServiceId;
    uint32_t Status;
    uint64_t RemoteContext;
    uint64_t AcceptingPipeContext;
};
struct XvSockDataWrite {
    uint32_t Type;
    uint32_t HeaderSize;
    uint64_t RemoteContext;
    uint64_t LocalContext;
    uint64_t SequenceNumber;
    uint64_t Flags;
    uint32_t Size;
};
struct XvSockPipeBroken {
    uint32_t Type;
    uint64_t RemoteContext;
    uint32_t Reason;
};
struct RazorConstantsMsg {               // drivers/razor/constants_module.h
    char ConsoleUniqueId[45];
    uint64_t SraVersion;
    char TelemetryContextId[128];
};
#pragma pack(pop)

static constexpr uint32_t XVSOCK_PIPE_OFFER = 1, XVSOCK_PIPE_CONNECT = 2, XVSOCK_PIPE_BROKEN = 3,
                          XVSOCK_PIPE_CLOSED = 4, XVSOCK_DATA_WRITE = 5;
static constexpr uint32_t RAZOR_CONSTANT_BROADCAST_PORT = 17003;

void HandleXvSockPacket(VmContext& vm, const uint8_t* payload, uint32_t len) {
    if (len < 4) return;
    uint32_t type = 0;
    std::memcpy(&type, payload, 4);

    if (type == XVSOCK_PIPE_OFFER && len >= sizeof(XvSockOfferAccept)) {
        XvSockOfferAccept offer{};
        std::memcpy(&offer, payload, sizeof(offer));
        uint32_t port = 0;
        std::memcpy(&port, offer.LocalServiceId.b, 4);

        XvSockOfferAccept reply = offer;
        reply.Type = XVSOCK_PIPE_CONNECT;
        reply.RemoteServiceId = offer.LocalServiceId;
        if (port != RAZOR_CONSTANT_BROADCAST_PORT) {
            vm.Log("[xvsock] offer for SRA port %u: no such service -> reject", port);
            reply.Status = 0xC0000236U; // STATUS_CONNECTION_REFUSED
            XvioRingWriteInBand(vm, vm.sockRing, &reply, sizeof(reply));
            return;
        }
        uint64_t acceptCtx = vm.sockNextAcceptCtx++;
        reply.Status = 0;
        reply.AcceptingPipeContext = acceptCtx;
        XvioRingWriteInBand(vm, vm.sockRing, &reply, sizeof(reply));
        vm.Log("[xvsock] accepted SRA port %u (guest ctx 0x%llx, host ctx 0x%llx)", port,
               (unsigned long long)offer.RemoteContext, (unsigned long long)acceptCtx);

        // Razor constants service: send u16 size, then the constants struct.
        RazorConstantsMsg c{};
        std::snprintf(c.ConsoleUniqueId, sizeof(c.ConsoleUniqueId), "XVHV-EMULATED-CONSOLE-0001");
        c.SraVersion = (10ULL << 48) | (0ULL << 32) | (26100ULL << 16) | 1ULL;
        std::snprintf(c.TelemetryContextId, sizeof(c.TelemetryContextId), "l:00000000-0000-0000-0000-000000000000");
        uint16_t csize = static_cast<uint16_t>(sizeof(c));

        auto sendData = [&](uint64_t seq, const void* data, uint32_t n) {
            std::vector<uint8_t> buf(sizeof(XvSockDataWrite) + n);
            XvSockDataWrite w{};
            w.Type = XVSOCK_DATA_WRITE;
            w.HeaderSize = sizeof(XvSockDataWrite);
            w.RemoteContext = offer.RemoteContext;   // receiving (guest) pipe
            w.LocalContext = acceptCtx;              // sending (host) pipe
            w.SequenceNumber = seq;
            w.Flags = 0;
            w.Size = n;
            std::memcpy(buf.data(), &w, sizeof(w));
            std::memcpy(buf.data() + sizeof(w), data, n);
            XvioRingWriteInBand(vm, vm.sockRing, buf.data(), static_cast<uint32_t>(buf.size()));
        };
        sendData(1, &csize, sizeof(csize));
        sendData(2, &c, sizeof(c));
        vm.Log("[xvsock] sent Razor constants (%u bytes)", (unsigned)sizeof(c));
        return;
    }
    if (type == XVSOCK_PIPE_CLOSED || type == XVSOCK_PIPE_BROKEN) {
        vm.LogV("[xvsock] guest closed pipe");
        return;
    }
    if (type == XVSOCK_DATA_WRITE) {
        vm.LogV("[xvsock] guest data write (%u bytes) ignored", len);
        return;
    }
    vm.LogV("[xvsock] unknown packet type %u (%u bytes)", type, len);
}

void DrainXvSockRing(VmContext& vm) {
    std::lock_guard<std::mutex> guard(vm.xvioLock);
    if (!vm.sockRing.active || vm.sockRing.c2sDataBytes == 0) return;
    uint8_t* ringBase = vm.GpaToHost(vm.sockRing.c2sGpa, XV_PAGE_SIZE + vm.sockRing.c2sDataBytes);
    if (!ringBase) return;
    auto* ctrl = reinterpret_cast<XvioVmRingControl*>(ringBase);
    const uint8_t* data = ringBase + XV_PAGE_SIZE;
    while (true) {
        uint32_t inOff = ctrl->In, outOff = ctrl->Out;
        MemoryBarrier();
        if (inOff == outOff) break;
        uint32_t avail = (inOff >= outOff) ? (inOff - outOff) : (vm.sockRing.c2sDataBytes - (outOff - inOff));
        if (avail < sizeof(XvioPacketHeader)) break;
        XvioPacketHeader hdr{};
        RingReadWrap(data, vm.sockRing.c2sDataBytes, outOff, &hdr, sizeof(hdr));
        uint32_t pktBytes = static_cast<uint32_t>(hdr.Length8) * 8U;
        if (pktBytes < sizeof(XvioPacketHeader) || pktBytes > avail) break;
        std::vector<uint8_t> pkt(pktBytes);
        RingReadWrap(data, vm.sockRing.c2sDataBytes, outOff, pkt.data(), pktBytes);
        outOff = (outOff + pktBytes) % vm.sockRing.c2sDataBytes;
        MemoryBarrier();
        ctrl->Out = outOff;
        MemoryBarrier();
        uint32_t off = static_cast<uint32_t>(hdr.DataOffset8) * 8U;
        if (off < pktBytes) HandleXvSockPacket(vm, pkt.data() + off, pktBytes - off);
    }
}

// ============================================================================
// Host-Side Minimal XVIO Responder (Host Part 1 + Stub SRA Part 2 + Stub XGPU)
// ============================================================================

void HandleGuestXvioPostMessage(VmContext& vm, uint32_t connectionId, const uint8_t* data, uint32_t size) {
    if (size < sizeof(XvioMessageHeader)) return;
    const auto* hdr = reinterpret_cast<const XvioMessageHeader*>(data);

    // Razor delivers incoming messages to VP 5 (XVIO_MSG_PROCESSING_VP_INDEX_ERA) when >= 6 VPs exist, else VP 0
    uint32_t targetVp = (vm.vps.size() > XVIO_MSG_PROCESSING_VP_INDEX_ERA) ? XVIO_MSG_PROCESSING_VP_INDEX_ERA : 0;
    bool toHost = (connectionId == XVIO_CONN_MSG_HOST_GUEST);
    uint32_t replySint = toHost ? XVIO_HOST_GUEST_SINT : XVIO_GUEST_GUEST_SINT;
    uint64_t senderPart = toHost ? XVMM_PARTITION_HOST : XVMM_PARTITION_SRA;

    vm.LogV("XVIO PostMessage conn=%u (%s) svc=%u type=0x%x size=%u",
            connectionId, toHost ? "HOST" : "SRA", hdr->ServiceId, hdr->Type, hdr->Size);

    if (hdr->ServiceId == XVIO_SERVICE_INTERNAL) {
        if (hdr->Type == XVIO_MSG_TYPE_INIT_CONFIG) {
            if (toHost) {
                uint8_t replyBuf[sizeof(XvioMessageHeader) + sizeof(XvioInitConfigCompletion)]{};
                auto* rh = reinterpret_cast<XvioMessageHeader*>(replyBuf);
                auto* body = reinterpret_cast<XvioInitConfigCompletion*>(replyBuf + sizeof(XvioMessageHeader));
                rh->ServiceId = XVIO_SERVICE_INTERNAL;
                rh->Type = XVIO_MSG_TYPE_INIT_CONFIG_COMPLETION;
                rh->Size = sizeof(XvioInitConfigCompletion);
                body->MemoryInformation.GpaBase = vm.ramGpaBase;
                body->MemoryInformation.SpaBase = vm.ramGpaBase;
                body->MemoryInformation.PageCount = vm.ramSize >> XV_PAGE_SHIFT;
                body->Status = 0;
                vm.Log("[xvio] Host INIT_CONFIG received -> sending INIT_CONFIG_COMPLETION to VP%u SINT%u",
                       targetVp, replySint);
                vm.PostSynicMessageToGuest(targetVp, replySint, senderPart, replyBuf,
                                           static_cast<uint8_t>(sizeof(replyBuf)));
            }
            return;
        }

        if (hdr->Type == XVIO_MSG_TYPE_INIT_VERSION && size >= sizeof(XvioMessageHeader) + sizeof(XvioVersionInformation)) {
            const auto* ver = reinterpret_cast<const XvioVersionInformation*>(data + sizeof(XvioMessageHeader));
            uint8_t replyBuf[sizeof(XvioMessageHeader) + sizeof(XvioVersionInformation)]{};
            auto* rh = reinterpret_cast<XvioMessageHeader*>(replyBuf);
            auto* rver = reinterpret_cast<XvioVersionInformation*>(replyBuf + sizeof(XvioMessageHeader));
            rh->ServiceId = XVIO_SERVICE_INTERNAL;
            rh->Type = XVIO_MSG_TYPE_INIT_VERSION_COMPLETION;
            rh->Size = sizeof(XvioVersionInformation);
            *rver = *ver;
            vm.LogV("XVIO INIT_VERSION svc=%u -> replying INIT_VERSION_COMPLETION", ver->ServiceId);
            vm.PostSynicMessageToGuest(targetVp, replySint, senderPart, replyBuf,
                                       static_cast<uint8_t>(sizeof(replyBuf)));
            return;
        }

        if (hdr->Type == XVIO_MSG_TYPE_SETUP_RING_BUFFER && size >= sizeof(XvioMessageHeader) + sizeof(XvioSetupRingBuffer)) {
            const auto* req = reinterpret_cast<const XvioSetupRingBuffer*>(data + sizeof(XvioMessageHeader));
            uint8_t replyBuf[sizeof(XvioMessageHeader) + sizeof(XvioSetupRingBufferCompletion)]{};
            auto* rh = reinterpret_cast<XvioMessageHeader*>(replyBuf);
            auto* comp = reinterpret_cast<XvioSetupRingBufferCompletion*>(replyBuf + sizeof(XvioMessageHeader));
            rh->ServiceId = XVIO_SERVICE_INTERNAL;
            rh->Type = XVIO_MSG_TYPE_SETUP_RING_BUFFER_COMPLETION;
            rh->Size = sizeof(XvioSetupRingBufferCompletion);
            comp->TargetServiceId = req->TargetServiceId;
            comp->TargetPartitionId = req->TargetPartitionId;
            comp->Status = 0;
            comp->Cleanup = 0;

            if (req->TargetServiceId == XVIO_SERVICE_STORAGE && req->TargetPartitionId == XVMM_PARTITION_HOST) {
                std::lock_guard<std::mutex> guard(vm.xvioLock);
                uint64_t baseGpa = req->SourceGpaBase << XV_PAGE_SHIFT;
                uint32_t c2sPages = req->PageCountOutgoing;
                uint32_t s2cPages = req->PageCountTotal - c2sPages;
                vm.storRing.active = true;
                vm.storRing.serviceId = req->TargetServiceId;
                vm.storRing.targetPartId = req->TargetPartitionId;
                vm.storRing.c2sGpa = baseGpa;
                vm.storRing.c2sDataBytes = (c2sPages > 1) ? ((c2sPages - 1) * XV_PAGE_SIZE) : 0;
                vm.storRing.s2cGpa = baseGpa + (static_cast<uint64_t>(c2sPages) * XV_PAGE_SIZE);
                vm.storRing.s2cDataBytes = (s2cPages > 1) ? ((s2cPages - 1) * XV_PAGE_SIZE) : 0;
                vm.storRing.flagNumber = req->FlagNumber;
                vm.storRing.flagBase = 32; // XvioServiceContexts[XVIO_SERVICE_STORAGE].FlagBase
                vm.storRing.targetVp = (vm.vps.size() > 4) ? 4 : 0; // EraTargetVpIndex = 4
            } else if (req->TargetServiceId == XVIO_SERVICE_XVSOCKET && req->TargetPartitionId == XVMM_PARTITION_SRA) {
                std::lock_guard<std::mutex> guard(vm.xvioLock);
                uint64_t baseGpa = req->SourceGpaBase << XV_PAGE_SHIFT;
                uint32_t c2sPages = req->PageCountOutgoing;
                uint32_t s2cPages = req->PageCountTotal - c2sPages;
                vm.sockRing.active = true;
                vm.sockRing.serviceId = req->TargetServiceId;
                vm.sockRing.targetPartId = req->TargetPartitionId;
                vm.sockRing.c2sGpa = baseGpa;
                vm.sockRing.c2sDataBytes = (c2sPages > 1) ? ((c2sPages - 1) * XV_PAGE_SIZE) : 0;
                vm.sockRing.s2cGpa = baseGpa + (static_cast<uint64_t>(c2sPages) * XV_PAGE_SIZE);
                vm.sockRing.s2cDataBytes = (s2cPages > 1) ? ((s2cPages - 1) * XV_PAGE_SIZE) : 0;
                vm.sockRing.flagNumber = req->FlagNumber;
                vm.sockRing.flagBase = 60;   // XvioServiceContexts[XVIO_SERVICE_XVSOCKET].FlagBase
                vm.sockRing.sint = XVIO_GUEST_GUEST_SINT;
                vm.sockRing.targetVp = (vm.vps.size() > 5) ? 5 : 0; // service TargetVp = 5
                vm.Log("[xvsock] SRA socket ring ready (in=%u B, out=%u B)", vm.sockRing.c2sDataBytes, vm.sockRing.s2cDataBytes);
            } else if (req->TargetServiceId == XVIO_SERVICE_NETWORK && req->TargetPartitionId == XVMM_PARTITION_HOST && req->PageCountTotal > 1) {
                std::lock_guard<std::mutex> guard(vm.xvioLock);
                uint64_t baseGpa = req->SourceGpaBase << XV_PAGE_SHIFT;
                uint32_t c2sPages = req->PageCountOutgoing;
                uint32_t s2cPages = req->PageCountTotal - c2sPages;
                vm.netRing.active = true;
                vm.netRing.serviceId = req->TargetServiceId;
                vm.netRing.targetPartId = req->TargetPartitionId;
                vm.netRing.c2sGpa = baseGpa;
                vm.netRing.c2sDataBytes = (c2sPages > 1) ? ((c2sPages - 1) * XV_PAGE_SIZE) : 0;
                vm.netRing.s2cGpa = baseGpa + (static_cast<uint64_t>(c2sPages) * XV_PAGE_SIZE);
                vm.netRing.s2cDataBytes = (s2cPages > 1) ? ((s2cPages - 1) * XV_PAGE_SIZE) : 0;
                vm.netRing.flagNumber = req->FlagNumber;
                vm.netRing.flagBase = 33;   // XvioServiceContexts[XVIO_SERVICE_NETWORK].FlagBase
                vm.netRing.sint = XVIO_HOST_GUEST_SINT;
                vm.netRing.targetVp = (vm.vps.size() > 5) ? 5 : 0; // service TargetVp = 5
                vm.Log("[netvsc] network ring ready (in=%u B, out=%u B)", vm.netRing.c2sDataBytes, vm.netRing.s2cDataBytes);
            }

            uint32_t compSint = (req->TargetPartitionId == XVMM_PARTITION_SRA) ? XVIO_GUEST_GUEST_SINT : XVIO_HOST_GUEST_SINT;
            uint64_t compSender = (req->TargetPartitionId == XVMM_PARTITION_SRA) ? XVMM_PARTITION_SRA : XVMM_PARTITION_HOST;
            vm.Log("[xvio] SETUP_RING_BUFFER svc=%u targetPart=%llu gpa=0x%llx pages=%u (out=%u) -> status=%d on SINT%u",
                   req->TargetServiceId,
                   (unsigned long long)req->TargetPartitionId,
                   (unsigned long long)(req->SourceGpaBase << XV_PAGE_SHIFT),
                   req->PageCountTotal, req->PageCountOutgoing, comp->Status, compSint);
            vm.PostSynicMessageToGuest(targetVp, compSint, compSender, replyBuf,
                                       static_cast<uint8_t>(sizeof(replyBuf)));
            return;
        }
    } else if (hdr->ServiceId == XVIO_SERVICE_XVSOCKET && !toHost) {
        // Guest says its ring is ready (XVSOCKET_REMOTE_SERVICE_READY = 1): acknowledge (READY_ACK = 2).
        if (hdr->Type == 1) {
            uint8_t ackBuf[sizeof(XvioMessageHeader) + 4]{};
            auto* ah = reinterpret_cast<XvioMessageHeader*>(ackBuf);
            ah->ServiceId = XVIO_SERVICE_XVSOCKET;
            ah->Type = 2;
            ah->Size = 4;
            std::memcpy(ackBuf + sizeof(XvioMessageHeader), data + sizeof(XvioMessageHeader),
                        std::min<uint32_t>(4, size - static_cast<uint32_t>(sizeof(XvioMessageHeader))));
            vm.Log("[xvsock] guest REMOTE_SERVICE_READY -> READY_ACK");
            vm.PostSynicMessageToGuest(targetVp, XVIO_GUEST_GUEST_SINT, XVMM_PARTITION_SRA, ackBuf,
                                       static_cast<uint8_t>(sizeof(ackBuf)));
        }
        return;
    } else if (hdr->ServiceId == XVIO_SERVICE_GRAPHICS_XGS && toHost && !vm.cfg.noXgpuInit) {
        if (hdr->Type == XVIOMSG_ERA_INIT) {
            uint8_t replyBuf[sizeof(XvioMessageHeader) + sizeof(XvioMessageEraInitResponse)]{};
            auto* rh = reinterpret_cast<XvioMessageHeader*>(replyBuf);
            auto* resp = reinterpret_cast<XvioMessageEraInitResponse*>(replyBuf + sizeof(XvioMessageHeader));
            rh->ServiceId = XVIO_SERVICE_GRAPHICS_XGS;
            rh->Type = XVIOMSG_ERA_INIT_RESPONSE;
            rh->Size = sizeof(XvioMessageEraInitResponse);
            resp->VmidMin = 8;
            resp->VmidMax = 15;
            resp->GuestToHostPhysicalOffset = 0;
            resp->SystemType = 3; // Anaconda/Arden
            vm.Log("[xgpu-mock] XVIOMSG_ERA_INIT -> sending XVIOMSG_ERA_INIT_RESPONSE + MMIO/RO-MMIO maps");
            vm.PostSynicMessageToGuest(targetVp, replySint, senderPart, replyBuf,
                                       static_cast<uint8_t>(sizeof(replyBuf)));
            auto sendXgpuMap = [&](uint64_t gpa, uint32_t pages, uint64_t ctxType, uint32_t memId) {
                uint8_t mapBuf[sizeof(XvioMessageHeader) + sizeof(XvioRegisterMemory)]{};
                auto* mh = reinterpret_cast<XvioMessageHeader*>(mapBuf);
                auto* rm = reinterpret_cast<XvioRegisterMemory*>(mapBuf + sizeof(XvioMessageHeader));
                mh->ServiceId = XVIO_SERVICE_INTERNAL;
                mh->Type = XVIO_MSG_TYPE_REGISTER_RANGE;
                mh->Size = sizeof(XvioRegisterMemory);
                rm->TargetServiceId = XVIO_SERVICE_GRAPHICS_XGS;
                rm->TargetPartitionId = XVMM_PARTITION_HOST;
                rm->TargetGpaBase = gpa >> XV_PAGE_SHIFT;
                rm->SourceGpaBase = gpa >> XV_PAGE_SHIFT;
                rm->PageCount = pages;
                rm->Context = ctxType;
                rm->MemoryId = memId;
                vm.PostSynicMessageToGuest(targetVp, XVIO_HOST_GUEST_SINT, XVMM_PARTITION_HOST,
                                           mapBuf, static_cast<uint8_t>(sizeof(mapBuf)));
            };
            sendXgpuMap(VmContext::XGPU_MMIO_GPA, VmContext::XGPU_MMIO_PAGES, 3 /* XVIOMEM_ERA_MAP_MMIO */, 101);
            sendXgpuMap(VmContext::XGPU_ROMMIO_GPA, VmContext::XGPU_ROMMIO_PAGES, 8 /* XVIOMEM_ERA_MAP_READONLY_MMIO */, 102);
            return;
        }
        if (hdr->Type == XVIOMSG_XGS_SHUTDOWN_XGSKMD) {
            XvioMessageHeader rh{};
            rh.ServiceId = XVIO_SERVICE_GRAPHICS_XGS;
            rh.Type = XVIOMSG_XGS_SHUTDOWN_XGSKMD_COMPLETE;
            rh.Size = 0;
            vm.PostSynicMessageToGuest(targetVp, replySint, senderPart, &rh, sizeof(rh));
            return;
        }
        if (hdr->Type == 451 /* XVIOMSG_ERA_CONFIGURE_GUEST_PAGETABLE */) {
            // Echo confirmation back to guest so ReceivePageTableConfirmationGCTX(VMID) unblocks!
            vm.LogV("[xgpu-mock] XVIOMSG_ERA_CONFIGURE_GUEST_PAGETABLE -> echo ACK (%u bytes)", size);
            vm.PostSynicMessageToGuest(targetVp, replySint, senderPart, data, static_cast<uint8_t>(size));
            return;
        }
    }
}

// ============================================================================
// KDVM MSR Console Emulator (0x400000F1..0x400000F6)
// Supports both stdout (DbgKdPrintStringApi) and interactive stdin (DbgKdGetStringApi)!
// ============================================================================

struct ConsoleModeGuard {
    HANDLE hIn = INVALID_HANDLE_VALUE;
    HANDLE hOut = INVALID_HANDLE_VALUE;
    DWORD origInMode = 0;
    DWORD origOutMode = 0;
    UINT origOutCp = 0;
    UINT origInCp = 0;
    bool hasIn = false;
    bool hasOut = false;

    void Enable() {
        _setmode(_fileno(stdout), _O_BINARY);

        hOut = GetStdHandle(STD_OUTPUT_HANDLE);
        if (hOut != INVALID_HANDLE_VALUE && hOut != nullptr && GetConsoleMode(hOut, &origOutMode)) {
            hasOut = true;
            origOutCp = GetConsoleOutputCP();
            SetConsoleOutputCP(CP_UTF8);
            DWORD outMode = origOutMode | ENABLE_PROCESSED_OUTPUT | ENABLE_VIRTUAL_TERMINAL_PROCESSING;
            SetConsoleMode(hOut, outMode);
        }

        hIn = GetStdHandle(STD_INPUT_HANDLE);
        if (hIn != INVALID_HANDLE_VALUE && hIn != nullptr && GetConsoleMode(hIn, &origInMode)) {
            hasIn = true;
            origInCp = GetConsoleCP();
            SetConsoleCP(CP_UTF8);
            DWORD inMode = (origInMode & ~(ENABLE_LINE_INPUT | ENABLE_ECHO_INPUT | ENABLE_PROCESSED_INPUT | ENABLE_QUICK_EDIT_MODE))
                         | ENABLE_VIRTUAL_TERMINAL_INPUT;
            SetConsoleMode(hIn, inMode);
        }
    }

    void Restore() {
        if (hasIn) {
            SetConsoleMode(hIn, origInMode);
            if (origInCp) SetConsoleCP(origInCp);
            hasIn = false;
        }
        if (hasOut) {
            SetConsoleMode(hOut, origOutMode);
            if (origOutCp) SetConsoleOutputCP(origOutCp);
            hasOut = false;
        }
    }

    ~ConsoleModeGuard() { Restore(); }
};

void StdinReaderLoop(VmContext* vm) {
    HANDLE hIn = GetStdHandle(STD_INPUT_HANDLE);
    if (hIn == INVALID_HANDLE_VALUE || hIn == nullptr) return;

    DWORD mode = 0;
    bool isConsole = (GetConsoleMode(hIn, &mode) != FALSE);

    while (!vm->shutdownRequested.load()) {
        if (isConsole) {
            DWORD waitRes = WaitForSingleObject(hIn, 100);
            if (waitRes != WAIT_OBJECT_0) continue;

            char buf[256]{};
            DWORD readBytes = 0;
            if (!ReadFile(hIn, buf, sizeof(buf), &readBytes, nullptr) || readBytes == 0) continue;

            std::lock_guard<std::mutex> guard(vm->kdvm.lock);
            for (DWORD i = 0; i < readBytes; ++i) {
                char ch = buf[i];
                if (ch == 0x1D) { // Ctrl+] -> clean host exit (like telnet/qemu)
                    vm->Log("\r\n[xvhv] Ctrl+] pressed -> exiting VM.");
                    vm->shutdownRequested.store(true);
                    for (uint32_t vp = 0; vp < vm->vps.size(); ++vp) {
                        WHvCancelRunVirtualProcessor(vm->partition, vp, 0);
                    }
                    return;
                }
                vm->kdvm.stdinQueue.push_back(ch);
            }
        } else {
            char buf[256]{};
            DWORD readBytes = 0;
            if (!ReadFile(hIn, buf, sizeof(buf), &readBytes, nullptr) || readBytes == 0) {
                break;
            }
            std::lock_guard<std::mutex> guard(vm->kdvm.lock);
            for (DWORD i = 0; i < readBytes; ++i) {
                char ch = buf[i];
                vm->kdvm.stdinQueue.push_back(ch);
            }
        }
    }
}

void HandleKdvmMsrWrite(VmContext& vm, uint32_t msr, uint64_t val) {
    std::lock_guard<std::mutex> guard(vm.kdvm.lock);
    switch (msr) {
    case XV_MSR_SYNTH_DEBUG_SEND_BUFFER:
        vm.kdvm.sendGpa = val & ~0xFFFULL;
        vm.LogV("KDVM SEND_BUFFER GPA=0x%llx", (unsigned long long)vm.kdvm.sendGpa);
        break;
    case XV_MSR_SYNTH_DEBUG_RECEIVE_BUFFER:
        vm.kdvm.recvGpa = val & ~0xFFFULL;
        vm.LogV("KDVM RECV_BUFFER GPA=0x%llx", (unsigned long long)vm.kdvm.recvGpa);
        break;
    case XV_MSR_SYNTH_DEBUG_PENDING_BUFFER:
        vm.kdvm.pendingGpa = val & ~0xFFFULL;
        if (uint8_t* p = vm.GpaToHost(vm.kdvm.pendingGpa, 8)) {
            std::memset(p, 0, 8);
        }
        vm.LogV("KDVM PENDING_BUFFER GPA=0x%llx", (unsigned long long)vm.kdvm.pendingGpa);
        break;
    case XV_MSR_SYNTH_DEBUG_CONTROL: {
        uint32_t cmd = static_cast<uint32_t>(val & 0xFFFF);
        uint32_t pktSize = static_cast<uint32_t>((val >> KD_PACKET_SIZE_SHIFT) & 0xFFFF);
        if (cmd & KD_SEND_PACKET) {
            vm.kdvm.lastStatus = KD_PACKET_SEND_SUCCESS;
            uint8_t* buf = vm.GpaToHost(vm.kdvm.sendGpa, XV_PAGE_SIZE);
            if (buf && pktSize >= sizeof(KdPacket) && pktSize <= XV_PAGE_SIZE) {
                const auto* pkt = reinterpret_cast<const KdPacket*>(buf);
                if (pkt->PacketLeader == KD_PACKET_LEADER) {
                    // Queue immediate ACK so KdSendPacket doesn't block
                    vm.kdvm.ackPending = true;
                    vm.kdvm.ackPacketId = pkt->PacketId;

                    if (pkt->PacketType == KD_PACKET_TYPE_DEBUG_IO &&
                        pkt->ByteCount >= sizeof(DbgKdDebugIo)) {
                        const auto* io = reinterpret_cast<const DbgKdDebugIo*>(buf + sizeof(KdPacket));
                        if (io->ApiNumber == KD_API_PRINT_STRING) {
                            uint32_t strLen = io->LengthOfString;
                            uint32_t maxAvail = pkt->ByteCount - static_cast<uint32_t>(sizeof(DbgKdDebugIo));
                            if (strLen > maxAvail) strLen = maxAvail;
                            const char* text = reinterpret_cast<const char*>(buf + sizeof(KdPacket) + sizeof(DbgKdDebugIo));
                            // Write directly to stdout handle in VT mode. Normalize bare '\n' (from early kernel printk)
                            // to "\r\n" when attached to a live Windows console so lines never stair-step or clip col 0!
                            HANDLE hOut = GetStdHandle(STD_OUTPUT_HANDLE);
                            DWORD conMode = 0;
                            bool outIsCon = (GetConsoleMode(hOut, &conMode) != FALSE);
                            if (outIsCon) {
                                std::string outBuf;
                                outBuf.reserve(strLen + 16);
                                for (uint32_t k = 0; k < strLen; ++k) {
                                    if (text[k] == '\n' && (k == 0 || text[k - 1] != '\r')) {
                                        outBuf.push_back('\r');
                                    }
                                    outBuf.push_back(text[k]);
                                }
                                DWORD writtenBytes = 0;
                                WriteFile(hOut, outBuf.data(), static_cast<DWORD>(outBuf.size()), &writtenBytes, nullptr);
                            } else {
                                DWORD writtenBytes = 0;
                                WriteFile(hOut, text, strLen, &writtenBytes, nullptr);
                            }
                            // If lnxnub passed "kgdbwait", kdb opens "[0]kdb> " ONCE at boot; auto-continue that initial break-in!
                            std::string chunk(text, strLen);
                            static bool s_autoKdbDone = false;
                            if (!s_autoKdbDone && chunk.find("Entering kdb") != std::string::npos) {
                                s_autoKdbDone = true;
                                const char* cont = "go\r";
                                vm.Log("[kdvm] Detected initial kdb kgdbwait prompt -> auto-continuing (go)");
                                for (int k = static_cast<int>(std::strlen(cont)) - 1; k >= 0; --k) {
                                    vm.kdvm.stdinQueue.push_front(cont[k]);
                                }
                            }
                        } else if (io->ApiNumber == KD_API_GET_STRING) {
                            // xhv_con.c polling for keyboard input!
                            vm.kdvm.getStringPending = true;
                            { static uint64_t n = 0; if ((++n % 200) == 1) vm.LogV("[kdvm] guest console read request #%llu (queued=%zu)", (unsigned long long)n, vm.kdvm.stdinQueue.size()); }
                            vm.kdvm.getStringMaxLen = io->Reserved; // LengthOfStringRead in DbgKdGetString union
                            if (vm.kdvm.getStringMaxLen == 0 || vm.kdvm.getStringMaxLen > 512) {
                                vm.kdvm.getStringMaxLen = 512;
                            }
                        }
                    }
                }
            }
        } else if (cmd & KD_RECEIVE_PACKET) {
            uint8_t* rbuf = vm.GpaToHost(vm.kdvm.recvGpa, XV_PAGE_SIZE);
            if (vm.kdvm.ackPending && rbuf) {
                vm.kdvm.ackPending = false;
                KdPacket ack{};
                ack.PacketLeader = KD_CONTROL_PACKET_LEADER;
                ack.PacketType = KD_PACKET_TYPE_ACKNOWLEDGE;
                ack.ByteCount = 0;
                ack.PacketId = vm.kdvm.ackPacketId;
                ack.Checksum = 0;
                std::memcpy(rbuf, &ack, sizeof(ack));
                vm.kdvm.lastStatus = KD_PACKET_AVAILABLE | (static_cast<uint64_t>(sizeof(ack)) << KD_PACKET_SIZE_SHIFT);
            } else if (vm.kdvm.getStringPending && rbuf) {
                vm.kdvm.getStringPending = false;
                // Build a PACKET_TYPE_KD_DEBUG_IO reply containing whatever stdin bytes are queued (0 bytes = no input yet)
                uint32_t take = static_cast<uint32_t>(std::min<size_t>(vm.kdvm.stdinQueue.size(), vm.kdvm.getStringMaxLen));
                if (take > 0) vm.LogV("[kdvm] console input -> guest: %u byte(s)", take);
                DbgKdDebugIo replyIo{};
                replyIo.ApiNumber = KD_API_GET_STRING;
                replyIo.ProcessorLevel = 0;
                replyIo.Processor = 0;
                replyIo.LengthOfString = 0;
                replyIo.Reserved = take;

                std::vector<uint8_t> payload(sizeof(DbgKdDebugIo) + take);
                std::memcpy(payload.data(), &replyIo, sizeof(replyIo));
                for (uint32_t i = 0; i < take; ++i) {
                    payload[sizeof(DbgKdDebugIo) + i] = static_cast<uint8_t>(vm.kdvm.stdinQueue.front());
                    vm.kdvm.stdinQueue.pop_front();
                }

                KdPacket pkt{};
                pkt.PacketLeader = KD_PACKET_LEADER;
                pkt.PacketType = KD_PACKET_TYPE_DEBUG_IO;
                pkt.ByteCount = static_cast<uint16_t>(payload.size());
                pkt.PacketId = vm.kdvm.hostPacketId++;
                pkt.Checksum = ComputeKdChecksum(payload.data(), static_cast<uint32_t>(payload.size()));

                uint32_t total = static_cast<uint32_t>(sizeof(KdPacket) + payload.size());
                std::memcpy(rbuf, &pkt, sizeof(pkt));
                std::memcpy(rbuf + sizeof(pkt), payload.data(), payload.size());
                vm.kdvm.lastStatus = KD_PACKET_AVAILABLE | (static_cast<uint64_t>(total) << KD_PACKET_SIZE_SHIFT);
            } else {
                vm.kdvm.lastStatus = 0;
            }
        }
        break;
    }
    case XV_MSR_SYNTH_DEBUG_STATUS:
        vm.kdvm.lastStatus = 0;
        break;
    case XV_MSR_SYNTH_DEBUG_TRANSITION:
        break;
    default:
        break;
    }
}

uint64_t HandleKdvmMsrRead(VmContext& vm, uint32_t msr) {
    std::lock_guard<std::mutex> guard(vm.kdvm.lock);
    if (msr == XV_MSR_SYNTH_DEBUG_CONTROL) {
        return 1; // 1 = MSR KDVM protocol supported
    }
    if (msr == XV_MSR_SYNTH_DEBUG_STATUS) {
        uint64_t st = vm.kdvm.lastStatus;
        vm.kdvm.lastStatus = 0;
        return st;
    }
    return 0;
}

// ============================================================================
// Secondary AP Startup (MSR 0x40000074 — XV_X64_MSR_STARTUP_AP)
// ============================================================================

void VpWorkerLoop(VmContext* vm, uint32_t vpIndex);

void HandleStartupApMsr(VmContext& vm, uint64_t val) {
    uint32_t apicId = static_cast<uint32_t>(val & 0xFF);
    uint64_t stateGpa = val & ~0xFFFULL;
    vm.Log("[smp] XV_X64_MSR_STARTUP_AP apicid=%u stateGpa=0x%llx", apicId, (unsigned long long)stateGpa);

    if (apicId == 0 || apicId >= vm.vps.size()) {
        vm.Log("[smp] Invalid APIC ID %u (vpCount=%zu)", apicId, vm.vps.size());
        return;
    }

    const uint8_t* p = vm.GpaToHost(stateGpa, sizeof(XvVpStartupState));
    if (!p) {
        vm.Log("[smp] Cannot read XvVpStartupState at GPA 0x%llx", (unsigned long long)stateGpa);
        return;
    }

    XvVpStartupState st{};
    std::memcpy(&st, p, sizeof(st));

    vm.Log("[smp] AP%u state: RIP=0x%llx RSP=0x%llx CR0=0x%llx CR3=0x%llx CR4=0x%llx EFER=0x%llx GDTR=0x%llx:%x IDTR=0x%llx:%x",
           apicId,
           (unsigned long long)st.rip.reg64, (unsigned long long)st.rsp.reg64,
           (unsigned long long)st.cr0.reg64, (unsigned long long)st.cr3.reg64,
           (unsigned long long)st.cr4.reg64, (unsigned long long)st.efer.reg64,
           (unsigned long long)st.gdtr.table.base, st.gdtr.table.limit,
           (unsigned long long)st.idtr.table.base, st.idtr.table.limit);

    // On WHP with LocalApicEmulationMode=X2Apic, APs start in Wait-for-SIPI activity state!
    // Must explicitly set WHvRegisterInternalActivityState = 0 (Active) or WHvRunVirtualProcessor blocks forever waiting for INIT-SIPI!
    WHV_REGISTER_NAME names[] = {
        WHvX64RegisterCr0, WHvX64RegisterCr3, WHvX64RegisterCr4,
        WHvX64RegisterEfer, WHvX64RegisterRip, WHvX64RegisterRsp,
        WHvX64RegisterRcx, WHvX64RegisterRflags,
        WHvX64RegisterCs, WHvX64RegisterDs, WHvX64RegisterEs,
        WHvX64RegisterFs, WHvX64RegisterGs, WHvX64RegisterSs,
        WHvX64RegisterGdtr, WHvX64RegisterIdtr, WHvX64RegisterLdtr, WHvX64RegisterTr,
        WHvX64RegisterPat, WHvX64RegisterApicBase, WHvX64RegisterTscAux,
        WHvRegisterInternalActivityState
    };
    WHV_REGISTER_VALUE vals[_countof(names)]{};

    vals[0].Reg64 = st.cr0.reg64;
    vals[1].Reg64 = st.cr3.reg64;
    vals[2].Reg64 = st.cr4.reg64;
    vals[3].Reg64 = st.efer.reg64 | EFER_LMA | EFER_LME;
    vals[4].Reg64 = st.rip.reg64;
    vals[5].Reg64 = st.rsp.reg64;
    vals[6].Reg64 = st.rcx.reg64;
    vals[7].Reg64 = 0x2ULL;

    // 64-bit kernel CS & valid data/TSS descriptors (Intel VMX requires present busy 64-bit TSS)
    uint16_t csSel = st.cs.seg.selector ? st.cs.seg.selector : 0x10;
    vals[8].Segment = MakeSeg(csSel, 0, 0xFFFFFFFF, 0xA09B);
    vals[9].Segment = MakeSeg(0, 0, 0xFFFFFFFF, 0xC093);
    vals[10].Segment = MakeSeg(0, 0, 0xFFFFFFFF, 0xC093);
    vals[11].Segment = MakeSeg(0, 0, 0xFFFFFFFF, 0xC093);
    vals[12].Segment = MakeSeg(0, st.gsbase.reg64, 0xFFFFFFFF, 0xC093);
    vals[13].Segment = MakeSeg(0, 0, 0xFFFFFFFF, 0xC093);

    vals[14].Table.Base = st.gdtr.table.base;
    vals[14].Table.Limit = st.gdtr.table.limit;
    vals[15].Table.Base = st.idtr.table.base;
    vals[15].Table.Limit = st.idtr.table.limit;
    vals[16].Segment = MakeSeg(0, 0, 0, 0x0082);
    vals[17].Segment = MakeSeg(0x40, LINUX_PAGE_OFFSET_L4 + ELF_TSS_GPA, 0x67, 0x008B);

    vals[18].Reg64 = XBOX_DEFAULT_PAT;
    vals[19].Reg64 = APIC_BASE_ADDR | APIC_BASE_ENABLE | APIC_BASE_X2APIC;
    vals[20].Reg64 = apicId;
    vals[21].InternalActivity.StartupSuspend = 0;
    vals[21].InternalActivity.HaltSuspend = 0;
    vals[21].InternalActivity.IdleSuspend = 0;

    HRESULT hr = WHvSetVirtualProcessorRegisters(vm.partition, apicId, names, _countof(names), vals);
    if (FAILED(hr)) {
        vm.Log("[smp] WHvSetVirtualProcessorRegisters(VP%u) failed: 0x%08X", apicId, (unsigned)hr);
        return;
    }

    auto& vp = vm.vps[apicId];
    bool expected = false;
    if (vp->started.compare_exchange_strong(expected, true)) {
        vp->tscAux = apicId;
        vp->worker = std::thread(VpWorkerLoop, &vm, apicId);
    }
}

// ============================================================================
// Console XHV Hypercall Dispatcher (0x0003..0x0034)
// ============================================================================

uint64_t DispatchXboxHypercall(VmContext& vm, uint32_t vpIndex, uint64_t rcx, uint64_t rdx, uint64_t r8) {
    uint16_t callCode = static_cast<uint16_t>(rcx & 0xFFFF);
    bool isFast = ((rcx >> 16) & 1) != 0;
    uint32_t repCount = static_cast<uint32_t>((rcx >> 32) & 0xFFF);

    uint64_t status = XV_STATUS_SUCCESS;

    switch (callCode) {
    case XVCALL_FLUSH_VA_LIST:
        status = XV_STATUS_SUCCESS;
        break;

    case XVCALL_GET_PARTITION_ID: {
        // r8 = output GPA (slow call)
        if (!isFast) {
            if (uint8_t* out = vm.GpaToHost(r8, 8)) {
                uint64_t partId = XVMM_PARTITION_ERA;
                std::memcpy(out, &partId, 8);
            } else {
                status = XV_STATUS_INVALID_PARAMETER;
            }
        }
        break;
    }

    case XVCALL_CREATE_PORT:
    case XVCALL_DELETE_PORT:
    case XVCALL_CONNECT_PORT:
    case XVCALL_DISCONNECT_PORT:
        vm.LogV("VP%u hypercall port op 0x%04x", vpIndex, callCode);
        status = XV_STATUS_SUCCESS;
        break;

    case XVCALL_POST_MESSAGE: {
        if (!isFast) {
            if (uint8_t* in = vm.GpaToHost(rdx, sizeof(XvInputPostMessage))) {
                XvInputPostMessage req{};
                std::memcpy(&req, in, sizeof(req));
                if (req.PayloadSize <= XV_MESSAGE_PAYLOAD_BYTE_COUNT) {
                    HandleGuestXvioPostMessage(vm, req.ConnectionId & 0xFFFFFF, req.Payload, req.PayloadSize);
                }
            }
        }
        status = XV_STATUS_SUCCESS;
        break;
    }

    case XVCALL_SIGNAL_EVENT: {
        uint32_t connId = static_cast<uint32_t>(rdx & 0xFFFFFF);
        uint16_t flagNum = static_cast<uint16_t>((rdx >> 32) & 0xFFFF);
        vm.LogV("VP%u XVCALL_SIGNAL_EVENT conn=%u flag=%u", vpIndex, connId, flagNum);
        if (vm.storRing.active) {
            DrainStorvscRing(vm);
        }
        if (vm.sockRing.active) {
            DrainXvSockRing(vm);
        }
        if (vm.netRing.active) {
            DrainNetRing(vm);
        }
        status = XV_STATUS_SUCCESS;
        break;
    }

    case XVCALL_COPY_CODE_PAGE: {
        // Real lnxnub calls HvlCopyCodePage via fast XMM hypercall (up to 11 * 24 = 264 bytes in RDX/R8 + XMM0..XMM15)!
        uint32_t count = (repCount > 0) ? repCount : 1;
        uint32_t maxBytes = count * sizeof(XvInputCopyCodePage);
        uint8_t raw[16 + 16 * 16]{}; // 272 bytes (RDX, R8, XMM0..XMM15)

        auto processEntries = [&](const XvInputCopyCodePage* entries) {
            for (uint32_t i = 0; i < count; ++i) {
                uint64_t srcGfn = entries[i].SrcWord >> 12;
                uint64_t dstGfn = entries[i].DstWord >> 12;
                bool delSrc = ((entries[i].SrcWord >> 11) & 1) != 0;
                uint64_t srcPa = (srcGfn << XV_PAGE_SHIFT) & ~VmContext::EXEC_ALIAS_BIT;
                uint64_t dstPa = (dstGfn << XV_PAGE_SHIFT) & ~VmContext::EXEC_ALIAS_BIT;
                uint8_t* srcPtr = vm.GpaToHost(srcPa, XV_PAGE_SIZE);
                uint8_t* dstPtr = vm.GpaToHost(dstPa, XV_PAGE_SIZE);
                if (srcPtr && dstPtr && srcPtr != dstPtr) {
                    std::memcpy(dstPtr, srcPtr, XV_PAGE_SIZE);
                }
                if (vm.cfg.strictXci) {
                    uint64_t srcExactPa = srcGfn << XV_PAGE_SHIFT;
                    uint64_t mapExactPa = (entries[i].MapWord >> 12) << XV_PAGE_SHIFT;
                    // Lock destination MapGfn RO+Execute in hardware EPT/NPT; if Delete bit set, unlock SrcGfn!
                    vm.XciSetGpaCodeLock(mapExactPa, 1, true);
                    if (delSrc && srcExactPa != mapExactPa) {
                        vm.XciSetGpaCodeLock(srcExactPa, 1, false);
                    }
                    ++vm.xciCopyCount;
                }
            }
        };

        if (isFast && maxBytes <= sizeof(raw)) {
            std::memcpy(raw + 0, &rdx, 8);
            std::memcpy(raw + 8, &r8, 8);
            if (maxBytes > 16) {
                static const WHV_REGISTER_NAME xmmNames[16] = {
                    WHvX64RegisterXmm0, WHvX64RegisterXmm1, WHvX64RegisterXmm2, WHvX64RegisterXmm3,
                    WHvX64RegisterXmm4, WHvX64RegisterXmm5, WHvX64RegisterXmm6, WHvX64RegisterXmm7,
                    WHvX64RegisterXmm8, WHvX64RegisterXmm9, WHvX64RegisterXmm10, WHvX64RegisterXmm11,
                    WHvX64RegisterXmm12, WHvX64RegisterXmm13, WHvX64RegisterXmm14, WHvX64RegisterXmm15
                };
                uint32_t xmmCount = ((maxBytes - 16) + 15) / 16;
                if (xmmCount > 16) xmmCount = 16;
                WHV_REGISTER_VALUE xmmVals[16]{};
                if (SUCCEEDED(WHvGetVirtualProcessorRegisters(vm.partition, vpIndex, xmmNames, xmmCount, xmmVals))) {
                    for (uint32_t x = 0; x < xmmCount; ++x) {
                        std::memcpy(raw + 16 + x * 16, &xmmVals[x].Reg128, 16);
                    }
                }
            }
            processEntries(reinterpret_cast<const XvInputCopyCodePage*>(raw));
        } else if (!isFast) {
            if (const uint8_t* inBuf = vm.GpaToHost(rdx, maxBytes)) {
                processEntries(reinterpret_cast<const XvInputCopyCodePage*>(inBuf));
            }
        }
        status = XV_STATUS_SUCCESS | (static_cast<uint64_t>(count) << 32);
        break;
    }

    case XVCALL_UNMAP_CODE_PAGE: {
        uint32_t count = (repCount > 0) ? repCount : 1;
        uint32_t processed = 0;
        if (vm.cfg.strictXci) {
            auto unmapOne = [&](uint64_t entry) -> bool {
                uint64_t codeGfn = entry >> 12;
                uint64_t exactPa = codeGfn << XV_PAGE_SHIFT;
                if (!vm.XciIsLockedCodePage(exactPa)) {
                    vm.LogV("[xci] UNMAP_CODE_PAGE non-code GPA 0x%llx (raw=0x%llx) -> returning INVALID_PARAMETER",
                            (unsigned long long)exactPa, (unsigned long long)entry);
                    return false;
                }
                vm.XciSetGpaCodeLock(exactPa, 1, false);
                ++vm.xciUnmapCount;
                return true;
            };
            bool ok = true;
            if (isFast) {
                if (count >= 1) { if (unmapOne(rdx)) ++processed; else ok = false; }
                if (ok && count >= 2) { if (unmapOne(r8)) ++processed; else ok = false; }
            } else if (const uint8_t* inBuf = vm.GpaToHost(rdx, count * 8ULL)) {
                const auto* entries = reinterpret_cast<const uint64_t*>(inBuf);
                for (uint32_t i = 0; i < count; ++i) {
                    if (!unmapOne(entries[i])) { ok = false; break; }
                    ++processed;
                }
            }
            status = (ok ? XV_STATUS_SUCCESS : XV_STATUS_INVALID_PARAMETER) | (static_cast<uint64_t>(processed) << 32);
        } else {
            status = XV_STATUS_SUCCESS | (static_cast<uint64_t>(count) << 32);
        }
        break;
    }

    case XVCALL_VERIFY_AND_MAP_CODE_PAGE: {
        uint32_t count = (repCount > 0) ? repCount : 1;
        if (vm.cfg.strictXci && !isFast) {
            // XV_INPUT_MAP_CODE_PAGE: uint64_t Id, followed by count x 24-byte MapList entries (Sig, Src, Map)
            if (const uint8_t* inBuf = vm.GpaToHost(rdx, 8ULL + count * 24ULL)) {
                const auto* words = reinterpret_cast<const uint64_t*>(inBuf + 8);
                for (uint32_t i = 0; i < count; ++i) {
                    uint64_t mapGfn = words[i * 3 + 2] >> 12;
                    uint64_t mapPa = (mapGfn << XV_PAGE_SHIFT) & ~VmContext::EXEC_ALIAS_BIT;
                    vm.XciSetRangeProtection(mapPa, 1, true);
                }
            }
        }
        status = XV_STATUS_SUCCESS | (static_cast<uint64_t>(count) << 32);
        break;
    }

    case XVCALL_MAKE_CODE_PAGE_WRITEABLE: {
        uint32_t count = (repCount > 0) ? repCount : 1;
        if (vm.cfg.strictXci) {
            // Green-signed Console XHV FORBIDS making code pages writeable!
            ++vm.xciMakeWritableRejected;
            if (vm.xciMakeWritableRejected <= 3) {
                vm.Log("[xci] REJECTED XVCALL_MAKE_CODE_PAGE_WRITEABLE (#%llu, green-signed strict XCI: code pages stay RO)",
                       (unsigned long long)vm.xciMakeWritableRejected);
            }
            status = 0x0006 /* XV_STATUS_ACCESS_DENIED */;
        } else {
            status = XV_STATUS_SUCCESS | (static_cast<uint64_t>(count) << 32);
        }
        break;
    }

    case XVCALL_VERIFY_SIGNATURE_PAGE:
    case XVCALL_MAKE_DATA_PAGE_READ_ONLY:
    case XVCALL_LOCK_VP_REGISTERS:
    case XVCALL_MAKE_DATA_PAGE_WRITEABLE: {
        uint64_t completed = (repCount > 0) ? repCount : 0;
        status = XV_STATUS_SUCCESS | (completed << 32);
        break;
    }

    case XVCALL_READ_CODE_BYTES:
        status = XV_STATUS_SUCCESS;
        break;

    default:
        vm.Log("VP%u UNHANDLED hypercall code=0x%04x fast=%d rep=%u rdx=0x%llx r8=0x%llx",
               vpIndex, callCode, isFast ? 1 : 0, repCount,
               (unsigned long long)rdx, (unsigned long long)r8);
        status = XV_STATUS_INVALID_HYPERCALL_CODE;
        break;
    }

    return status;
}

// ============================================================================
// Console XHV MSR Emulator (0x40000000..0x40000122)
// ============================================================================

uint64_t PackUtcFields() {
    SYSTEMTIME st{};
    GetSystemTime(&st);
    uint64_t v = 0;
    v |= (static_cast<uint64_t>(st.wYear) & 0xFFFULL) << 52;
    v |= (static_cast<uint64_t>(st.wMonth) & 0xFFULL) << 44;
    v |= (static_cast<uint64_t>(st.wDay) & 0xFFULL) << 36;
    v |= (static_cast<uint64_t>(st.wHour) & 0xFFULL) << 28;
    v |= (static_cast<uint64_t>(st.wMinute) & 0xFFULL) << 20;
    v |= (static_cast<uint64_t>(st.wSecond) & 0xFFULL) << 12;
    return v;
}

uint64_t QueryUtcFileTime() {
    FILETIME ft{};
    GetSystemTimeAsFileTime(&ft);
    return (static_cast<uint64_t>(ft.dwHighDateTime) << 32) | ft.dwLowDateTime;
}


// Flush this VP's guest TLB. WHP has no flush call: rewriting CR3 drops non-global entries,
// and toggling CR4.PGE also drops global ones. Must run on the VP's own worker thread.
static void FlushOwnTlb(VmContext& vm, uint32_t vpIndex, bool global) {
    WHV_REGISTER_NAME n[2] = { WHvX64RegisterCr3, WHvX64RegisterCr4 };
    WHV_REGISTER_VALUE v[2]{};
    if (FAILED(WHvGetVirtualProcessorRegisters(vm.partition, vpIndex, n, 2, v))) return;
    WHvSetVirtualProcessorRegisters(vm.partition, vpIndex, &n[0], 1, &v[0]);
    if (global && (v[1].Reg64 & (1ULL << 7))) {
        WHV_REGISTER_VALUE c4 = v[1];
        c4.Reg64 &= ~(1ULL << 7);
        WHvSetVirtualProcessorRegisters(vm.partition, vpIndex, &n[1], 1, &c4);
        WHvSetVirtualProcessorRegisters(vm.partition, vpIndex, &n[1], 1, &v[1]);
    }
}

// Handle a guest TLB flush request from VP 'self'. cpuSet 0 = all VPs.
static void HandleTbFlush(VmContext& vm, uint32_t self, uint64_t cpuSet, bool global) {
    const uint32_t n = static_cast<uint32_t>(vm.vps.size());
    std::vector<std::pair<uint32_t, uint64_t>> waitFor;
    for (uint32_t i = 0; i < n; ++i) {
        if (cpuSet != 0 && !(cpuSet & (1ULL << i))) continue;
        if (i == self) { FlushOwnTlb(vm, i, global); continue; }
        auto& vp = vm.vps[i];
        if (!vp->started.load()) continue;
        uint64_t seq = vp->flushSeq.load();
        uint32_t want = global ? 2u : 1u, cur = vp->flushPending.load();
        while (cur < want && !vp->flushPending.compare_exchange_weak(cur, want)) {}
        WHvCancelRunVirtualProcessor(vm.partition, i, 0);
        waitFor.emplace_back(i, seq);
    }
    // Wait (bounded) until each target VP has flushed, as the console does before the MSR write returns.
    for (auto& w : waitFor) {
        for (int spin = 0; spin < 200000 && vm.vps[w.first]->flushSeq.load() == w.second &&
                           !vm.shutdownRequested.load(); ++spin) {
            if (spin > 64) Sleep(0); else YieldProcessor();
        }
    }
}

bool HandleConsoleMsr(VmContext& vm, uint32_t vpIndex, uint32_t msr, bool isWrite, uint64_t writeVal, uint64_t* readVal) {
    auto& vp = vm.vps[vpIndex];

    if (msr >= XV_MSR_SINT0 && msr <= XV_MSR_SINT15) {
        uint32_t sintIdx = msr - XV_MSR_SINT0;
        std::lock_guard<std::mutex> guard(vp->synicLock);
        auto& s = vp->sints[sintIdx];
        if (isWrite) {
            s.vector = static_cast<uint8_t>(writeVal & 0xFF);
            s.masked = ((writeVal >> 16) & 1) != 0;
            s.autoEoi = ((writeVal >> 17) & 1) != 0;
            vm.LogV("VP%u SINT%u <- vec=0x%02x masked=%d autoEoi=%d",
                    vpIndex, sintIdx, s.vector, s.masked ? 1 : 0, s.autoEoi ? 1 : 0);
            if (!s.masked) {
                vm.DeliverNextSynicMessageLocked(vpIndex, sintIdx);
            }
        } else {
            uint64_t v = s.vector | (s.masked ? (1ULL << 16) : 0) | (s.autoEoi ? (1ULL << 17) : 0);
            *readVal = v;
        }
        return true;
    }

    switch (msr) {
    case XV_MSR_GUEST_OS_ID:
        if (isWrite) vm.guestOsId = writeVal;
        else *readVal = vm.guestOsId;
        return true;

    case XV_MSR_VP_INDEX:
        if (!isWrite) *readVal = vpIndex;
        return true;

    case XV_MSR_VP_COUNT:
        if (!isWrite) *readVal = vm.vps.size();
        return true;

    case XV_MSR_RESET:
        if (isWrite) {
            vm.Log("[vm] Guest wrote XV_MSR_RESET (0x%llx) -> shutting down", (unsigned long long)writeVal);
            vm.shutdownRequested.store(true);
            for (uint32_t i = 0; i < vm.vps.size(); ++i) {
                WHvCancelRunVirtualProcessor(vm.partition, i, 0);
            }
        } else {
            *readVal = 0;
        }
        return true;

    case XV_MSR_DEBUG_OUTPUT:
        if (isWrite) {
            // Razor's xhv_write_msr packs up to 8 ASCII bytes into one 64-bit WRMSR (zero-padded)!
            char chars[9]{};
            std::memcpy(chars, &writeVal, 8);
            for (int i = 0; i < 8 && chars[i] != '\0'; ++i) {
                std::fputc(static_cast<unsigned char>(chars[i]), stdout);
            }
            std::fflush(stdout);
        } else {
            *readVal = 0;
        }
        return true;

    case XV_MSR_FLUSH_TB_THRESHOLD:
        if (!isWrite) *readVal = 62;
        return true;

    case XV_MSR_TBFLUSH:
    case XV_MSR_TBFLUSH_ALL:
        if (isWrite) {
            // XV_MSR_TBFLUSH_CONTROL: CpuSet = bits 0..31 (0 = all CPUs), Global = bit 32, All = bit 33.
            // TBFLUSH_ALL: the written value is the control word.
            // TBFLUSH (range): control is in EDX, range in EAX; the written value is EDX:EAX, so the
            // control's CpuSet is in bits 32..63 and its Global bit is not visible here (treated as global).
            uint64_t cpuSet;
            bool global = true;
            if (msr == XV_MSR_TBFLUSH_ALL) {
                cpuSet = writeVal & 0xFFFFFFFFULL;
                global = ((writeVal >> 32) & 1) != 0;
            } else {
                cpuSet = writeVal >> 32;
            }
            HandleTbFlush(vm, vpIndex, cpuSet, global);
        } else {
            *readVal = 0;
        }
        return true;

    case XV_MSR_FLUSHTB_CURRENT:
        if (isWrite) FlushOwnTlb(vm, vpIndex, true);
        else *readVal = 0;
        return true;

    case XV_MSR_WBINVD:
    case XV_MSR_FLUSHWB:
    case XV_MSR_XONLY:
    case XV_MSR_LNXNUB_MARKER:
        if (!isWrite) *readVal = 0;
        return true;

    case XV_MSR_KCFG_DONE:
        if (isWrite) vm.kcfgDone = writeVal;
        else *readVal = vm.kcfgDone;
        return true;

    case XV_MSR_OS_FLAVOR:
        if (!isWrite) *readVal = 2; // GameCore / Linux
        return true;

    case XV_MSR_BOOT_ID:
        if (!isWrite) *readVal = 1;
        return true;

    case XV_MSR_TIME_REF_COUNT:
        if (!isWrite) *readVal = vm.Now100ns();
        return true;

    case XV_MSR_TSC_FREQUENCY:
        if (!isWrite) *readVal = vm.tscFrequencyHz;
        return true;

    case XV_MSR_APIC_FREQUENCY:
        if (!isWrite) *readVal = 10000000ULL; // 10 MHz console X2APIC timer
        return true;

    case XV_MSR_UTC_TIME:
    case XV_MSR_UTC_TIME_GCPC:
        if (!isWrite) *readVal = QueryUtcFileTime();
        return true;

    case XV_MSR_UTC_FIELDS:
        if (!isWrite) *readVal = PackUtcFields();
        return true;

    case XV_MSR_EOI:
        if (isWrite) {
            WHV_REGISTER_NAME n = WHvX64RegisterApicEoi;
            WHV_REGISTER_VALUE v{};
            v.Reg64 = 0;
            WHvSetVirtualProcessorRegisters(vm.partition, vpIndex, &n, 1, &v);
        } else {
            *readVal = 0;
        }
        return true;

    case XV_MSR_STARTUP_AP:
        if (isWrite) HandleStartupApMsr(vm, writeVal);
        else *readVal = 0;
        return true;

    case XV_MSR_SCONTROL:
        if (isWrite) {
            vp->synicEnabled.store((writeVal & 1) != 0);
            vm.LogV("VP%u SCONTROL <- 0x%llx", vpIndex, (unsigned long long)writeVal);
        } else {
            *readVal = vp->synicEnabled.load() ? 1ULL : 0ULL;
        }
        return true;

    case XV_MSR_SVERSION:
        if (!isWrite) *readVal = 1;
        return true;

    case XV_MSR_EOM:
        if (isWrite) {
            std::lock_guard<std::mutex> guard(vp->synicLock);
            for (uint32_t s = 0; s < XV_SYNIC_SINT_COUNT; ++s) {
                vm.DeliverNextSynicMessageLocked(vpIndex, s);
            }
        } else {
            *readVal = 0;
        }
        return true;

    case XV_MSR_VPTIMER_CONTROL1:
    case XV_MSR_VPTIMER_CONTROL0:
    case XV_MSR_VMTIMER_CONTROL0:
    case XV_MSR_VMTIMER_CONTROL1:
        if (isWrite) {
            vp->vpTimerControl1 = writeVal;
            bool enabled = ((writeVal >> 8) & 1) != 0;
            uint32_t count = static_cast<uint32_t>(writeVal >> 32);
            if (enabled && count > 0) {
                // Count is in 100ns units (or shifted by bits [31:28])
                uint32_t shift = static_cast<uint32_t>((writeVal >> 28) & 0xF);
                uint64_t ticks100ns = static_cast<uint64_t>(count) << shift;
                vp->vpTimerDeadline100ns = vm.Now100ns() + ticks100ns;
            } else {
                vp->vpTimerDeadline100ns = 0;
            }
        } else {
            *readVal = vp->vpTimerControl1;
        }
        return true;

    case XV_MSR_SYNTH_DEBUG_CONTROL:
    case XV_MSR_SYNTH_DEBUG_STATUS:
    case XV_MSR_SYNTH_DEBUG_SEND_BUFFER:
    case XV_MSR_SYNTH_DEBUG_RECEIVE_BUFFER:
    case XV_MSR_SYNTH_DEBUG_PENDING_BUFFER:
    case XV_MSR_SYNTH_DEBUG_TRANSITION:
        if (isWrite) HandleKdvmMsrWrite(vm, msr, writeVal);
        else *readVal = HandleKdvmMsrRead(vm, msr);
        return true;

    case XV_MSR_CRASH_CTL:
        if (isWrite) {
            vm.Log("[vm] Guest wrote CRASH_CTL (0x%llx) -> shutting down", (unsigned long long)writeVal);
            vm.shutdownRequested.store(true);
        } else {
            *readVal = 0;
        }
        return true;

    default:
        if (vm.cfg.strictXci) {
            // Real Console XHV (xbox/lnm/hv/hvx/im/ImMsr.c): any unspecified MSR access by a child VM
            // injects #GP(0) (HV_STATUS_MSR_ACCESS_FAILED) — NEVER silently returns 0 / ignores writes!
            vm.Log("[xci] STRICT: VP%u illegal MSR 0x%08X %s val=0x%llx -> injecting #GP(0)",
                   vpIndex, msr, isWrite ? "WR" : "RD", (unsigned long long)writeVal);
            return false;
        }
        vm.LogV("VP%u unhandled MSR 0x%08X %s val=0x%llx (emulating 0/nop)",
                vpIndex, msr, isWrite ? "WR" : "RD", (unsigned long long)writeVal);
        if (!isWrite) *readVal = 0;
        return true;
    }
}

// ============================================================================
// CPUID Emulation (Microsoft Xb Console Hypervisor Signature & Capabilities)
// ============================================================================

void HandleCpuidExit(VmContext& vm, uint32_t vpIndex, const WHV_RUN_VP_EXIT_CONTEXT& ctx) {
    uint32_t leaf = static_cast<uint32_t>(ctx.CpuidAccess.Rax);
    uint32_t subleaf = static_cast<uint32_t>(ctx.CpuidAccess.Rcx);

    uint32_t eax = static_cast<uint32_t>(ctx.CpuidAccess.DefaultResultRax);
    uint32_t ebx = static_cast<uint32_t>(ctx.CpuidAccess.DefaultResultRbx);
    uint32_t ecx = static_cast<uint32_t>(ctx.CpuidAccess.DefaultResultRcx);
    uint32_t edx = static_cast<uint32_t>(ctx.CpuidAccess.DefaultResultRdx);

    switch (leaf) {
    case 0x00000000:
        // Console XHV (vpcpuid.c VppQueryCpuVendorAndMaxFunction): vendor from hardware,
        // max leaf clamped. The console is AMD, so always report AuthenticAMD.
        std::memcpy(&ebx, "Auth", 4);
        std::memcpy(&edx, "enti", 4);
        std::memcpy(&ecx, "cAMD", 4);
        if (eax > 0x0000000DU) eax = 0x0000000DU;
        break;

    case 0x00000001:
        // Report the console CPU signature: AMD Zen 2, family 0x17 (base 0xF + ext 0x8), model 0x71.
        eax = (0x8U << 20) | (0x7U << 16) | (0xFU << 8) | (0x1U << 4) | 0x0U;
        // Console XHV VppQueryCpuVersionAndFeatures, function 1 ECX/EDX:
        ecx &= ~((1U << 2) | (1U << 3) | (1U << 4) | (1U << 5) | (1U << 6) | (1U << 7) |
                 (1U << 8) | (1U << 10) | (1U << 14) | (1U << 15) | (1U << 18) | (1U << 24));
        // (DTES64, MONITOR, DS-CPL, VMX, SMX, EST, TM2, CNXT-ID, xTPR, PDCM, DCA, TSC-deadline)
        ecx |= (1U << 21) | (1U << 31);          // X2APIC, hypervisor present
        edx &= ~((1U << 12) | (1U << 18) | (1U << 21) | (1U << 22) | (1U << 29) | (1U << 31));
        // (MTRR, PSN, DS, ACPI, TM, PBE)
        edx |= (1U << 28);                       // MtPerSocket (HTT)
        // Initial APIC ID in EBX[31:24]; EBX[23:16] = logical processors per package (N).
        ebx = (ebx & 0x0000FFFFU) | ((static_cast<uint32_t>(vm.vps.size()) & 0xFFU) << 16) | ((vpIndex & 0xFFU) << 24);
        break;

    case 0x00000007:
        // Console XHV VppQueryCpuExtendedFeatures: subleaf 0 only; hide SMEP, SMAP, UMIP, FSGSBASE.
        if (subleaf == 0) {
            eax = 0;                              // MaxSubleaf = 0
            ebx &= ~((1U << 0) | (1U << 7) | (1U << 20)); // FSGSBASE, SMEP, SMAP
            ecx &= ~(1U << 2);                    // UMIP
        } else {
            eax = ebx = ecx = edx = 0;
        }
        break;

    case 0x80000000:
        // Console XHV VppQueryExtendedMaxFunction: clamp to the AMD maximum.
        if (eax > 0x8000001FU) eax = 0x8000001FU;
        std::memcpy(&ebx, "Auth", 4);
        std::memcpy(&edx, "enti", 4);
        std::memcpy(&ecx, "cAMD", 4);
        break;

    case 0x80000002:
    case 0x80000003:
    case 0x80000004: {
        static const char brand[48] = "AMD Zen 2 (Xbox console, emulated by xvhv)";
        const uint32_t* w = reinterpret_cast<const uint32_t*>(brand) + (leaf - 0x80000002U) * 4;
        eax = w[0]; ebx = w[1]; ecx = w[2]; edx = w[3];
        break;
    }

    case 0x80000008: {
        // Keep the address sizes (EAX), report N cores in one package (ECX[7:0] = N-1,
        // ECX[15:12] = APIC ID bits for the core index).
        uint32_t n = static_cast<uint32_t>(vm.vps.size());
        uint32_t bits = 0;
        while ((1U << bits) < n) ++bits;
        ecx = (bits << 12) | ((n - 1) & 0xFF);
        ebx &= ~((1U << 12) | (1U << 14) | (1U << 15));  // hide IBPB/IBRS/STIBP host bits as in "no mitigations" Razor
        edx = 0;
        break;
    }

    case 0x8000001E:
        // Console XHV: CpuId_8000001E with CoresPerComputeUnit (EBX[15:8]) = 0 (no SMT) for a
        // non-system partition (VppIsSmtEnabled() == FALSE). EAX = extended APIC ID, EBX[7:0] = core ID.
        eax = vpIndex;
        ebx = vpIndex & 0xFF;
        ecx = 0;                                         // node 0, 1 node per package
        edx = 0;
        break;

    case 0x0000000B:
    case 0x0000001F:
        // Intel extended topology: not present on the AMD console (max basic leaf is 0xD).
        eax = ebx = ecx = edx = 0;
        break;

    case 0x80000001:
        // Console XHV VppQueryExtendedVersionAndFeatures: hide SVM, ExtApicSpace, SKINIT,
        // IBS, WDT, LWP, NodeId; EDX: MTRR, 1GB pages.
        eax = (0x8U << 20) | (0x7U << 16) | (0xFU << 8) | (0x1U << 4);
        ecx &= ~((1U << 2) | (1U << 3) | (1U << 10) | (1U << 12) | (1U << 13) | (1U << 15) | (1U << 19));
        edx &= ~((1U << 12) | (1U << 26));
        break;

    case 0x40000000:
        // "Microsoft Xb" — required by Razor's ms_hyperv_platform() (mshyperv.c:713)!
        eax = 0x4000000A;
        std::memcpy(&ebx, "Micr", 4);
        std::memcpy(&ecx, "osof", 4);
        std::memcpy(&edx, "t Xb", 4);
        break;

    case 0x40000001:
        // "Hv#1"
        std::memcpy(&eax, "Hv#1", 4);
        ebx = ecx = edx = 0;
        break;

    case 0x40000002:
        eax = 26100;
        ebx = 0x000A0000;
        ecx = edx = 0;
        break;

    case 0x40000003:
        // Feature flags: TimeRefCount(1), Synic(2), Stimer(3), ApicMsrs(4), Hypercall(5), VpIndex(6), Reset(7), FreqMsrs(11)
        eax = (1U << 1) | (1U << 2) | (1U << 3) | (1U << 4) | (1U << 5) | (1U << 6) | (1U << 7) | (1U << 11);
        ebx = 0;
        ecx = 0;
        edx = (1U << 3) | (1U << 12); // Frequency regs + direct timers hint
        break;

    case 0x40000004:
        // Enlightenment recommendations
        eax = (1U << 3) | (1U << 4) | (1U << 5); // APIC MSRs, reset MSR, relaxed timing
        ebx = 0xFFFFFFFF;
        ecx = edx = 0;
        break;

    case 0x40000005:
        // Implementation limits: max VPs / LPs
        eax = static_cast<uint32_t>(vm.vps.size());
        ebx = static_cast<uint32_t>(vm.vps.size());
        ecx = edx = 0;
        break;

    case 0x40000009:
        // Console Hypervisor Platform Capabilities (checked by lnxnub at init):
        // Bit 1 = AllowKernelModeDebugging -> enables lnxnub to pass earlyprintk=xhvc console=ttyX0!
        eax = (1U << 1);
        ebx = ecx = edx = 0;
        break;

    default:
        if (leaf >= 0x40000006 && leaf <= 0x400000FF) {
            eax = ebx = ecx = edx = 0;
        }
        break;
    }

    vm.LogV("VP%u CPUID leaf=0x%08x sub=0x%x -> %08x:%08x:%08x:%08x",
            vpIndex, leaf, subleaf, eax, ebx, ecx, edx);

    WHV_REGISTER_NAME names[] = {
        WHvX64RegisterRax, WHvX64RegisterRbx, WHvX64RegisterRcx, WHvX64RegisterRdx, WHvX64RegisterRip
    };
    WHV_REGISTER_VALUE vals[5]{};
    vals[0].Reg64 = eax;
    vals[1].Reg64 = ebx;
    vals[2].Reg64 = ecx;
    vals[3].Reg64 = edx;
    vals[4].Reg64 = ctx.VpContext.Rip + ctx.VpContext.InstructionLength;
    WHvSetVirtualProcessorRegisters(vm.partition, vpIndex, names, 5, vals);
}

// ============================================================================
// Per-VP Execution Loop
// ============================================================================

static void InjectGuestException(VmContext& vm, uint32_t vpIndex, uint8_t vector, bool hasErrorCode, uint32_t errorCode) {
    WHV_REGISTER_NAME n = WHvRegisterPendingEvent;
    WHV_REGISTER_VALUE v{};
    v.ExceptionEvent.EventPending = 1;
    v.ExceptionEvent.EventType = WHvX64PendingEventException;
    v.ExceptionEvent.Vector = vector;
    v.ExceptionEvent.DeliverErrorCode = hasErrorCode ? 1 : 0;
    v.ExceptionEvent.ErrorCode = errorCode;
    HRESULT hr = WHvSetVirtualProcessorRegisters(vm.partition, vpIndex, &n, 1, &v);
    if (FAILED(hr)) {
        vm.Log("[vp%u] Failed to inject exception %u: 0x%08X", vpIndex, vector, (unsigned)hr);
    }
}

void VpWorkerLoop(VmContext* vm, uint32_t vpIndex) {
    vm->Log("[vp%u] Started worker thread", vpIndex);

    while (!vm->shutdownRequested.load()) {
        WHV_RUN_VP_EXIT_CONTEXT ctx{};
        if (uint32_t pf = vm->vps[vpIndex]->flushPending.exchange(0)) {
            FlushOwnTlb(*vm, vpIndex, pf >= 2);
            vm->vps[vpIndex]->flushSeq.fetch_add(1);
        }
        HRESULT hr = WHvRunVirtualProcessor(vm->partition, vpIndex, &ctx, sizeof(ctx));
        if (FAILED(hr)) {
            vm->Log("[vp%u] WHvRunVirtualProcessor failed: 0x%08X", vpIndex, (unsigned)hr);
            vm->shutdownRequested.store(true);
            break;
        }

        switch (ctx.ExitReason) {
        case WHvRunVpExitReasonX64MsrAccess: {
            uint32_t msr = ctx.MsrAccess.MsrNumber;
            bool isWrite = ctx.MsrAccess.AccessInfo.IsWrite != 0;
            uint64_t writeVal = (ctx.MsrAccess.Rdx << 32) | (ctx.MsrAccess.Rax & 0xFFFFFFFFULL);
            uint64_t readVal = 0;

            if (!HandleConsoleMsr(*vm, vpIndex, msr, isWrite, writeVal, &readVal)) {
                // Strict mode: Console XHV (im/ImMsr.c) fails the access -> guest #GP(0). RIP is not advanced.
                InjectGuestException(*vm, vpIndex, static_cast<uint8_t>(WHvX64ExceptionTypeGeneralProtectionFault), true, 0);
                break;
            }

            uint64_t nextRip = ctx.VpContext.Rip + (ctx.VpContext.InstructionLength ? ctx.VpContext.InstructionLength : 2);
            if (!isWrite) {
                WHV_REGISTER_NAME names[] = { WHvX64RegisterRax, WHvX64RegisterRdx, WHvX64RegisterRip };
                WHV_REGISTER_VALUE vals[3]{};
                vals[0].Reg64 = readVal & 0xFFFFFFFFULL;
                vals[1].Reg64 = readVal >> 32;
                vals[2].Reg64 = nextRip;
                WHvSetVirtualProcessorRegisters(vm->partition, vpIndex, names, 3, vals);
            } else {
                WHV_REGISTER_NAME n = WHvX64RegisterRip;
                WHV_REGISTER_VALUE v{};
                v.Reg64 = nextRip;
                WHvSetVirtualProcessorRegisters(vm->partition, vpIndex, &n, 1, &v);
            }
            break;
        }

        case WHvRunVpExitReasonHypercall: {
            uint64_t result = DispatchXboxHypercall(*vm, vpIndex,
                                                    ctx.Hypercall.Rcx,
                                                    ctx.Hypercall.Rdx,
                                                    ctx.Hypercall.R8);
            uint64_t nextRip = ctx.VpContext.Rip + (ctx.VpContext.InstructionLength ? ctx.VpContext.InstructionLength : 3);
            WHV_REGISTER_NAME names[] = { WHvX64RegisterRax, WHvX64RegisterRip };
            WHV_REGISTER_VALUE vals[2]{};
            vals[0].Reg64 = result;
            vals[1].Reg64 = nextRip;
            WHvSetVirtualProcessorRegisters(vm->partition, vpIndex, names, 2, vals);
            break;
        }

        case WHvRunVpExitReasonX64Cpuid:
            HandleCpuidExit(*vm, vpIndex, ctx);
            break;

        case WHvRunVpExitReasonException: {
            uint8_t vec = ctx.VpException.ExceptionType;
            const uint8_t* ib = ctx.VpException.InstructionBytes;
            uint8_t ibCount = ctx.VpException.InstructionByteCount;

            // Fetch faulting instruction bytes from guest memory via CR3 if WHP didn't populate InstructionBytes
            uint8_t fetched[4]{};
            uint8_t fetchedLen = 0;
            if (ibCount >= 3) {
                std::memcpy(fetched, ib, std::min<uint8_t>(ibCount, 4));
                fetchedLen = std::min<uint8_t>(ibCount, 4);
            } else {
                WHV_REGISTER_NAME cr3Name = WHvX64RegisterCr3;
                WHV_REGISTER_VALUE cr3Val{};
                uint64_t ripGpa = 0;
                if (SUCCEEDED(WHvGetVirtualProcessorRegisters(vm->partition, vpIndex, &cr3Name, 1, &cr3Val)) &&
                    vm->TranslateGva(cr3Val.Reg64, ctx.VpContext.Rip, &ripGpa)) {
                    if (uint8_t* p = vm->GpaToHost(ripGpa, 3)) {
                        std::memcpy(fetched, p, 3);
                        fetchedLen = 3;
                    }
                }
            }

            // Intel host: guest executed AMD 'vmmcall' (0F 01 D9) -> #UD (vector 6). Emulate Console XHV hypercall!
            if (vec == WHvX64ExceptionTypeInvalidOpcodeFault &&
                fetchedLen >= 3 && fetched[0] == 0x0F && fetched[1] == 0x01 && fetched[2] == 0xD9) {
                WHV_REGISTER_NAME rNames[] = { WHvX64RegisterRcx, WHvX64RegisterRdx, WHvX64RegisterR8 };
                WHV_REGISTER_VALUE rVals[3]{};
                WHvGetVirtualProcessorRegisters(vm->partition, vpIndex, rNames, 3, rVals);

                uint64_t result = DispatchXboxHypercall(*vm, vpIndex, rVals[0].Reg64, rVals[1].Reg64, rVals[2].Reg64);

                WHV_REGISTER_NAME wNames[] = { WHvX64RegisterRax, WHvX64RegisterRip };
                WHV_REGISTER_VALUE wVals[2]{};
                wVals[0].Reg64 = result;
                wVals[1].Reg64 = ctx.VpContext.Rip + 3;
                WHvSetVirtualProcessorRegisters(vm->partition, vpIndex, wNames, 2, wVals);
                break;
            }

            // #GP (vector 13): intercept collided Hyper-V MSRs like 0x40000040 (XV_MSR_UTC_TIME vs NPIEP_CONFIG)
            if (vec == WHvX64ExceptionTypeGeneralProtectionFault &&
                fetchedLen >= 2 && fetched[0] == 0x0F && (fetched[1] == 0x32 || fetched[1] == 0x30)) {
                bool isWrite = (fetched[1] == 0x30);
                WHV_REGISTER_NAME rNames[] = { WHvX64RegisterRax, WHvX64RegisterRcx, WHvX64RegisterRdx };
                WHV_REGISTER_VALUE rVals[3]{};
                WHvGetVirtualProcessorRegisters(vm->partition, vpIndex, rNames, 3, rVals);
                uint32_t msr = static_cast<uint32_t>(rVals[1].Reg64);
                uint64_t wv = (rVals[2].Reg64 << 32) | (rVals[0].Reg64 & 0xFFFFFFFFULL);
                uint64_t rv = 0;
                // Strict mode: an MSR that Console XHV does not know falls through and the real #GP is reflected.
                if ((msr & 0xFFFF0000U) == 0x40000000U &&
                    HandleConsoleMsr(*vm, vpIndex, msr, isWrite, wv, &rv)) {
                    WHV_REGISTER_NAME wNames[] = { WHvX64RegisterRax, WHvX64RegisterRdx, WHvX64RegisterRip };
                    WHV_REGISTER_VALUE wVals[3]{};
                    wVals[0].Reg64 = isWrite ? rVals[0].Reg64 : (rv & 0xFFFFFFFFULL);
                    wVals[1].Reg64 = isWrite ? rVals[2].Reg64 : (rv >> 32);
                    wVals[2].Reg64 = ctx.VpContext.Rip + 2;
                    WHvSetVirtualProcessorRegisters(vm->partition, vpIndex, wNames, 3, wVals);
                    break;
                }
            }

            // Real guest exception: log and reflect back into guest IDT
            vm->Log("[vp%u] Exception vec=%u err=0x%x param=0x%llx RIP=0x%llx bytes=%02x %02x %02x",
                    vpIndex, vec, ctx.VpException.ErrorCode,
                    (unsigned long long)ctx.VpException.ExceptionParameter,
                    (unsigned long long)ctx.VpContext.Rip,
                    fetchedLen > 0 ? fetched[0] : 0, fetchedLen > 1 ? fetched[1] : 0, fetchedLen > 2 ? fetched[2] : 0);

            WHV_REGISTER_NAME pName = WHvRegisterPendingEvent;
            WHV_REGISTER_VALUE pVal{};
            pVal.ExceptionEvent.EventPending = 1;
            pVal.ExceptionEvent.EventType = WHvX64PendingEventException;
            pVal.ExceptionEvent.Vector = vec;
            pVal.ExceptionEvent.DeliverErrorCode = ctx.VpException.ExceptionInfo.ErrorCodeValid;
            pVal.ExceptionEvent.ErrorCode = ctx.VpException.ErrorCode;
            pVal.ExceptionEvent.ExceptionParameter = ctx.VpException.ExceptionParameter;
            WHvSetVirtualProcessorRegisters(vm->partition, vpIndex, &pName, 1, &pVal);
            break;
        }

        case WHvRunVpExitReasonX64IoPortAccess: {
            uint16_t port = ctx.IoPortAccess.PortNumber;
            bool isWrite = ctx.IoPortAccess.AccessInfo.IsWrite != 0;
            if (vm->cfg.strictXci) {
                // Console XHV (dm/svm/SvmExec.c): a non-root partition has no I/O ports; IN/OUT -> #UD.
                vm->Log("[xci] STRICT: VP%u illegal I/O port 0x%04x %s RIP=0x%llx -> injecting #UD",
                        vpIndex, port, isWrite ? "OUT" : "IN", (unsigned long long)ctx.VpContext.Rip);
                InjectGuestException(*vm, vpIndex, static_cast<uint8_t>(WHvX64ExceptionTypeInvalidOpcodeFault), false, 0);
                break;
            }
            // Minimal I/O port stub (non-strict mode only)
            uint64_t nextRip = ctx.VpContext.Rip + (ctx.VpContext.InstructionLength ? ctx.VpContext.InstructionLength : 1);
            if (!isWrite) {
                uint64_t rax = ctx.IoPortAccess.Rax;
                if (port == 0x3FD) rax = (rax & ~0xFFULL) | 0x60ULL; // UART LSR ready
                else rax = (rax & ~0xFFULL) | 0xFFULL;
                WHV_REGISTER_NAME names[] = { WHvX64RegisterRax, WHvX64RegisterRip };
                WHV_REGISTER_VALUE vals[2]{};
                vals[0].Reg64 = rax;
                vals[1].Reg64 = nextRip;
                WHvSetVirtualProcessorRegisters(vm->partition, vpIndex, names, 2, vals);
            } else {
                if (port == 0x3F8) {
                    std::fputc(static_cast<int>(ctx.IoPortAccess.Rax & 0xFF), stdout);
                    std::fflush(stdout);
                }
                WHV_REGISTER_NAME n = WHvX64RegisterRip;
                WHV_REGISTER_VALUE v{};
                v.Reg64 = nextRip;
                WHvSetVirtualProcessorRegisters(vm->partition, vpIndex, &n, 1, &v);
            }
            break;
        }

        case WHvRunVpExitReasonMemoryAccess: {
            uint64_t gpa = ctx.MemoryAccess.Gpa;
            uint8_t accType = ctx.MemoryAccess.AccessInfo.AccessType;
            if (vm->cfg.strictXci && accType == WHvMemoryAccessWrite && vm->XciIsLockedCodePage(gpa)) {
                vm->xciViolationHit = true;
                vm->Log("\r\n========================================================================");
                vm->Log("[XCI VIOLATION] RUNTIME WRITE TO LOCKED KERNEL CODE PAGE DETECTED!");
                vm->Log("  VP   : %u", vpIndex);
                vm->Log("  RIP  : 0x%016llx", (unsigned long long)ctx.VpContext.Rip);
                vm->Log("  GVA  : 0x%016llx", (unsigned long long)ctx.MemoryAccess.Gva);
                vm->Log("  GPA  : 0x%016llx (hardware EPT/NPT locked Read+Execute, NO WRITE)", (unsigned long long)gpa);
                vm->Log("  Action: Killing VM (matches green-signed Console XHV behavior).");
                vm->Log("========================================================================");
            } else {
                vm->unexpectedExit = true;
                vm->Log("[vp%u] UNEXPECTED MemoryAccess exit (unmapped GPA) gpa=0x%llx gva=0x%llx access=%u (0=R,1=W,2=X) RIP=0x%llx",
                        vpIndex,
                        (unsigned long long)gpa,
                        (unsigned long long)ctx.MemoryAccess.Gva,
                        accType,
                        (unsigned long long)ctx.VpContext.Rip);
            }
            vm->shutdownRequested.store(true);
            for (uint32_t j = 0; j < vm->vps.size(); ++j) {
                if (j != vpIndex) WHvCancelRunVirtualProcessor(vm->partition, j, 0);
            }
            break;
        }

        case WHvRunVpExitReasonX64Halt:
            Sleep(1);
            break;

        case WHvRunVpExitReasonCanceled:
            break;

        case WHvRunVpExitReasonUnrecoverableException:
            vm->unexpectedExit = true;
            vm->Log("[vp%u] Triple fault / UnrecoverableException at RIP=0x%llx",
                    vpIndex, (unsigned long long)ctx.VpContext.Rip);
            vm->shutdownRequested.store(true);
            break;

        default:
            vm->unexpectedExit = true;
            vm->Log("[vp%u] Unexpected exit reason=%u RIP=0x%llx",
                    vpIndex, static_cast<unsigned>(ctx.ExitReason), (unsigned long long)ctx.VpContext.Rip);
            vm->shutdownRequested.store(true);
            break;
        }
    }

    vm->Log("[vp%u] Exiting worker thread", vpIndex);
}

// Background timer loop for XV_MSR_VPTIMER_CONTROL1
void TimerWorkerLoop(VmContext* vm) {
    uint64_t lastDump = vm->Now100ns();
    while (!vm->shutdownRequested.load()) {
        uint64_t now = vm->Now100ns();
        for (uint32_t i = 0; i < vm->vps.size(); ++i) {
            auto& vp = vm->vps[i];
            if (!vp->started.load()) continue;

            // Console XHV auto-EOIs ALL high system/IPI/timer/XVIO vectors on Razor:
            //   LOCAL_TIMER_VECTOR (0xEC), XV_XVIO_VECTOR0..3 (0xF0..0xF3), IRQ_WORK (0xF6),
            //   CALL_FUNCTION_SINGLE (0xFB), CALL_FUNCTION (0xFC), RESCHEDULE (0xFD), REBOOT (0xFE)
            // Razor omits ack_APIC_irq() in all of them (#ifndef CONFIG_RAZOR_OS in apic.c & smp.c).
            // Clear any set ISR7 bit immediately so the WHP architectural X2APIC matches Console XHV auto-EOI!
            {
                WHV_REGISTER_NAME isrName = WHvX64RegisterApicIsr7;
                WHV_REGISTER_VALUE isrVal{};
                if (SUCCEEDED(WHvGetVirtualProcessorRegisters(vm->partition, i, &isrName, 1, &isrVal))) {
                    uint32_t isr7 = isrVal.Reg32;
                    while (isr7 != 0) {
                        WHV_REGISTER_NAME eoiName = WHvX64RegisterApicEoi;
                        WHV_REGISTER_VALUE eoiVal{};
                        eoiVal.Reg64 = 0;
                        WHvSetVirtualProcessorRegisters(vm->partition, i, &eoiName, 1, &eoiVal);
                        // Clear highest set bit (one EOI clears the highest-priority ISR bit)
                        unsigned long bit = 0;
                        _BitScanReverse(&bit, isr7);
                        isr7 &= ~(1U << bit);
                    }
                }
            }

            uint64_t dl = vp->vpTimerDeadline100ns;
            if (dl != 0 && now >= dl) {
                uint64_t ctrl = vp->vpTimerControl1;
                uint8_t vec = static_cast<uint8_t>(ctrl & 0xFF);
                bool periodic = ((ctrl >> 9) & 1) != 0;
                if (periodic) {
                    uint32_t count = static_cast<uint32_t>(ctrl >> 32);
                    uint32_t shift = static_cast<uint32_t>((ctrl >> 28) & 0xF);
                    vp->vpTimerDeadline100ns = now + (static_cast<uint64_t>(count) << shift);
                } else {
                    vp->vpTimerDeadline100ns = 0;
                }
                if (vec >= 16) {
                    vm->InjectInterrupt(i, vec);
                }
            }
        }
        if (vm->storRing.active) {
            DrainStorvscRing(*vm);
            DrainXvSockRing(*vm);
            DrainNetRing(*vm);
        }
        if (vm->cfg.verbose && (now - lastDump) >= 40000000ULL) { // every 4s
            lastDump = now;
            for (uint32_t i = 0; i < vm->vps.size(); ++i) {
                if (!vm->vps[i]->started.load()) continue;
                WHV_REGISTER_NAME rn[] = {
                    WHvX64RegisterRip, WHvX64RegisterRflags, WHvX64RegisterApicIsr7,
                    WHvX64RegisterApicLvtTimer, WHvX64RegisterApicInitCount, WHvX64RegisterApicCurrentCount,
                    WHvX64RegisterApicIrr7, WHvRegisterInternalActivityState
                };
                WHV_REGISTER_VALUE rv[_countof(rn)]{};
                if (SUCCEEDED(WHvGetVirtualProcessorRegisters(vm->partition, i, rn, _countof(rn), rv))) {
                    // Extra registers read one at a time: an unsupported one must not hide the rest.
                    auto one = [&](WHV_REGISTER_NAME n) -> long long {
                        WHV_REGISTER_VALUE v{};
                        return SUCCEEDED(WHvGetVirtualProcessorRegisters(vm->partition, i, &n, 1, &v)) ? (long long)v.Reg64 : -1LL;
                    };
                    long long isr[7];
                    for (int k = 0; k < 7; ++k) isr[k] = one(static_cast<WHV_REGISTER_NAME>(WHvX64RegisterApicIsr0 + k));
                    vm->Log("[watch] VP%u RIP=0x%llx RFL=0x%llx ISR7=0x%x IRR7=0x%x LVTT=0x%llx TMICT=0x%llx TMCCT=0x%llx ACT=0x%llx "
                            "TPR=%lld PPR=%lld SVR=0x%llx INTST=%lld ISR0-6=%llx,%llx,%llx,%llx,%llx,%llx,%llx",
                            i, (unsigned long long)rv[0].Reg64, (unsigned long long)rv[1].Reg64,
                            rv[2].Reg32, rv[6].Reg32, (unsigned long long)rv[3].Reg64,
                            (unsigned long long)rv[4].Reg64, (unsigned long long)rv[5].Reg64,
                            (unsigned long long)rv[7].Reg64,
                            one(WHvX64RegisterApicTpr), one(WHvX64RegisterApicPpr),
                            (unsigned long long)one(WHvX64RegisterApicSpurious), one(WHvRegisterInterruptState),
                            isr[0], isr[1], isr[2], isr[3], isr[4], isr[5], isr[6]);
                }
            }
        }
        Sleep(1);
    }
}

// ============================================================================
// Partition & Memory Allocation
// ============================================================================

bool CreateAndMapMemory(VmContext& vm, uint64_t ramGpaBase, uint64_t ramSize) {
    vm.ramGpaBase = ramGpaBase;
    vm.ramSize = ramSize;

    // Allocate RAM backed by anonymous pagefile section so we can create an Alias-1 view if needed
    LARGE_INTEGER li{};
    li.QuadPart = static_cast<LONGLONG>(ramSize);
    vm.ramSection = CreateFileMappingW(INVALID_HANDLE_VALUE, nullptr, PAGE_READWRITE,
                                       li.HighPart, li.LowPart, nullptr);
    if (!vm.ramSection) {
        vm.Log("CreateFileMapping(%llu MB) failed: %lu", (unsigned long long)(ramSize / ONE_MB), GetLastError());
        return false;
    }

    vm.ramHost = static_cast<uint8_t*>(MapViewOfFile(vm.ramSection, FILE_MAP_ALL_ACCESS, 0, 0, ramSize));
    if (!vm.ramHost) {
        vm.Log("MapViewOfFile(%llu MB) failed: %lu", (unsigned long long)(ramSize / ONE_MB), GetLastError());
        return false;
    }

    HRESULT hr = WHvMapGpaRange(vm.partition, vm.ramHost, vm.ramGpaBase, vm.ramSize,
                                WHvMapGpaRangeFlagRead | WHvMapGpaRangeFlagWrite | WHvMapGpaRangeFlagExecute);
    if (FAILED(hr)) {
        vm.Log("WHvMapGpaRange(RAM 0x%llx, %llu MB) failed: 0x%08X",
               (unsigned long long)vm.ramGpaBase, (unsigned long long)(vm.ramSize / ONE_MB), (unsigned)hr);
        return false;
    }

    if (vm.cfg.mapAlias1) {
        vm.alias1Host = static_cast<uint8_t*>(MapViewOfFile(vm.ramSection, FILE_MAP_ALL_ACCESS, 0, 0, ramSize));
        if (!vm.alias1Host) {
            vm.Log("MapViewOfFile(Alias-1) failed: %lu", GetLastError());
            return false;
        }
        hr = WHvMapGpaRange(vm.partition, vm.alias1Host, vm.ramGpaBase + ALIAS1_OFFSET, vm.ramSize,
                            WHvMapGpaRangeFlagRead | WHvMapGpaRangeFlagWrite);
        if (FAILED(hr)) {
            vm.Log("WHvMapGpaRange(Alias-1 0x%llx) failed: 0x%08X",
                   (unsigned long long)(vm.ramGpaBase + ALIAS1_OFFSET), (unsigned)hr);
            return false;
        }
        vm.Log("[mem] Mapped Alias-1 mirror at GPA 0x%llx (%llu MB RW)",
               (unsigned long long)(vm.ramGpaBase + ALIAS1_OFFSET), (unsigned long long)(vm.ramSize / ONE_MB));
    }

    // For VBI mode, map the Console Bit-38 Executable Code Alias at (ramGpaBase | 1ULL<<38) backed by the exact same RAM!
    if (!vm.cfg.vbiPath.empty()) {
        vm.execAliasHost = static_cast<uint8_t*>(MapViewOfFile(vm.ramSection, FILE_MAP_ALL_ACCESS, 0, 0, ramSize));
        if (!vm.execAliasHost) {
            vm.Log("MapViewOfFile(Bit38-Exec) failed: %lu", GetLastError());
            return false;
        }
        uint64_t execBase = vm.ramGpaBase | VmContext::EXEC_ALIAS_BIT;
        hr = WHvMapGpaRange(vm.partition, vm.execAliasHost, execBase, vm.ramSize,
                            WHvMapGpaRangeFlagRead | WHvMapGpaRangeFlagWrite | WHvMapGpaRangeFlagExecute);
        if (FAILED(hr)) {
            vm.Log("WHvMapGpaRange(Bit38-Exec 0x%llx) failed: 0x%08X",
                   (unsigned long long)execBase, (unsigned)hr);
            return false;
        }
        vm.Log("[mem] Mapped Bit-38 Executable Code mirror at GPA 0x%llx (%llu MB RWX)",
               (unsigned long long)execBase, (unsigned long long)(vm.ramSize / ONE_MB));
    }

    // Allocate & map the 128-page Console Overlay Region at XV_OVERLAY_ADDRESS_BASE (0x1FFF80000)
    vm.overlayHost = static_cast<uint8_t*>(VirtualAlloc(nullptr, XV_OVERLAY_REGION_SIZE,
                                                        MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE));
    if (!vm.overlayHost) {
        vm.Log("VirtualAlloc(Overlay) failed: %lu", GetLastError());
        return false;
    }
    hr = WHvMapGpaRange(vm.partition, vm.overlayHost, XV_OVERLAY_ADDRESS_BASE, XV_OVERLAY_REGION_SIZE,
                        WHvMapGpaRangeFlagRead | WHvMapGpaRangeFlagWrite);
    if (FAILED(hr)) {
        vm.Log("WHvMapGpaRange(Overlay 0x%llx) failed: 0x%08X",
               (unsigned long long)XV_OVERLAY_ADDRESS_BASE, (unsigned)hr);
        return false;
    }

    // Allocate & map 4 pages (1 RW MMIO + 3 RO MMIO) for mock drivers/xgpu registers
    const uint64_t xgpuMmioBytes = (VmContext::XGPU_MMIO_PAGES + VmContext::XGPU_ROMMIO_PAGES) * XV_PAGE_SIZE;
    vm.xgpuMmioHost = static_cast<uint8_t*>(VirtualAlloc(nullptr, xgpuMmioBytes,
                                                         MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE));
    if (!vm.xgpuMmioHost) {
        vm.Log("VirtualAlloc(XGPU MMIO) failed: %lu", GetLastError());
        return false;
    }
    // Pre-populate mmERAKMD_VM_INVALIDATE_ENG_ACK (RO page 1, dword 3 -> byte offset 0x1000 + 0x100C = 0x200C) = 0xFFFF
    *reinterpret_cast<uint32_t*>(vm.xgpuMmioHost + XV_PAGE_SIZE + 0x100C) = 0x0000FFFFU;
    hr = WHvMapGpaRange(vm.partition, vm.xgpuMmioHost, VmContext::XGPU_MMIO_GPA, xgpuMmioBytes,
                        WHvMapGpaRangeFlagRead | WHvMapGpaRangeFlagWrite);
    if (FAILED(hr)) {
        vm.Log("WHvMapGpaRange(XGPU MMIO 0x%llx) failed: 0x%08X",
               (unsigned long long)VmContext::XGPU_MMIO_GPA, (unsigned)hr);
        return false;
    }

    vm.Log("[mem] Mapped RAM GPA 0x%llx..0x%llx (%llu MB) + Overlay GPA 0x%llx (%llu KB)",
           (unsigned long long)vm.ramGpaBase, (unsigned long long)(vm.ramGpaBase + vm.ramSize),
           (unsigned long long)(vm.ramSize / ONE_MB),
           (unsigned long long)XV_OVERLAY_ADDRESS_BASE, (unsigned long long)(XV_OVERLAY_REGION_SIZE / 1024));
    return true;
}

bool SetupWhpPartition(VmContext& vm) {
    // Check WHP presence
    WHV_CAPABILITY cap{};
    UINT32 written = 0;
    HRESULT hr = WHvGetCapability(WHvCapabilityCodeHypervisorPresent, &cap, sizeof(cap), &written);
    if (FAILED(hr) || !cap.HypervisorPresent) {
        vm.Log("Windows Hypervisor Platform is not available (hr=0x%08X, present=%d). Enable 'Windows Hypervisor Platform' feature.",
               (unsigned)hr, cap.HypervisorPresent ? 1 : 0);
        return false;
    }

    // Detect Intel vs AMD host CPU
    int cpuInfo[4]{};
    __cpuid(cpuInfo, 0);
    char vendor[13]{};
    std::memcpy(vendor + 0, &cpuInfo[1], 4);
    std::memcpy(vendor + 4, &cpuInfo[3], 4);
    std::memcpy(vendor + 8, &cpuInfo[2], 4);
    vm.isIntelHost = (std::strcmp(vendor, "GenuineIntel") == 0);
    vm.Log("[host] CPU vendor: %s (%s)", vendor,
           vm.isIntelHost ? "Intel VMX: trapping AMD vmmcall via #UD" : "AMD SVM: native vmmcall HypercallExit");

    hr = WHvCreatePartition(&vm.partition);
    if (FAILED(hr)) {
        vm.Log("WHvCreatePartition failed: 0x%08X", (unsigned)hr);
        return false;
    }

    // 1. Processor count
    WHV_PARTITION_PROPERTY prop{};
    prop.ProcessorCount = vm.cfg.vpCount;
    hr = WHvSetPartitionProperty(vm.partition, WHvPartitionPropertyCodeProcessorCount, &prop, sizeof(prop));
    if (FAILED(hr)) { vm.Log("SetProcessorCount failed: 0x%08X", (unsigned)hr); return false; }

    // 2. Hardware X2APIC + 10 MHz Console APIC timer clock
    prop = {};
    prop.LocalApicEmulationMode = WHvX64LocalApicEmulationModeX2Apic;
    hr = WHvSetPartitionProperty(vm.partition, WHvPartitionPropertyCodeLocalApicEmulationMode, &prop, sizeof(prop));
    if (FAILED(hr)) { vm.Log("SetLocalApicEmulationMode(X2APIC) failed: 0x%08X", (unsigned)hr); return false; }

    prop = {};
    prop.InterruptClockFrequency = 10000000ULL; // 10 MHz (Console XHV)
    hr = WHvSetPartitionProperty(vm.partition, WHvPartitionPropertyCodeInterruptClockFrequency, &prop, sizeof(prop));
    if (FAILED(hr)) {
        vm.Log("[warn] SetInterruptClockFrequency(10MHz) failed: 0x%08X (continuing with default)", (unsigned)hr);
    }

    // 3. Extended VM exits: MSRs, Hypercalls, CPUID, and #UD/#GP exceptions
    prop = {};
    prop.ExtendedVmExits.X64MsrExit = 1;
    prop.ExtendedVmExits.HypercallExit = 1;
    prop.ExtendedVmExits.X64CpuidExit = 1;
    prop.ExtendedVmExits.ExceptionExit = 1;
    hr = WHvSetPartitionProperty(vm.partition, WHvPartitionPropertyCodeExtendedVmExits, &prop, sizeof(prop));
    if (FAILED(hr)) { vm.Log("SetExtendedVmExits failed: 0x%08X", (unsigned)hr); return false; }

    // Intercept all unhandled MSRs (every 0x40000xxx console MSR when SyntheticProcessorFeatures == 0)
    prop = {};
    prop.X64MsrExitBitmap.UnhandledMsrs = 1;
    hr = WHvSetPartitionProperty(vm.partition, WHvPartitionPropertyCodeX64MsrExitBitmap, &prop, sizeof(prop));
    if (FAILED(hr)) { vm.Log("SetX64MsrExitBitmap failed: 0x%08X", (unsigned)hr); return false; }

    // Intercept #UD (6, for AMD vmmcall on Intel hosts) and #GP (13, for 0x40000040 NPIEP collision)
    prop = {};
    prop.ExceptionExitBitmap = (1ULL << WHvX64ExceptionTypeInvalidOpcodeFault) |
                               (1ULL << WHvX64ExceptionTypeGeneralProtectionFault);
    hr = WHvSetPartitionProperty(vm.partition, WHvPartitionPropertyCodeExceptionExitBitmap, &prop, sizeof(prop));
    if (FAILED(hr)) { vm.Log("SetExceptionExitBitmap failed: 0x%08X", (unsigned)hr); return false; }

    // Intercept leaf 0x0/0x1/0x7 + Hypervisor range 0x40000000..0x4000000A
    uint32_t cpuidLeaves[] = {
        0x00000000, 0x00000001, 0x00000007,
        0x80000000, 0x80000001, 0x80000002, 0x80000003, 0x80000004,
        0x80000008, 0x8000001E, 0x0000000B, 0x0000001F,
        0x40000000, 0x40000001, 0x40000002, 0x40000003,
        0x40000004, 0x40000005, 0x40000006, 0x40000007,
        0x40000009, 0x4000000A
    };
    hr = WHvSetPartitionProperty(vm.partition, WHvPartitionPropertyCodeCpuidExitList,
                                 cpuidLeaves, sizeof(cpuidLeaves));
    if (FAILED(hr)) { vm.Log("SetCpuidExitList failed: 0x%08X", (unsigned)hr); return false; }

    // Note: SyntheticProcessorFeaturesBanks is intentionally left 0 so Hyper-V does NOT hijack 0x40000xxx MSRs or hypercalls!
    hr = WHvSetupPartition(vm.partition);
    if (FAILED(hr)) {
        vm.Log("WHvSetupPartition failed: 0x%08X", (unsigned)hr);
        return false;
    }

    // Query effective TSC frequency
    prop = {};
    hr = WHvGetPartitionProperty(vm.partition, WHvPartitionPropertyCodeProcessorClockFrequency,
                                 &prop, sizeof(prop), &written);
    vm.tscFrequencyHz = (SUCCEEDED(hr) && prop.ProcessorClockFrequency) ? prop.ProcessorClockFrequency : 3000000000ULL;
    vm.Log("[whp] Partition setup OK (%u VPs, TSC=%llu MHz)",
           vm.cfg.vpCount, (unsigned long long)(vm.tscFrequencyHz / 1000000ULL));

    // Create VPs
    vm.vps.reserve(vm.cfg.vpCount);
    for (uint32_t i = 0; i < vm.cfg.vpCount; ++i) {
        hr = WHvCreateVirtualProcessor(vm.partition, i, 0);
        if (FAILED(hr)) {
            vm.Log("WHvCreateVirtualProcessor(%u) failed: 0x%08X", i, (unsigned)hr);
            return false;
        }
        auto vp = std::make_unique<VpState>();
        vp->vpIndex = i;
        vp->tscAux = i;
        if (i == 0) vp->apicBase |= APIC_BASE_BSP;
        vm.vps.push_back(std::move(vp));
    }

    return true;
}

// ============================================================================
// Loader 1: Unmodified Xbox VBI Loader (--vbi)
// ============================================================================

bool LoadVbiImage(VmContext& vm) {
    std::vector<uint8_t> data;
    if (!ReadEntireFile(vm.cfg.vbiPath, data)) {
        vm.Log("Failed to read VBI file: %s", vm.cfg.vbiPath.c_str());
        return false;
    }
    if (data.size() < sizeof(VbiHeader)) {
        vm.Log("VBI file too small (%zu bytes)", data.size());
        return false;
    }

    const auto* hdr = reinterpret_cast<const VbiHeader*>(data.data());
    if (hdr->Magic != VBI_HEADER_MAGIC) {
        vm.Log("Invalid VBI magic: 0x%08X (expected 0x%08X 'VBI1')", hdr->Magic, VBI_HEADER_MAGIC);
        return false;
    }

    auto getDir = [&](VbiDirectoryType type, uint32_t minSize) -> const uint8_t* {
        if (type >= hdr->DirectoryEntryCount || type >= VbiDirectoryMax) return nullptr;
        const auto& d = hdr->Directory[type];
        if (d.Size < minSize || d.Offset + d.Size > data.size()) return nullptr;
        return data.data() + d.Offset;
    };

    const auto* env = reinterpret_cast<const VbiEnv*>(getDir(VbiDirectoryEnvironment, sizeof(VbiEnv)));
    if (!env) {
        vm.Log("VBI missing VbiDirectoryEnvironment");
        return false;
    }

    uint64_t gpaBase = 0x100000000ULL; // Default 4 GB GameCore base
    uint64_t ramSize = (vm.cfg.memoryMb ? vm.cfg.memoryMb : 2048ULL) * ONE_MB;

    const auto* mem = reinterpret_cast<const VbiMemSizeEntry*>(getDir(VbiDirectoryMemorySize, 24));
    if (mem) {
        if (!mem->ExpandDown && mem->AddressLimit != 0) {
            gpaBase = mem->AddressLimit << XV_PAGE_SHIFT;
        }
        uint64_t minBytes = static_cast<uint64_t>(mem->MinimumSize) << XV_PAGE_SHIFT;
        if (ramSize < minBytes) ramSize = minBytes;
        vm.Log("[vbi] MemSize: min=%llu MB expandDown=%u addrLimitPfn=0x%llx -> gpaBase=0x%llx ram=%llu MB",
               (unsigned long long)(minBytes / ONE_MB), mem->ExpandDown,
               (unsigned long long)mem->AddressLimit, (unsigned long long)gpaBase,
               (unsigned long long)(ramSize / ONE_MB));
    }

    vm.Log("[vbi] Version=%u Flags=0x%08X BasePA=0x%llx ImageSize=0x%X DataOff=0x%X RIP=0x%llx CR3=0x%llx",
           hdr->MinimumVersion, hdr->Flags,
           (unsigned long long)hdr->BasePhysicalAddress, hdr->ImageSize, hdr->DataOffset,
           (unsigned long long)env->Rip, (unsigned long long)env->Cr3);

    if (!CreateAndMapMemory(vm, gpaBase, ramSize)) return false;

    if (hdr->DataOffset + hdr->ImageSize > data.size()) {
        vm.Log("VBI image payload out of range");
        return false;
    }

    uint8_t* dst = vm.GpaToHost(hdr->BasePhysicalAddress, hdr->ImageSize);
    if (!dst) {
        vm.Log("VBI BasePhysicalAddress 0x%llx outside RAM 0x%llx..0x%llx",
               (unsigned long long)hdr->BasePhysicalAddress,
               (unsigned long long)vm.ramGpaBase, (unsigned long long)(vm.ramGpaBase + vm.ramSize));
        return false;
    }
    std::memcpy(dst, data.data() + hdr->DataOffset, hdr->ImageSize);

    // Patch highest free memory descriptor page count (same logic as console xvmm/driver/vbi.c:752-767)
    // so lnxnub gives Linux the full partition RAM instead of only the default 128 MB minimum!
    if (mem && !mem->ExpandDown && mem->BasePagePhysicalAddress != 0) {
        uint8_t* bpPtr = vm.GpaToHost(mem->BasePagePhysicalAddress, 16);
        uint8_t* cntPtr = vm.GpaToHost(mem->BasePagePhysicalAddress + mem->PageCountOffset, 4);
        if (bpPtr && cntPtr) {
            uint32_t descBasePfn = 0;
            uint32_t oldCount = 0;
            std::memcpy(&descBasePfn, bpPtr, 4);
            std::memcpy(&oldCount, cntPtr, 4);
            uint64_t totalPfns = vm.ramSize >> XV_PAGE_SHIFT;
            uint64_t basePfn = vm.ramGpaBase >> XV_PAGE_SHIFT;
            if (descBasePfn >= basePfn && (descBasePfn - basePfn) < totalPfns) {
                uint32_t newCount = static_cast<uint32_t>(totalPfns - (descBasePfn - basePfn));
                std::memcpy(cntPtr, &newCount, 4);
                vm.Log("[vbi] Patched MemDesc@0x%llx: BasePage=0x%x PageCount 0x%x (%u MB) -> 0x%x (%u MB)",
                       (unsigned long long)mem->BasePagePhysicalAddress,
                       descBasePfn, oldCount, (oldCount * 4) / 1024, newCount, (newCount * 4) / 1024);
            }
        }
    }

    // Zero-fill image ranges specified in VbiDirectoryImageRanges
    if (hdr->DirectoryEntryCount > VbiDirectoryImageRanges) {
        const auto& rd = hdr->Directory[VbiDirectoryImageRanges];
        if (rd.Size >= sizeof(VbiImageRangeEntry) && rd.Offset + rd.Size <= data.size()) {
            uint32_t count = rd.Size / sizeof(VbiImageRangeEntry);
            const auto* entries = reinterpret_cast<const VbiImageRangeEntry*>(data.data() + rd.Offset);
            for (uint32_t i = 0; i < count; ++i) {
                if (entries[i].ImageAddress == 0 && entries[i].Size > 0) {
                    if (uint8_t* p = vm.GpaToHost(entries[i].LoadAddress, entries[i].Size)) {
                        std::memset(p, 0, entries[i].Size);
                    }
                }
            }
        }
    }

    // Strict XCI (green-signed Console XHV mode): lock every VbiDirectoryHash code page at ExecutableBaseGpa
    // (Bit-38, e.g. 0x41001c1000) Read+Execute (NO WRITE) in hardware EPT/NPT — matching real Console XHV!
    // Canonical GPAs (0x1001c1000..) remain writable data until lnxnub moves/maps code pages onto canonical
    // GPAs via XVCALL_COPY_CODE_PAGE (which then locks the exact MapGfn destination RO+Exec!).
    if (vm.cfg.strictXci) {
        if (const auto* hashDir = reinterpret_cast<const VbiHashEntry*>(getDir(VbiDirectoryHash, sizeof(VbiHashEntry)))) {
            uint64_t execBasePa = hashDir->ExecutableBaseGpa;
            uint32_t codePages = hashDir->NumberOfCodePages;
            if (codePages > 0) {
                if (!vm.XciSetGpaCodeLock(execBasePa, codePages, true)) {
                    vm.Log("[xci] Failed to lock %u VBI code pages at 0x%llx",
                           codePages, (unsigned long long)execBasePa);
                    return false;
                }
                vm.Log("[xci] STRICT XCI ENABLED: locked %u VBI code pages (%u KB) at ExecutableBaseGpa 0x%llx..0x%llx Read+Execute (NO WRITE)",
                       codePages, codePages * 4,
                       (unsigned long long)execBasePa,
                       (unsigned long long)(execBasePa + static_cast<uint64_t>(codePages) * XV_PAGE_SIZE));
            }
        }
    }

    // Initialize VP0 registers from VbiEnv (matching XclInitializeVp in xcl/fw/xcl/vbi.c)
    // RDX bit 0 = 1 tells lnxnub to pass "earlyprintk=xhvc console=ttyX0 ..." instead of "earlyprintk=none"
    WHV_REGISTER_NAME names[] = {
        WHvX64RegisterRflags, WHvX64RegisterCr0, WHvX64RegisterCr4, WHvX64RegisterEfer,
        WHvX64RegisterCr3, WHvX64RegisterRip, WHvX64RegisterRsp, WHvX64RegisterRcx, WHvX64RegisterRdx,
        WHvX64RegisterGdtr, WHvX64RegisterIdtr,
        WHvX64RegisterCs, WHvX64RegisterDs, WHvX64RegisterEs, WHvX64RegisterFs, WHvX64RegisterGs,
        WHvX64RegisterSs, WHvX64RegisterTr, WHvX64RegisterPat, WHvX64RegisterApicBase, WHvX64RegisterTscAux
    };
    WHV_REGISTER_VALUE vals[_countof(names)]{};

    vals[0].Reg64 = 0x2ULL;
    vals[1].Reg64 = CR0_PG | CR0_WP | CR0_NE | CR0_ET | CR0_MP | CR0_PE;
    vals[2].Reg64 = CR4_OSFXSR | CR4_PAE | CR4_PGE | CR4_MCE | CR4_OSXMMEXCPT | CR4_PSE | CR4_OSXSAVE;
    vals[3].Reg64 = EFER_LME | EFER_LMA | EFER_NXE | EFER_SCE;
    vals[4].Reg64 = env->Cr3;
    vals[5].Reg64 = env->Rip;
    vals[6].Reg64 = env->Rsp;
    vals[7].Reg64 = env->Rcx;
    if ((hdr->Flags & VBI_HEADER_FLAG_LINUX_VM) != 0) {
        // As on the console: RDX = default gateway (high 32 bits) : IPv4 address (low 32 bits), both in
        // network byte order. lnxnub copies them to boot_params alt_mem_k / scratch for Razor's DHCP.
        // Bit 0 (the IP's first byte is odd) also turns on the serial console in lnxnub.
        uint32_t ip = 0, gw = 0;
        std::memcpy(&ip, vm.cfg.guestIp, 4);
        std::memcpy(&gw, vm.cfg.gatewayIp, 4);
        vals[8].Reg64 = (static_cast<uint64_t>(gw) << 32) | ip | 1ULL;
        vm.Log("[net] Linux VM address %u.%u.%u.%u, gateway %u.%u.%u.%u (passed in RDX)",
               vm.cfg.guestIp[0], vm.cfg.guestIp[1], vm.cfg.guestIp[2], vm.cfg.guestIp[3],
               vm.cfg.gatewayIp[0], vm.cfg.gatewayIp[1], vm.cfg.gatewayIp[2], vm.cfg.gatewayIp[3]);
    } else {
        vals[8].Reg64 = 0;
    }

    vals[9].Table.Base = env->GdtDescriptor.Base;
    vals[9].Table.Limit = static_cast<uint16_t>(env->GdtDescriptor.Limit);
    vals[10].Table.Base = env->IdtDescriptor.Base;
    vals[10].Table.Limit = static_cast<uint16_t>(env->IdtDescriptor.Limit);

    // Fix CS/DS/SS/TR descriptors for Intel VMX checks (same fix as Xbox.BackCompat xcl/fw/xcl/vbi.c:183)
    vals[11].Segment = MakeSeg(env->CsDescriptor.Selector, env->CsDescriptor.Base, 0xFFFFFFFF, 0xA09B);
    vals[12].Segment = MakeSeg(env->DsDescriptor.Selector, env->DsDescriptor.Base, 0xFFFFFFFF, 0xC093);
    vals[13].Segment = MakeSeg(env->EsDescriptor.Selector, env->EsDescriptor.Base, 0xFFFFFFFF, 0xC093);
    vals[14].Segment = MakeSeg(env->FsDescriptor.Selector, env->FsDescriptor.Base, 0xFFFFFFFF, 0xC093);
    vals[15].Segment = MakeSeg(env->GsDescriptor.Selector, env->GsDescriptor.Base, 0xFFFFFFFF, 0xC093);
    vals[16].Segment = MakeSeg(env->SsDescriptor.Selector, env->SsDescriptor.Base, 0xFFFFFFFF, 0xC093);
    vals[17].Segment = MakeSeg(env->TrDescriptor.Selector, env->TrDescriptor.Base, env->TrDescriptor.Limit, 0x008B);
    vals[18].Reg64 = XBOX_DEFAULT_PAT;
    vals[19].Reg64 = APIC_BASE_ADDR | APIC_BASE_BSP | APIC_BASE_ENABLE | APIC_BASE_X2APIC;
    vals[20].Reg64 = 0;

    HRESULT hr = WHvSetVirtualProcessorRegisters(vm.partition, 0, names, _countof(names), vals);
    if (FAILED(hr)) {
        vm.Log("WHvSetVirtualProcessorRegisters(VP0 VBI) failed: 0x%08X", (unsigned)hr);
        return false;
    }
    {
        WHV_REGISTER_NAME dn = WHvX64RegisterApicDivide;
        WHV_REGISTER_VALUE dv{};
        dv.Reg64 = 0x3; // APIC_TDR_DIV_16 (Razor skips APIC_TDCR write)
        WHvSetVirtualProcessorRegisters(vm.partition, 0, &dn, 1, &dv);
    }
    return true;
}

// ============================================================================
// Loader 2: Direct Razor Linux ELF64 Loader (--elf vmlinux.bin)
// Replicates the exact lnxnub handoff to Razor's startup_64 (head_64.S:46-127)
// ============================================================================

bool LoadRazorElf(VmContext& vm) {
    std::vector<uint8_t> elf;
    if (!ReadEntireFile(vm.cfg.elfPath, elf)) {
        vm.Log("Failed to read ELF file: %s", vm.cfg.elfPath.c_str());
        return false;
    }
    if (elf.size() < sizeof(Elf64Ehdr)) {
        vm.Log("ELF file too small");
        return false;
    }

    const auto* eh = reinterpret_cast<const Elf64Ehdr*>(elf.data());
    if (eh->e_ident[0] != 0x7F || eh->e_ident[1] != 'E' || eh->e_ident[2] != 'L' || eh->e_ident[3] != 'F') {
        vm.Log("Not a valid ELF64 image");
        return false;
    }

    uint64_t ramSize = (vm.cfg.memoryMb ? vm.cfg.memoryMb : 1024ULL) * ONE_MB;
    if (!CreateAndMapMemory(vm, 0, ramSize)) return false;

    uint64_t kernelPhysBase = 0;
    uint64_t percpuPhysBase = 0;
    uint64_t percpuFileSize = 0;

    const auto* phdrs = reinterpret_cast<const Elf64Phdr*>(elf.data() + eh->e_phoff);
    for (uint16_t i = 0; i < eh->e_phnum; ++i) {
        const auto& ph = phdrs[i];
        if (ph.p_type != ELF_PT_LOAD || ph.p_memsz == 0) continue;

        if (ph.p_vaddr >= LINUX_START_KERNEL_MAP && kernelPhysBase == 0) {
            kernelPhysBase = ph.p_paddr;
        }
        if (ph.p_vaddr == 0 && ph.p_paddr != 0) {
            // .data..percpu segment (vaddr=0, paddr=__per_cpu_load - __START_KERNEL_map)
            percpuPhysBase = ph.p_paddr;
            percpuFileSize = ph.p_filesz;
        }

        uint8_t* dst = vm.GpaToHost(ph.p_paddr, ph.p_memsz);
        if (!dst) {
            vm.Log("ELF PT_LOAD[%u] paddr=0x%llx memsz=0x%llx exceeds RAM (%llu MB)",
                   i, (unsigned long long)ph.p_paddr, (unsigned long long)ph.p_memsz,
                   (unsigned long long)(ramSize / ONE_MB));
            return false;
        }
        if (ph.p_filesz > 0) {
            std::memcpy(dst, elf.data() + ph.p_offset, ph.p_filesz);
        }
        if (ph.p_memsz > ph.p_filesz) {
            std::memset(dst + ph.p_filesz, 0, ph.p_memsz - ph.p_filesz);
        }
        vm.Log("[elf] Loaded PT_LOAD[%u]: VA=0x%llx PA=0x%llx file=0x%llx mem=0x%llx",
               i, (unsigned long long)ph.p_vaddr, (unsigned long long)ph.p_paddr,
               (unsigned long long)ph.p_filesz, (unsigned long long)ph.p_memsz);
        if (vm.cfg.strictXci && (ph.p_flags & 1 /* PF_X */) != 0) {
            // Lock executable kernel code pages (only up to _etext or whole PF_X segment aligned down to 4KB;
            // note Razor's PT_LOAD[0] mixes .text and .rodata, both read-only at runtime!)
            uint64_t codePages = (ph.p_memsz + XV_PAGE_SIZE - 1) >> XV_PAGE_SHIFT;
            if (!vm.XciSetRangeProtection(ph.p_paddr, codePages, true)) {
                vm.Log("[xci] Failed to lock ELF PF_X segment at PA 0x%llx (%llu pages)",
                       (unsigned long long)ph.p_paddr, (unsigned long long)codePages);
                return false;
            }
            vm.Log("[xci] STRICT XCI ENABLED: locked ELF PF_X segment PA 0x%llx (%llu pages / %llu KB) Read+Execute (NO WRITE)",
                   (unsigned long long)ph.p_paddr, (unsigned long long)codePages, (unsigned long long)(codePages * 4));
        }
    }

    if (kernelPhysBase == 0) kernelPhysBase = 0x1000000ULL; // 16 MB default
    uint64_t startup64Va = LINUX_START_KERNEL_MAP + eh->e_entry;
    // Per-CPU template virtual address in kernel direct/high map (Razor expects GS_BASE = initial per-CPU base,
    // where GS_BASE + 0xB000 is gdt_page — see head_64.S:101!)
    uint64_t initialGsBase = (percpuPhysBase != 0)
        ? (LINUX_START_KERNEL_MAP + percpuPhysBase)
        : (LINUX_START_KERNEL_MAP + ELF_PERCPU_BASE_GPA);

    vm.Log("[elf] Entry startup_64 VA=0x%llx (PA=0x%llx), initial GS_BASE=0x%llx",
           (unsigned long long)startup64Va, (unsigned long long)kernelPhysBase,
           (unsigned long long)initialGsBase);

    // Optional initrd
    uint64_t initrdAddr = 0, initrdSize = 0;
    if (!vm.cfg.initrdPath.empty()) {
        std::vector<uint8_t> initrd;
        if (!ReadEntireFile(vm.cfg.initrdPath, initrd)) {
            vm.Log("Failed to read initrd: %s", vm.cfg.initrdPath.c_str());
            return false;
        }
        uint8_t* idst = vm.GpaToHost(ELF_INITRD_BASE_GPA, initrd.size());
        if (!idst) {
            vm.Log("initrd too large for guest RAM");
            return false;
        }
        std::memcpy(idst, initrd.data(), initrd.size());
        initrdAddr = ELF_INITRD_BASE_GPA;
        initrdSize = initrd.size();
        vm.Log("[elf] Loaded initrd (%zu bytes) at GPA 0x%llx", initrd.size(), (unsigned long long)initrdAddr);
    }

    // Build temporary 4-level page tables at ELF_PGT_BASE_GPA (1 MB):
    //   - Identity map 0..4 GB (2 MB large pages)
    //   - Direct map __PAGE_OFFSET_BASE_L4 (0xFFFF888000000000) -> 0..4 GB
    //   - Kernel high map __START_KERNEL_map (0xFFFFFFFF80000000) -> 0..1 GB
    //   - Direct map Overlay region (__PAGE_OFFSET_BASE_L4 + 0x1FFF80000) -> 127..128 GB
    uint64_t pml4Pa = ELF_PGT_BASE_GPA;
    uint64_t pdptLowPa = ELF_PGT_BASE_GPA + 0x1000;
    uint64_t pdptHighPa = ELF_PGT_BASE_GPA + 0x2000;
    uint64_t pd0Pa = ELF_PGT_BASE_GPA + 0x3000; // 0..1 GB (512 * 2MB)
    uint64_t pd1Pa = ELF_PGT_BASE_GPA + 0x4000; // 1..2 GB
    uint64_t pd2Pa = ELF_PGT_BASE_GPA + 0x5000; // 2..3 GB
    uint64_t pd3Pa = ELF_PGT_BASE_GPA + 0x6000; // 3..4 GB
    uint64_t pdOverlayPa = ELF_PGT_BASE_GPA + 0x7000; // 127..128 GB (for XV_OVERLAY_ADDRESS_BASE)

    auto* pml4 = reinterpret_cast<uint64_t*>(vm.GpaToHost(pml4Pa, 0x1000));
    auto* pdptLow = reinterpret_cast<uint64_t*>(vm.GpaToHost(pdptLowPa, 0x1000));
    auto* pdptHigh = reinterpret_cast<uint64_t*>(vm.GpaToHost(pdptHighPa, 0x1000));
    auto* pd0 = reinterpret_cast<uint64_t*>(vm.GpaToHost(pd0Pa, 0x1000));
    auto* pd1 = reinterpret_cast<uint64_t*>(vm.GpaToHost(pd1Pa, 0x1000));
    auto* pd2 = reinterpret_cast<uint64_t*>(vm.GpaToHost(pd2Pa, 0x1000));
    auto* pd3 = reinterpret_cast<uint64_t*>(vm.GpaToHost(pd3Pa, 0x1000));
    auto* pdOv = reinterpret_cast<uint64_t*>(vm.GpaToHost(pdOverlayPa, 0x1000));

    constexpr uint64_t PTE_P = 1ULL << 0;
    constexpr uint64_t PTE_W = 1ULL << 1;
    constexpr uint64_t PTE_PS = 1ULL << 7;

    // PML4[0] = identity map, PML4[273] = 0xFFFF8880_00000000 (__PAGE_OFFSET_BASE_L4), PML4[511] = __START_KERNEL_map
    uint64_t l4DirectIdx = (LINUX_PAGE_OFFSET_L4 >> 39) & 0x1FF; // 273
    uint64_t l4KernelIdx = (LINUX_START_KERNEL_MAP >> 39) & 0x1FF; // 511
    uint64_t l3KernelIdx = (LINUX_START_KERNEL_MAP >> 30) & 0x1FF; // 510

    pml4[0] = pdptLowPa | PTE_P | PTE_W;
    pml4[l4DirectIdx] = pdptLowPa | PTE_P | PTE_W;
    pml4[l4KernelIdx] = pdptHighPa | PTE_P | PTE_W;

    pdptLow[0] = pd0Pa | PTE_P | PTE_W;
    pdptLow[1] = pd1Pa | PTE_P | PTE_W;
    pdptLow[2] = pd2Pa | PTE_P | PTE_W;
    pdptLow[3] = pd3Pa | PTE_P | PTE_W;
    pdptLow[127] = pdOverlayPa | PTE_P | PTE_W; // Covers 0x1FC0000000..0x2000000000

    pdptHigh[l3KernelIdx] = pd0Pa | PTE_P | PTE_W;

    for (uint64_t i = 0; i < 512; ++i) {
        pd0[i] = (0ULL * ONE_GB + (i << 21)) | PTE_P | PTE_W | PTE_PS;
        pd1[i] = (1ULL * ONE_GB + (i << 21)) | PTE_P | PTE_W | PTE_PS;
        pd2[i] = (2ULL * ONE_GB + (i << 21)) | PTE_P | PTE_W | PTE_PS;
        pd3[i] = (3ULL * ONE_GB + (i << 21)) | PTE_P | PTE_W | PTE_PS;
        pdOv[i] = (127ULL * ONE_GB + (i << 21)) | PTE_P | PTE_W | PTE_PS;
    }

    // Populate kernel command line at ELF_CMDLINE_GPA
    uint8_t* cmdDst = vm.GpaToHost(ELF_CMDLINE_GPA, 4096);
    std::memset(cmdDst, 0, 4096);
    std::strncpy(reinterpret_cast<char*>(cmdDst), vm.cfg.cmdline.c_str(), 2047);

    // Populate Linux boot_params at ELF_BOOT_PARAMS_GPA
    auto* bp = reinterpret_cast<LinuxBootParams*>(vm.GpaToHost(ELF_BOOT_PARAMS_GPA, sizeof(LinuxBootParams)));
    std::memset(bp, 0, sizeof(*bp));
    bp->hdr.header = 0x53726448; // "HdrS"
    bp->hdr.version = 0x020F;
    bp->hdr.type_of_loader = 0xFF;
    bp->hdr.loadflags = 0x01; // LOADED_HIGH
    bp->hdr.cmd_line_ptr = static_cast<uint32_t>(ELF_CMDLINE_GPA & 0xFFFFFFFFULL);
    bp->ext_cmd_line_ptr = static_cast<uint32_t>(ELF_CMDLINE_GPA >> 32);
    bp->hdr.cmdline_size = 2048;
    bp->hdr.ramdisk_image = static_cast<uint32_t>(initrdAddr & 0xFFFFFFFFULL);
    bp->ext_ramdisk_image = static_cast<uint32_t>(initrdAddr >> 32);
    bp->hdr.ramdisk_size = static_cast<uint32_t>(initrdSize & 0xFFFFFFFFULL);
    bp->ext_ramdisk_size = static_cast<uint32_t>(initrdSize >> 32);

    // E820 map for Razor:
    //   - Reserve < 1 MB (Razor skips init_memory_mapping(0, ISA_END_ADDRESS) in arch/x86/mm/init.c:740).
    //   - Advertise overlay region (0x1FFFF80000..0x2000000000) as LINUX_E820_RAM (1) so
    //     e820__end_of_ram_pfn() covers 0x2000000000 and init_mem_mapping() maps it into swapper_pg_dir,
    //     while early_reserve_memory() (setup.c:756) calls memblock_reserve() so it is never allocated!
    bp->e820_entries = 3;
    bp->e820_table[0] = { 0x00000000ULL, 0x00100000ULL, LINUX_E820_RESERVED };
    bp->e820_table[1] = { 0x00100000ULL, ramSize - 0x00100000ULL, LINUX_E820_RAM };
    bp->e820_table[2] = { XV_OVERLAY_ADDRESS_BASE, XV_OVERLAY_REGION_SIZE, LINUX_E820_RAM };

    // Build bootstrap GDT at ELF_GDT_GPA (matching Linux GDT offsets: 0x10 = 64-bit code, 0x18 = data)
    auto* gdt = reinterpret_cast<uint64_t*>(vm.GpaToHost(ELF_GDT_GPA, 4096));
    gdt[0] = 0x0000000000000000ULL;
    gdt[1] = 0x00CF9B000000FFFFULL; // 0x08: 32-bit code
    gdt[2] = 0x00AF9B000000FFFFULL; // 0x10: 64-bit kernel code (__KERNEL_CS)
    gdt[3] = 0x00CF93000000FFFFULL; // 0x18: 64-bit kernel data (__KERNEL_DS)
    gdt[8] = 0x00008B00A0000067ULL; // 0x40: 64-bit TSS low
    gdt[9] = 0x0000000000000000ULL; // 0x48: 64-bit TSS high

    // Initialize VP0 registers for Razor startup_64 (head_64.S:46-127):
    //   RCX = boot_params PA (passed to copy_bootdata(__va(bp)))
    //   RDX = kernel physical base (0x1000000)
    //   RIP = startup_64 virtual address (0xFFFFFFFF81000000)
    //   GS.Base = initialGsBase (so initial_gs + 0xb000 == init_per_cpu__gdt_page)
    WHV_REGISTER_NAME names[] = {
        WHvX64RegisterRflags, WHvX64RegisterCr0, WHvX64RegisterCr4, WHvX64RegisterEfer,
        WHvX64RegisterCr3, WHvX64RegisterRip, WHvX64RegisterRsp,
        WHvX64RegisterRcx, WHvX64RegisterRdx,
        WHvX64RegisterGdtr, WHvX64RegisterIdtr,
        WHvX64RegisterCs, WHvX64RegisterDs, WHvX64RegisterEs, WHvX64RegisterFs, WHvX64RegisterGs,
        WHvX64RegisterSs, WHvX64RegisterTr, WHvX64RegisterPat, WHvX64RegisterApicBase, WHvX64RegisterTscAux
    };
    WHV_REGISTER_VALUE vals[_countof(names)]{};

    vals[0].Reg64 = 0x2ULL;
    vals[1].Reg64 = CR0_PG | CR0_WP | CR0_NE | CR0_ET | CR0_MP | CR0_PE;
    vals[2].Reg64 = CR4_OSFXSR | CR4_PAE | CR4_PGE | CR4_MCE | CR4_OSXMMEXCPT | CR4_PSE | CR4_OSXSAVE;
    vals[3].Reg64 = EFER_LME | EFER_LMA | EFER_NXE | EFER_SCE;
    vals[4].Reg64 = pml4Pa;
    vals[5].Reg64 = startup64Va;
    vals[6].Reg64 = LINUX_START_KERNEL_MAP + 0x00080000ULL; // temp bootstrap stack
    vals[7].Reg64 = ELF_BOOT_PARAMS_GPA; // RCX = boot_params PA
    vals[8].Reg64 = kernelPhysBase;      // RDX = kernel physical base

    vals[9].Table.Base = LINUX_PAGE_OFFSET_L4 + ELF_GDT_GPA;
    vals[9].Table.Limit = 0x7F;
    vals[10].Table.Base = 0;
    vals[10].Table.Limit = 0;

    vals[11].Segment = MakeSeg(0x10, 0, 0xFFFFFFFF, 0xA09B); // __KERNEL_CS
    vals[12].Segment = MakeSeg(0x18, 0, 0xFFFFFFFF, 0xC093);
    vals[13].Segment = MakeSeg(0x18, 0, 0xFFFFFFFF, 0xC093);
    vals[14].Segment = MakeSeg(0, 0, 0xFFFFFFFF, 0xC093);
    vals[15].Segment = MakeSeg(0, initialGsBase, 0xFFFFFFFF, 0xC093); // MSR_GS_BASE
    vals[16].Segment = MakeSeg(0x18, 0, 0xFFFFFFFF, 0xC093);
    vals[17].Segment = MakeSeg(0x40, LINUX_PAGE_OFFSET_L4 + ELF_TSS_GPA, 0x67, 0x008B);
    vals[18].Reg64 = XBOX_DEFAULT_PAT;
    vals[19].Reg64 = APIC_BASE_ADDR | APIC_BASE_BSP | APIC_BASE_ENABLE | APIC_BASE_X2APIC;
    vals[20].Reg64 = 0;

    HRESULT hr = WHvSetVirtualProcessorRegisters(vm.partition, 0, names, _countof(names), vals);
    if (FAILED(hr)) {
        vm.Log("WHvSetVirtualProcessorRegisters(VP0 ELF) failed: 0x%08X", (unsigned)hr);
        return false;
    }

    (void)percpuFileSize;
    return true;
}

void PrintUsage() {
    std::fprintf(stderr,
        "xvhv - Xbox console hypervisor (Console XHV) stand-in for Razor Linux on Windows 11 (WHP)\n"
        "\n"
        "Usage:\n"
        "  xvhv.exe --vbi <file.vbi> [--disk <file>] [options]\n"
        "  xvhv.exe --elf <vmlinux.bin> [--initrd <file>] [--cmdline \"...\"] [--disk <file>] [options]\n"
        "\n"
        "Options:\n"
        "  --vbi <file>          Boot an unmodified console VBI (lnxnub + Razor kernel)\n"
        "  --elf <file>          Boot a Razor vmlinux.bin directly (xvhv builds boot_params, page tables)\n"
        "  --initrd <file>       initramfs for --elf\n"
        "  --cmdline \"<text>\"    Kernel command line for --elf (for --vbi it is built into lnxnub)\n"
        "  --disk <file>         Guest disk (sda): a raw image (read-write), or an unencrypted XVD without\n"
        "                        data integrity (read-only; guest writes stay in memory and are lost at exit)\n"
        "  --xvd-overlay <file>  Pages preloaded into the XVD's in-memory copy: { u64 page, 4096 bytes }...\n"
        "  --cpus <N>            Virtual processors (default 6; Razor needs 6 or more for XVIO on VP 5)\n"
        "  --mem <MB>            Guest RAM (default 2048 for --vbi, 1024 for --elf)\n"
        "  --guest-ip <a.b.c.d>  IPv4 address passed to the VM (default 11.0.2.15; first number must be odd)\n"
        "  --gateway <a.b.c.d>   Gateway passed to the VM and stand-in host address (default 11.0.2.2)\n"
        "  --strict-xci          Green-signed console rules: read-only code pages, no writable-code requests,\n"
        "                        #UD on I/O ports, #GP on unknown synthetic and hidden AMD MSRs\n"
        "  --pause-kdb           Stop at the first kdb prompt instead of sending 'go'\n"
        "  --no-xgpu-init        Do not answer the GPU driver's start-up message\n"
        "  --alias1              Map the Alias-1 (unencrypted) RAM mirror at GPA + 128 GB\n"
        "  --verbose             Log MSR, hypercall, CPUID and XVIO activity\n"
        "\n"
        "Keys: Ctrl+] ends the VM. Exit codes: 0 = guest shut down, 42 = code-integrity violation,\n"
        "      43 = guest crash (triple fault, unmapped memory, unknown exit).\n"
        "See the comment at the top of xvhv.cpp for what xvhv simulates and what it does not.\n");
}

} // namespace

int main(int argc, char** argv) {
    VmContext vm;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--vbi" && i + 1 < argc) vm.cfg.vbiPath = argv[++i];
        else if (a == "--elf" && i + 1 < argc) vm.cfg.elfPath = argv[++i];
        else if (a == "--initrd" && i + 1 < argc) vm.cfg.initrdPath = argv[++i];
        else if (a == "--disk" && i + 1 < argc) vm.cfg.diskPath = argv[++i];
        else if (a == "--xvd-overlay" && i + 1 < argc) vm.cfg.xvdOverlayPath = argv[++i];
        else if ((a == "--guest-ip" || a == "--gateway") && i + 1 < argc) {
            unsigned b[4];
            const char* s = argv[++i];
            if (std::sscanf(s, "%u.%u.%u.%u", &b[0], &b[1], &b[2], &b[3]) != 4 || b[0] > 255 || b[1] > 255 || b[2] > 255 || b[3] > 255) {
                std::fprintf(stderr, "%s needs an IPv4 address like 11.0.2.15\n", a.c_str());
                return 1;
            }
            uint8_t* dst = (a == "--guest-ip") ? vm.cfg.guestIp : vm.cfg.gatewayIp;
            for (int k = 0; k < 4; ++k) dst[k] = static_cast<uint8_t>(b[k]);
        }
        else if (a == "--cmdline" && i + 1 < argc) vm.cfg.cmdline = argv[++i];
        else if (a == "--cpus" && i + 1 < argc) vm.cfg.vpCount = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        else if (a == "--mem" && i + 1 < argc) vm.cfg.memoryMb = std::strtoull(argv[++i], nullptr, 10);
        else if (a == "--alias1") vm.cfg.mapAlias1 = true;
        else if (a == "--strict-xci") vm.cfg.strictXci = true;
        else if (a == "--pause-kdb") vm.cfg.pauseKdb = true;
        else if (a == "--no-xgpu-init") vm.cfg.noXgpuInit = true;
        else if (a == "--verbose" || a == "-v") vm.cfg.verbose = true;
        else if (a == "--help" || a == "-h" || a == "-?") { PrintUsage(); return 0; }
        else {
            std::fprintf(stderr, "Unknown option: %s\n", a.c_str());
            PrintUsage();
            return 1;
        }
    }

    if (vm.cfg.vbiPath.empty() == vm.cfg.elfPath.empty()) {
        std::fprintf(stderr, "Specify exactly one of --vbi or --elf.\n\n");
        PrintUsage();
        return 1;
    }

    std::memcpy(kHostIp, vm.cfg.gatewayIp, 4);
    if ((vm.cfg.guestIp[0] & 1) == 0) {
        std::fprintf(stderr, "--guest-ip: the first number must be odd (its low bit also turns on the console in lnxnub).\n");
        return 1;
    }

    if (vm.cfg.vpCount < 1 || vm.cfg.vpCount > XV_MAX_SMT_VPS_PER_VM) {
        std::fprintf(stderr, "--cpus must be between 1 and %u.\n", XV_MAX_SMT_VPS_PER_VM);
        return 1;
    }

    if (!vm.cfg.diskPath.empty()) {
        bool looksXvd = false;
        {
            HANDLE probe = CreateFileA(vm.cfg.diskPath.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE,
                                       nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
            if (probe != INVALID_HANDLE_VALUE) {
                char magic[8]{};
                looksXvd = FileReadAt(probe, 0x200, magic, 8) && std::memcmp(magic, "msft-xvd", 8) == 0;
                CloseHandle(probe);
            }
        }
        vm.diskHandle = looksXvd ? INVALID_HANDLE_VALUE : CreateFileA(vm.cfg.diskPath.c_str(), GENERIC_READ | GENERIC_WRITE,
                                    FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING,
                                    FILE_ATTRIBUTE_NORMAL, nullptr);
        bool diskReadOnly = false;
        if (vm.diskHandle == INVALID_HANDLE_VALUE) {
            vm.diskHandle = CreateFileA(vm.cfg.diskPath.c_str(), GENERIC_READ,
                                        FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING,
                                        FILE_ATTRIBUTE_NORMAL, nullptr);
            diskReadOnly = (vm.diskHandle != INVALID_HANDLE_VALUE);
        }
        if (vm.diskHandle == INVALID_HANDLE_VALUE) {
            vm.Log("Failed to open --disk %s (err=%lu)", vm.cfg.diskPath.c_str(), GetLastError());
            return 1;
        }
        if (!XvdOpen(vm)) return 1;
        LARGE_INTEGER sz{};
        if (vm.diskIsXvd) {
            vm.Log("[disk] Attached XVD %s (%llu MB drive) as XVIO storvsc LUN 0",
                   vm.cfg.diskPath.c_str(), (unsigned long long)(vm.diskSizeBytes / ONE_MB));
        } else if (GetFileSizeEx(vm.diskHandle, &sz)) {
            vm.diskSizeBytes = static_cast<uint64_t>(sz.QuadPart);
            vm.Log("[disk] Attached %s (%llu MB%s) as XVIO storvsc LUN 0",
                   vm.cfg.diskPath.c_str(), (unsigned long long)(vm.diskSizeBytes / ONE_MB),
                   diskReadOnly ? ", read-only" : "");
        }
    }

    LARGE_INTEGER freq{}, now{};
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&now);
    vm.qpcFreq = static_cast<uint64_t>(freq.QuadPart);
    vm.startQpc = static_cast<uint64_t>(now.QuadPart);

    if (!SetupWhpPartition(vm)) return 2;

    bool loaded = !vm.cfg.vbiPath.empty() ? LoadVbiImage(vm) : LoadRazorElf(vm);
    if (!loaded) {
        WHvDeletePartition(vm.partition);
        return 3;
    }

    vm.Log("[vm] Starting VP0... (Ctrl+] to exit host VM, or 'reboot -f' inside guest)");
    ConsoleModeGuard consoleGuard;
    consoleGuard.Enable();
    vm.timerThread = std::thread(TimerWorkerLoop, &vm);
    vm.stdinThread = std::thread(StdinReaderLoop, &vm);
    vm.vps[0]->started.store(true);
    vm.vps[0]->worker = std::thread(VpWorkerLoop, &vm, 0);

    // Wait for VP0 to exit
    if (vm.vps[0]->worker.joinable()) vm.vps[0]->worker.join();
    vm.shutdownRequested.store(true);

    for (uint32_t i = 1; i < vm.vps.size(); ++i) {
        WHvCancelRunVirtualProcessor(vm.partition, i, 0);
        if (vm.vps[i]->worker.joinable()) vm.vps[i]->worker.join();
    }
    if (vm.timerThread.joinable()) vm.timerThread.join();
    if (vm.stdinThread.joinable()) vm.stdinThread.detach();

    // Cleanup
    for (uint32_t i = 0; i < vm.vps.size(); ++i) {
        WHvDeleteVirtualProcessor(vm.partition, i);
    }
    WHvDeletePartition(vm.partition);
    if (vm.diskHandle != INVALID_HANDLE_VALUE) CloseHandle(vm.diskHandle);
    if (vm.overlayHost) VirtualFree(vm.overlayHost, 0, MEM_RELEASE);
    if (vm.alias1Host) UnmapViewOfFile(vm.alias1Host);
    if (vm.ramHost) UnmapViewOfFile(vm.ramHost);
    if (vm.ramSection) CloseHandle(vm.ramSection);

    if (vm.cfg.strictXci) {
        vm.Log("[xci] Summary: locked=%llu active_ro_code_pages=%zu copy_code=%llu unmap_code=%llu make_writable_rejected=%llu violation=%s",
               (unsigned long long)vm.xciLockCount,
               vm.xciCodePages.size(),
               (unsigned long long)vm.xciCopyCount,
               (unsigned long long)vm.xciUnmapCount,
               (unsigned long long)vm.xciMakeWritableRejected,
               vm.xciViolationHit ? "YES (FAILED)" : "NONE (PASSED)");
    }
    vm.Log("[vm] Cleanly terminated.");
    return vm.xciViolationHit ? 42 : (vm.unexpectedExit ? 43 : 0);
}
