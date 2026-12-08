#pragma once

#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable: 4201) // nameless struct/union
#endif

#include <cstdint>
#include <cstring>

// ============================================================================
// Legacy Console XHV ABI Constants (from Razor-5.15 & xbox/lnm/hv/hvx)
// ============================================================================

constexpr uint64_t XV_PAGE_SIZE = 4096;
constexpr uint64_t XV_PAGE_SHIFT = 12;

// Console Overlay Region: 128 pages ending at 128 GB (0x20_0000_0000)
constexpr uint64_t XV_OVERLAY_ADDRESS_TOP = 0x0000002000000000ULL;
constexpr uint64_t XV_OVERLAY_REGION_PAGES = 128ULL;
constexpr uint64_t XV_OVERLAY_REGION_SIZE = XV_OVERLAY_REGION_PAGES * XV_PAGE_SIZE;
constexpr uint64_t XV_OVERLAY_ADDRESS_BASE = XV_OVERLAY_ADDRESS_TOP - XV_OVERLAY_REGION_SIZE;

constexpr uint32_t XV_MAX_LEGACY_VPS_PER_VM = 8;
constexpr uint32_t XV_MAX_SMT_VPS_PER_VM = 16;
constexpr uint32_t XV_MAX_PARTITIONS = 4;
constexpr uint32_t XV_OVERLAY_SMT_VPS_BIAS = XV_MAX_PARTITIONS + 1;

constexpr uint32_t XVMM_PARTITION_ALL = 0;
constexpr uint32_t XVMM_PARTITION_HOST = 1;
constexpr uint32_t XVMM_PARTITION_SRA = 2;
constexpr uint32_t XVMM_PARTITION_ERA = 3;

// Legacy Console XHV MSRs
constexpr uint32_t XV_MSR_GUEST_OS_ID = 0x40000000;
constexpr uint32_t XV_MSR_HYPERCALL = 0x40000001;
constexpr uint32_t XV_MSR_VP_INDEX = 0x40000002;
constexpr uint32_t XV_MSR_RESET = 0x40000003;
constexpr uint32_t XV_MSR_TBFLUSH = 0x40000007;
constexpr uint32_t XV_MSR_DEBUG_OUTPUT = 0x4000000A;
constexpr uint32_t XV_MSR_FLUSH_TB_THRESHOLD = 0x4000000B;
constexpr uint32_t XV_MSR_VP_COUNT = 0x40000013;
constexpr uint32_t XV_MSR_WBINVD = 0x40000014;
constexpr uint32_t XV_MSR_FLUSHWB = 0x40000015;
constexpr uint32_t XV_MSR_FLUSHTB_CURRENT = 0x40000016;
constexpr uint32_t XV_MSR_TBFLUSH_ALL = 0x4000001A;
constexpr uint32_t XV_MSR_XONLY = 0x40000123; // HV_X64_MSR_XONLY (0x10=OFF, 0x11=ON)
constexpr uint32_t XV_MSR_TIME_REF_COUNT = 0x40000020;
constexpr uint32_t XV_MSR_REFERENCE_TSC = 0x40000021;
constexpr uint32_t XV_MSR_TSC_FREQUENCY = 0x40000022;
constexpr uint32_t XV_MSR_APIC_FREQUENCY = 0x40000023;
constexpr uint32_t XV_MSR_UTC_TIME = 0x40000040;
constexpr uint32_t XV_MSR_POWER_STATE = 0x40000041;
constexpr uint32_t XV_MSR_CAPABILITY_RESCAN = 0x40000042;
constexpr uint32_t XV_MSR_BOOT_ID = 0x40000043;
constexpr uint32_t XV_MSR_VP_YIELD = 0x40000044;
constexpr uint32_t XV_MSR_UTC_FIELDS = 0x40000045;
constexpr uint32_t XV_MSR_UTC_TIME_GCPC = 0x40000060;
constexpr uint32_t XV_MSR_EOI = 0x40000070;
constexpr uint32_t XV_MSR_ICR = 0x40000071;
constexpr uint32_t XV_MSR_TPR = 0x40000072;
constexpr uint32_t XV_MSR_VP_ASSIST_PAGE = 0x40000073;
constexpr uint32_t XV_MSR_STARTUP_AP = 0x40000074;
constexpr uint32_t XV_MSR_SCONTROL = 0x40000080;
constexpr uint32_t XV_MSR_SVERSION = 0x40000081;
constexpr uint32_t XV_MSR_SIEFP = 0x40000082;
constexpr uint32_t XV_MSR_SIMP = 0x40000083;
constexpr uint32_t XV_MSR_EOM = 0x40000084;
constexpr uint32_t XV_MSR_SINT0 = 0x40000090;
constexpr uint32_t XV_MSR_SINT15 = 0x4000009F;
constexpr uint32_t XV_MSR_VMTIMER_CONTROL0 = 0x400000B8;
constexpr uint32_t XV_MSR_VMTIMER_CONTROL1 = 0x400000B9;
constexpr uint32_t XV_MSR_VPTIMER_CONTROL0 = 0x400000BA;
constexpr uint32_t XV_MSR_VPTIMER_CONTROL1 = 0x400000BB;
constexpr uint32_t XV_MSR_SYNTH_DEBUG_CONTROL = 0x400000F1;
constexpr uint32_t XV_MSR_SYNTH_DEBUG_STATUS = 0x400000F2;
constexpr uint32_t XV_MSR_SYNTH_DEBUG_SEND_BUFFER = 0x400000F3;
constexpr uint32_t XV_MSR_SYNTH_DEBUG_RECEIVE_BUFFER = 0x400000F4;
constexpr uint32_t XV_MSR_SYNTH_DEBUG_PENDING_BUFFER = 0x400000F5;
constexpr uint32_t XV_MSR_SYNTH_DEBUG_TRANSITION = 0x400000F6;
constexpr uint32_t XV_MSR_CRASH_P0 = 0x40000100;
constexpr uint32_t XV_MSR_CRASH_P4 = 0x40000104;
constexpr uint32_t XV_MSR_CRASH_CTL = 0x40000105;
constexpr uint32_t XV_MSR_LNXNUB_MARKER = 0x40000122;
constexpr uint32_t XV_MSR_KCFG_DONE = 0x40000018;
constexpr uint32_t XV_MSR_OS_FLAVOR = 0x40000012;

// Legacy Console XHV Hypercall Codes
constexpr uint16_t XVCALL_FLUSH_VA_LIST = 0x0003;
constexpr uint16_t XVCALL_READ_CODE_BYTES = 0x000D;
constexpr uint16_t XVCALL_CREATE_PORT = 0x0015;
constexpr uint16_t XVCALL_DELETE_PORT = 0x0016;
constexpr uint16_t XVCALL_CONNECT_PORT = 0x0017;
constexpr uint16_t XVCALL_DISCONNECT_PORT = 0x0018;
constexpr uint16_t XVCALL_POST_MESSAGE = 0x0019;
constexpr uint16_t XVCALL_SIGNAL_EVENT = 0x001A;
constexpr uint16_t XVCALL_GET_PARTITION_ID = 0x0028;
constexpr uint16_t XVCALL_VERIFY_SIGNATURE_PAGE = 0x0029;
constexpr uint16_t XVCALL_VERIFY_AND_MAP_CODE_PAGE = 0x002A;
constexpr uint16_t XVCALL_UNMAP_CODE_PAGE = 0x002B;
constexpr uint16_t XVCALL_COPY_CODE_PAGE = 0x002C;
constexpr uint16_t XVCALL_MAKE_CODE_PAGE_WRITEABLE = 0x002D;
constexpr uint16_t XVCALL_MAKE_DATA_PAGE_READ_ONLY = 0x0032;
constexpr uint16_t XVCALL_LOCK_VP_REGISTERS = 0x0033;
constexpr uint16_t XVCALL_MAKE_DATA_PAGE_WRITEABLE = 0x0034;

// Hypercall status codes
constexpr uint16_t XV_STATUS_SUCCESS = 0x0000;
constexpr uint16_t XV_STATUS_INVALID_HYPERCALL_CODE = 0x0002;
constexpr uint16_t XV_STATUS_INVALID_HYPERCALL_INPUT = 0x0003;
constexpr uint16_t XV_STATUS_INVALID_PARAMETER = 0x0005;

// ============================================================================
// VBI Format Structures (from Xbox.BackCompat /deps/razzle/guest/native/inc/vbi.h)
// ============================================================================

constexpr uint32_t VBI_HEADER_MAGIC = 0x56424931; // 'VBI1'
constexpr uint32_t VBI_HEADER_FLAG_CPU_COUNT_MASK = 0x0000001F;
constexpr uint32_t VBI_HEADER_FLAG_LINUX_VM = 0x00000400;

enum VbiDirectoryType : uint32_t {
    VbiDirectoryEnvironment = 0,
    VbiDirectoryLoaderBlock = 1,
    VbiDirectoryHostDebug = 2,
    VbiDirectoryImageRanges = 3,
    VbiDirectoryDebugInfo = 4,
    VbiDirectoryDevkitIni = 5,
    VbiDirectoryHash = 6,
    VbiDirectoryPhysicalReloc = 7,
    VbiDirectoryMemorySize = 8,
    VbiDirectoryGsCookies = 9,
    VbiDirectoryAslr = 10,
    VbiDirectoryMemExt = 11,
    VbiDirectoryBootEntropy = 12,
    VbiDirectoryDynamicThunks = 13,
    VbiDirectoryAuxiliaryTitleMemory = 14,
    VbiDirectoryLoadOptions = 15,
    VbiDirectoryTransferThunks = 16,
    VbiDirectoryMax = 17
};

#pragma pack(push, 1)

struct VbiEnvDescriptor {
    uint16_t Selector;
    uint16_t Attributes;
    uint32_t Limit;
    uint64_t Base;
};

struct VbiEnv {
    union {
        struct {
            VbiEnvDescriptor EsDescriptor;
            VbiEnvDescriptor CsDescriptor;
            VbiEnvDescriptor SsDescriptor;
            VbiEnvDescriptor DsDescriptor;
            VbiEnvDescriptor FsDescriptor;
            VbiEnvDescriptor GsDescriptor;
            VbiEnvDescriptor GdtDescriptor;
            VbiEnvDescriptor LdtDescriptor;
            VbiEnvDescriptor IdtDescriptor;
            VbiEnvDescriptor TrDescriptor;
        };
        VbiEnvDescriptor SegmentDescriptors[10];
    };
    union {
        struct {
            uint64_t Cr0;
            uint64_t Cr3;
            uint64_t Cr4;
            uint64_t Cr8;
            uint64_t Efer;
            uint64_t PAT;
        };
        uint64_t ControlRegisters[6];
    };
    uint64_t Rcx;
    uint64_t Rip;
    uint64_t Rsp;
};

struct VbiDirectory {
    uint32_t Offset;
    uint32_t Size;
};

struct VbiHeader {
    uint32_t Magic;
    uint32_t MinimumVersion;
    uint32_t SizeOfHeaders;
    uint32_t ImageSize;
    uint64_t BasePhysicalAddress;
    uint64_t TrampolineVirtualAddress;
    uint32_t DataOffset;
    uint32_t Flags;
    uint32_t DirectoryEntryCount;
    VbiDirectory Directory[VbiDirectoryMax];
};

struct VbiImageRangeEntry {
    uint64_t ImageAddress;
    uint64_t LoadAddress;
    uint32_t Size;
};

struct VbiMemSizeEntry {
    uint64_t BasePagePhysicalAddress;
    int32_t PageCountOffset;
    uint32_t MinimumSize;
    uint32_t MaximumSize;
    uint8_t ExpandDown;
    uint8_t Unused[3];
    uint64_t AddressLimit;
    uint64_t HighestMemDescPhysicalAddress;
};

struct VbiHashEntry {
    uint64_t CodeBasePhysicalAddress;
    uint64_t ExecutableBaseGpa;
    uint32_t NumberOfCodePages;
    uint32_t HashDataOffset;
    uint64_t NumberOfHashPages;
};

struct XvInputCopyCodePage {
    uint64_t SrcWord; // [9:0]=rsvd, [10]=NoFlush, [11]=Delete, [63:12]=SrcGfn
    uint64_t DstWord; // [11:0]=rsvd, [63:12]=DstGfn
    uint64_t MapWord; // [11:0]=rsvd, [63:12]=MapGfn
};
static_assert(sizeof(XvInputCopyCodePage) == 24, "XvInputCopyCodePage size");

// ============================================================================
// ELF64 Structures (for direct Razor vmlinux.bin loading)
// ============================================================================

struct Elf64Ehdr {
    uint8_t  e_ident[16];
    uint16_t e_type;
    uint16_t e_machine;
    uint32_t e_version;
    uint64_t e_entry;
    uint64_t e_phoff;
    uint64_t e_shoff;
    uint32_t e_flags;
    uint16_t e_ehsize;
    uint16_t e_phentsize;
    uint16_t e_phnum;
    uint16_t e_shentsize;
    uint16_t e_shnum;
    uint16_t e_shstrndx;
};

struct Elf64Phdr {
    uint32_t p_type;
    uint32_t p_flags;
    uint64_t p_offset;
    uint64_t p_vaddr;
    uint64_t p_paddr;
    uint64_t p_filesz;
    uint64_t p_memsz;
    uint64_t p_align;
};

struct Elf64Shdr {
    uint32_t sh_name;
    uint32_t sh_type;
    uint64_t sh_flags;
    uint64_t sh_addr;
    uint64_t sh_offset;
    uint64_t sh_size;
    uint32_t sh_link;
    uint32_t sh_info;
    uint64_t sh_addralign;
    uint64_t sh_entsize;
};

constexpr uint32_t ELF_PT_LOAD = 1;
constexpr uint32_t ELF_SHT_SYMTAB = 2;

struct Elf64Sym {
    uint32_t st_name;
    uint8_t  st_info;
    uint8_t  st_other;
    uint16_t st_shndx;
    uint64_t st_value;
    uint64_t st_size;
};

// ============================================================================
// Linux x86_64 boot_params (zeropage) — matches arch/x86/include/uapi/asm/bootparam.h
// ============================================================================

struct LinuxBootE820Entry {
    uint64_t addr;
    uint64_t size;
    uint32_t type;
};
static_assert(sizeof(LinuxBootE820Entry) == 20, "e820 entry size mismatch");

constexpr uint32_t LINUX_E820_RAM = 1;
constexpr uint32_t LINUX_E820_RESERVED = 2;
constexpr uint32_t LINUX_E820_RESERVED_KERN = 128;

struct LinuxSetupHeader {
    uint8_t  setup_sects;
    uint16_t root_flags;
    uint32_t syssize;
    uint16_t ram_size;
    uint16_t vid_mode;
    uint16_t root_dev;
    uint16_t boot_flag;
    uint16_t jump;
    uint32_t header;
    uint16_t version;
    uint32_t realmode_swtch;
    uint16_t start_sys_seg;
    uint16_t kernel_version;
    uint8_t  type_of_loader;
    uint8_t  loadflags;
    uint16_t setup_move_size;
    uint32_t code32_start;
    uint32_t ramdisk_image;
    uint32_t ramdisk_size;
    uint32_t bootsect_kludge;
    uint16_t heap_end_ptr;
    uint8_t  ext_loader_ver;
    uint8_t  ext_loader_type;
    uint32_t cmd_line_ptr;
    uint32_t initrd_addr_max;
    uint32_t kernel_alignment;
    uint8_t  relocatable_kernel;
    uint8_t  min_alignment;
    uint16_t xloadflags;
    uint32_t cmdline_size;
    uint32_t hardware_subarch;
    uint64_t hardware_subarch_data;
    uint32_t payload_offset;
    uint32_t payload_length;
    uint64_t setup_data;
    uint64_t pref_address;
    uint32_t init_size;
    uint32_t handover_offset;
    uint32_t kernel_info_offset;
};

struct LinuxBootParams {
    uint8_t  pad_000[0x0c0];
    uint32_t ext_ramdisk_image;   // 0x0c0
    uint32_t ext_ramdisk_size;    // 0x0c4
    uint32_t ext_cmd_line_ptr;    // 0x0c8
    uint8_t  pad_0cc[0x1e0 - 0x0cc];
    uint32_t alt_mem_k;           // 0x1e0 (Razor: default gateway)
    uint32_t scratch;             // 0x1e4 (Razor: platform IP)
    uint8_t  e820_entries;        // 0x1e8
    uint8_t  eddbuf_entries;      // 0x1e9
    uint8_t  edd_mbr_sig_entries; // 0x1ea
    uint8_t  kbd_status;          // 0x1eb
    uint8_t  secure_boot;         // 0x1ec
    uint8_t  pad_1ed[2];          // 0x1ed
    uint8_t  sentinel;            // 0x1ef (must be 0!)
    uint8_t  pad_1f0[1];          // 0x1f0
    LinuxSetupHeader hdr;         // 0x1f1
    uint8_t  pad_hdr[0x2d0 - 0x1f1 - sizeof(LinuxSetupHeader)];
    LinuxBootE820Entry e820_table[128]; // 0x2d0
    uint8_t  pad_end[4096 - 0x2d0 - sizeof(LinuxBootE820Entry) * 128];
};
static_assert(sizeof(LinuxBootParams) == 4096, "boot_params must be 4096 bytes");
static_assert(offsetof(LinuxBootParams, e820_entries) == 0x1e8, "e820_entries offset");
static_assert(offsetof(LinuxBootParams, hdr) == 0x1f1, "hdr offset");
static_assert(offsetof(LinuxBootParams, e820_table) == 0x2d0, "e820_table offset");

// ============================================================================
// Razor AP Startup State (arch/x86/include/asm/apic.h)
// ============================================================================

union XvRegisterValue {
    uint64_t reg64;
    struct {
        uint64_t base;
        uint32_t limit;
        uint16_t selector;
        uint16_t attr;
    } seg;
    struct {
        uint16_t pad[3];
        uint16_t limit;
        uint64_t base;
    } table;
};
static_assert(sizeof(XvRegisterValue) == 16, "XvRegisterValue must be 16 bytes");

struct XvVpStartupState {
    XvRegisterValue cr0;
    XvRegisterValue cr3;
    XvRegisterValue cr4;
    XvRegisterValue rcx;
    XvRegisterValue rip;
    XvRegisterValue rsp;
    XvRegisterValue rflags;
    XvRegisterValue cs;
    XvRegisterValue ds;
    XvRegisterValue es;
    XvRegisterValue fs;
    XvRegisterValue gs;
    XvRegisterValue ss;
    XvRegisterValue gdtr;
    XvRegisterValue idtr;
    XvRegisterValue ldtr;
    XvRegisterValue tr;
    XvRegisterValue gsbase;
    XvRegisterValue star;
    XvRegisterValue lstar;
    XvRegisterValue cstar;
    XvRegisterValue efer;
};

// ============================================================================
// KDVM MSR Protocol Structures (drivers/tty/serial/kdvm.h & xhv_con.c)
// ============================================================================

constexpr uint32_t KD_SEND_PACKET = 0x1;
constexpr uint32_t KD_RECEIVE_PACKET = 0x2;
constexpr uint32_t KD_PACKET_SEND_SUCCESS = 0x1;
constexpr uint32_t KD_PACKET_SEND_FAILURE = 0x2;
constexpr uint32_t KD_PACKET_AVAILABLE = 0x4;
constexpr uint32_t KD_PACKET_SIZE_SHIFT = 16;

constexpr uint32_t KD_PACKET_LEADER = 0x30303030;
constexpr uint32_t KD_CONTROL_PACKET_LEADER = 0x69696969;

constexpr uint16_t KD_PACKET_TYPE_DEBUG_IO = 3;
constexpr uint16_t KD_PACKET_TYPE_ACKNOWLEDGE = 4;
constexpr uint16_t KD_PACKET_TYPE_RESET = 6;

constexpr uint32_t KD_API_PRINT_STRING = 0x00003230;
constexpr uint32_t KD_API_GET_STRING = 0x00003231;

struct KdPacket {
    uint32_t PacketLeader;
    uint16_t PacketType;
    uint16_t ByteCount;
    uint32_t PacketId;
    uint32_t Checksum;
};
static_assert(sizeof(KdPacket) == 16, "KdPacket must be 16 bytes");

struct DbgKdDebugIo {
    uint32_t ApiNumber;
    uint16_t ProcessorLevel;
    uint16_t Processor;
    uint32_t LengthOfString;
    uint32_t Reserved;
};

// ============================================================================
// SynIC & XVIO Structures (arch/x86/include/asm/hyperv-tlfs.h)
// ============================================================================

constexpr uint32_t XV_SYNIC_SINT_COUNT = 16;
constexpr uint32_t XV_MESSAGE_PAYLOAD_BYTE_COUNT = 240;

struct XvMessageHeader {
    uint32_t MessageType;
    uint8_t  PayloadSize;
    uint8_t  MessageFlags;
    uint8_t  Reserved[2];
    uint64_t Sender;
};

struct XvMessage {
    XvMessageHeader Header;
    uint8_t Payload[XV_MESSAGE_PAYLOAD_BYTE_COUNT];
};
static_assert(sizeof(XvMessage) == 256, "XvMessage must be 256 bytes");

struct XvMessagePage {
    XvMessage SintMessage[XV_SYNIC_SINT_COUNT];
};
static_assert(sizeof(XvMessagePage) == 4096, "XvMessagePage must be 4096 bytes");

struct XvInputPostMessage {
    uint32_t ConnectionId;
    uint32_t Reserved;
    uint32_t MessageType;
    uint32_t PayloadSize;
    uint8_t  Payload[XV_MESSAGE_PAYLOAD_BYTE_COUNT];
};

constexpr uint32_t XVIO_CONN_MSG_HOST_GUEST = 1;
constexpr uint32_t XVIO_CONN_MSG_GUEST_GUEST = 2;
constexpr uint32_t XVIO_CONN_EVENT_HOST_GUEST = 3;
constexpr uint32_t XVIO_CONN_EVENT_GUEST_GUEST = 4;

constexpr uint32_t XVIO_HOST_GUEST_SINT = 2;
constexpr uint32_t XVIO_GUEST_GUEST_SINT = 3;
constexpr uint32_t XVIO_MSG_PROCESSING_VP_INDEX_ERA = 5;

constexpr uint16_t XVIO_SERVICE_INTERNAL = 0;
constexpr uint16_t XVIO_SERVICE_GRAPHICS = 1;
constexpr uint16_t XVIO_SERVICE_GRAPHICS_XGS = 2;
constexpr uint16_t XVIO_SERVICE_STORAGE = 3;
constexpr uint16_t XVIO_SERVICE_NETWORK = 4;
constexpr uint16_t XVIO_SERVICE_VM_MGMT = 15;
constexpr uint16_t XVIO_SERVICE_XVSOCKET = 27;

constexpr uint16_t XVIO_MSG_TYPE_INIT_VERSION = 0x0;
constexpr uint16_t XVIO_MSG_TYPE_REGISTER_RANGE = 0x1;
constexpr uint16_t XVIO_MSG_TYPE_REGISTER_RANGE_COMPLETION = 0x2;
constexpr uint16_t XVIO_MSG_TYPE_SETUP_RING_BUFFER = 0x5;
constexpr uint16_t XVIO_MSG_TYPE_SETUP_RING_BUFFER_COMPLETION = 0x6;
constexpr uint16_t XVIO_MSG_TYPE_INIT_CONFIG = 0xB;
constexpr uint16_t XVIO_MSG_TYPE_INIT_CONFIG_COMPLETION = 0xC;
constexpr uint16_t XVIO_MSG_TYPE_INIT_VERSION_COMPLETION = 0x13;

struct XvioRegisterMemory {
    uint32_t TargetServiceId;
    uint32_t Pad0;
    uint64_t TargetPartitionId;
    uint64_t TargetGpaBase;
    uint32_t MapFlags;
    uint32_t Pad1;
    uint64_t SourceGpaBase;
    uint32_t CacheAttribute;
    uint32_t PageCount;
    uint64_t Context;
    uint32_t MemoryId;
    uint32_t ProviderMemoryId;
};
static_assert(sizeof(XvioRegisterMemory) == 64, "XvioRegisterMemory size");

struct XvioMessageHeader {
    uint16_t ServiceId;
    uint16_t Type;
    uint16_t Size;
    uint16_t Reserved0;
};

struct XvioVersionInformation {
    uint32_t ServiceId;
    uint16_t Version;
    uint16_t Build;
    uint16_t QFE;
    uint16_t Pad;
};
static_assert(sizeof(XvioVersionInformation) == 12, "XvioVersionInformation size");

struct XvioVmMemoryInformation {
    uint64_t GpaBase;
    uint64_t SpaBase;
    uint64_t PageCount;
    uint64_t SfrBase;
    uint64_t DevkitGpaBase;
    uint64_t DevkitSpaBase;
    uint64_t DevkitPageCount;
    uint64_t DevkitExtendedGpaBase;
    uint64_t DevkitExtendedSpaBase;
    uint64_t DevkitExtendedPageCount;
    uint64_t ReserveMemoryGpaBase;
    uint64_t ReserveMemoryPageCount;
};
static_assert(sizeof(XvioVmMemoryInformation) == 96, "XvioVmMemoryInformation size");

struct XvioInitConfigCompletion {
    XvioVmMemoryInformation MemoryInformation;
    int32_t Status;
    int32_t Pad;
};
static_assert(sizeof(XvioInitConfigCompletion) == 104, "XvioInitConfigCompletion size");

struct XvioSetupRingBuffer {
    uint32_t TargetServiceId;
    uint32_t Pad0;
    uint64_t TargetPartitionId;
    uint64_t SourceGpaBase;
    uint32_t PageCountTotal;
    uint32_t PageCountOutgoing;
    uint32_t HostMemoryId;
    uint16_t FlagNumber;
    uint16_t Pad1;
};
static_assert(sizeof(XvioSetupRingBuffer) == 40, "XvioSetupRingBuffer size");

struct XvioSetupRingBufferCompletion {
    uint32_t TargetServiceId;
    uint32_t Pad0;
    uint64_t TargetPartitionId;
    int32_t  Status;
    uint8_t  Cleanup;
    uint8_t  Pad1[3];
};
static_assert(sizeof(XvioSetupRingBufferCompletion) == 24, "XvioSetupRingBufferCompletion size");

// Mock XGPU init response (drivers/xgpu/xvio_messages.h)
constexpr uint16_t XVIOMSG_ERA_INIT = 401;
constexpr uint16_t XVIOMSG_ERA_INIT_RESPONSE = 402;
constexpr uint16_t XVIOMSG_ERA_QUERY_HARDWARE_VERSION = 414;
constexpr uint16_t XVIOMSG_ERA_QUERY_HARDWARE_VERSION_RESPONSE = 415;
constexpr uint16_t XVIOMSG_XGS_SHUTDOWN_XGSKMD = 432;
constexpr uint16_t XVIOMSG_XGS_SHUTDOWN_XGSKMD_COMPLETE = 433;

struct XvioEraSecondLevelTranslation {
    uint64_t Gpa;
    uint64_t Spa;
    uint64_t SizeBytes;
};

struct XvioMessageEraInitResponse {
    uint32_t VmidMin;
    uint32_t VmidMax;
    uint64_t EsramPhysicalAddressLow;
    uint64_t EsramPhysicalAddressHi;
    uint64_t GuestToHostPhysicalOffset;
    uint64_t Key1GuestPhysicalOffsetBytes;
    uint8_t  IsScorpioHardware;
    uint8_t  IsFissionBackCompat;
    uint16_t Fill[3];
    uint32_t SystemType;
    uint32_t PTESystemBitValue;
    XvioEraSecondLevelTranslation SecondLevelTranslations[4];
};

// ============================================================================
// XVIO Packetlib Ring & Trigger Page Structures (drivers/xvio/xvio.h)
// ============================================================================

struct XvTriggerPage {
    volatile uint64_t ServerTriggers;
    volatile uint64_t ClientTriggers;
    uint32_t ServerConnections[64];
    uint32_t ClientConnections[64];
    uint8_t  Reserved[3568];
};
static_assert(sizeof(XvTriggerPage) == 4096, "XvTriggerPage must be 4096 bytes");

struct XvioVmRingControl {
    volatile uint32_t In;
    volatile uint32_t Out;
};

constexpr uint8_t XVIO_PKT_DATA_INBAND = 1;
constexpr uint8_t XVIO_PKT_DATA_GPA_DIRECT = 2;

struct XvioPacketHeader {
    uint8_t  Type;
    uint8_t  Reserved0;
    uint16_t Length8;      // Total packet length in 8-byte units (including header)
    uint16_t DataOffset8;  // Payload offset in 8-byte units from packet start
    uint16_t Reserved1;
};
static_assert(sizeof(XvioPacketHeader) == 8, "XvioPacketHeader size");

struct XvmmGpaListHeader {
    uint32_t ByteCount;
    uint32_t ByteOffset;
    // followed by uint64_t Gpas[] (PFN numbers, NOT shifted byte addresses)
};

// ============================================================================
// Razor storvsc vstor_packet / vmscsi_request (drivers/scsi/storvsc_drv.c)
// ============================================================================

constexpr uint32_t VSTOR_OP_COMPLETE_IO = 1;
constexpr uint32_t VSTOR_OP_REMOVE_DEVICE = 2;
constexpr uint32_t VSTOR_OP_EXECUTE_SRB = 3;
constexpr uint32_t VSTOR_OP_RESET_LUN = 4;
constexpr uint32_t VSTOR_OP_RESET_ADAPTER = 5;
constexpr uint32_t VSTOR_OP_RESET_BUS = 6;
constexpr uint32_t VSTOR_OP_BEGIN_INITIALIZATION = 7;
constexpr uint32_t VSTOR_OP_END_INITIALIZATION = 8;
constexpr uint32_t VSTOR_OP_QUERY_PROTOCOL_VERSION = 9;
constexpr uint32_t VSTOR_OP_QUERY_PROPERTIES = 10;
constexpr uint32_t VSTOR_OP_ENUMERATE_BUS = 11;

constexpr uint8_t SRB_STATUS_SUCCESS = 0x01;
constexpr uint8_t SRB_STATUS_ERROR = 0x04;
constexpr uint8_t SRB_STATUS_INVALID_LUN = 0x20;
constexpr uint8_t SRB_STATUS_AUTOSENSE_VALID = 0x80;

struct VmScsiRequest {
    uint16_t length;
    uint8_t  srb_status;
    uint8_t  scsi_status;
    uint8_t  port_number;
    uint8_t  path_id;
    uint8_t  target_id;
    uint8_t  lun;
    uint8_t  cdb_length;
    uint8_t  sense_info_length;
    uint8_t  data_in; // 0 = WRITE, 1 = READ, 2 = UNKNOWN
    uint8_t  reserved;
    uint32_t data_transfer_length;
    union {
        uint8_t cdb[16];
        uint8_t sense_data[20];
    };
};
static_assert(sizeof(VmScsiRequest) == 0x24, "VmScsiRequest must match Razor 0x24");

struct VmStorageChannelProperties {
    uint16_t protocol_version;
    uint8_t  path_id;
    uint8_t  target_id;
    uint8_t  port_number;
    uint8_t  reserved[3];
    uint32_t flags;
    uint32_t max_transfer_bytes;
    uint64_t reserved2;
};

struct VmStorageProtocolVersion {
    uint16_t major_minor;
    uint16_t revision;
};

struct VstorPacket {
    uint32_t operation;
    uint32_t flags;
    uint64_t completion_context;
    uint32_t status;
    union {
        VmScsiRequest vm_srb;
        VmStorageChannelProperties storage_channel_properties;
        VmStorageProtocolVersion version;
        uint8_t buffer[0x34];
    };
    uint8_t reserved[0x10];
};
static_assert(sizeof(VstorPacket) == 0x58, "VstorPacket must be 0x58 (Razor XVSTOR_PACKET)");

#pragma pack(pop)
