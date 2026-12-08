// bindcheck -- static-import bind checker.
//
// Simulates what the Windows loader does when it snaps a PE's imports, WITHOUT
// executing game code, so it is safe to run in-context on a GameCore OS (over
// telnet) to discover which of a game's transitive dependencies bind and which
// do not against that OS's actual DLL set + API-set schema.
//
//   bindcheck.exe <target.exe|dll> [-o report.csv] [--game-dir <dir>]
//
// Model:
//   * Game-private modules (the target and any DLL found under --game-dir) are
//     mapped as image resources (LOAD_LIBRARY_AS_IMAGE_RESOURCE -- mapped like
//     an image, imports NOT snapped, DllMain NOT called). Their import tables
//     are parsed and the closure is walked THROUGH them.
//   * API-set contracts (api-ms-win-* / ext-ms-*) are verified with GetProcAddress
//     against the OS's real host DLL -- authoritative for the local schema.
//   * Other system DLLs are mapped as image resources and their exports parsed.
//     They are treated as leaves: a system DLL that loads has, by definition,
//     already had its own static imports satisfied by the OS.
//   * Imported symbols are confirmed against the resolved module's exports,
//     following forwarders.
//
// Output: a CSV of every binding and a human summary of what is missing.

#include <windows.h>

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

// ---------------------------------------------------------------------------
// String helpers.
// ---------------------------------------------------------------------------
static std::string LowerA(std::string s)
{
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}
static std::wstring LowerW(std::wstring s)
{
    for (wchar_t& c : s) c = static_cast<wchar_t>(towlower(c));
    return s;
}
static std::wstring Widen(const std::string& s)
{
    if (s.empty()) return {};
    int n = MultiByteToWideChar(CP_ACP, 0, s.c_str(), -1, nullptr, 0);
    std::wstring w(n ? n - 1 : 0, L'\0');
    if (n) MultiByteToWideChar(CP_ACP, 0, s.c_str(), -1, &w[0], n);
    return w;
}
static std::string Narrow(const std::wstring& w)
{
    if (w.empty()) return {};
    int n = WideCharToMultiByte(CP_UTF8, 0, w.c_str(), -1, nullptr, 0, nullptr, nullptr);
    std::string s(n ? n - 1 : 0, '\0');
    if (n) WideCharToMultiByte(CP_UTF8, 0, w.c_str(), -1, &s[0], n, nullptr, nullptr);
    return s;
}
static std::wstring FileNameOf(const std::wstring& path)
{
    size_t p = path.find_last_of(L"\\/");
    return p == std::wstring::npos ? path : path.substr(p + 1);
}

// Canonicalize to an absolute path. Required because SetDefaultDllDirectories
// removes the current directory from the loader search order (so a relative
// target fails with ERROR_FILE_NOT_FOUND), and AddDllDirectory ignores
// relative paths outright.
static std::wstring FullPath(const std::wstring& p)
{
    wchar_t buf[MAX_PATH * 4] = {};
    DWORD n = GetFullPathNameW(p.c_str(), static_cast<DWORD>(std::size(buf)), buf, nullptr);
    return (n && n < std::size(buf)) ? std::wstring(buf) : p;
}

// ---------------------------------------------------------------------------
// Parsed representation of one module.
// ---------------------------------------------------------------------------
struct ImportRef
{
    std::string module;
    bool        byOrdinal = false;
    uint32_t    ordinal = 0;
    std::string name;
    bool        delayLoad = false;
};

struct ParsedModule
{
    bool         found = false;
    bool         isPrivate = false;   // game module: exports parsed, closure recursed
    bool         isContract = false;  // api-ms-win-* / ext-ms-*: checked via GetProcAddress
    HMODULE      live = nullptr;      // kept-loaded handle for contract GetProcAddress
    std::wstring path;

    std::unordered_set<std::string> expNames;
    std::unordered_set<uint32_t>    expOrdinals;
    std::unordered_map<std::string, std::string> fwdName;
    std::unordered_map<uint32_t, std::string>    fwdOrd;

    std::vector<ImportRef> imports;   // parsed for private modules + root
};

static std::unordered_map<std::string, std::shared_ptr<ParsedModule>>  g_byName;
static std::unordered_map<std::wstring, std::shared_ptr<ParsedModule>> g_byPath;
static std::unordered_map<std::wstring, std::wstring>                  g_privateFiles; // filename(lower) -> full path
static std::wstring g_gameDir;

// ---------------------------------------------------------------------------
// PE parsing over an image layout (see MapImageByHand).
// ---------------------------------------------------------------------------
static IMAGE_NT_HEADERS64* NtHeaders(BYTE* base)
{
    auto dos = reinterpret_cast<IMAGE_DOS_HEADER*>(base);
    if (dos->e_magic != IMAGE_DOS_SIGNATURE) return nullptr;
    auto nt = reinterpret_cast<IMAGE_NT_HEADERS64*>(base + dos->e_lfanew);
    if (nt->Signature != IMAGE_NT_SIGNATURE) return nullptr;
    return nt;
}

static void ParseExports(BYTE* base, IMAGE_NT_HEADERS64* nt, ParsedModule& pm)
{
    const IMAGE_DATA_DIRECTORY& dd = nt->OptionalHeader.DataDirectory[IMAGE_DIRECTORY_ENTRY_EXPORT];
    if (!dd.VirtualAddress || !dd.Size) return;

    auto exp = reinterpret_cast<IMAGE_EXPORT_DIRECTORY*>(base + dd.VirtualAddress);
    auto funcs = reinterpret_cast<DWORD*>(base + exp->AddressOfFunctions);
    auto names = reinterpret_cast<DWORD*>(base + exp->AddressOfNames);
    auto ords = reinterpret_cast<WORD*>(base + exp->AddressOfNameOrdinals);

    const DWORD lo = dd.VirtualAddress, hi = dd.VirtualAddress + dd.Size;
    auto isFwd = [&](DWORD rva) { return rva >= lo && rva < hi; };

    for (DWORD i = 0; i < exp->NumberOfFunctions; ++i)
    {
        DWORD rva = funcs[i];
        if (!rva) continue;
        uint32_t ord = exp->Base + i;
        if (isFwd(rva)) pm.fwdOrd[ord] = reinterpret_cast<const char*>(base + rva);
        else            pm.expOrdinals.insert(ord);
    }
    for (DWORD i = 0; i < exp->NumberOfNames; ++i)
    {
        const char* nm = reinterpret_cast<const char*>(base + names[i]);
        DWORD rva = funcs[ords[i]];
        if (isFwd(rva)) pm.fwdName[nm] = reinterpret_cast<const char*>(base + rva);
        else            pm.expNames.insert(nm);
    }
}

static void ParseThunks(BYTE* base, IMAGE_THUNK_DATA64* names, const char* dll,
                        bool delayLoad, std::vector<ImportRef>& out)
{
    for (; names->u1.AddressOfData; ++names)
    {
        ImportRef ref;
        ref.module = dll;
        ref.delayLoad = delayLoad;
        if (IMAGE_SNAP_BY_ORDINAL64(names->u1.Ordinal))
        {
            ref.byOrdinal = true;
            ref.ordinal = static_cast<uint32_t>(IMAGE_ORDINAL64(names->u1.Ordinal));
        }
        else
        {
            auto ibn = reinterpret_cast<IMAGE_IMPORT_BY_NAME*>(base + names->u1.AddressOfData);
            ref.name = ibn->Name;
        }
        out.push_back(std::move(ref));
    }
}

static void ParseImports(BYTE* base, IMAGE_NT_HEADERS64* nt, ParsedModule& pm)
{
    if (const IMAGE_DATA_DIRECTORY& dd = nt->OptionalHeader.DataDirectory[IMAGE_DIRECTORY_ENTRY_IMPORT];
        dd.VirtualAddress)
    {
        auto imp = reinterpret_cast<IMAGE_IMPORT_DESCRIPTOR*>(base + dd.VirtualAddress);
        for (; imp->Name; ++imp)
        {
            const char* dll = reinterpret_cast<const char*>(base + imp->Name);
            DWORD t = imp->OriginalFirstThunk ? imp->OriginalFirstThunk : imp->FirstThunk;
            if (t) ParseThunks(base, reinterpret_cast<IMAGE_THUNK_DATA64*>(base + t), dll, false, pm.imports);
        }
    }
    if (const IMAGE_DATA_DIRECTORY& dd = nt->OptionalHeader.DataDirectory[IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT];
        dd.VirtualAddress)
    {
        auto dl = reinterpret_cast<IMAGE_DELAYLOAD_DESCRIPTOR*>(base + dd.VirtualAddress);
        for (; dl->DllNameRVA; ++dl)
        {
            const char* dll = reinterpret_cast<const char*>(base + dl->DllNameRVA);
            if (dl->ImportNameTableRVA)
                ParseThunks(base, reinterpret_cast<IMAGE_THUNK_DATA64*>(base + dl->ImportNameTableRVA),
                            dll, true, pm.imports);
        }
    }
}

// ---------------------------------------------------------------------------
// Resolution.
// ---------------------------------------------------------------------------

// A PE laid out in memory the way the loader would, built by hand.
//
// The loader is deliberately not used for this. LoadLibraryEx with
// LOAD_LIBRARY_AS_IMAGE_RESOURCE works on a desktop but fails on a GameCore
// kit with ERROR_BAD_EXE_FORMAT (193) -- and running ON the kit is the only
// way to resolve system DLLs against the console's own System32 instead of the
// host's, which is the entire point of the tool. Mapping by hand also means no
// DllMain, no code integrity check, and no dependency on the target being
// loadable in this process at all: a DLL for another platform can be examined
// just as well as one for this one.
//
// Sections are copied to their virtual addresses so every `base + rva` in the
// parsers below is correct without change. Relocations and imports are NOT
// applied -- nothing here is executed, and import/export tables are described
// entirely in RVAs and strings.
struct ImageMap
{
    BYTE* base = nullptr;
    ~ImageMap() { if (base) VirtualFree(base, 0, MEM_RELEASE); }
    ImageMap() = default;
    ImageMap(const ImageMap&) = delete;
    ImageMap& operator=(const ImageMap&) = delete;
};

static bool MapImageByHand(const std::wstring& path, ImageMap& out)
{
    HANDLE f = CreateFileW(path.c_str(), GENERIC_READ,
                           FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                           nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (f == INVALID_HANDLE_VALUE) return false;

    LARGE_INTEGER fsize{};
    if (!GetFileSizeEx(f, &fsize) || fsize.QuadPart < static_cast<LONGLONG>(sizeof(IMAGE_DOS_HEADER)))
    {
        CloseHandle(f);
        return false;
    }

    HANDLE m = CreateFileMappingW(f, nullptr, PAGE_READONLY, 0, 0, nullptr);
    CloseHandle(f);
    if (!m) return false;
    auto flat = static_cast<BYTE*>(MapViewOfFile(m, FILE_MAP_READ, 0, 0, 0));
    CloseHandle(m);
    if (!flat) return false;

    const uint64_t fileSize = static_cast<uint64_t>(fsize.QuadPart);
    bool ok = false;

    // Every field below is attacker-controlled as far as this tool is
    // concerned -- it is pointed at arbitrary binaries -- so each offset is
    // range-checked against the real file size before it is dereferenced.
    do
    {
        auto dos = reinterpret_cast<IMAGE_DOS_HEADER*>(flat);
        if (dos->e_magic != IMAGE_DOS_SIGNATURE) break;
        if (dos->e_lfanew < 0 ||
            static_cast<uint64_t>(dos->e_lfanew) + sizeof(IMAGE_NT_HEADERS64) > fileSize) break;

        auto nt = reinterpret_cast<IMAGE_NT_HEADERS64*>(flat + dos->e_lfanew);
        if (nt->Signature != IMAGE_NT_SIGNATURE) break;
        if (nt->OptionalHeader.Magic != IMAGE_NT_OPTIONAL_HDR64_MAGIC) break;

        const DWORD sizeOfImage = nt->OptionalHeader.SizeOfImage;
        const DWORD sizeOfHeaders = nt->OptionalHeader.SizeOfHeaders;
        if (sizeOfImage == 0 || sizeOfImage > (1u << 30)) break;      // 1GB sanity cap
        if (sizeOfHeaders > fileSize || sizeOfHeaders > sizeOfImage) break;

        const WORD nsec = nt->FileHeader.NumberOfSections;
        auto sec = IMAGE_FIRST_SECTION(nt);
        if (reinterpret_cast<BYTE*>(sec + nsec) > flat + fileSize) break;

        auto img = static_cast<BYTE*>(VirtualAlloc(nullptr, sizeOfImage,
                                                   MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE));
        if (!img) break;

        memcpy(img, flat, sizeOfHeaders);
        for (WORD i = 0; i < nsec; ++i)
        {
            const DWORD va = sec[i].VirtualAddress;
            const DWORD raw = sec[i].PointerToRawData;
            const DWORD rawSize = sec[i].SizeOfRawData;
            if (rawSize == 0) continue;
            if (va >= sizeOfImage || rawSize > sizeOfImage - va) continue;  // section escapes the image
            if (raw >= fileSize || rawSize > fileSize - raw) continue;      // section escapes the file
            memcpy(img + va, flat + raw, rawSize);
        }

        out.base = img;
        ok = true;
    } while (false);

    UnmapViewOfFile(flat);
    return ok;
}

// Turn a bare module name into a path the way the loader would, so that a run
// on the kit resolves against the kit's own system directory.
static std::wstring FindModuleFile(const std::wstring& name)
{
    wchar_t buf[MAX_PATH * 2] = {};
    if (SearchPathW(nullptr, name.c_str(), nullptr, static_cast<DWORD>(std::size(buf)), buf, nullptr))
        return buf;

    // GameCore keeps a directory of pure forwarder DLLs -- ADVAPI32.dll lives
    // there rather than in System32 proper, and SearchPath does not know to
    // look. Missing this reports a whole module as absent when it is present.
    wchar_t sys[MAX_PATH] = {};
    if (GetSystemDirectoryW(sys, static_cast<UINT>(std::size(sys))))
    {
        std::wstring fwd = std::wstring(sys) + L"\\forwarders\\" + name;
        if (GetFileAttributesW(fwd.c_str()) != INVALID_FILE_ATTRIBUTES) return fwd;
    }
    return L"";
}

static bool IsApiSetName(const std::string& lower)
{
    return lower.rfind("api-", 0) == 0 || lower.rfind("ext-", 0) == 0;
}

static void FillPath(HMODULE h, ParsedModule& pm)
{
    wchar_t path[MAX_PATH * 2] = {};
    if (GetModuleFileNameW(h, path, static_cast<DWORD>(std::size(path))))
        pm.path = path;
}

// Map a real file (private or system, non-contract) and parse it. No loader
// involvement, so no DllMain and no format/CI rejection.
static std::shared_ptr<ParsedModule> MapImage(const std::wstring& path, bool isPrivate)
{
    ImageMap img;
    if (!MapImageByHand(path, img)) return std::make_shared<ParsedModule>();

    auto pm = std::make_shared<ParsedModule>();
    pm->found = true;
    pm->isPrivate = isPrivate;
    pm->path = path;
    if (IMAGE_NT_HEADERS64* nt = NtHeaders(img.base))
    {
        ParseExports(img.base, nt, *pm);
        if (isPrivate) ParseImports(img.base, nt, *pm); // only private modules are recursed
    }
    return pm;   // every parsed string was copied out; the mapping can go
}

// Normal-load an API-set contract so the OS schema maps it to its host; keep the
// handle loaded so symbols can be verified with GetProcAddress (authoritative).
static std::shared_ptr<ParsedModule> LoadContract(const std::wstring& wname)
{
    HMODULE h = LoadLibraryExW(wname.c_str(), nullptr, 0);
    if (!h) return std::make_shared<ParsedModule>();

    auto pm = std::make_shared<ParsedModule>();
    pm->found = true;
    pm->isContract = true;
    pm->live = h; // intentionally kept loaded for the tool's lifetime
    FillPath(h, *pm);
    return pm;
}

static std::shared_ptr<ParsedModule> ResolveByName(const std::string& name)
{
    std::string key = LowerA(name);
    if (auto it = g_byName.find(key); it != g_byName.end())
        return it->second;

    std::shared_ptr<ParsedModule> pm;
    if (IsApiSetName(key))
    {
        pm = LoadContract(Widen(name));
    }
    else if (auto pit = g_privateFiles.find(LowerW(Widen(name))); pit != g_privateFiles.end())
    {
        pm = MapImage(pit->second, /*isPrivate*/ true);
    }
    else
    {
        std::wstring path = FindModuleFile(Widen(name));
        pm = path.empty() ? std::make_shared<ParsedModule>() : MapImage(path, /*isPrivate*/ false);
        // Dedup system DLLs shared across the closure.
        if (pm->found && !pm->path.empty())
        {
            std::wstring plow = LowerW(pm->path);
            if (auto it = g_byPath.find(plow); it != g_byPath.end()) pm = it->second;
            else g_byPath[plow] = pm;
        }
    }

    g_byName[key] = pm;
    return pm;
}

static std::shared_ptr<ParsedModule> ResolveRoot(const std::wstring& path)
{
    ImageMap img;
    if (!MapImageByHand(path, img)) return std::make_shared<ParsedModule>();
    auto pm = std::make_shared<ParsedModule>();
    pm->found = true;
    pm->isPrivate = true;
    pm->path = path;
    if (IMAGE_NT_HEADERS64* nt = NtHeaders(img.base))
        ParseImports(img.base, nt, *pm);
    return pm;
}

// ---------------------------------------------------------------------------
// Symbol checking.
// ---------------------------------------------------------------------------
enum class Status { Ok, ForwardedOk, MissingModule, MissingExport, ForwardedMissing };

static const char* StatusStr(Status s)
{
    switch (s)
    {
    case Status::Ok:               return "OK";
    case Status::ForwardedOk:      return "FORWARDED_OK";
    case Status::MissingModule:    return "MISSING_MODULE";
    case Status::MissingExport:    return "MISSING_EXPORT";
    case Status::ForwardedMissing: return "FORWARDED_MISSING";
    }
    return "?";
}

static Status FollowForwarder(const std::string& fwd, int depth);

static Status CheckName(const ParsedModule& pm, const std::string& sym, int depth)
{
    if (pm.isContract)
        return GetProcAddress(pm.live, sym.c_str()) ? Status::Ok : Status::MissingExport;
    if (pm.expNames.count(sym)) return Status::Ok;
    if (auto it = pm.fwdName.find(sym); it != pm.fwdName.end()) return FollowForwarder(it->second, depth);
    return Status::MissingExport;
}

static Status CheckOrdinal(const ParsedModule& pm, uint32_t ord, int depth)
{
    if (pm.isContract)
        return GetProcAddress(pm.live, reinterpret_cast<LPCSTR>(static_cast<uintptr_t>(ord)))
                   ? Status::Ok : Status::MissingExport;
    if (pm.expOrdinals.count(ord)) return Status::Ok;
    if (auto it = pm.fwdOrd.find(ord); it != pm.fwdOrd.end()) return FollowForwarder(it->second, depth);
    return Status::MissingExport;
}

static bool HasDllSuffix(const std::string& s)
{
    return s.size() >= 4 && LowerA(s.substr(s.size() - 4)) == ".dll";
}

static Status FollowForwarder(const std::string& fwd, int depth)
{
    if (depth <= 0) return Status::ForwardedMissing;
    size_t dot = fwd.find_last_of('.');
    if (dot == std::string::npos) return Status::ForwardedMissing;

    // Most forward strings name the module without an extension
    // ("api-ms-win-core-string-l2-1-0.CharLowerW"), but some carry one
    // ("windows.storage.dll.DragQueryFileW"). Appending unconditionally turns
    // the second form into windows.storage.dll.dll, which resolves to nothing
    // and reports a working forward as broken.
    std::string mod = fwd.substr(0, dot);
    if (!HasDllSuffix(mod)) mod += ".dll";

    auto pm = ResolveByName(mod);
    if (!pm->found) return Status::ForwardedMissing;

    std::string sym = fwd.substr(dot + 1);
    Status s = (!sym.empty() && sym[0] == '#')
                   ? CheckOrdinal(*pm, static_cast<uint32_t>(std::atoi(sym.c_str() + 1)), depth - 1)
                   : CheckName(*pm, sym, depth - 1);
    return (s == Status::Ok || s == Status::ForwardedOk) ? Status::ForwardedOk : Status::ForwardedMissing;
}

// ---------------------------------------------------------------------------
struct Row
{
    std::string  importer, module, symbol;
    std::wstring resolved;
    bool         delayLoad = false;
    Status       status = Status::Ok;
};

static std::string CsvEscape(const std::string& s)
{
    if (s.find_first_of(",\"\n") == std::string::npos) return s;
    std::string out = "\"";
    for (char c : s) { if (c == '"') out += '"'; out += c; }
    return out + "\"";
}

static void IndexPrivateFiles(const std::wstring& dir)
{
    WIN32_FIND_DATAW fd;
    HANDLE h = FindFirstFileW((dir + L"\\*").c_str(), &fd);
    if (h == INVALID_HANDLE_VALUE) return;
    do
    {
        std::wstring name = fd.cFileName;
        if (name == L"." || name == L"..") continue;
        std::wstring full = dir + L"\\" + name;
        if (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY)
        {
            IndexPrivateFiles(full); // recurse
        }
        else
        {
            std::wstring low = LowerW(name);
            if (low.size() > 4 && (low.compare(low.size() - 4, 4, L".dll") == 0 ||
                                   low.compare(low.size() - 4, 4, L".exe") == 0))
                g_privateFiles[low] = full;
        }
    } while (FindNextFileW(h, &fd));
    FindClose(h);
}

int wmain(int argc, wchar_t** argv)
{
    std::wstring target, outCsv = L"bindcheck-report.csv";
    for (int i = 1; i < argc; ++i)
    {
        std::wstring a = argv[i];
        if (a == L"-o" && i + 1 < argc) outCsv = argv[++i];
        else if (a == L"--game-dir" && i + 1 < argc) g_gameDir = argv[++i];
        else if (!a.empty() && a[0] != L'-' && target.empty()) target = a;
    }
    if (target.empty())
    {
        std::fwprintf(stderr, L"Usage: bindcheck <target.exe|dll> [-o report.csv] [--game-dir <dir>]\n");
        return 2;
    }

    target = FullPath(target);
    if (g_gameDir.empty())
    {
        size_t p = target.find_last_of(L"\\/");
        g_gameDir = (p == std::wstring::npos) ? L"." : target.substr(0, p);
    }
    g_gameDir = FullPath(g_gameDir);
    SetDefaultDllDirectories(LOAD_LIBRARY_SEARCH_DEFAULT_DIRS | LOAD_LIBRARY_SEARCH_USER_DIRS);
    AddDllDirectory(g_gameDir.c_str());
    IndexPrivateFiles(g_gameDir);

    auto root = ResolveRoot(target);
    if (!root->found)
    {
        std::fwprintf(stderr,
                      L"error: could not parse target as a 64-bit PE image: %s\n"
                      L"       (file unreadable, not a PE, or 32-bit)\n",
                      target.c_str());
        return 1;
    }

    std::vector<Row> rows;
    std::unordered_set<std::wstring> walked; // private modules already expanded

    std::vector<std::pair<std::string, std::shared_ptr<ParsedModule>>> queue;
    queue.emplace_back(Narrow(FileNameOf(target)), root);

    while (!queue.empty())
    {
        auto [importer, pm] = queue.back();
        queue.pop_back();

        for (const ImportRef& ir : pm->imports)
        {
            auto dep = ResolveByName(ir.module);

            Row row;
            row.importer = importer;
            row.module = ir.module;
            row.resolved = dep->path;
            row.delayLoad = ir.delayLoad;
            row.symbol = ir.byOrdinal ? ("#" + std::to_string(ir.ordinal)) : ir.name;
            if (!dep->found)         row.status = Status::MissingModule;
            else if (ir.byOrdinal)   row.status = CheckOrdinal(*dep, ir.ordinal, 8);
            else                     row.status = CheckName(*dep, ir.name, 8);
            rows.push_back(std::move(row));

            // Recurse THROUGH game-private modules only; system DLLs are leaves.
            if (dep->found && dep->isPrivate && !dep->path.empty())
            {
                std::wstring key = LowerW(dep->path);
                if (walked.insert(key).second)
                    queue.emplace_back(Narrow(FileNameOf(dep->path)), dep);
            }
        }
    }

    if (FILE* f = _wfopen(outCsv.c_str(), L"w, ccs=UTF-8"))
    {
        std::fputws(L"Importer,ImportedModule,ResolvedPath,Symbol,Kind,Status\n", f);
        for (const Row& r : rows)
        {
            std::string line = CsvEscape(r.importer) + "," + CsvEscape(r.module) + "," +
                               CsvEscape(Narrow(r.resolved)) + "," + CsvEscape(r.symbol) + "," +
                               (r.delayLoad ? "delay" : "static") + "," + StatusStr(r.status) + "\n";
            std::fputws(Widen(line).c_str(), f);
        }
        std::fclose(f);
    }
    else
        std::fwprintf(stderr, L"error: cannot write %s\n", outCsv.c_str());

    size_t ok = 0, fwdOk = 0, missMod = 0, missExp = 0, fwdMiss = 0;
    std::unordered_set<std::string> missingModules;
    std::unordered_map<std::string, int> unbound;
    for (const Row& r : rows)
    {
        switch (r.status)
        {
        case Status::Ok:               ++ok; break;
        case Status::ForwardedOk:      ++fwdOk; break;
        case Status::MissingModule:    ++missMod; missingModules.insert(LowerA(r.module)); break;
        case Status::MissingExport:    ++missExp; unbound[r.module]++; break;
        case Status::ForwardedMissing: ++fwdMiss; unbound[r.module]++; break;
        }
    }

    std::wprintf(L"\n==== bindcheck: %s ====\n", FileNameOf(target).c_str());
    std::wprintf(L"private modules walked : %zu\n", walked.size() + 1);
    std::wprintf(L"bindings checked       : %zu\n", rows.size());
    std::wprintf(L"  OK                   : %zu\n", ok);
    std::wprintf(L"  forwarded OK         : %zu\n", fwdOk);
    std::wprintf(L"  MISSING module       : %zu\n", missMod);
    std::wprintf(L"  MISSING export       : %zu\n", missExp);
    std::wprintf(L"  forwarded MISSING    : %zu\n", fwdMiss);

    if (!missingModules.empty())
    {
        std::wprintf(L"\n-- absent modules (not resolvable on this OS) --\n");
        std::vector<std::string> m(missingModules.begin(), missingModules.end());
        std::sort(m.begin(), m.end());
        for (const auto& s : m) std::wprintf(L"  %hs\n", s.c_str());
    }
    if (!unbound.empty())
    {
        std::wprintf(L"\n-- present but unbound exports (module: count) --\n");
        std::vector<std::pair<std::string, int>> m(unbound.begin(), unbound.end());
        std::sort(m.begin(), m.end(), [](auto& a, auto& b) { return a.second > b.second; });
        for (const auto& [mod, cnt] : m) std::wprintf(L"  %-44hs %d\n", mod.c_str(), cnt);
    }

    std::wprintf(L"\nfull report: %s\n", outCsv.c_str());
    return (missMod || missExp || fwdMiss) ? 1 : 0;
}
