// makevbi-razor.cpp - Build a console .vbi for Razor Linux.
//
// Usage:
//   makevbi-razor.exe --kernel <vmlinux.bin> --out <file.vbi> --tools <dir>
//                     [--cmdline "<kernel command line>"] [--keep-temp]
//
//   --kernel   Stripped Razor kernel (strip --strip-debug -o vmlinux.bin vmlinux).
//   --out      Output VBI file.
//   --tools    Folder with the console tools: l2p.exe, makevbi.exe, apisethelp.dll,
//              lnxnub_nodebug.exe, kdvm.dll and ApiSetSchema.dll.
//   --cmdline  Kernel command line built into lnxnub (at most 100 characters).
//              Default (for Razor.xvd): "acpi=off panic=60 rd.auto=1 root=/dev/sda1 rw rootfstype=ext4 init=/init loglevel=6"
//              lnxnub appends "earlyprintk=xhvc console=ttyX0 xkgdboc kgdbwait" when the console bit is set at boot.
//   --keep-temp  Keep the work folder (for checking).
//
// Steps (same as the console build):
//   1. Copy lnxnub_nodebug.exe, kdvm.dll, ApiSetSchema.dll and the kernel into a work folder.
//   2. Replace lnxnub's built-in command line in the copy. The original string is 101 bytes and
//      appears twice; the new one is padded with spaces to the same length, so no offsets move.
//   3. l2p.exe -lk vmlinux.bin                 -> vmlinux.bin.dll (ELF wrapped as PE)
//   4. makevbi.exe -gamecore -linux <layout>  -> the VBI (the layout file is written into the work folder)
//
// Build: cl /nologo /std:c++20 /O2 /W4 /WX /EHsc makevbi-razor.cpp

#include <windows.h>

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

static const char kOriginalCmdline[] =
    "acpi=off panic=60 rd.auto=1 root=PARTLABEL=razor ro rootfstype=ext4 init=/init loglevel=6 nowatchdog";
static const char kDefaultCmdline[] =
    "acpi=off panic=60 rd.auto=1 root=/dev/sda1 rw rootfstype=ext4 init=/init loglevel=6";
static const char kBuildLab[] = "26100.10716.amd64fre.xb_flt_rhea.261204-0325";

// makevbi layout: lnxnub is the "kernel", the Linux image is the only boot driver.
static const char kLayout[] =
    "[defines]\r\n"
    "_XOSBIN=$(_WIMBIN)\r\n"
    "_XOSDRV=$(_WIMDRV)\r\n"
    "_LNMKRN=$(_NTOS)\r\n"
    "\r\n"
    "[kernelhal]\r\n"
    "ntoskrnl.exe=$(_XOSBIN)\\$(_LNMKRN)\r\n"
    "\r\n"
    "[bootdrv]\r\n"
    "$(_XOSDRV)\\vmlinux.bin.dll\r\n";

static bool ReadFileBytes(const fs::path& p, std::vector<char>& out) {
    std::ifstream f(p, std::ios::binary);
    if (!f) return false;
    out.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
    return true;
}

static bool WriteFileBytes(const fs::path& p, const std::vector<char>& data) {
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    if (!f) return false;
    f.write(data.data(), static_cast<std::streamsize>(data.size()));
    return static_cast<bool>(f);
}

// Run a program, wait, and return its exit code (-1 if it could not start).
static int Run(const std::wstring& cmdline, const fs::path& cwd) {
    std::vector<wchar_t> buf(cmdline.begin(), cmdline.end());
    buf.push_back(L'\0');
    STARTUPINFOW si{};
    si.cb = sizeof(si);
    PROCESS_INFORMATION pi{};
    if (!CreateProcessW(nullptr, buf.data(), nullptr, nullptr, FALSE, 0, nullptr, cwd.c_str(), &si, &pi)) {
        std::fwprintf(stderr, L"Cannot start: %ls (error %lu)\n", cmdline.c_str(), GetLastError());
        return -1;
    }
    WaitForSingleObject(pi.hProcess, INFINITE);
    DWORD code = 1;
    GetExitCodeProcess(pi.hProcess, &code);
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    return static_cast<int>(code);
}

static std::wstring Q(const fs::path& p) { return L"\"" + p.wstring() + L"\""; }

static void Usage() {
    std::fprintf(stderr,
                 "Usage: makevbi-razor.exe --kernel <vmlinux.bin> --out <file.vbi> --tools <dir> "
                 "[--cmdline \"<line>\"] [--keep-temp]\n");
}

int wmain(int argc, wchar_t** argv) {
    fs::path kernel, out, tools;
    std::string cmdline = kDefaultCmdline;
    bool keepTemp = false;

    for (int i = 1; i < argc; ++i) {
        std::wstring a = argv[i];
        if (a == L"--kernel" && i + 1 < argc) kernel = argv[++i];
        else if (a == L"--out" && i + 1 < argc) out = argv[++i];
        else if (a == L"--tools" && i + 1 < argc) tools = argv[++i];
        else if (a == L"--cmdline" && i + 1 < argc) {
            const wchar_t* w = argv[++i];
            for (const wchar_t* c = w; *c; ++c) {
                if (*c < 0x20 || *c > 0x7E) {
                    std::fprintf(stderr, "--cmdline must be printable ASCII.\n");
                    return 1;
                }
            }
            int n = WideCharToMultiByte(CP_ACP, 0, w, -1, nullptr, 0, nullptr, nullptr);
            std::string s(static_cast<size_t>(n > 0 ? n - 1 : 0), '\0');
            if (n > 1) WideCharToMultiByte(CP_ACP, 0, w, -1, s.data(), n, nullptr, nullptr);
            cmdline = s;
        } else if (a == L"--keep-temp") keepTemp = true;
        else { Usage(); return 1; }
    }
    if (kernel.empty() || out.empty() || tools.empty()) { Usage(); return 1; }

    const size_t origLen = std::strlen(kOriginalCmdline);
    if (cmdline.size() > origLen) {
        std::fprintf(stderr, "--cmdline is %zu characters; the limit is %zu.\n", cmdline.size(), origLen);
        return 1;
    }

    const char* need[] = {"l2p.exe", "makevbi.exe", "apisethelp.dll", "lnxnub_nodebug.exe",
                          "kdvm.dll", "ApiSetSchema.dll"};
    for (const char* n : need) {
        if (!fs::exists(tools / n)) {
            std::fprintf(stderr, "Missing %s in %ls\n", n, tools.c_str());
            return 1;
        }
    }
    if (!fs::exists(kernel)) {
        std::fprintf(stderr, "Missing kernel %ls\n", kernel.c_str());
        return 1;
    }

    // 1. Work folder.
    fs::path work = fs::temp_directory_path() / (L"makevbi-razor-" + std::to_wstring(GetCurrentProcessId()));
    std::error_code ec;
    fs::remove_all(work, ec);
    fs::create_directories(work);
    for (const char* n : {"kdvm.dll", "ApiSetSchema.dll"}) fs::copy_file(tools / n, work / n);
    fs::copy_file(kernel, work / "vmlinux.bin");
    if (!WriteFileBytes(work / "layout.txt", std::vector<char>(kLayout, kLayout + std::strlen(kLayout)))) {
        std::fprintf(stderr, "Cannot write the layout file\n");
        return 1;
    }

    // 2. lnxnub copy with the new command line.
    std::vector<char> nub;
    if (!ReadFileBytes(tools / "lnxnub_nodebug.exe", nub)) {
        std::fprintf(stderr, "Cannot read lnxnub_nodebug.exe\n");
        return 1;
    }
    std::string padded = cmdline + std::string(origLen - cmdline.size(), ' ');
    int replaced = 0;
    for (size_t pos = 0; pos + origLen <= nub.size(); ++pos) {
        if (std::memcmp(nub.data() + pos, kOriginalCmdline, origLen) == 0) {
            std::memcpy(nub.data() + pos, padded.data(), origLen);
            ++replaced;
            pos += origLen - 1;
        }
    }
    if (replaced != 2) {
        std::fprintf(stderr, "Expected 2 copies of the command line in lnxnub_nodebug.exe, found %d.\n", replaced);
        return 1;
    }
    if (!WriteFileBytes(work / "lnxnub_nodebug.exe", nub)) {
        std::fprintf(stderr, "Cannot write the lnxnub copy\n");
        return 1;
    }

    // 3. l2p.
    if (Run(Q(tools / "l2p.exe") + L" -lk " + Q(work / "vmlinux.bin"), tools) != 0) {
        std::fprintf(stderr, "l2p.exe failed\n");
        return 1;
    }

    // 4. makevbi.
    std::wstring lab(kBuildLab, kBuildLab + std::strlen(kBuildLab));
    std::wstring mk = Q(tools / "makevbi.exe") + L" -gamecore -linux -noaslr -nodynthunk " +
                      Q(work / "layout.txt") + L" -o " + Q(fs::absolute(out)) +
                      L" -buildLab " + lab + L" -buildLabEx " + lab +
                      L" -D_WIMBIN=" + Q(work) + L" -D_WIMDRV=" + Q(work) + L" -D_NTOS=lnxnub_nodebug.exe";
    if (Run(mk, tools) != 0) {
        std::fprintf(stderr, "makevbi.exe failed\n");
        return 1;
    }

    if (!keepTemp) fs::remove_all(work, ec);
    std::printf("Built %ls\n  kernel:  %ls\n  cmdline: %s\n", fs::absolute(out).c_str(), kernel.c_str(), cmdline.c_str());
    return 0;
}
