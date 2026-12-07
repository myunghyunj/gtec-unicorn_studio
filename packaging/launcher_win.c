/* Native Windows x64 GUI launcher for gtec-Unicorn Studio (GNCL-compliant thin launcher).
 *
 * Launches `.venv\Scripts\pythonw.exe <install_dir>\view_eeg.py ...` with working
 * directory set to the user's Documents folder (so relative outputs never land in
 * `$INSTDIR`) without a console flash and without redistributing g.tec GNCL vendor
 * binaries. On first run — or whenever `.venv\.unicorn_setup_complete` is missing
 * or does not match the SHA-256 of `requirements.txt` — prompts the user to run
 * `scripts\setup_windows.ps1` while preserving ALL CLI arguments (e.g. `--simulate`).
 *
 * Build with MSVC x64:
 *   rc /fo packaging\unicorn_studio.res packaging\unicorn_studio.rc
 *   cl /nologo /O2 /W4 /DUNICODE /D_UNICODE /Fe:gtec-Unicorn-Studio.exe ^
 *      packaging\launcher_win.c packaging\unicorn_studio.res ^
 *      user32.lib shell32.lib ole32.lib uuid.lib bcrypt.lib /link /SUBSYSTEM:WINDOWS
 */

#define _CRT_SECURE_NO_WARNINGS
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <shellapi.h>
#include <shlobj.h>
#include <knownfolders.h>
#include <bcrypt.h>
#include <wchar.h>
#include <stdlib.h>
#include <string.h>

static int nt_ok(NTSTATUS status) {
    return status >= 0;
}

static int file_exists_w(const wchar_t *path) {
    DWORD attr = GetFileAttributesW(path);
    return (attr != INVALID_FILE_ATTRIBUTES) && !(attr & FILE_ATTRIBUTE_DIRECTORY);
}

static int dir_exists_w(const wchar_t *path) {
    DWORD attr = GetFileAttributesW(path);
    return (attr != INVALID_FILE_ATTRIBUTES) && ((attr & FILE_ATTRIBUTE_DIRECTORY) != 0);
}

static void resolve_user_work_dir(wchar_t *out, size_t cap, const wchar_t *fallback_dir) {
    PWSTR known_docs = NULL;
    HRESULT hr = SHGetKnownFolderPath(&FOLDERID_Documents, 0, NULL, &known_docs);
    if (SUCCEEDED(hr) && known_docs != NULL) {
        if (known_docs[0] != L'\0' && dir_exists_w(known_docs)) {
            _snwprintf(out, cap, L"%ls", known_docs);
            out[cap - 1] = L'\0';
            CoTaskMemFree(known_docs);
            return;
        }
        CoTaskMemFree(known_docs);
    }

    wchar_t *userprofile = (wchar_t *)calloc(cap, sizeof(wchar_t));
    if (userprofile) {
        DWORD n = GetEnvironmentVariableW(L"USERPROFILE", userprofile, (DWORD)cap);
        if (n > 0 && n < cap) {
            wchar_t *docs = (wchar_t *)calloc(cap, sizeof(wchar_t));
            if (docs) {
                _snwprintf(docs, cap, L"%ls\\Documents", userprofile);
                docs[cap - 1] = L'\0';
                if (dir_exists_w(docs)) {
                    _snwprintf(out, cap, L"%ls", docs);
                    out[cap - 1] = L'\0';
                    free(docs);
                    free(userprofile);
                    return;
                }
                free(docs);
            }
            if (dir_exists_w(userprofile)) {
                _snwprintf(out, cap, L"%ls", userprofile);
                out[cap - 1] = L'\0';
                free(userprofile);
                return;
            }
        }
        free(userprofile);
    }

    _snwprintf(out, cap, L"%ls", fallback_dir);
    out[cap - 1] = L'\0';
}

static int sha256_file_hex(const wchar_t *path, char out_hex[65]) {
    static const char hex_digits[] = "0123456789abcdef";
    HANDLE hFile = INVALID_HANDLE_VALUE;
    BCRYPT_ALG_HANDLE hAlg = NULL;
    BCRYPT_HASH_HANDLE hHash = NULL;
    PUCHAR hash_obj = NULL;
    DWORD obj_len = 0;
    DWORD hash_len = 0;
    DWORD cb_data = 0;
    UCHAR digest[32];
    UCHAR io_buf[16384];
    int ok = 0;

    hFile = CreateFileW(
        path,
        GENERIC_READ,
        FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
        NULL,
        OPEN_EXISTING,
        FILE_ATTRIBUTE_NORMAL,
        NULL
    );
    if (hFile == INVALID_HANDLE_VALUE) {
        goto cleanup;
    }

    if (!nt_ok(BCryptOpenAlgorithmProvider(&hAlg, BCRYPT_SHA256_ALGORITHM, NULL, 0))) {
        goto cleanup;
    }
    if (!nt_ok(BCryptGetProperty(hAlg, BCRYPT_OBJECT_LENGTH, (PUCHAR)&obj_len, sizeof(obj_len), &cb_data, 0))) {
        goto cleanup;
    }
    if (!nt_ok(BCryptGetProperty(hAlg, BCRYPT_HASH_LENGTH, (PUCHAR)&hash_len, sizeof(hash_len), &cb_data, 0)) ||
        hash_len != 32) {
        goto cleanup;
    }
    hash_obj = (PUCHAR)calloc(obj_len, 1);
    if (!hash_obj) {
        goto cleanup;
    }
    if (!nt_ok(BCryptCreateHash(hAlg, &hHash, hash_obj, obj_len, NULL, 0, 0))) {
        goto cleanup;
    }

    for (;;) {
        DWORD bytes_read = 0;
        if (!ReadFile(hFile, io_buf, (DWORD)sizeof(io_buf), &bytes_read, NULL)) {
            goto cleanup;
        }
        if (bytes_read == 0) {
            break;
        }
        if (!nt_ok(BCryptHashData(hHash, io_buf, bytes_read, 0))) {
            goto cleanup;
        }
    }

    if (!nt_ok(BCryptFinishHash(hHash, digest, 32, 0))) {
        goto cleanup;
    }
    for (size_t i = 0; i < 32; ++i) {
        out_hex[i * 2] = hex_digits[(digest[i] >> 4) & 0x0F];
        out_hex[i * 2 + 1] = hex_digits[digest[i] & 0x0F];
    }
    out_hex[64] = '\0';
    ok = 1;

cleanup:
    if (hHash) BCryptDestroyHash(hHash);
    if (hash_obj) free(hash_obj);
    if (hAlg) BCryptCloseAlgorithmProvider(hAlg, 0);
    if (hFile != INVALID_HANDLE_VALUE) CloseHandle(hFile);
    return ok;
}

static char ascii_tolower(char ch) {
    if (ch >= 'A' && ch <= 'Z') return (char)(ch + ('a' - 'A'));
    return ch;
}

static int setup_stamp_matches(const wchar_t *req_path, const wchar_t *stamp_path) {
    char expected_hex[65];
    if (!sha256_file_hex(req_path, expected_hex)) {
        return 0;
    }

    HANDLE hFile = CreateFileW(
        stamp_path,
        GENERIC_READ,
        FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
        NULL,
        OPEN_EXISTING,
        FILE_ATTRIBUTE_NORMAL,
        NULL
    );
    if (hFile == INVALID_HANDLE_VALUE) {
        return 0;
    }

    char buf[129];
    DWORD bytes_read = 0;
    BOOL read_ok = ReadFile(hFile, buf, (DWORD)(sizeof(buf) - 1), &bytes_read, NULL);
    CloseHandle(hFile);
    if (!read_ok || bytes_read < 64) {
        return 0;
    }
    buf[bytes_read] = '\0';

    size_t start = 0;
    if (bytes_read >= 3 &&
        (unsigned char)buf[0] == 0xEF &&
        (unsigned char)buf[1] == 0xBB &&
        (unsigned char)buf[2] == 0xBF) {
        start = 3;
    }
    while (start < bytes_read &&
           (buf[start] == ' ' || buf[start] == '\t' || buf[start] == '\r' || buf[start] == '\n')) {
        ++start;
    }
    size_t end = bytes_read;
    while (end > start &&
           (buf[end - 1] == ' ' || buf[end - 1] == '\t' || buf[end - 1] == '\r' || buf[end - 1] == '\n')) {
        --end;
    }
    if ((end - start) != 64) {
        return 0;
    }
    for (size_t i = 0; i < 64; ++i) {
        if (ascii_tolower(buf[start + i]) != expected_hex[i]) {
            return 0;
        }
    }
    return 1;
}

static wchar_t *base64_encode_to_w(const unsigned char *data, size_t len) {
    static const wchar_t table[] =
        L"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    size_t out_len = ((len + 2) / 3) * 4;
    wchar_t *out = (wchar_t *)calloc(out_len + 1, sizeof(wchar_t));
    if (!out) return NULL;
    size_t j = 0;
    for (size_t i = 0; i < len; i += 3) {
        unsigned int a = data[i];
        unsigned int b = (i + 1 < len) ? data[i + 1] : 0;
        unsigned int c = (i + 2 < len) ? data[i + 2] : 0;
        unsigned int triple = (a << 16) | (b << 8) | c;
        out[j++] = table[(triple >> 18) & 0x3F];
        out[j++] = table[(triple >> 12) & 0x3F];
        out[j++] = (i + 1 < len) ? table[(triple >> 6) & 0x3F] : L'=';
        out[j++] = (i + 2 < len) ? table[triple & 0x3F] : L'=';
    }
    out[j] = L'\0';
    return out;
}

static wchar_t *encode_forward_args_b64(int argc, LPWSTR *argv) {
    if (argc <= 1 || !argv) return NULL;
    size_t total = 0;
    for (int i = 1; i < argc; ++i) {
        int needed = WideCharToMultiByte(CP_UTF8, 0, argv[i], -1, NULL, 0, NULL, NULL);
        if (needed <= 0) return NULL;
        total += (size_t)needed;
    }
    unsigned char *raw = (unsigned char *)calloc(total, 1);
    if (!raw) return NULL;
    size_t offset = 0;
    for (int i = 1; i < argc; ++i) {
        int written = WideCharToMultiByte(
            CP_UTF8, 0, argv[i], -1, (LPSTR)(raw + offset), (int)(total - offset), NULL, NULL
        );
        if (written <= 0) {
            free(raw);
            return NULL;
        }
        offset += (size_t)written;
    }
    wchar_t *b64 = base64_encode_to_w(raw, offset);
    free(raw);
    return b64;
}

static size_t append_quoted_arg(wchar_t *dst, size_t cap, size_t pos, const wchar_t *arg) {
    if (pos + 2 >= cap) return cap;
    if (pos > 0) dst[pos++] = L' ';
    dst[pos++] = L'"';
    for (const wchar_t *p = arg; *p; ++p) {
        size_t backslashes = 0;
        while (*p == L'\\') {
            ++backslashes;
            ++p;
        }
        if (*p == L'\0') {
            for (size_t i = 0; i < backslashes * 2 && pos + 1 < cap; ++i) dst[pos++] = L'\\';
            break;
        } else if (*p == L'"') {
            for (size_t i = 0; i < backslashes * 2 + 1 && pos + 1 < cap; ++i) dst[pos++] = L'\\';
            if (pos + 1 < cap) dst[pos++] = L'"';
        } else {
            for (size_t i = 0; i < backslashes && pos + 1 < cap; ++i) dst[pos++] = L'\\';
            if (pos + 1 < cap) dst[pos++] = *p;
        }
    }
    if (pos + 1 < cap) dst[pos++] = L'"';
    dst[pos] = L'\0';
    return pos;
}

static int launch_process(const wchar_t *work_dir, wchar_t *cmdline, int wait_for_exit) {
    STARTUPINFOW si;
    PROCESS_INFORMATION pi;
    ZeroMemory(&si, sizeof(si));
    ZeroMemory(&pi, sizeof(pi));
    si.cb = sizeof(si);
    if (!CreateProcessW(NULL, cmdline, NULL, NULL, FALSE, 0, NULL, work_dir, &si, &pi)) {
        return -1;
    }
    DWORD exit_code = 0;
    if (wait_for_exit) {
        WaitForSingleObject(pi.hProcess, INFINITE);
        GetExitCodeProcess(pi.hProcess, &exit_code);
    }
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    return (int)exit_code;
}

int WINAPI wWinMain(HINSTANCE hInstance, HINSTANCE hPrevInstance, PWSTR lpCmdLine, int nCmdShow) {
    (void)hInstance;
    (void)hPrevInstance;
    (void)lpCmdLine;
    (void)nCmdShow;

    wchar_t exe_path[32768];
    DWORD len = GetModuleFileNameW(NULL, exe_path, (DWORD)(sizeof(exe_path) / sizeof(exe_path[0])));
    if (len == 0 || len >= (sizeof(exe_path) / sizeof(exe_path[0]))) {
        MessageBoxW(NULL, L"Could not resolve gtec-Unicorn-Studio.exe location.", L"gtec-Unicorn Studio", MB_OK | MB_ICONERROR);
        return 1;
    }

    wchar_t *slash = wcsrchr(exe_path, L'\\');
    if (!slash) {
        MessageBoxW(NULL, L"Invalid gtec-Unicorn-Studio.exe directory.", L"gtec-Unicorn Studio", MB_OK | MB_ICONERROR);
        return 1;
    }
    *slash = L'\0';

    wchar_t *view_script = (wchar_t *)calloc(32768, sizeof(wchar_t));
    wchar_t *pythonw_path = (wchar_t *)calloc(32768, sizeof(wchar_t));
    wchar_t *python_path = (wchar_t *)calloc(32768, sizeof(wchar_t));
    wchar_t *setup_script = (wchar_t *)calloc(32768, sizeof(wchar_t));
    wchar_t *req_path = (wchar_t *)calloc(32768, sizeof(wchar_t));
    wchar_t *stamp_path = (wchar_t *)calloc(32768, sizeof(wchar_t));
    wchar_t *work_dir = (wchar_t *)calloc(32768, sizeof(wchar_t));
    if (!view_script || !pythonw_path || !python_path || !setup_script || !req_path || !stamp_path || !work_dir) {
        free(view_script);
        free(pythonw_path);
        free(python_path);
        free(setup_script);
        free(req_path);
        free(stamp_path);
        free(work_dir);
        return 1;
    }

    _snwprintf(view_script, 32768, L"%ls\\view_eeg.py", exe_path);
    _snwprintf(pythonw_path, 32768, L"%ls\\.venv\\Scripts\\pythonw.exe", exe_path);
    _snwprintf(python_path, 32768, L"%ls\\.venv\\Scripts\\python.exe", exe_path);
    _snwprintf(setup_script, 32768, L"%ls\\scripts\\setup_windows.ps1", exe_path);
    _snwprintf(req_path, 32768, L"%ls\\requirements.txt", exe_path);
    _snwprintf(stamp_path, 32768, L"%ls\\.venv\\.unicorn_setup_complete", exe_path);

    if (!file_exists_w(view_script)) {
        MessageBoxW(
            NULL,
            L"Keep gtec-Unicorn-Studio.exe in the project folder beside view_eeg.py and its Python environment.",
            L"gtec-Unicorn Studio could not start",
            MB_OK | MB_ICONERROR
        );
        free(view_script);
        free(pythonw_path);
        free(python_path);
        free(setup_script);
        free(req_path);
        free(stamp_path);
        free(work_dir);
        return 1;
    }

    int argc = 0;
    LPWSTR *argv = CommandLineToArgvW(GetCommandLineW(), &argc);
    int use_console_python = 0;
    for (int i = 1; i < argc; ++i) {
        if (wcscmp(argv[i], L"--help") == 0 || wcscmp(argv[i], L"-h") == 0) {
            use_console_python = 1;
        }
    }

    const wchar_t *py_exe = NULL;
    if (use_console_python && file_exists_w(python_path)) {
        py_exe = python_path;
    } else if (file_exists_w(pythonw_path)) {
        py_exe = pythonw_path;
    } else if (file_exists_w(python_path)) {
        py_exe = python_path;
    }

    int env_ready = (py_exe != NULL) && setup_stamp_matches(req_path, stamp_path);
    if (!env_ready) {
        if (file_exists_w(setup_script)) {
            const wchar_t *prompt_msg = (py_exe == NULL)
                ? L"Python environment (.venv) is not set up yet.\n\n"
                  L"Run first-time setup now? This installs PySide6, gpype 4.2.0, and gtec-unicorn 2.0.0 "
                  L"directly from PyPI into .venv (g.tec Non-Commercial License, no Unicorn device license code required)."
                : L"Python environment (.venv) is incomplete or out of date with requirements.txt.\n\n"
                  L"Run setup now to reconcile dependencies and launch gtec-Unicorn Studio?";
            int choice = MessageBoxW(
                NULL,
                prompt_msg,
                L"gtec-Unicorn Studio — Setup",
                MB_YESNO | MB_ICONINFORMATION
            );
            if (choice == IDYES) {
                wchar_t *setup_cmd = (wchar_t *)calloc(32768, sizeof(wchar_t));
                if (setup_cmd) {
                    size_t p = 0;
                    p = append_quoted_arg(setup_cmd, 32768, p, L"powershell.exe");
                    p = append_quoted_arg(setup_cmd, 32768, p, L"-NoProfile");
                    p = append_quoted_arg(setup_cmd, 32768, p, L"-ExecutionPolicy");
                    p = append_quoted_arg(setup_cmd, 32768, p, L"Bypass");
                    p = append_quoted_arg(setup_cmd, 32768, p, L"-File");
                    p = append_quoted_arg(setup_cmd, 32768, p, setup_script);
                    p = append_quoted_arg(setup_cmd, 32768, p, L"-Launch");
                    if (argc > 1) {
                        wchar_t *b64_args = encode_forward_args_b64(argc, argv);
                        if (b64_args) {
                            p = append_quoted_arg(setup_cmd, 32768, p, L"-LaunchArgsB64");
                            p = append_quoted_arg(setup_cmd, 32768, p, b64_args);
                            free(b64_args);
                        }
                    }
                    launch_process(exe_path, setup_cmd, 0);
                    free(setup_cmd);
                }
            }
        } else {
            MessageBoxW(
                NULL,
                L"Python virtual environment (.venv\\Scripts\\pythonw.exe) is missing or incomplete.\n"
                L"Run: python -m venv .venv && .venv\\Scripts\\python -m pip install -r requirements.txt",
                L"gtec-Unicorn Studio could not start",
                MB_OK | MB_ICONERROR
            );
        }
        if (argv) LocalFree(argv);
        free(view_script);
        free(pythonw_path);
        free(python_path);
        free(setup_script);
        free(req_path);
        free(stamp_path);
        free(work_dir);
        return 0;
    }

    const size_t cmd_cap = 32768;
    wchar_t *cmdline = (wchar_t *)calloc(cmd_cap, sizeof(wchar_t));
    if (!cmdline) {
        if (argv) LocalFree(argv);
        free(view_script);
        free(pythonw_path);
        free(python_path);
        free(setup_script);
        free(req_path);
        free(stamp_path);
        free(work_dir);
        return 1;
    }

    size_t pos = 0;
    pos = append_quoted_arg(cmdline, cmd_cap, pos, py_exe);
    pos = append_quoted_arg(cmdline, cmd_cap, pos, L"-B");
    pos = append_quoted_arg(cmdline, cmd_cap, pos, view_script);
    for (int i = 1; i < argc; ++i) {
        pos = append_quoted_arg(cmdline, cmd_cap, pos, argv[i]);
    }
    if (argv) LocalFree(argv);

    resolve_user_work_dir(work_dir, 32768, exe_path);
    int rc = launch_process(work_dir, cmdline, use_console_python);
    free(cmdline);
    free(view_script);
    free(pythonw_path);
    free(python_path);
    free(setup_script);
    free(req_path);
    free(stamp_path);
    free(work_dir);
    if (rc < 0) {
        MessageBoxW(
            NULL,
            L"Failed to start Python from .venv\\Scripts\\. Try re-running scripts\\setup_windows.ps1.",
            L"gtec-Unicorn Studio could not start",
            MB_OK | MB_ICONERROR
        );
        return 1;
    }
    return use_console_python ? rc : 0;
}
