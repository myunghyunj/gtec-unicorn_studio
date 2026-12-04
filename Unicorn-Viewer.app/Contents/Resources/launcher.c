/* Build from the project root with:
   cc -Os Unicorn-Viewer.app/Contents/Resources/launcher.c -o Unicorn-Viewer.app/Contents/MacOS/UnicornViewer */
#include <dlfcn.h>
#include <libgen.h>
#include <limits.h>
#include <mach-o/dyld.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

typedef int (*python_main)(int, char **);

static python_main venv_python_main(void) {
    /* Ask the venv which shared library matches this exact interpreter. The
       probe takes no user arguments and skips environment and site imports. */
    FILE *probe = popen(
        "exec .venv/bin/python -I -S -c 'import os,sysconfig;"
        "g=sysconfig.get_config_var;"
        "root=(g(\"PYTHONFRAMEWORKPREFIX\") if g(\"PYTHONFRAMEWORK\") else g(\"LIBDIR\"));"
        "print(os.path.join(root,g(\"LDLIBRARY\")),end=\"\")'", "r");
    if (!probe) return NULL;
    char path[PATH_MAX];
    size_t n = fread(path, 1, sizeof(path), probe);
    if (pclose(probe) != 0 || n == 0 || n == sizeof(path) || path[0] != '/') return NULL;
    path[n] = '\0';
    /* Extension modules import CPython symbols from the global namespace. */
    void *library = dlopen(path, RTLD_NOW | RTLD_GLOBAL);
    return library ? (python_main)dlsym(library, "Py_BytesMain") : NULL;
}

static int run_viewer(const char *bundle_exe, int argc, char **argv) {
    char directory[PATH_MAX];
    strlcpy(directory, bundle_exe, sizeof(directory));
    if (chdir(dirname(directory)) != 0 || chdir("../../..") != 0 ||
        access("view_eeg.py", R_OK) != 0) return -1;
    if (access(".venv/bin/python", X_OK) != 0) {
        return (access(".", W_OK) == 0) ? -3 : -2;
    }

    /* Keep the venv symlink in argv[0] for CPython prefix discovery. */
    char venv_python[PATH_MAX];
    const char suffix[] = "/.venv/bin/python";
    if (!getcwd(venv_python, sizeof(venv_python) - strlen(suffix))) return -1;
    strcat(venv_python, suffix);

    char bundle_option[sizeof("unicorn_viewer_bundle=") + PATH_MAX];
    snprintf(bundle_option, sizeof(bundle_option), "unicorn_viewer_bundle=%s", bundle_exe);
    char **args = calloc((size_t)argc + 4, sizeof(*args));
    if (!args) return -1;
    args[0] = venv_python;
    args[1] = "-X";
    args[2] = bundle_option;
    args[3] = "view_eeg.py";
    for (int i = 1; i < argc; ++i) args[i + 3] = argv[i];

    python_main run = venv_python_main();
    if (run) {
        int result = run(argc + 3, args);
        free(args);
        if (result != 0 && argc == 1 && access(".venv/.unicorn_setup_complete", R_OK) != 0) {
            return (access(".", W_OK) == 0) ? -3 : -2;
        }
        return result;
    }
    /* Static-only CPython installs can still launch the viewer. */
    execv(venv_python, args);
    free(args);
    return -1;
}

int main(int argc, char **argv) {
    char path[PATH_MAX], bundle_exe[PATH_MAX];
    uint32_t capacity = sizeof(path);
    int result = -1;
    if (_NSGetExecutablePath(path, &capacity) == 0 && realpath(path, bundle_exe)) {
        result = run_viewer(bundle_exe, argc, argv);
        if (result >= 0) return result;
    }
    const char *alert_script =
        "display alert \"Unicorn Viewer could not start\" message \"Keep this launcher in the project folder beside view_eeg.py and its Python environment.\" as critical";
    if (result == -2) {
        alert_script =
            "display alert \"Copy Unicorn Viewer to a writable folder first\" message \"You opened Unicorn-Viewer.app from a read-only folder or .dmg disk image. Drag the entire 'Unicorn Viewer' folder to Applications (or another writable folder), then double-click Unicorn-Viewer.command once to set up .venv.\" as critical";
    } else if (result == -3) {
        alert_script =
            "display alert \"First-time Python setup required\" message \"Python environment (.venv) is not set up yet. Double-click Unicorn-Viewer.command (or scripts/setup_macos.command) once to install dependencies from PyPI, then open Unicorn-Viewer.app.\" as critical";
    }
    execl("/usr/bin/osascript", "osascript", "-e", alert_script, (char *)NULL);
    return 1;
}
