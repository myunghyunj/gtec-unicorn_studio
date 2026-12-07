/* The checkout launcher uses its sibling project. The distributed launcher
   uses its signed resources and a per-user Python environment. */
#include <dlfcn.h>
#include <libgen.h>
#include <limits.h>
#include <mach-o/dyld.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

typedef int (*python_main)(int, char **);

/* These fixed shell commands run from the project root. Only the child stdout
   carries its single absolute path; installation diagnostics go to a log. */
static int read_path(const char *command, char *path, size_t size) {
    FILE *child = popen(command, "r");
    if (!child) return -1;
    size_t n = fread(path, 1, size, child);
    if (pclose(child) != 0 || n == 0 || n == size || path[0] != '/') return -1;
    path[n] = '\0';
    return 0;
}

static python_main venv_python_main(const char *python) {
    if (setenv("UNICORN_LAUNCH_PYTHON", python, 1) != 0) return NULL;
    char path[PATH_MAX];
    int result = read_path(
        "exec \"$UNICORN_LAUNCH_PYTHON\" -I -S -c 'import os,sysconfig;"
        "g=sysconfig.get_config_var;"
        "root=(g(\"PYTHONFRAMEWORKPREFIX\") if g(\"PYTHONFRAMEWORK\") else g(\"LIBDIR\"));"
        "print(os.path.join(root,g(\"LDLIBRARY\")),end=\"\")'", path, sizeof(path));
    unsetenv("UNICORN_LAUNCH_PYTHON");
    if (result != 0) return NULL;
    void *library = dlopen(path, RTLD_NOW | RTLD_GLOBAL);
    return library ? (python_main)dlsym(library, "Py_BytesMain") : NULL;
}

static int run_viewer(const char *bundle_exe, int argc, char **argv) {
    char directory[PATH_MAX], python[PATH_MAX], script[PATH_MAX];
    strlcpy(directory, bundle_exe, sizeof(directory));
    if (chdir(dirname(directory)) != 0) return -1;

#ifdef UNICORN_PACKAGED
    if (chdir("../Resources/runtime") != 0 || !realpath("view_eeg.py", script)) return -1;
    if (read_path("exec /bin/zsh -f scripts/setup_macos.command --bundle-python", python, sizeof(python)) != 0)
        return -4;
    const char *home = getenv("HOME");
    if (!home || chdir(home) != 0) return -1;
#else
    if (chdir("../../..") != 0 || !realpath("view_eeg.py", script)) return -1;
    if (access(".venv/bin/python", X_OK) != 0) return access(".", W_OK) == 0 ? -3 : -2;
    /* Keep the venv symlink in argv[0] for CPython prefix discovery. */
    if (!getcwd(python, sizeof(python)) ||
        strlcat(python, "/.venv/bin/python", sizeof(python)) >= sizeof(python)) return -1;
#endif

    char bundle_option[sizeof("unicorn_studio_bundle=") + PATH_MAX];
    snprintf(bundle_option, sizeof(bundle_option), "unicorn_studio_bundle=%s", bundle_exe);
    char **args = calloc((size_t)argc + 5, sizeof(*args));
    if (!args) return -1;
    args[0] = python;
    args[1] = "-B";
    args[2] = "-X";
    args[3] = bundle_option;
    args[4] = script;
    for (int i = 1; i < argc; ++i) args[i + 4] = argv[i];

    python_main run = venv_python_main(python);
    if (run) {
        int result = run(argc + 4, args);
        free(args);
#ifndef UNICORN_PACKAGED
        if (result != 0 && argc == 1 && access(".venv/.unicorn_setup_complete", R_OK) != 0)
            return access(".", W_OK) == 0 ? -3 : -2;
#endif
        return result;
    }
    /* Static-only CPython installs can still launch the viewer. */
    execv(python, args);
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
#ifdef UNICORN_PACKAGED
    const char *message = result == -4
        ? "Dependency setup failed. Check your internet connection and install uv or Python 3.12, then reopen gtec-Unicorn Studio. Setup details are in ~/Library/Application Support/gtec-Unicorn Studio/setup.log."
        : "The application is missing required files or could not launch Python. Copy gtec-Unicorn-Studio.app again from the disk image.";
#else
    const char *message = "Keep this development launcher in the project folder beside view_eeg.py and its Python environment.";
    if (result == -2) message = "Copy the source project to a writable folder and run gtec-Unicorn-Studio.command.";
    if (result == -3) message = "Run gtec-Unicorn-Studio.command once to install the development environment, then reopen the app.";
#endif
    fprintf(stderr, "gtec-Unicorn Studio could not start: %s\n", message);
    if (argc == 1) {
        const char *dialog = "on run argv\ndisplay alert \"gtec-Unicorn Studio could not start\" message (item 1 of argv) as critical\nend run";
        execl("/usr/bin/osascript", "osascript", "-e", dialog, message, (char *)NULL);
    }
    return 1;
}
