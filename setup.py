"""Include the repository-root viewer entry point alongside the modules in src/."""
from setuptools import setup
from setuptools.command.build_py import build_py


class BuildViewerModules(build_py):
    def find_modules(self):
        return [*super().find_modules(), ("", "view_eeg", "view_eeg.py")]


setup(cmdclass={"build_py": BuildViewerModules})
