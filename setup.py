import multiprocessing
import json
import logging
import os
import platform
import stat
import subprocess
import sys
from pathlib import Path
from typing import Union

import torch
from setuptools import Extension, find_packages, setup
from setuptools.command.build_clib import build_clib
from setuptools.command.build_ext import build_ext
from setuptools.command.develop import develop
from setuptools.errors import OptionError
from packaging.version import Version

BASE_DIR = os.path.dirname(os.path.realpath(__file__))
VERSION = "1.0.0"

_a5_flag = "--a5" in sys.argv or "--A5" in sys.argv
for _flag in ("--a5", "--A5"):
    if _flag in sys.argv:
        sys.argv.remove(_flag)
detect_use_arch35 = os.environ.get("USE_ARCH35", "false").lower() == "true" or _a5_flag

BUILD_PREFIX = os.environ.get("BUILD_PREFIX", "")
if "bdist_wheel" in sys.argv:
    for _index, _arg in enumerate(sys.argv):
        if _arg.startswith("--prefix="):
            BUILD_PREFIX = _arg.split("=", 1)[1]
            del sys.argv[_index]
            break
        if _arg == "--prefix":
            if _index + 1 >= len(sys.argv):
                raise SystemExit("--prefix requires a value")
            BUILD_PREFIX = sys.argv[_index + 1]
            del sys.argv[_index : _index + 2]
            break


def which(thefile):
    path = os.environ.get("PATH", os.defpath).split(os.pathsep)
    for d in path:
        fname = os.path.join(d, thefile)
        fnames = [fname]
        if sys.platform == "win32":
            exts = os.environ.get("PATHEXT", "").split(os.pathsep)
            fnames += [fname + ext for ext in exts]
        for name in fnames:
            if os.access(name, os.F_OK | os.X_OK) and not os.path.isdir(name):
                return name
    return None


def get_cmake_command():
    def _get_version(cmd):
        for line in subprocess.check_output([cmd, "--version"]).decode("utf-8").split("\n"):
            if "version" in line:
                return Version(line.strip().split(" ")[2])
        raise RuntimeError("no version found")

    "Returns cmake command."
    cmake_command = "cmake"
    if platform.system() == "Windows":
        return cmake_command
    cmake3 = which("cmake3")
    cmake = which("cmake")
    if cmake3 is not None and _get_version(cmake3) >= Version("3.19.0"):
        cmake_command = "cmake3"
        return cmake_command
    elif cmake is not None and _get_version(cmake) >= Version("3.19.0"):
        return cmake_command
    else:
        raise RuntimeError("no cmake or cmake3 with version >= 3.19.0 found")


def record_compile_commands(build_temp: str, stage: int) -> None:
    compile_commands = Path(build_temp) / "compile_commands.json"
    if not compile_commands.exists():
        return

    stage_compile_commands = Path(build_temp) / f"compile_commands_stage{stage}.json"
    stage_compile_commands.write_text(compile_commands.read_text(encoding="utf-8"), encoding="utf-8")


def merge_compile_commands(build_temp: str) -> None:
    merged = []
    seen = set()
    for path in sorted(Path(build_temp).glob("compile_commands_stage*.json")):
        for item in json.loads(path.read_text(encoding="utf-8")):
            key = (item.get("file"), item.get("directory"), item.get("command") or tuple(item.get("arguments", [])))
            if key in seen:
                continue
            seen.add(key)
            merged.append(item)

    if merged:
        Path(BASE_DIR, "compile_commands.json").write_text(json.dumps(merged, indent=2) + "\n", encoding="utf-8")


def get_mx_driving_dir(command) -> str:
    build_py = command.get_finalized_command("build_py")
    is_develop = getattr(command, "editable_mode", False) or not build_py.build_lib
    if is_develop:
        build_root = BASE_DIR
    else:
        build_root = os.path.join(BASE_DIR, build_py.build_lib)
    return os.path.join(build_root, build_py.get_package_dir("mx_driving"))


def get_cmake_build_type(debug: bool) -> str:
    return os.environ.get("MX_DRIVING_BUILD_TYPE", "Debug" if debug else "Release")


class CPPLibBuild(build_clib):
    editable_mode = False

    def initialize_options(self) -> None:
        super().initialize_options()
        self.kernel_name = None

    def run(self) -> None:
        cmake = get_cmake_command()
        if not cmake:
            raise RuntimeError("CMake must be installed to build the libraries")
        self.cmake = cmake

        mx_driving_dir = get_mx_driving_dir(self)
        if not os.path.exists(mx_driving_dir):
            os.makedirs(mx_driving_dir)

        use_arch35 = "ON" if detect_use_arch35 else "OFF"
        cmake_args = [
            "--preset=default",
            f"-DCMAKE_BUILD_TYPE={get_cmake_build_type(self.debug)}",
            "-B",
            self.build_temp,
            f"-DMX_DRIVING_PATH={mx_driving_dir}",
            f"-DKERNEL_NAME={self.kernel_name if self.kernel_name else '*'}",
            f"-DUSE_ARCH35={use_arch35}",
        ]

        max_jobs = os.getenv("MAX_JOBS") or str(multiprocessing.cpu_count())
        build_args = ["--build", self.build_temp, f"-j{max_jobs}"]

        for stage in range(2):
            subprocess.check_call(
                [self.cmake, BASE_DIR] + cmake_args + ["-DBUILD_STAGE=" + str(stage)],
                cwd=BASE_DIR,
                env=os.environ,
            )
            subprocess.check_call(
                [self.cmake] + build_args,
                cwd=BASE_DIR,
                env=os.environ,
            )
            record_compile_commands(self.build_temp, stage)
            merge_compile_commands(self.build_temp)


class ExtBuild(build_ext):
    def run(self) -> None:
        cmake = get_cmake_command()
        if not cmake:
            raise RuntimeError("CMake must be installed to build the libraries")
        self.cmake = cmake

        mx_driving_dir = get_mx_driving_dir(self)
        if not os.path.exists(mx_driving_dir):
            os.makedirs(mx_driving_dir)

        ext_cxx_flags = ["-std=c++17"]
        for name in ["COMPILER_TYPE", "STDLIB", "BUILD_ABI"]:
            val = getattr(torch._C, f"_PYBIND11_{name}", "")
            if val:
                ext_cxx_flags.append(f"-D_PYBIND11_{name}={val}")

        use_arch35 = "ON" if detect_use_arch35 else "OFF"
        cmake_args = [
            "--preset=default",
            f"-DCMAKE_BUILD_TYPE={get_cmake_build_type(self.debug)}",
            "-B",
            self.build_temp,
            f"-DMX_DRIVING_PATH={mx_driving_dir}",
            f"-DEXT_CXX_FLAGS={' '.join(ext_cxx_flags)}",
            f"-DPython3_EXECUTABLE={sys.executable}",
            f"-DUSE_ARCH35={use_arch35}",
        ]
        if Version(torch.__version__) < Version("2.1.0"):
            cmake_args.append("-DCOMPILE_WITH_XLA:BOOL=ON")

        if torch.compiled_with_cxx11_abi():
            cmake_args.append("-DABI=1")
        else:
            cmake_args.append("-DABI=0")

        max_jobs = os.getenv("MAX_JOBS") or str(multiprocessing.cpu_count())
        build_args = ["--build", self.build_temp, f"-j{max_jobs}"]

        subprocess.check_call(
            [self.cmake, BASE_DIR] + cmake_args + ["-DBUILD_STAGE=2"],
            cwd=BASE_DIR,
            env=os.environ,
        )
        subprocess.check_call(
            [self.cmake] + build_args,
            cwd=BASE_DIR,
            env=os.environ,
        )
        record_compile_commands(self.build_temp, 2)
        merge_compile_commands(self.build_temp)


class DevelopBuild(develop):
    user_options = develop.user_options + [
        ("kernel-name=", None, "Build the single kernel with the specified name"),
        ("release", None, "Build the release version"),
    ]

    def initialize_options(self) -> None:
        super().initialize_options()
        self.kernel_name = None
        self.release = False

    def finalize_options(self) -> None:
        # Older setuptools fills these fields with computed installation paths.
        # Capture the configured values before finalization to avoid forwarding
        # those defaults as explicit pip destinations.
        self._explicit_install_dir = self.install_dir
        self._explicit_prefix = self.prefix
        super().finalize_options()

    def run(self) -> None:
        if getattr(self, "uninstall", False):
            raise OptionError("develop --uninstall is unsupported; use 'python -m pip uninstall mx_driving'")
        if self.dry_run:
            self.announce("Dry run: skipping develop installation/build.", level=logging.INFO)
            return
        if self.kernel_name:
            self.install_for_development()
            return

        command = [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-e",
            ".",
            "--use-pep517",
            "--no-build-isolation",
        ]
        if self.no_deps:
            command.append("--no-deps")
        if self.user:
            command.append("--user")
        if self._explicit_prefix:
            command.extend(["--prefix", self._explicit_prefix])
        if self._explicit_install_dir:
            command.extend(["--target", self._explicit_install_dir])
        if self.index_url:
            command.extend(["--index-url", self.index_url])

        child_env = os.environ.copy()
        child_env["USE_ARCH35"] = "true" if detect_use_arch35 else "false"
        child_env["MX_DRIVING_BUILD_TYPE"] = "Release" if self.release else "Debug"
        subprocess.check_call(command, cwd=BASE_DIR, env=child_env)

    def install_for_development(self) -> None:
        self.reinitialize_command("build_py", build_lib="")
        self.reinitialize_command("build_clib", kernel_name=self.kernel_name, debug=not self.release)
        self.reinitialize_command("build_ext", debug=not self.release)

        if self.kernel_name:
            self.run_command("build_clib")
            return

        self.run_command("egg_info")
        self.run_command("build_clib")
        self.run_command("build_ext")

        if not self.dry_run:
            with os.fdopen(
                os.open(self.egg_link, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, stat.S_IWUSR | stat.S_IRUSR),
                "w",
                encoding="utf-8",
            ) as f:
                f.write(self.egg_path + "\n" + self.setup_path)
        self.process_distribution(None, self.dist, not self.no_deps)


def get_sha(pytorch_root: Union[str, Path]) -> str:
    try:
        return (
            subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=pytorch_root).decode("ascii").strip()  # nosec B607
        )
    except Exception:
        return "Unknown"


def _apply_build_prefix(version: str, prefix: str) -> str:
    if "+" in version:
        release, local = version.split("+", 1)
    else:
        release, local = version, ""
    parts = release.split(".")
    if len(parts) >= 3 and parts[0] == "1" and parts[1] == "0":
        if parts[2] == "0":
            base = "1.0.0"
            stamp = ".".join(parts[3:])
        else:
            base = "1.0.0"
            stamp = ".".join(parts[2:])
    elif release == "1.0":
        base = "1.0.0"
        stamp = ""
    else:
        base = release
        stamp = ""
    if stamp.startswith("git") and not local:
        local = stamp
        stamp = ""
    result = base
    if stamp:
        if prefix and stamp.startswith(prefix):
            result += "." + stamp
        else:
            result += "." + prefix + stamp
    elif prefix:
        result += "." + prefix
    if local:
        result += "+" + local
    return result


sha = get_sha(BASE_DIR)
if not os.getenv("BUILD_WITHOUT_SHA"):
    VERSION += "+git" + sha[:7]
VERSION = _apply_build_prefix(VERSION, BUILD_PREFIX)

setup(
    name="mx_driving",
    version=VERSION,
    description="A Library of acceleration for autonomous driving systems on Ascend-NPU.",
    keywords="mx_driving",
    ext_modules=[Extension("mx_driving._C", sources=[])],
    author="Ascend Contributors",
    libraries=[("mx_driving", {"sources": []})],
    cmdclass={
        "build_clib": CPPLibBuild,
        "build_ext": ExtBuild,
        "develop": DevelopBuild,
    },
    packages=find_packages(),
    include_package_data=True,
)
