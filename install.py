#install.py  Cross-platform isolated installer for HEPHAESTUS (macOS, Linux, Windows)
# Installs into ~/.hephaestus without touching global Python, builds the C99 kernel, and links `hephaestus`.

import argparse
import os
import platform
import shutil
import stat
import subprocess
import sys
import venv


def _rmtree_force(path):
    def _on_error(func, target, _exc):
        try:
            os.chmod(target, stat.S_IWRITE)
            func(target)
        except OSError:
            pass

    if os.path.exists(path):
        shutil.rmtree(path, onerror=_on_error)


def _paths():
    home = os.path.abspath(os.path.expanduser(os.environ.get("HEPHAESTUS_HOME", "~/.hephaestus")))
    bin_dir = os.path.abspath(os.path.expanduser(os.environ.get("HEPHAESTUS_BIN", "~/.local/bin")))
    scripts_dir = os.path.join(home, "Scripts" if os.name == "nt" else "bin")
    py_exe = os.path.join(scripts_dir, "python.exe" if os.name == "nt" else "python")
    return home, bin_dir, scripts_dir, py_exe


def _norm_dir(path):
    return os.path.normcase(os.path.normpath(os.path.abspath(os.path.expanduser(path))))


def _on_path(directory):
    norm = _norm_dir(directory)
    entries = os.environ.get("PATH", "").split(os.pathsep)
    return any(_norm_dir(p) == norm for p in entries if p.strip())


def _prompt_add_path(target_dir, mode=None):
    if mode is True:
        return True
    if mode is False:
        return False
    if not sys.stdin.isatty():
        return False
    try:
        answer = input(f"Add {target_dir} to your user PATH so `hephaestus` works in new terminals? [Y/n]: ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        print()
        return False
    return answer in ("", "y", "yes")


def _broadcast_env_change():
    if os.name != "nt":
        return
    try:
        import ctypes
        HWND_BROADCAST = 0xFFFF
        WM_SETTINGCHANGE = 0x001A
        SMTO_ABORTIFHUNG = 0x0002
        ctypes.windll.user32.SendMessageTimeoutW(
            HWND_BROADCAST, WM_SETTINGCHANGE, 0, "Environment", SMTO_ABORTIFHUNG, 5000, None
        )
    except Exception:
        pass


def _merge_path_entries(current_raw, target_dir, remove=False):
    target_norm = _norm_dir(target_dir)
    entries = [p for p in (current_raw or "").split(";") if p.strip()]
    kept = [p for p in entries if _norm_dir(p) != target_norm]
    if remove:
        return ";".join(kept), len(kept) != len(entries)
    if len(kept) != len(entries):
        return current_raw, False
    kept.append(target_dir)
    return ";".join(kept), True


def _update_windows_user_path(directory, remove=False):
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Environment", 0, winreg.KEY_READ | winreg.KEY_SET_VALUE) as key:
            try:
                current, reg_type = winreg.QueryValueEx(key, "Path")
            except FileNotFoundError:
                current, reg_type = "", winreg.REG_EXPAND_SZ
            updated, changed = _merge_path_entries(current, directory, remove=remove)
            if changed:
                winreg.SetValueEx(key, "Path", 0, reg_type or winreg.REG_EXPAND_SZ, updated)
                _broadcast_env_change()
            return True, changed
    except OSError:
        return False, False


def _detect_shell_rc():
    shell = os.environ.get("SHELL", "")
    if shell.endswith("zsh") or sys.platform == "darwin":
        return os.path.expanduser("~/.zshrc")
    if shell.endswith("bash"):
        return os.path.expanduser("~/.bashrc")
    return os.path.expanduser("~/.profile")


def _add_to_posix_rc(bin_dir, rc_path=None):
    rc_path = rc_path or _detect_shell_rc()
    default_bin = _norm_dir("~/.local/bin")
    export_line = 'export PATH="$HOME/.local/bin:$PATH"' if _norm_dir(bin_dir) == default_bin else f'export PATH="{bin_dir}:$PATH"'
    try:
        existing = ""
        if os.path.exists(rc_path):
            with open(rc_path, encoding="utf-8", errors="ignore") as handle:
                existing = handle.read()
        if bin_dir in existing or (default_bin == _norm_dir(bin_dir) and ".local/bin" in existing):
            return rc_path, False
        with open(rc_path, "a", encoding="utf-8") as handle:
            if existing and not existing.endswith("\n"):
                handle.write("\n")
            handle.write(f"\n# HEPHAESTUS\n{export_line}\n")
        return rc_path, True
    except OSError:
        return rc_path, False


def _precompile_and_warmup(py_exe):
    try:
        subprocess.run(
            [py_exe, "-c", "import compileall, hephaestus, os; compileall.compile_dir(os.path.dirname(hephaestus.__file__), quiet=1)"],
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        subprocess.run([py_exe, "-m", "hephaestus", "doctor"], check=False)
    except OSError:
        pass


def install(repo_dir, editable=False, path_mode=None):
    if sys.version_info < (3, 11):
        print(f"HEPHAESTUS needs Python 3.11+ (got {platform.python_version()}).")
        sys.exit(1)

    home, bin_dir, scripts_dir, py_exe = _paths()

    if not os.path.exists(py_exe):
        print(f"Creating isolated environment in {home} ...")
        venv.create(home, with_pip=True)
        subprocess.run([py_exe, "-m", "pip", "install", "--quiet", "--upgrade", "pip"], check=True)

    cmd = [py_exe, "-m", "pip", "install", "--quiet", "--upgrade"]
    if editable:
        cmd.append("-e")
    cmd.append(repo_dir)

    print("Installing HEPHAESTUS ...")
    subprocess.run(cmd, check=True)
    _precompile_and_warmup(py_exe)

    if os.name == "nt":
        print(f"\nInstalled in {home}")
        if _on_path(scripts_dir):
            print("Done. Run `heph` (or `hephaestus`) from any terminal.")
            return
        if _prompt_add_path(scripts_dir, path_mode):
            ok, changed = _update_windows_user_path(scripts_dir, remove=False)
            if ok:
                status = "Added" if changed else "Already present in"
                print(f"{status} your user PATH: {scripts_dir}")
                print("Open a new terminal and run `heph` (or `hephaestus`, or run once in this PowerShell):")
                print(f'  $env:Path = "$env:Path;{scripts_dir}"; heph doctor')
                return
            print("Could not update user PATH automatically.")
        print("Add this folder to your user PATH manually to run `heph` / `hephaestus` from anywhere:")
        print(f"  {scripts_dir}")
        return

    os.makedirs(bin_dir, exist_ok=True)
    for exe_name in ("hephaestus", "heph"):
        src = os.path.join(scripts_dir, exe_name)
        dst = os.path.join(bin_dir, exe_name)
        if os.path.lexists(dst):
            os.unlink(dst)
        if os.path.exists(src):
            os.symlink(src, dst)

    print(f"\nInstalled in {home} and linked into {bin_dir}")
    if _on_path(bin_dir):
        print("Done. Run `heph doctor` from any terminal.")
        return
    if _prompt_add_path(bin_dir, path_mode):
        rc_path, changed = _add_to_posix_rc(bin_dir)
        if changed:
            print(f"Added {bin_dir} to {rc_path}.")
            print(f"Run `source {rc_path}` or open a new terminal, then run `heph doctor`.")
            return
        print(f"{bin_dir} is already configured in {rc_path}. Open a new terminal and run `heph doctor`.")
        return
    shell_rc = _detect_shell_rc()
    print(f"Add {bin_dir} to your PATH to run `heph` / `hephaestus` from anywhere:")
    print(f'  echo \'export PATH="{bin_dir}:$PATH"\' >> {shell_rc} && source {shell_rc}')


def uninstall():
    home, bin_dir, scripts_dir, _ = _paths()
    if os.name == "nt":
        _update_windows_user_path(scripts_dir, remove=True)
    else:
        for exe_name in ("hephaestus", "heph"):
            dst = os.path.join(bin_dir, exe_name)
            if os.path.islink(dst):
                os.unlink(dst)
    _rmtree_force(home)
    print(f"Removed {home} and HEPHAESTUS links.")


def main():
    parser = argparse.ArgumentParser(description="Isolated cross-platform installer for HEPHAESTUS")
    parser.add_argument("--editable", "-e", action="store_true", help="Install in editable dev mode")
    parser.add_argument("--uninstall", action="store_true", help="Remove HEPHAESTUS isolated install")
    path_group = parser.add_mutually_exclusive_group()
    path_group.add_argument("--add-path", action="store_true", help="Automatically add HEPHAESTUS to user PATH")
    path_group.add_argument("--no-path", action="store_true", help="Do not modify PATH")
    args = parser.parse_args()

    if args.uninstall:
        uninstall()
        return

    path_mode = True if args.add_path else (False if args.no_path else None)
    repo_dir = os.path.dirname(os.path.abspath(__file__))
    install(repo_dir, editable=args.editable, path_mode=path_mode)


if __name__ == "__main__":
    main()
