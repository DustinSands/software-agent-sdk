import errno
import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from openhands.tools.file_editor.editor import FileEditor


_CREATE_WITH_UMASK = """
import os
import sys
from pathlib import Path

from openhands.tools.file_editor.editor import FileEditor

directory = Path(sys.argv[1])
editor = FileEditor(workspace_root=str(directory))
os.umask(int(sys.argv[2], 8))
with (directory / "plain.txt").open("w") as file:
    file.write("plain")
editor(command="create", path=str(directory / "edited.txt"), file_text="edited")
"""


def _create_with_umask(directory: Path, umask: int) -> None:
    subprocess.run(
        [sys.executable, "-c", _CREATE_WITH_UMASK, str(directory), f"{umask:o}"],
        check=True,
        timeout=30,
    )


@pytest.mark.skipif(os.name != "posix", reason="requires POSIX permission bits")
@pytest.mark.parametrize(
    ("umask", "expected_mode"),
    [(0o022, 0o644), (0o002, 0o664), (0o077, 0o600), (0o000, 0o666), (0o700, 0o066)],
)
def test_create_matches_plain_open_under_umask(
    tmp_path: Path, umask: int, expected_mode: int
) -> None:
    tmp_path.chmod(0o755)
    _create_with_umask(tmp_path, umask)

    plain = tmp_path / "plain.txt"
    edited = tmp_path / "edited.txt"
    assert stat.S_IMODE(plain.stat().st_mode) == expected_mode
    assert stat.S_IMODE(edited.stat().st_mode) == expected_mode
    assert set(tmp_path.iterdir()) == {plain, edited}


@pytest.mark.skipif(os.name != "posix", reason="requires POSIX permission bits")
@pytest.mark.parametrize("mode", [0o751, 0o400])
def test_existing_file_permissions_preserved(tmp_path: Path, mode: int) -> None:
    target = tmp_path / "script.sh"
    target.write_text("before\n", encoding="utf-8")
    target.chmod(mode)

    editor = FileEditor(workspace_root=str(tmp_path))
    editor(command="str_replace", path=str(target), old_str="before", new_str="after")

    assert stat.S_IMODE(target.stat().st_mode) == mode
    assert target.read_text(encoding="utf-8") == "after\n"


@pytest.mark.skipif(sys.platform != "linux", reason="requires Linux POSIX ACLs")
def test_default_acl_inherited_matches_plain_open(tmp_path: Path) -> None:
    setfacl = shutil.which("setfacl")
    getfacl = shutil.which("getfacl")
    if setfacl is None or getfacl is None:
        pytest.skip("setfacl and getfacl are required")

    named_uid = tmp_path.stat().st_uid
    subprocess.run(
        [setfacl, "-m", f"d:u:{named_uid}:rwx,d:g::---", str(tmp_path)],
        check=True,
        timeout=10,
    )
    _create_with_umask(tmp_path, 0o077)

    plain = tmp_path / "plain.txt"
    edited = tmp_path / "edited.txt"
    plain_acl, edited_acl = [
        subprocess.check_output(
            [getfacl, "-cn", "--", str(path)], text=True, timeout=10
        )
        for path in (plain, edited)
    ]
    assert f"user:{named_uid}:rwx" in plain_acl
    assert edited_acl == plain_acl
    assert stat.S_IMODE(edited.stat().st_mode) == stat.S_IMODE(plain.stat().st_mode)


def test_setgid_directory_inherits_group(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if sys.platform != "linux":
        pytest.skip("requires Linux setgid directory inheritance")

    group = next((gid for gid in os.getgroups() if gid != os.getegid()), None)
    if group is not None:
        try:
            os.chown(tmp_path, -1, group)
        except OSError as exc:
            # A user namespace can report supplementary groups it cannot map.
            if exc.errno not in (errno.EINVAL, errno.EPERM):
                raise
    tmp_path.chmod(0o755 | stat.S_ISGID)
    gid = tmp_path.stat().st_gid
    replace = Path.replace

    def check_staging_group(source: Path, destination: Path) -> Path:
        assert source.parent.stat().st_mode & stat.S_ISGID
        return replace(source, destination)

    monkeypatch.setattr(Path, "replace", check_staging_group)
    plain = tmp_path / "plain.txt"
    plain.write_text("plain", encoding="utf-8")
    edited = tmp_path / "edited.txt"
    FileEditor(workspace_root=str(tmp_path)).write_file(edited, "edited")

    assert plain.stat().st_gid == gid
    assert edited.stat().st_gid == gid


@pytest.mark.skipif(sys.platform != "win32", reason="requires Windows DACLs")
def test_windows_inherited_dacl_matches_plain_open(tmp_path: Path) -> None:
    powershell = shutil.which("powershell.exe")
    if powershell is None:
        pytest.skip("PowerShell is required to read Windows DACLs")

    plain = tmp_path / "plain.txt"
    plain.write_text("plain", encoding="utf-8")
    edited = tmp_path / "edited.txt"
    FileEditor(workspace_root=str(tmp_path))(
        command="create", path=str(edited), file_text="edited"
    )

    dacl_check = """
$ErrorActionPreference = 'Stop'
foreach ($name in 'plain.txt', 'edited.txt') {
    $acl = Get-Acl -LiteralPath (Join-Path $env:FILE_EDITOR_TEST_DIR $name)
    $acl.GetSecurityDescriptorSddlForm('Access')
}
"""
    plain_dacl, edited_dacl = subprocess.check_output(
        [powershell, "-NoProfile", "-NonInteractive", "-Command", dacl_check],
        env={**os.environ, "FILE_EDITOR_TEST_DIR": str(tmp_path)},
        text=True,
        timeout=30,
    ).splitlines()
    assert plain_dacl.startswith("D:")
    assert edited_dacl == plain_dacl
    assert edited.read_text(encoding="utf-8") == "edited"
    assert set(tmp_path.iterdir()) == {plain, edited}
