"""Directory trees and workspace objects moved to and from a remote machine arrive intact.

``Machines_handler.put_dir`` / ``get_dir`` copy a directory tree between
localhost and a ``machine_type: remote`` server over the machine's SSH session:
remote directories are made by ``mkdir -p`` through ``Machine.run_command`` (an
SSH exec request) and the bytes and remote listings go through the shared SFTP
client of ``Machine.sftp_session``. ``Data_transfer.put_objects`` /
``get_objects`` map a local work directory under the ``localhost`` workspace
root to the same relative directory under the remote workspace root and move
either the whole directory or the listed files, directories and glob matches.

The remote side is a real paramiko SSH/SFTP server in this process on a
``socket.socketpair()`` (no network), confined to a directory of ``tmp_path``.
The reference is the file system: the tree written at the source (file bytes,
directories, empty directories) compared with the tree read back at the target.
"""

# Copyright (C) 2024- Kosuke Nakano
# All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions
# are met:
#
# * Redistributions of source code must retain the above copyright
#   notice, this list of conditions and the following disclaimer.
#
# * Redistributions in binary form must reproduce the above copyright
#   notice, this list of conditions and the following disclaimer in
#   the documentation and/or other materials provided with the
#   distribution.
#
# * Neither the name of the copyright holder nor the names of its
#   contributors may be used to endorse or promote products derived
#   from this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
# "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
# LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS
# FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE
# COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT,
# INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING,
# BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
# LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT
# LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN
# ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
# POSSIBILITY OF SUCH DAMAGE.

from __future__ import annotations

import os

import paramiko
import pytest

from jqmc_workflow._transfer import Data_transfer
from jqmc_workflow.machine import Machines_handler, close_all_machines, get_machine

from tests.test_jqmc_workflow._sftp_stand_in import HOST_ALIAS, connected, remote_machine_entry

pytestmark = [pytest.mark.light, pytest.mark.with_chdir]

# More than one SFTP read/write block (32 KiB), so the transfer is chunked.
_PAYLOAD = bytes((7 * i + 3) % 256 for i in range(100_003))

# The source tree: relative path -> bytes (file) or None (directory). It has
# files at three depths, an empty directory at the top and at depth three, and
# entries that the exclusion patterns below remove at every depth.
_TREE = {
    "hamiltonian_data.h5": _PAYLOAD,
    "input.toml": b"[control]\njob_type = 'mcmc'\n",
    "scratch_top.dat": b"top scratch\n",
    "empty": None,
    "sub": None,
    "sub/out_vmc.txt": _PAYLOAD[::-1],
    "sub/scratch_mid.dat": b"mid scratch\n",
    "sub/core.4711": b"core dump\n",
    "sub/deeper": None,
    "sub/deeper/restart.h5": _PAYLOAD[::3],
    "sub/deeper/scratch_low.dat": b"low scratch\n",
    "sub/deeper/empty_leaf": None,
    "scratch_dir": None,
    "scratch_dir/kept_name.txt": b"inside an excluded directory\n",
}

# re.match patterns, applied to the name of each entry at every depth.
_PATTERNS = [r"scratch_", r"core\."]

# What survives _PATTERNS: every entry whose own name, or the name of one of
# its parent directories, starts with "scratch_" or "core." is gone.
_TREE_AFTER_EXCLUSION = {
    "hamiltonian_data.h5": _PAYLOAD,
    "input.toml": b"[control]\njob_type = 'mcmc'\n",
    "empty": None,
    "sub": None,
    "sub/out_vmc.txt": _PAYLOAD[::-1],
    "sub/deeper": None,
    "sub/deeper/restart.h5": _PAYLOAD[::3],
    "sub/deeper/empty_leaf": None,
}


def _write_tree(root, tree):
    root.mkdir(parents=True, exist_ok=True)
    for rel, content in sorted(tree.items()):
        path = root / rel
        if content is None:
            path.mkdir(parents=True, exist_ok=True)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)


def _read_tree(root):
    """Every entry below *root*: relative path -> bytes (file) or None (directory)."""
    tree = {}
    for dirpath, dirnames, filenames in os.walk(root):
        for name in dirnames:
            tree[os.path.relpath(os.path.join(dirpath, name), root)] = None
        for name in filenames:
            path = os.path.join(dirpath, name)
            with open(path, "rb") as fh:
                tree[os.path.relpath(path, root)] = fh.read()
    return tree


def _write_machine_yaml(setting_dir, remote_workspace_root, local_root):
    (setting_dir / "machine_data.yaml").write_text(
        remote_machine_entry(remote_workspace_root)
        + "localhost:\n"
        + "  machine_type: local\n"
        + f"  workspace_root: {local_root}\n"
        + "  queuing: false\n"
        + "  jobsubmit: /bin/echo\n"
        + "  jobcheck: /usr/bin/true\n"
        + "  jobdel: /usr/bin/true\n"
        + "  jobnum_index: 1\n"
    )


@pytest.fixture(scope="module")
def _host_key():
    return paramiko.RSAKey.generate(2048)


@pytest.fixture
def remote(tmp_path, tmp_jqmc_setting_dir, _host_key):
    """The connected remote machine with a ``localhost`` entry for path mapping.

    Yields ``(machine, local_root, remote_root)``; ``local_root`` is the
    ``localhost`` workspace root and ``remote_root`` the remote one.
    """
    remote_root = tmp_path / "remote"
    local_root = tmp_path / "local"
    remote_root.mkdir()
    local_root.mkdir()
    _write_machine_yaml(tmp_jqmc_setting_dir, remote_root, local_root)
    close_all_machines()

    # The process-wide registry instance, so Data_transfer finds it connected.
    machine = get_machine(HOST_ALIAS)
    try:
        with connected(machine, remote_root, _host_key):
            yield machine, local_root, remote_root
    finally:
        close_all_machines()


def _sides(direction, local_root, remote_root):
    return (local_root, remote_root) if direction == "put" else (remote_root, local_root)


# -- Machines_handler.put_dir / get_dir -----------------------------------


@pytest.mark.parametrize("direction", ["put", "get"])
@pytest.mark.parametrize("target", ["run_copy", "stage/new/run_copy"], ids=["new-dir", "new-nested-dir"])
def test_dir_transfer_copies_the_whole_tree(remote, direction, target):
    """A directory transfer reproduces the source tree at the target.

    Every file arrives byte-identical at the same relative path, every
    directory exists, including empty ones at the top and at depth three, and
    no other entry appears. The target directory and its missing parents are
    created on the receiving side. The source tree is left unchanged.
    """
    machine, local_root, remote_root = remote
    src_root, dst_root = _sides(direction, local_root, remote_root)
    handler = Machines_handler(machine)
    source = src_root / "run"
    _write_tree(source, _TREE)
    transfer = handler.put_dir if direction == "put" else handler.get_dir

    transfer(str(source), str(dst_root / target))

    assert _read_tree(dst_root / target) == _TREE
    assert _read_tree(source) == _TREE


@pytest.mark.parametrize("direction", ["put", "get"])
def test_dir_transfer_into_an_existing_target_overwrites_and_keeps_others(remote, direction):
    """A directory transfer into an existing target merges into it.

    Files of the source replace same-named target files (also in an existing
    subdirectory), new entries are added, and target entries that the source
    does not have are kept.
    """
    machine, local_root, remote_root = remote
    src_root, dst_root = _sides(direction, local_root, remote_root)
    handler = Machines_handler(machine)
    source = src_root / "run"
    target = dst_root / "run"
    _write_tree(source, _TREE)
    stale = {
        "hamiltonian_data.h5": b"stale hamiltonian\n",
        "sub": None,
        "sub/out_vmc.txt": b"stale output\n",
        "sub/previous.log": b"from an earlier step\n",
        "earlier_only": None,
        "earlier_only/old.toml": b"old input\n",
    }
    _write_tree(target, stale)
    transfer = handler.put_dir if direction == "put" else handler.get_dir

    transfer(str(source), str(target))

    expected = dict(_TREE)
    expected.update(
        {
            "sub/previous.log": b"from an earlier step\n",
            "earlier_only": None,
            "earlier_only/old.toml": b"old input\n",
        }
    )
    assert _read_tree(target) == expected


@pytest.mark.parametrize("direction", ["put", "get"])
def test_dir_transfer_excludes_matching_entries_at_every_depth(remote, direction):
    """Exclude patterns are matched against the name of each entry at every depth.

    A file whose name matches (``re.match``) is not transferred at the top, at
    depth two or at depth three; a directory whose name matches is not
    transferred with anything below it. Every other entry, including the empty
    directories, arrives as in the source. The source tree is left unchanged.
    """
    machine, local_root, remote_root = remote
    src_root, dst_root = _sides(direction, local_root, remote_root)
    handler = Machines_handler(machine)
    source = src_root / "run"
    _write_tree(source, _TREE)
    transfer = handler.put_dir if direction == "put" else handler.get_dir

    transfer(str(source), str(dst_root / "run_copy"), exclude_patterns=_PATTERNS)

    assert _read_tree(dst_root / "run_copy") == _TREE_AFTER_EXCLUSION
    assert _read_tree(source) == _TREE


@pytest.mark.parametrize("direction", ["put", "get"])
def test_dir_transfer_of_a_missing_source_raises_and_copies_nothing(remote, direction):
    """A directory transfer whose source directory does not exist raises FileNotFoundError.

    No file appears below the target.
    """
    machine, local_root, remote_root = remote
    src_root, dst_root = _sides(direction, local_root, remote_root)
    handler = Machines_handler(machine)
    transfer = handler.put_dir if direction == "put" else handler.get_dir

    with pytest.raises(FileNotFoundError):
        transfer(str(src_root / "absent_run"), str(dst_root / "run_copy"))

    assert not any(content is not None for content in _read_tree(dst_root).values())


# -- Data_transfer.put_objects / get_objects --------------------------------


def _work_dirs(direction, local_root, remote_root):
    """The source and target directory of one work directory, and the work_dir argument."""
    local_work = local_root / "project" / "vmc_run"
    remote_work = remote_root / "project" / "vmc_run"
    src, dst = (local_work, remote_work) if direction == "put" else (remote_work, local_work)
    return src, dst, str(local_work)


def _move_objects(machine, direction, work_dir, **kwargs):
    transfer = Data_transfer(machine.name)
    if direction == "put":
        transfer.put_objects(work_dir=work_dir, **kwargs)
    else:
        transfer.get_objects(work_dir=work_dir, **kwargs)


@pytest.mark.parametrize("direction", ["put", "get"])
def test_objects_without_a_list_sync_the_whole_work_dir(remote, direction):
    """Without a list of objects, the whole work directory is copied to its counterpart.

    ``put_objects`` copies the local work directory to the same relative
    directory under the remote workspace root, ``get_objects`` the remote
    directory back to the local work directory: the whole tree, empty
    directories included, with the source left unchanged.
    """
    machine, local_root, remote_root = remote
    src, dst, work_dir = _work_dirs(direction, local_root, remote_root)
    _write_tree(src, _TREE)
    if direction == "get":
        dst.mkdir(parents=True)

    _move_objects(machine, direction, work_dir)

    assert _read_tree(dst) == _TREE
    assert _read_tree(src) == _TREE


@pytest.mark.parametrize("direction", ["put", "get"])
def test_listed_objects_files_directories_and_globs_are_moved(remote, direction):
    """Listed objects are moved and nothing else.

    The list names a file, a directory and a glob. The named file arrives
    byte-identical, the named directory arrives with its whole subtree, every
    file of the work directory matching the glob arrives, and no other entry of
    the source appears at the target.
    """
    machine, local_root, remote_root = remote
    src, dst, work_dir = _work_dirs(direction, local_root, remote_root)
    _write_tree(src, _TREE)
    if direction == "get":
        dst.mkdir(parents=True)

    _move_objects(machine, direction, work_dir, from_objects=["input.toml", "sub", "*.h5"])

    expected = {
        rel: content for rel, content in _TREE.items() if rel in ("input.toml", "hamiltonian_data.h5") or rel.startswith("sub")
    }
    assert _read_tree(dst) == expected
    assert _read_tree(src) == _TREE


@pytest.mark.parametrize("listed", [False, True], ids=["whole-dir", "listed"])
@pytest.mark.parametrize("direction", ["put", "get"])
def test_objects_exclude_patterns_apply_at_every_depth(remote, direction, listed):
    """Exclude patterns given to put_objects / get_objects remove matching entries at every depth.

    The patterns are exact entry names. Matching files at the top, at depth
    two and at depth three are not moved, a matching directory is not moved
    with anything below it, and every other entry arrives, both when the whole
    work directory is synced and when files and a directory are listed.
    """
    machine, local_root, remote_root = remote
    src, dst, work_dir = _work_dirs(direction, local_root, remote_root)
    _write_tree(src, _TREE)
    if direction == "get":
        dst.mkdir(parents=True)
    exact_names = ["scratch_top.dat", "scratch_mid.dat", "scratch_low.dat", "core.4711", "scratch_dir"]
    kwargs = {"exclude_patterns": exact_names}
    if listed:
        kwargs["from_objects"] = ["hamiltonian_data.h5", "scratch_top.dat", "sub"]

    _move_objects(machine, direction, work_dir, **kwargs)

    expected = dict(_TREE_AFTER_EXCLUSION)
    if listed:
        del expected["input.toml"]
        del expected["empty"]
    assert _read_tree(dst) == expected
    assert _read_tree(src) == _TREE


def test_get_objects_skips_a_missing_optional_object_and_fetches_the_rest(remote):
    """A listed object that is missing on the server but matches an optional pattern is skipped.

    The other listed objects are fetched.
    """
    machine, local_root, remote_root = remote
    src, dst, work_dir = _work_dirs("get", local_root, remote_root)
    _write_tree(src, _TREE)
    dst.mkdir(parents=True)

    _move_objects(
        machine,
        "get",
        work_dir,
        from_objects=["forces.dat", "input.toml"],
        optional_patterns=["forces*"],
    )

    assert _read_tree(dst) == {"input.toml": _TREE["input.toml"]}


def test_get_objects_of_a_missing_required_object_raises(remote):
    """A listed object that is missing on the server and is not optional raises FileNotFoundError.

    The message names the missing remote path, and the missing object does
    not appear locally.
    """
    machine, local_root, remote_root = remote
    src, dst, work_dir = _work_dirs("get", local_root, remote_root)
    _write_tree(src, _TREE)
    dst.mkdir(parents=True)

    with pytest.raises(FileNotFoundError, match="forces.dat"):
        _move_objects(machine, "get", work_dir, from_objects=["forces.dat"], optional_patterns=["restart*"])

    assert not (dst / "forces.dat").exists()


@pytest.mark.parametrize("direction", ["put", "get"])
def test_objects_with_a_work_dir_in_a_disjoint_tree_raise(remote, direction, tmp_path):
    """A work directory in a tree disjoint from the localhost workspace root raises ValueError.

    The work directory path does not contain the workspace root path at all, so
    it cannot be mapped to the remote workspace, and nothing is moved.
    """
    machine, local_root, remote_root = remote
    outside = tmp_path / "elsewhere" / "vmc_run"
    _write_tree(outside, _TREE)
    _write_tree(remote_root / "elsewhere" / "vmc_run", _TREE)
    before_remote = _read_tree(remote_root)
    before_outside = _read_tree(outside)

    with pytest.raises(ValueError, match="not under local root"):
        _move_objects(machine, direction, str(outside))

    assert _read_tree(remote_root) == before_remote
    assert _read_tree(outside) == before_outside


def test_put_objects_in_safe_mode_refuses_a_missing_server_root(tmp_path, tmp_jqmc_setting_dir, _host_key):
    """In safe mode, put_objects raises FileNotFoundError when the remote workspace root is missing.

    The remote machine is configured with a workspace root that does not
    exist on the server; nothing is written on the server.
    """
    sftp_root = tmp_path / "remote"
    local_root = tmp_path / "local"
    sftp_root.mkdir()
    _write_tree(local_root / "project" / "vmc_run", _TREE)
    _write_machine_yaml(tmp_jqmc_setting_dir, sftp_root / "not_created", local_root)
    close_all_machines()
    try:
        with connected(get_machine(HOST_ALIAS), sftp_root, _host_key):
            with pytest.raises(FileNotFoundError, match="not_created"):
                Data_transfer(HOST_ALIAS, safe_mode=True).put_objects(work_dir=str(local_root / "project" / "vmc_run"))
    finally:
        close_all_machines()

    assert _read_tree(sftp_root) == {}
