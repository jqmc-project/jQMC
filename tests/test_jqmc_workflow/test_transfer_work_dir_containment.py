"""A work directory maps to the remote workspace only when it lies under the local workspace root.

``Data_transfer.put_objects``, ``get_objects`` and ``remove_objects`` map a
local work directory to the server by its path below the ``localhost``
workspace root, joined onto the remote workspace root. Containment is a matter
of path components: a directory whose path merely contains the root's path
string (a ``<root>-backup`` sibling, or the root path repeated inside another
directory) is outside the root and is never mapped, while a directory under
the root maps to the same relative directory under the remote root.

The server here is the real paramiko SSH server of ``_sftp_stand_in``, running
in this process on one end of a ``socket.socketpair()``; there is no network.
It serves SFTP on the remote workspace root (requests for paths outside it are
refused) and runs exec requests, such as the remote cleanup's ``find``, with
``/bin/sh -c`` anywhere on the file system. The reference is the file system
itself: every file and directory below the test's ``tmp_path``, read before and
after the call.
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
from jqmc_workflow.machine import close_all_machines, get_machine

from tests.test_jqmc_workflow._sftp_stand_in import HOST_ALIAS as _HOST_ALIAS
from tests.test_jqmc_workflow._sftp_stand_in import connected

pytestmark = [pytest.mark.light, pytest.mark.with_chdir]

# More than one SFTP read/write block (32 KiB), so the transfer is chunked.
_PAYLOAD = bytes((7 * i + 3) % 256 for i in range(100_003))

_TREE = {
    "hamiltonian_data.h5": _PAYLOAD,
    "input.toml": b"[control]\njob_type = 'mcmc'\n",
    "restart.h5": _PAYLOAD[::5],
    "sub": None,
    "sub/out_vmc.txt": _PAYLOAD[::-1],
    "sub/deeper": None,
    "sub/deeper/restart.h5": _PAYLOAD[::3],
}

# Named objects of the listed transfers: one file and one directory.
_LISTED = ["hamiltonian_data.h5", "sub"]

# Cleanup pattern of the remove_objects cases.
_CLEANUP_PATTERN = "restart.h5"


@pytest.fixture(scope="module")
def _host_key():
    return paramiko.RSAKey.generate(2048)


@pytest.fixture
def remote(tmp_path, tmp_jqmc_setting_dir, _host_key):
    """The connected remote machine with a ``localhost`` entry for path mapping.

    Yields ``(machine, local_root, remote_root)``: ``local_root`` is the
    ``localhost`` workspace root, ``remote_root`` the remote one, to which the
    server's SFTP is confined.
    """
    remote_root = tmp_path / "remote"
    local_root = tmp_path / "local"
    remote_root.mkdir()
    local_root.mkdir()
    entries = {
        _HOST_ALIAS: ("remote", remote_root, f"  ssh_host: {_HOST_ALIAS}\n"),
        "localhost": ("local", local_root, ""),
    }
    (tmp_jqmc_setting_dir / "machine_data.yaml").write_text(
        "".join(
            f"{name}:\n"
            f"  machine_type: {machine_type}\n"
            f"{extra}"
            f"  workspace_root: {root}\n"
            "  queuing: false\n"
            "  jobsubmit: /bin/echo\n"
            "  jobcheck: /usr/bin/true\n"
            "  jobdel: /usr/bin/true\n"
            "  jobnum_index: 1\n"
            for name, (machine_type, root, extra) in entries.items()
        )
    )
    close_all_machines()

    # The process-wide registry instance, so Data_transfer finds it connected.
    machine = get_machine(_HOST_ALIAS)
    try:
        with connected(machine, remote_root, _host_key):
            yield machine, local_root, remote_root
    finally:
        close_all_machines()


# -- File trees -----------------------------------------------------------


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


def _below(tmp_path, directory, tree):
    """*tree* re-keyed relative to *tmp_path*, for a tree written at *directory*."""
    prefix = os.path.relpath(directory, tmp_path)
    return {os.path.join(prefix, rel): content for rel, content in tree.items()}


def _subtree(tree, names):
    """The entries of *tree* that are one of *names* or lie below one of them."""
    return {rel: content for rel, content in tree.items() if any(rel == n or rel.startswith(n + "/") for n in names)}


def _without_cleanup_matches(tree):
    return {rel: content for rel, content in tree.items() if content is None or os.path.basename(rel) != _CLEANUP_PATTERN}


def _strip_root(path):
    """*path* as a relative path, so that it can be repeated below another directory."""
    return str(path).lstrip(os.sep)


def _run(machine, op, work_dir):
    transfer = Data_transfer(machine.name)
    if op == "put":
        transfer.put_objects(work_dir=str(work_dir))
    elif op == "put-listed":
        transfer.put_objects(from_objects=list(_LISTED), work_dir=str(work_dir))
    elif op == "get":
        transfer.get_objects(work_dir=str(work_dir))
    elif op == "get-listed":
        transfer.get_objects(from_objects=list(_LISTED), work_dir=str(work_dir))
    else:
        transfer.remove_objects([_CLEANUP_PATTERN], work_dir=str(work_dir))


# -- Work directory outside the localhost workspace root -----------------

# Each case gives the local work directory and the directory of the same
# shape next to the remote workspace root, as functions of
# (tmp_path, local_root, remote_root).
_OUTSIDE_CASES = {
    # A sibling of the local root whose name starts with the root's name.
    "prefix-sibling": (
        lambda tmp, lr, rr: tmp / f"{lr.name}-backup" / "run",
        lambda tmp, lr, rr: tmp / f"{rr.name}-backup" / "run",
    ),
    # A directory whose path contains the whole local-root path, not at its start.
    "embedded-root": (
        lambda tmp, lr, rr: tmp / "outer" / _strip_root(lr) / "run",
        lambda tmp, lr, rr: tmp / "outer" / _strip_root(rr) / "run",
    ),
}


@pytest.mark.parametrize("case", sorted(_OUTSIDE_CASES))
@pytest.mark.parametrize("op", ["put", "put-listed", "get", "get-listed", "remove"])
def test_work_dir_outside_the_local_root_by_path_components_is_not_mapped(remote, tmp_path, op, case):
    """A work directory outside the localhost workspace root is never mapped to the server.

    The work directory is outside the root by its path components although its
    path string contains the root's path: a sibling whose name starts with the
    root's name (``<root>-backup/run``), or a directory whose path contains the
    whole root path below another directory. A directory of the same shape
    next to the remote workspace root holds files too.

    ``put_objects`` and ``get_objects`` (whole directory or listed objects)
    raise ValueError ("not under local root") and nothing changes on either
    side. ``remove_objects`` deletes the matching local files and skips the
    remote cleanup, so every remote file is left byte-identical.
    """
    machine, local_root, remote_root = remote
    local_of, remote_of = _OUTSIDE_CASES[case]
    work_dir = local_of(tmp_path, local_root, remote_root)
    lookalike = remote_of(tmp_path, local_root, remote_root)
    _write_tree(work_dir, _TREE)
    _write_tree(lookalike, _TREE)
    before = _read_tree(tmp_path)

    if op == "remove":
        _run(machine, op, work_dir)
        expected = dict(before)
        for rel in _TREE:
            del expected[os.path.relpath(work_dir / rel, tmp_path)]
        expected.update(_below(tmp_path, work_dir, _without_cleanup_matches(_TREE)))
    else:
        with pytest.raises(ValueError, match="not under local root"):
            _run(machine, op, work_dir)
        expected = before

    assert _read_tree(tmp_path) == expected


# -- Work directory under the localhost workspace root -------------------

# Each case gives the work directory's path below both workspace roots.
_INSIDE_CASES = {
    "the-root-itself": lambda lr: ".",
    "nested": lambda lr: os.path.join("project", "vmc_run"),
    # A nested directory whose relative path repeats the whole local-root path.
    "nested-repeating-root-path": lambda lr: os.path.join(_strip_root(lr), "run"),
}


@pytest.mark.parametrize("case", sorted(_INSIDE_CASES))
@pytest.mark.parametrize("op", ["put", "put-listed", "get", "get-listed", "remove"])
def test_work_dir_under_the_local_root_maps_to_the_same_relative_remote_dir(remote, tmp_path, op, case):
    """A work directory under the localhost workspace root maps to the same relative remote directory.

    The work directory is the root itself or a directory nested below it,
    also one whose relative path repeats the whole root path. Its counterpart
    is the directory at the same relative path below the remote workspace
    root. For a nested work directory, another remote directory next to the
    counterpart (``other_run``) holds files too.

    ``put_objects`` copies the work directory (whole, or the listed file and
    directory) into the counterpart, ``get_objects`` copies the counterpart
    back, and ``remove_objects`` deletes the matching files at every depth on
    both sides. Nothing else changes on either side.
    """
    machine, local_root, remote_root = remote
    rel = _INSIDE_CASES[case](local_root)
    work_dir = local_root / rel
    counterpart = remote_root / rel
    source, target = (work_dir, counterpart) if op.startswith("put") else (counterpart, work_dir)
    if rel != ".":
        _write_tree(remote_root / "other_run", _TREE)
    _write_tree(source, _TREE)
    target.mkdir(parents=True, exist_ok=True)
    if op == "remove":
        _write_tree(target, _TREE)
    before = _read_tree(tmp_path)

    _run(machine, op, work_dir)

    expected = dict(before)
    if op == "remove":
        for side in (work_dir, counterpart):
            for name in _TREE:
                del expected[os.path.relpath(side / name, tmp_path)]
            expected.update(_below(tmp_path, side, _without_cleanup_matches(_TREE)))
    else:
        moved = _subtree(_TREE, _LISTED) if op.endswith("-listed") else _TREE
        expected.update(_below(tmp_path, target, moved))
    assert _read_tree(tmp_path) == expected
