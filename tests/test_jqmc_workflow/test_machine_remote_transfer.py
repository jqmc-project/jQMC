"""Single-file transfers to and from a remote machine arrive intact at the requested path.

``Machines_handler.put`` / ``get`` move one file between localhost and a
``machine_type: remote`` server over the machine's SSH session: the remote
``mkdir -p`` goes through ``Machine.run_command`` (an SSH exec request) and the
bytes through the shared SFTP client of ``Machine.sftp_session``.

The server here is a real paramiko SSH server running in this process on one
end of a ``socket.socketpair()``; there is no network. It serves SFTP on a
directory of ``tmp_path`` (requests for paths outside that directory are
refused) and runs exec requests with ``/bin/sh -c``. The Machine is given the
connected client exactly as ``Machine.ssh_open`` leaves it (``ssh``, ``sftp``,
``ssh_status``), so every transfer takes the production route from the public
``put`` / ``get`` call down to the paramiko client. The reference is the file
system itself: the bytes written at the source and read back at the target.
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

import paramiko
import pytest

from jqmc_workflow.machine import Machine, Machines_handler, close_all_machines

from tests.test_jqmc_workflow._sftp_stand_in import HOST_ALIAS, connected, remote_machine_entry

pytestmark = [pytest.mark.light, pytest.mark.with_chdir]

# More than one SFTP read/write block (32 KiB), so the transfer is chunked.
_PAYLOAD = bytes((7 * i + 3) % 256 for i in range(100_003))


@pytest.fixture(scope="module")
def _host_key():
    return paramiko.RSAKey.generate(2048)


@pytest.fixture
def remote(tmp_path, tmp_jqmc_setting_dir, _host_key):
    """A remote Machine connected to the in-process server, plus both file trees."""
    remote_root = tmp_path / "remote"
    local_root = tmp_path / "local"
    remote_root.mkdir()
    local_root.mkdir()
    (tmp_jqmc_setting_dir / "machine_data.yaml").write_text(remote_machine_entry(remote_root))
    close_all_machines()

    machine = Machine(HOST_ALIAS)
    try:
        with connected(machine, remote_root, _host_key):
            yield Machines_handler(machine), local_root, remote_root
    finally:
        close_all_machines()


# -- put ------------------------------------------------------------------


@pytest.mark.parametrize("target_dir", [".", "stage/run_1"], ids=["existing-dir", "new-nested-dir"])
def test_put_single_file_arrives_with_its_content(remote, target_dir):
    """A put file arrives byte-identical at the remote target path.

    The target lies either in an existing remote directory or in a nested
    remote directory that does not exist yet and is created by the put. The
    local source is left unchanged.
    """
    handler, local_root, remote_root = remote
    source = local_root / "hamiltonian_data.h5"
    source.write_bytes(_PAYLOAD)
    target = remote_root / target_dir / "hamiltonian_data.h5"

    handler.put(str(source), str(target))

    assert target.read_bytes() == _PAYLOAD
    assert source.read_bytes() == _PAYLOAD


def test_put_helper_creates_its_remote_target_directory(remote):
    """The single-file put helper creates the remote target directory itself.

    ``_put_sftp_file`` is called directly, without the directory that
    ``_transfer`` prepares; the file still arrives in the new nested directory.
    """
    handler, local_root, remote_root = remote
    source = local_root / "input.toml"
    source.write_bytes(_PAYLOAD)
    target = remote_root / "fresh" / "nested" / "input.toml"

    handler._put_sftp_file(str(source), str(target), [])

    assert target.read_bytes() == _PAYLOAD


# -- get ------------------------------------------------------------------


@pytest.mark.parametrize("target_dir", [".", "fetched/run_1"], ids=["existing-dir", "new-nested-dir"])
def test_get_single_file_arrives_with_its_content(remote, target_dir):
    """A fetched file arrives byte-identical at the local target path.

    The target lies either in an existing local directory or in a nested
    local directory that does not exist yet and is created by the get. The
    remote source is left unchanged.
    """
    handler, local_root, remote_root = remote
    source = remote_root / "out_vmc.txt"
    source.write_bytes(_PAYLOAD)
    target = local_root / target_dir / "out_vmc.txt"

    handler.get(str(source), str(target))

    assert target.read_bytes() == _PAYLOAD
    assert source.read_bytes() == _PAYLOAD


def test_get_helper_creates_its_local_target_directory(remote):
    """The single-file get helper creates the local target directory itself.

    ``_get_sftp_file`` is called directly, without the directory that
    ``_transfer`` prepares; the file still arrives in the new nested directory.
    """
    handler, local_root, remote_root = remote
    source = remote_root / "restart.h5"
    source.write_bytes(_PAYLOAD)
    target = local_root / "fresh" / "nested" / "restart.h5"

    handler._get_sftp_file(str(source), str(target), [])

    assert target.read_bytes() == _PAYLOAD


# -- exclusion ------------------------------------------------------------


@pytest.mark.parametrize("direction", ["put", "get"])
def test_excluded_basename_is_not_transferred(remote, direction):
    """A file whose basename matches an exclude pattern is not transferred.

    The pattern is matched with ``re.match`` against the basename of the
    source. Under the same pattern list a file whose basename does not match
    is transferred. The target directory is created even for the excluded
    file (it is prepared before the pattern is checked).
    """
    handler, local_root, remote_root = remote
    src_root, dst_root = (local_root, remote_root) if direction == "put" else (remote_root, local_root)
    transfer = handler.put if direction == "put" else handler.get
    patterns = [r"scratch_", r"core\."]

    excluded = src_root / "scratch_buffer.dat"
    kept = src_root / "result.dat"
    excluded.write_bytes(_PAYLOAD)
    kept.write_bytes(_PAYLOAD[::-1])

    transfer(str(excluded), str(dst_root / "excluded_dir" / excluded.name), exclude_patterns=patterns)
    transfer(str(kept), str(dst_root / "kept_dir" / kept.name), exclude_patterns=patterns)

    assert (dst_root / "excluded_dir").is_dir()
    assert not (dst_root / "excluded_dir" / excluded.name).exists()
    assert (dst_root / "kept_dir" / kept.name).read_bytes() == _PAYLOAD[::-1]
    assert excluded.read_bytes() == _PAYLOAD


# -- missing source -------------------------------------------------------


def test_put_of_missing_local_source_raises_and_writes_nothing(remote):
    """A put whose local source does not exist raises FileNotFoundError.

    No file appears at the remote target.
    """
    handler, local_root, remote_root = remote
    target = remote_root / "stage" / "absent.h5"

    with pytest.raises(FileNotFoundError):
        handler.put(str(local_root / "absent.h5"), str(target))

    assert not target.exists()


def test_get_of_missing_remote_source_raises(remote):
    """A get whose remote source does not exist raises FileNotFoundError."""
    handler, local_root, remote_root = remote

    with pytest.raises(FileNotFoundError):
        handler.get(str(remote_root / "absent.h5"), str(local_root / "fetched" / "absent.h5"))
