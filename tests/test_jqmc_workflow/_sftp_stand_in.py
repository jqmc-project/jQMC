"""In-process SSH/SFTP server for the remote-machine transfer tests.

A real paramiko SSH server runs in the test process on one end of a
``socket.socketpair()``; there is no network. It serves SFTP on one directory
(requests for paths outside that directory are refused) and runs exec requests
with ``/bin/sh -c``. :func:`connected` gives a ``Machine`` the connected client
exactly as ``Machine.ssh_open`` leaves it (``ssh``, ``sftp``, ``ssh_status``), so
every transfer takes the production route from the public call down to the
paramiko client. A reopen of that session fails the test (see :func:`connected`).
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

import contextlib
import os
import socket
import subprocess
import threading

import paramiko

HOST_ALIAS = "sftp-stand-in"
USER = "jqmc"
PASSWORD = "stand-in-password"


class _Handle(paramiko.SFTPHandle):
    def stat(self):
        try:
            return paramiko.SFTPAttributes.from_stat(os.fstat(self.readfile.fileno()))
        except OSError as exc:
            return paramiko.SFTPServer.convert_errno(exc.errno)


class _RootedSFTP(paramiko.SFTPServerInterface):
    """SFTP on the real file system, restricted to one directory."""

    def __init__(self, server, root, *args, **kwargs):
        super().__init__(server, *args, **kwargs)
        self._root = os.path.normpath(root)

    def _inside(self, path):
        path = os.path.normpath(path)
        return path == self._root or path.startswith(self._root + os.sep)

    def _stat(self, path, fn):
        if not self._inside(path):
            return paramiko.SFTP_PERMISSION_DENIED
        try:
            return paramiko.SFTPAttributes.from_stat(fn(path))
        except OSError as exc:
            return paramiko.SFTPServer.convert_errno(exc.errno)

    def stat(self, path):
        return self._stat(path, os.stat)

    def lstat(self, path):
        return self._stat(path, os.lstat)

    def list_folder(self, path):
        if not self._inside(path):
            return paramiko.SFTP_PERMISSION_DENIED
        try:
            return [paramiko.SFTPAttributes.from_stat(os.lstat(os.path.join(path, name)), name) for name in os.listdir(path)]
        except OSError as exc:
            return paramiko.SFTPServer.convert_errno(exc.errno)

    def open(self, path, flags, attr):
        if not self._inside(path):
            return paramiko.SFTP_PERMISSION_DENIED
        try:
            fd = os.open(path, flags, 0o644)
        except OSError as exc:
            return paramiko.SFTPServer.convert_errno(exc.errno)
        if flags & os.O_WRONLY:
            mode = "ab" if flags & os.O_APPEND else "wb"
        elif flags & os.O_RDWR:
            mode = "a+b" if flags & os.O_APPEND else "r+b"
        else:
            mode = "rb"
        f = os.fdopen(fd, mode)
        handle = _Handle(flags)
        handle.filename = path
        handle.readfile = f
        handle.writefile = f
        return handle


def _run_exec(channel, command):
    # This thread starts before the server transport replies to the exec
    # request, so everything it sends may reach the client before that reply.
    # Output, exit status and EOF are harmless there; a CHANNEL_CLOSE is not:
    # paramiko's client fails the pending exec request with "Channel closed."
    # (issue 1266). So the channel is only half-closed here and the client
    # closes it, as with a real sshd, which replies before the command's close.
    proc = subprocess.run(["/bin/sh", "-c", command], capture_output=True, timeout=60)
    channel.sendall(proc.stdout)
    channel.sendall_stderr(proc.stderr)
    channel.send_exit_status(proc.returncode)
    channel.shutdown_write()


class _Server(paramiko.ServerInterface):
    def get_allowed_auths(self, username):
        return "password"

    def check_auth_password(self, username, password):
        if username == USER and password == PASSWORD:
            return paramiko.AUTH_SUCCESSFUL
        return paramiko.AUTH_FAILED

    def check_channel_request(self, kind, chanid):
        if kind == "session":
            return paramiko.OPEN_SUCCEEDED
        return paramiko.OPEN_FAILED_ADMINISTRATIVELY_PROHIBITED

    def check_channel_exec_request(self, channel, command):
        if isinstance(command, bytes):
            command = command.decode("utf-8")
        threading.Thread(target=_run_exec, args=(channel, command), daemon=True).start()
        return True


def remote_machine_entry(remote_root) -> str:
    """The ``machine_data.yaml`` entry of the remote stand-in machine."""
    return (
        f"{HOST_ALIAS}:\n"
        "  machine_type: remote\n"
        f"  ssh_host: {HOST_ALIAS}\n"
        f"  workspace_root: {remote_root}\n"
        "  queuing: false\n"
        "  jobsubmit: /bin/echo\n"
        "  jobcheck: /usr/bin/true\n"
        "  jobdel: /usr/bin/true\n"
        "  jobnum_index: 1\n"
    )


@contextlib.contextmanager
def connected(machine, remote_root, host_key):
    """Connect *machine* to an in-process server whose SFTP is confined to *remote_root*.

    The session must stay connected: a reopen (``Machine.ssh_open`` on a
    closed session, as ``Machine._run_remote`` does after a failed exec)
    raises AssertionError instead of reading ``$HOME/.ssh/config`` and
    dialling out, and fails the test on exit also when the caller swallowed
    that error. The SSH session is closed and the server stopped on exit.
    """
    server_sock, client_sock = socket.socketpair()
    server_transport = paramiko.Transport(server_sock)
    server_transport.add_server_key(host_key)
    server_transport.set_subsystem_handler("sftp", paramiko.SFTPServer, _RootedSFTP, str(remote_root))
    server_transport.start_server(event=threading.Event(), server=_Server())

    client = paramiko.SSHClient()
    client.get_host_keys().add(HOST_ALIAS, host_key.get_name(), host_key)
    client.connect(
        HOST_ALIAS,
        username=USER,
        password=PASSWORD,
        sock=client_sock,
        allow_agent=False,
        look_for_keys=False,
    )

    machine.username = USER
    machine.ssh = client
    machine.sftp = client.open_sftp()
    machine.ssh_status = True
    reopen = machine.ssh_open
    reopened = []
    message = f"the SSH session to {HOST_ALIAS} was reopened; the in-process session must stay connected"

    def _no_reopen():
        if not machine.ssh_status:
            # Recorded as well: a caller may swallow the error (best-effort remote cleanup).
            reopened.append(True)
            raise AssertionError(message)
        reopen()

    machine.ssh_open = _no_reopen
    try:
        yield machine
        assert not reopened, message
    finally:
        del machine.ssh_open
        machine.ssh_close()
        server_transport.close()
        server_sock.close()
        client_sock.close()
