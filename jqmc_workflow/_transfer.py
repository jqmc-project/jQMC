"""Data transfer between localhost and a remote server.

The client is always localhost, so only server_machine_name is required.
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

import fnmatch
import glob
import os
import posixpath
import shlex
from logging import getLogger

from .machine import Machines_handler, get_machine

logger = getLogger("jqmc-workflow").getChild(__name__)


def _server_path_under_root(local_path: str, local_root: str, server_root: str) -> str | None:
    """Map *local_path* to the server by its path components below *local_root*.

    The part of *local_path* below *local_root* is joined onto *server_root*
    (with POSIX separators, as the server is reached over SSH/SFTP).  Both
    roots are normalized first, so containment is decided per path
    component: a sibling sharing a name prefix with the root (``<root>-backup``)
    or a path that merely contains the root string is not under the root.

    Returns:
        str | None: The server path, or ``None`` when *local_path* is neither
        *local_root* itself nor below it.
    """
    root = os.path.normpath(os.path.abspath(local_root))
    rel = os.path.relpath(os.path.normpath(os.path.abspath(local_path)), root)
    if rel == os.pardir or rel.startswith(os.pardir + os.sep) or os.path.isabs(rel):
        return None
    server_root = posixpath.normpath(server_root)
    if rel == os.curdir:
        return server_root
    return posixpath.join(server_root, *rel.split(os.sep))


class Data_transfer:
    """Map workflow file operations between localhost and a configured server.

    Remote paths preserve the local path below the ``localhost`` workspace
    root, joined onto the server's ``workspace_root``. Mapping normalizes
    absolute local path components; it does not resolve symbolic links.
    The local root defaults to the user's home directory when the localhost
    entry or its workspace root is unavailable.

    Uploads and downloads copy their source, overwrite matching destination
    files, and retain unrelated destination entries. Operations are not
    transactional: an error does not roll back earlier copies or deletions.
    The server ``Machine`` is process-shared; ``ssh_close()`` is a no-op,
    and ``close_all_machines()`` owns final connection shutdown.

    Args:
        server_machine_name (str):
            Server entry in ``~/.jqmc_setting/machine_data.yaml``.
        safe_mode (bool):
            Before uploading, check that the server root is a directory if
            it is nonempty, even for a local server. Downloads and
            cleanup do not perform this additional check.
    """

    def __init__(self, server_machine_name: str, safe_mode: bool = False):
        # Process-wide cached Machine so all JobSubmissions on the same
        # server share a single authenticated SSH transport. See the
        # registry block in ``machine.py`` for the rationale.
        self.server_machine = get_machine(server_machine_name)
        self.machine_handler = Machines_handler(self.server_machine)
        self.safe_mode = safe_mode

        # Local root from machine_data.yaml (for path mapping)
        self._local_root = self._resolve_local_root()

    def _resolve_local_root(self) -> str:
        """Determine the local workspace_root from localhost entry."""
        try:
            # localhost Machine never opens SSH (``ssh_open`` returns
            # early when ``machine_type != "remote"``) so caching it is
            # free, and an explicit ``ssh_close()`` would be a no-op here.
            local_m = get_machine("localhost")
            return local_m.workspace_root or os.path.expanduser("~")
        except (KeyError, FileNotFoundError):
            return os.path.expanduser("~")

    def ssh_close(self):
        # No-op: the underlying Machine is shared via ``get_machine``
        # and torn down centrally by :py:func:`close_all_machines` at
        # workflow end. Tearing it down here would force the next
        # ``_submit_and_wait`` to re-authenticate (OTP again).
        return

    # -- put (local -> remote) --------------------------------------

    def put_objects(self, from_objects=None, exclude_patterns=None, *, work_dir=None):
        """Copy local files or directories to their mapped server paths.

        A local server performs no transfer, after the optional safe-mode
        root check. For a remote server, both *work_dir* and each selected
        source must map below the configured localhost workspace root.

        Args:
            from_objects (list[str], optional):
                File or directory paths, or local glob patterns, resolved
                relative to *work_dir*. Absolute paths are also accepted
                under the local root. ``None`` or an empty list copies the
                whole directory tree. Glob expansion is not recursive;
                selected directories are copied recursively. Unmatched
                globs and missing literal paths under the root are skipped.
            exclude_patterns (list[str], optional):
                Regular expressions matched with ``re.match`` against file
                basenames and entries encountered inside copied directories.
                Matching directory entries exclude their entire subtree;
                a selected directory's own basename is not checked.
            work_dir (str, optional):
                Local directory whose relative path below the localhost
                workspace root determines the remote counterpart. Relative
                paths use the current directory; ``None`` or an empty string
                uses ``os.getcwd()``. Pass explicitly for concurrent jobs.

        Raises:
            ValueError: The remote workspace root is unset, or *work_dir*
                or a selected source lies outside the local workspace root.
            FileNotFoundError: Safe mode cannot find a nonempty configured
                server root as a directory.

        Transfer exceptions propagate; earlier copies are not rolled back.
        """
        from_objects = from_objects or []
        exclude_patterns = exclude_patterns or []

        local_root = self._local_root
        server_root = self.server_machine.workspace_root

        if self.safe_mode:
            if server_root and not self.server_machine.is_dir(server_root):
                raise FileNotFoundError(f"Server root {server_root} not found.")

        local_cwd = os.path.abspath(work_dir) if work_dir else os.path.abspath(os.getcwd())

        if self.server_machine.machine_type == "local":
            logger.debug("Server is localhost; skipping put_objects.")
            return

        if server_root is None:
            raise ValueError("server workspace_root is not configured.")

        server_dir = _server_path_under_root(local_cwd, local_root, server_root)
        if server_dir is None:
            raise ValueError(f"work_dir ({local_cwd}) is not under local root ({local_root}). Cannot map paths to remote.")

        if not from_objects:
            # Sync entire work_dir
            client_dir = local_cwd
            self.machine_handler.put_dir(
                from_dir=client_dir,
                to_dir=server_dir,
                exclude_patterns=exclude_patterns,
            )
        else:
            # Expand local glob patterns (e.g. "*.h5")
            expanded = []
            for obj in from_objects:
                if any(c in obj for c in ("*", "?", "[")):
                    expanded.extend(glob.glob(os.path.join(local_cwd, obj)))
                else:
                    expanded.append(os.path.join(local_cwd, obj))

            for obj_abs in expanded:
                from_path = obj_abs
                to_path = _server_path_under_root(obj_abs, local_root, server_root)
                if to_path is None:
                    raise ValueError(f"{obj_abs} is not under local root ({local_root}). Cannot map paths to remote.")
                if os.path.isfile(from_path):
                    self.machine_handler.put(
                        from_file=from_path,
                        to_file=to_path,
                        exclude_patterns=exclude_patterns,
                    )
                elif os.path.isdir(from_path):
                    self.machine_handler.put_dir(
                        from_dir=from_path,
                        to_dir=to_path,
                        exclude_patterns=exclude_patterns,
                    )

    # -- get (remote -> local) --------------------------------------

    def get_objects(self, from_objects=None, exclude_patterns=None, *, work_dir=None, optional_patterns=None):
        """Copy objects from the mapped server directory into *work_dir*.

        A local server returns without validating or copying files. Remote
        downloads require *work_dir* to map below the localhost workspace
        root. The server source and unrelated local entries are retained.

        Args:
            from_objects (list[str], optional):
                Literal file/directory paths relative to the mapped remote
                directory, or glob patterns. ``None`` or an empty list copies
                the whole directory tree. Globs match only top-level entry
                basenames; directory components in a glob are ignored.
                Selected directories are copied recursively. An unmatched
                glob requests nothing, and an ``OSError`` while listing
                entries for a glob is treated as an empty match.
            exclude_patterns (list[str], optional):
                Regular expressions matched with ``re.match`` against file
                basenames and entries encountered inside copied directories.
                Matching directory entries exclude their entire subtree;
                a selected directory's own basename is not checked.
            work_dir (str, optional):
                Local directory that identifies the remote counterpart and
                receives downloaded objects at the same relative paths.
                Relative paths use the current directory; ``None`` or an
                empty string uses ``os.getcwd()``. Pass explicitly for
                concurrent jobs.
            optional_patterns (list[str], optional):
                ``fnmatch`` patterns applied to each requested object name
                after glob expansion. A missing matching object is skipped
                with a warning. These patterns do not suppress errors while
                copying an existing object or the whole directory tree.

        Raises:
            ValueError: The remote workspace root is unset, or *work_dir*
                lies outside the local workspace root.
            FileNotFoundError: A requested remote object is missing and
                matches no optional pattern.

        Transfer exceptions propagate; earlier copies are not rolled back.
        """
        from_objects = from_objects or []
        exclude_patterns = exclude_patterns or []
        optional_patterns = optional_patterns or []

        local_root = self._local_root
        server_root = self.server_machine.workspace_root

        if self.server_machine.machine_type == "local":
            logger.debug("Server is localhost; skipping get_objects.")
            return

        if server_root is None:
            raise ValueError("server workspace_root is not configured.")

        local_cwd = os.path.abspath(work_dir) if work_dir else os.path.abspath(os.getcwd())
        server_dir = _server_path_under_root(local_cwd, local_root, server_root)
        if server_dir is None:
            raise ValueError(f"work_dir ({local_cwd}) is not under local root ({local_root}).")

        client_dir = local_cwd

        if not from_objects:
            self.machine_handler.get_dir(
                from_dir=server_dir,
                to_dir=client_dir,
                exclude_patterns=exclude_patterns,
            )
        else:
            # Expand glob patterns (e.g. "*.h5") via SFTP listdir
            expanded = []
            for obj in from_objects:
                if any(c in obj for c in ("*", "?", "[")):
                    pattern = os.path.basename(obj)
                    try:
                        with self.server_machine.sftp_session() as sftp:
                            entries = sftp.listdir(server_dir)
                    except OSError:
                        entries = []
                    matched = [e for e in entries if fnmatch.fnmatch(e, pattern)]
                    expanded.extend(matched)
                else:
                    expanded.append(obj)

            for obj in expanded:
                from_path = os.path.join(server_dir, obj)
                if not self.server_machine.exist(object_name=from_path):
                    if any(fnmatch.fnmatch(obj, pat) for pat in optional_patterns):
                        logger.warning(f"Optional file not found on server (skipped): {from_path}")
                        continue
                    raise FileNotFoundError(f"{from_path} not found on server.")
                # The local counterpart of from_path, relative to the mapped directories.
                to_path = os.path.join(client_dir, posixpath.relpath(from_path, server_dir))
                if self.server_machine.is_file(file_name=from_path):
                    self.machine_handler.get(
                        from_file=from_path,
                        to_file=to_path,
                        exclude_patterns=exclude_patterns,
                    )
                else:
                    self.machine_handler.get_dir(
                        from_dir=from_path,
                        to_dir=to_path,
                        exclude_patterns=exclude_patterns,
                    )

    # -- remove (local + remote) ----------------------------------

    def remove_objects(
        self,
        patterns: list[str],
        *,
        work_dir: str | None = None,
        protected_basenames: "frozenset[str] | set[str] | None" = None,
    ) -> None:
        """Delete matching local files, then attempt remote cleanup.

        Local cleanup runs even for a local server or an unmappable remote
        directory. Only files are deleted; matching directories are retained.
        Local filesystem errors propagate and prevent the remote phase.
        Earlier deletions are not rolled back.

        For a remote server, cleanup uses the same relative directory below
        its workspace root. An unset server root or a *work_dir* outside the
        local root produces a warning and skips remote cleanup. Each remote
        command failure is logged as a warning, then the next pattern is
        attempted; remote failure does not undo local cleanup.

        Args:
            patterns (list[str]):
                Patterns expanded locally as ``work_dir/**/pattern`` with
                recursive globbing. Remote cleanup uses ``find -name`` at
                every depth. Basename patterns such as ``restart.h5`` or
                ``hamiltonian_data_opt_step_*.h5`` can be used in both phases.
                Patterns with no matching files do nothing.
            work_dir (str, optional):
                Local cleanup directory and the basis for remote mapping.
                Relative paths use the current directory; ``None`` or an
                empty string uses ``os.getcwd()``.
            protected_basenames (frozenset[str] | set[str], optional):
                Basenames to retain at every depth, such as
                ``workflow_state.toml``. Local comparisons are exact;
                remote protection uses ``find -name``. The caller supplies
                the protected names; none are added automatically.
        """
        local_cwd = os.path.abspath(work_dir) if work_dir else os.path.abspath(os.getcwd())
        protected = frozenset(protected_basenames or ())

        # -- Local deletion (always, recursive) -------------------
        for pattern in patterns:
            for fpath in sorted(glob.glob(os.path.join(local_cwd, "**", pattern), recursive=True)):
                if not os.path.isfile(fpath):
                    continue
                if os.path.basename(fpath) in protected:
                    logger.warning(f"  Cleanup: refusing to delete protected file {os.path.relpath(fpath, local_cwd)}")
                    continue
                os.remove(fpath)
                relpath = os.path.relpath(fpath, local_cwd)
                logger.info(f"  Cleanup: removed local file {relpath}")

        # -- Remote deletion (only for non-local machines) --------
        if self.server_machine.machine_type == "local":
            return

        local_root = self._local_root
        server_root = self.server_machine.workspace_root
        if server_root is None:
            logger.warning("Cleanup: server workspace_root not configured; skipping remote cleanup.")
            return

        server_dir = _server_path_under_root(local_cwd, local_root, server_root)
        if server_dir is None:
            logger.warning(f"Cleanup: work_dir ({local_cwd}) is not under local root ({local_root}). Skipping remote cleanup.")
            return

        # Build a `find ... -name X ! -name P1 ! -name P2 ... -delete` clause
        # so protected files are spared remotely as well.
        protect_clause = " ".join(f"! -name {shlex.quote(p)}" for p in sorted(protected))
        for pattern in patterns:
            try:
                # Quote both the directory and the user-supplied glob to
                # prevent shell-meta-character injection.
                cmd = (f"find {shlex.quote(server_dir)} -name {shlex.quote(pattern)} {protect_clause} -type f -delete").rstrip()
                self.server_machine.run_command(cmd)
                logger.info(f"  Cleanup: removed remote files matching {pattern} (recursive)")
            except Exception as exc:
                logger.warning(f"  Cleanup: failed to remove remote '{pattern}': {exc}")
