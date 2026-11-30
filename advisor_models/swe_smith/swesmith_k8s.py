"""Run swesmith's grader with Kubernetes pods instead of Docker containers (E10 on Nautilus).

swesmith 0.0.9 grades a patch in ``run_patch_in_container``
(``swesmith/harness/utils.py``) through the Docker SDK: ``docker.from_env()``,
``containers.create`` + ``start``, ``exec_run``, ``put_archive`` (swebench's
``copy_to_container``), the low-level ``api.exec_create/exec_start/
exec_inspect`` (swebench's ``exec_run_with_timeout``), ``stop`` and ``remove``.
Nautilus pods cannot reach a Docker daemon, so ``install()`` swaps the
``docker`` module those two swesmith modules use for a stand-in whose client
creates a pod per container (``container_backend.KubeBackend``) and runs each
call with ``kubectl exec``. Everything else is swesmith's own code, unchanged:
the checkout steps, the patch application, the test command, the eval script,
the log parser and ``get_eval_report``.

What the stand-in keeps from Docker, so the grader sees the same results:

- ``exec_run(cmd)`` splits a string command with ``shlex`` and runs it without a
  shell, as docker-py does; ``workdir`` and ``environment`` are honoured; the
  output is stdout and stderr together (docker-py's default, demux off); the
  exit code is the command's.
- ``exec_start(stream=True)`` streams that combined output while the command
  runs; ``exec_inspect`` gives its PID inside the container, so the grader's
  timeout kill reaches it.
- ``user`` other than root and ``detach`` on a call that needs output are
  refused instead of being silently ignored.

Active only with ``E10_CONTAINER_BACKEND=k8s``, and only on top of
``swesmith_arm.install()`` (``SWESMITH_IMAGE_OVERRIDE`` names the image to
grade in; on Nautilus, E7's x86 Tenacity image from the lab registry).
``pull_image`` becomes a no-op: the kubelet pulls the pinned image.

Written against swesmith 0.0.9 / swebench 4.1.0; ``install()`` checks the code
it stands in for still makes the calls listed above.
"""

import inspect
import itertools
import shlex
import subprocess
import threading
import types
import uuid
from collections import namedtuple
from typing import Any, Dict, Iterator, Optional

from .container_backend import KubeBackend, k8s_memory, pod_name, use_k8s

ExecResult = namedtuple("ExecResult", "exit_code,output")

_lock = threading.Lock()
_installed = False


class SwesmithK8sError(RuntimeError):
    pass


def _split(cmd: Any) -> list:
    return shlex.split(cmd) if isinstance(cmd, str) else list(cmd)


def _check_user(user: Optional[str]) -> None:
    if user not in (None, "", "root"):
        raise SwesmithK8sError(f"exec as user {user!r} is not supported on Kubernetes (sandbox pods run as root)")


class KubeContainer:
    """Docker SDK ``Container`` for one sandbox pod."""

    def __init__(self, client: "KubeClient", name: str, image: str, command: list, memory: str):
        self.client = client
        self.name = name
        self.id = name
        self.image = image
        self._command = command
        self._memory = memory
        self.status = "created"

    @property
    def _kube(self) -> KubeBackend:
        return self.client.kube

    def start(self) -> None:
        self._kube.start(self.id, self.image, self._command, role="grade", memory=self._memory)
        self.status = "running"

    def exec_run(self, cmd: Any, workdir: Optional[str] = None, user: Optional[str] = None,
                 environment: Optional[Dict[str, str]] = None, detach: bool = False, **_: Any) -> ExecResult:
        _check_user(user)
        argv = self._kube.exec_argv(self.id, _split(cmd), workdir=workdir, env=environment, merge_stderr=True)
        if detach:
            subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return ExecResult(None, None)
        proc = subprocess.run(argv, capture_output=True, timeout=3600)
        return ExecResult(proc.returncode, proc.stdout)

    def put_archive(self, path: str, data: bytes) -> bool:
        self._kube.put_archive(self.id, path, data)
        return True

    def stop(self, timeout: int = 10) -> None:
        self.status = "exited"

    def kill(self, *_: Any, **__: Any) -> None:
        self.status = "exited"

    def remove(self, force: bool = False, **_: Any) -> None:
        self._kube.delete(self.id)
        self.status = "removed"


class KubeContainers:
    def __init__(self, client: "KubeClient"):
        self.client = client

    def create(self, image: str, command: Any = None, name: Optional[str] = None, user: Optional[str] = None,
               mem_limit: Optional[str] = None, **_: Any) -> KubeContainer:
        # platform, detach, ... do not apply: the pod's node architecture comes
        # from E10_K8S_ARCH, and a pod always runs detached.
        _check_user(user)
        raw = name or f"e10cx-grade-{uuid.uuid4().hex[:8]}"
        memory = k8s_memory(mem_limit) if mem_limit else None
        return KubeContainer(self.client, pod_name(raw), image, _split(command or "sleep 4h"), memory)

    def run(self, image: str, command: Any = None, **kw: Any) -> KubeContainer:
        c = self.create(image, command, **kw)
        c.start()
        return c


class KubeApi:
    """The low-level calls of swebench's ``exec_run_with_timeout``."""

    def __init__(self, client: "KubeClient"):
        self.client = client
        self._execs: Dict[str, dict] = {}
        self._ids = itertools.count(1)
        self._lock = threading.Lock()

    def exec_create(self, container: Any, cmd: Any, **_: Any) -> dict:
        cid = getattr(container, "id", container)
        with self._lock:
            exec_id = f"e10exec{next(self._ids)}-{uuid.uuid4().hex[:6]}"
            self._execs[exec_id] = {"container": cid, "argv": _split(cmd), "pidfile": f"/tmp/.{exec_id}.pid"}
        return {"Id": exec_id}

    def exec_start(self, exec_id: str, stream: bool = False, **_: Any):
        e = self._execs[exec_id]
        # Write the command's PID (inside the container) before exec, so
        # exec_inspect can report it; exec keeps the PID.
        argv = ["sh", "-c", 'echo $$ > "$1"; shift; exec "$@" 2>&1', "e10", e["pidfile"], *e["argv"]]
        proc = subprocess.Popen(self.client.kube.exec_argv(e["container"], argv),
                                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        e["proc"] = proc

        def chunks() -> Iterator[bytes]:
            for chunk in iter(lambda: proc.stdout.read1(65536), b""):
                yield chunk
            proc.wait()

        if stream:
            return chunks()
        return b"".join(chunks())

    def exec_inspect(self, exec_id: str) -> dict:
        e = self._execs[exec_id]
        out = self.client.kube.exec(e["container"], ["cat", e["pidfile"]], check=False, timeout=60)
        pid = int(out.stdout.strip()) if out.returncode == 0 and out.stdout.strip().isdigit() else 0
        proc = e.get("proc")
        running = proc is not None and proc.poll() is None
        return {"Pid": pid, "Running": running, "ExitCode": None if running or proc is None else proc.returncode}

    def inspect_container(self, container: Any) -> dict:
        # Only used by swebench when stop() fails; ours does not.
        return {"State": {"Pid": 0}}


class KubeClient:
    def __init__(self):
        self.kube = KubeBackend()
        self.containers = KubeContainers(self)
        self.api = KubeApi(self)


def _docker_module_stand_in(docker_module: types.ModuleType) -> types.ModuleType:
    mod = types.ModuleType("docker")
    mod.__dict__.update({k: v for k, v in docker_module.__dict__.items() if not k.startswith("__")})
    mod.from_env = lambda *a, **kw: KubeClient()
    mod.__e10_k8s__ = True
    return mod


def _check_code(utils_mod: Any, docker_utils: Any) -> None:
    expected = [
        (utils_mod.run_patch_in_container, "docker.from_env()"),
        (utils_mod.run_patch_in_container, "client.containers.create("),
        (utils_mod.run_patch_in_container, "container.start()"),
        (utils_mod.run_patch_in_container, "container.exec_run("),
        (docker_utils.copy_to_container, "container.put_archive("),
        (docker_utils.exec_run_with_timeout, "container.client.api.exec_create("),
        (docker_utils.exec_run_with_timeout, "container.client.api.exec_start(exec_id, stream=True)"),
        (docker_utils.exec_run_with_timeout, 'container.client.api.exec_inspect(exec_id)["Pid"]'),
        (docker_utils.cleanup_container, "container.remove(force=True)"),
    ]
    for fn, snippet in expected:
        if snippet not in inspect.getsource(fn):
            raise SwesmithK8sError(
                f"{fn.__qualname__} no longer contains {snippet!r}; the Kubernetes stand-in "
                "would not do what it says. Stop and re-check."
            )


def install() -> bool:
    """Grade in pods. No-op (False) unless E10_CONTAINER_BACKEND=k8s. Idempotent."""
    global _installed
    if not use_k8s():
        return False
    with _lock:
        if _installed:
            return True
        from .swesmith_arm import install as install_arm

        if not install_arm():
            raise SwesmithK8sError("E10_CONTAINER_BACKEND=k8s needs SWESMITH_IMAGE_OVERRIDE (the image to grade in)")
        import docker
        import swebench.harness.docker_utils as docker_utils
        import swesmith.harness.utils as utils_mod
        import swesmith.profiles.base as base_mod

        _check_code(utils_mod, docker_utils)
        KubeBackend()  # fail now, not at the first grading, if the namespace is unknown

        def pull_image(self: Any) -> None:
            return None  # the kubelet pulls the (pinned) image

        base_mod.RepoProfile.pull_image = pull_image
        stand_in = _docker_module_stand_in(docker)
        utils_mod.docker = stand_in
        base_mod.docker = stand_in
        _installed = True
        return True


def describe() -> Optional[dict]:
    if not _installed:
        return None
    kube = KubeBackend()
    return {"backend": "k8s", "namespace": kube.namespace, "arch": kube.arch}
