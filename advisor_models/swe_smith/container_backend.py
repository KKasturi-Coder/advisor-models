"""Where E10's sandbox containers run: Docker on the Spark, Kubernetes pods on Nautilus.

Two places start containers from the SWE-smith Tenacity image:

  - codex_agent_server.py: one container per Codex session (``e10cx-sess-*``);
  - the swesmith grader (via swesmith_k8s.py): one container per grading.

On the Spark both use the local Docker daemon. Nautilus pods cannot run Docker
(no privileged pods), so with ``E10_CONTAINER_BACKEND=k8s`` each container
becomes a pod in the same namespace, driven with ``kubectl`` exactly the way
the Docker path drives ``docker``: create, exec (argv, no shell), copy a file
in, delete. The commands run inside the container are unchanged.

``kubectl`` uses the in-cluster ServiceAccount of the pod it runs in
(``nautilus/rbac.yaml`` in the hecate repo grants pods create/get/list/delete
and pods/exec). Settings, all from the environment:

  E10_CONTAINER_BACKEND   docker (default) | k8s
  E10_K8S_NAMESPACE       default: the ServiceAccount's namespace
  E10_KUBECTL             kubectl binary (default "kubectl")
  E10_K8S_ARCH            node architecture for sandbox pods (default amd64)
  E10_K8S_CPU             CPU per sandbox pod, requests = limits (default 2)
  E10_K8S_MEMORY          memory per session pod, requests = limits (default 8Gi);
                          a grading pod uses swesmith's own mem_limit (10g)
  E10_K8S_READY_TIMEOUT   seconds to wait for a pod to be Ready (default 900)
  E10_K8S_PULL_SECRET     imagePullSecret name (optional)
  E10_K8S_NODE_AFFINITY   comma-separated node hostnames sandbox pods prefer
                          (optional; nodes that already hold the image)
  E10_CODEX_IMAGE         image whose /opt/codex holds the Codex package
                          (session pods only; copied in by an initContainer)
  E10_OWNER_POD_NAME/UID  the pod that starts sandboxes (downward API); set as
                          ownerReference, so sandboxes die with it
  E10_RUN_LABEL           value of the e10cx-run label (default "unset")
  E10_PURPOSE             value of the purpose label (default "e10")
  E10_DELETE_AFTER        value of the delete-after label, YYYY-MM-DD (required)
  E10_PROXY_HOST          address sandboxes use to reach this pod (POD_IP)
"""

import hashlib
import json
import os
import re
import subprocess
from pathlib import Path
from typing import Dict, List, Optional, Sequence

BACKEND_ENV = "E10_CONTAINER_BACKEND"
SA_NAMESPACE_FILE = "/var/run/secrets/kubernetes.io/serviceaccount/namespace"
# What a session container ran on the Spark (`docker run ... sleep 4h`).
SANDBOX_LIFETIME_S = 4 * 3600


def backend_name() -> str:
    name = os.environ.get(BACKEND_ENV, "docker").strip().lower() or "docker"
    if name not in ("docker", "k8s"):
        raise ValueError(f"{BACKEND_ENV} must be docker or k8s, got {name!r}")
    return name


def use_k8s() -> bool:
    return backend_name() == "k8s"


def pod_name(raw: str) -> str:
    """A valid, unique pod name (DNS-1123, <= 63 chars) for a container name.

    Docker names such as ``swesmith.eval.eval_1a2b.jd__tenacity.0d40e76f.lm_rewrite__x``
    have underscores and can be long; a hash of the raw name keeps them distinct.
    """
    clean = re.sub(r"[^a-z0-9-]+", "-", raw.lower()).strip("-")
    digest = hashlib.sha256(raw.encode()).hexdigest()[:8]
    if clean == raw and len(clean) <= 63:
        return clean
    return f"{clean[:54].rstrip('-')}-{digest}"


def k8s_memory(docker_mem: str) -> str:
    """Docker's mem_limit ("10g", "512m") as a Kubernetes quantity ("10Gi", "512Mi")."""
    m = re.fullmatch(r"(\d+)([kmgt]?)b?", docker_mem.strip().lower())
    if not m:
        return docker_mem
    num, unit = m.groups()
    return num + {"": "", "k": "Ki", "m": "Mi", "g": "Gi", "t": "Ti"}[unit]


def in_dir_argv(argv: Sequence[str], workdir: Optional[str] = None,
                env: Optional[Dict[str, str]] = None, merge_stderr: bool = False) -> List[str]:
    """argv run in ``workdir`` with ``env`` added, without a shell parsing argv.

    ``docker exec -w W -e K=V c argv`` has no kubectl equivalent; this is
    ``sh -c 'cd "$1" && shift && exec env K=V argv'``, argv passed as
    positional parameters so nothing in it is re-parsed.
    """
    kv = [f"{k}={v}" for k, v in (env or {}).items()]
    redirect = " 2>&1" if merge_stderr else ""
    if workdir is None and not merge_stderr:
        return ["env", *kv, *argv] if kv else list(argv)
    script = ('cd "$1" && shift && ' if workdir is not None else "") + f'exec env "$@"{redirect}'
    return ["sh", "-c", script, "e10", *([workdir] if workdir is not None else []), *kv, *argv]


class KubeBackend:
    """Sandbox pods driven with kubectl (see module docstring)."""

    def __init__(self):
        self.kubectl = os.environ.get("E10_KUBECTL", "kubectl")
        ns = os.environ.get("E10_K8S_NAMESPACE", "").strip()
        if not ns and Path(SA_NAMESPACE_FILE).exists():
            ns = Path(SA_NAMESPACE_FILE).read_text().strip()
        if not ns:
            raise RuntimeError("E10_K8S_NAMESPACE is not set and no ServiceAccount namespace is mounted")
        self.namespace = ns
        self.arch = os.environ.get("E10_K8S_ARCH", "amd64")
        self.cpu = os.environ.get("E10_K8S_CPU", "2")
        self.memory = os.environ.get("E10_K8S_MEMORY", "8Gi")
        self.ready_timeout = int(os.environ.get("E10_K8S_READY_TIMEOUT", "900"))
        self.pull_secret = os.environ.get("E10_K8S_PULL_SECRET", "").strip()
        self.preferred_nodes = [n for n in os.environ.get("E10_K8S_NODE_AFFINITY", "").split(",") if n.strip()]
        self.codex_image = os.environ.get("E10_CODEX_IMAGE", "").strip()
        self.owner_name = os.environ.get("E10_OWNER_POD_NAME", "").strip()
        self.owner_uid = os.environ.get("E10_OWNER_POD_UID", "").strip()
        self.run_label = re.sub(r"[^A-Za-z0-9_.-]", "-", os.environ.get("E10_RUN_LABEL", "unset"))[:63]
        # Namespace policy: every pod carries purpose and delete-after labels.
        self.purpose = re.sub(r"[^A-Za-z0-9_.-]", "-", os.environ.get("E10_PURPOSE", "e10").strip() or "e10")[:63]
        self.delete_after = os.environ.get("E10_DELETE_AFTER", "").strip()
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", self.delete_after):
            raise RuntimeError("E10_DELETE_AFTER must be set to a date (YYYY-MM-DD) for sandbox pod labels")

    # ------------------------------------------------------------ kubectl

    def _kubectl(self, *args: str, timeout: int = 300, check: bool = True,
                 input: Optional[bytes] = None) -> subprocess.CompletedProcess:
        proc = subprocess.run([self.kubectl, "-n", self.namespace, *args], input=input,
                              capture_output=True, timeout=timeout)
        if check and proc.returncode != 0:
            raise RuntimeError(f"kubectl {args[0]} failed ({proc.returncode}): "
                               f"{proc.stderr.decode(errors='replace').strip()[:500]}")
        return proc

    # ------------------------------------------------------------ pods

    def manifest(self, name: str, image: str, command: Sequence[str], *, role: str,
                 workdir: Optional[str] = None, memory: Optional[str] = None,
                 with_codex: bool = False) -> dict:
        memory = memory or self.memory
        container = {
            "name": "main", "image": image, "imagePullPolicy": "IfNotPresent",
            "command": list(command),
            "resources": {"requests": {"cpu": self.cpu, "memory": memory},
                          "limits": {"cpu": self.cpu, "memory": memory}},
        }
        if workdir:
            container["workingDir"] = workdir
        spec: dict = {
            "restartPolicy": "Never",
            "activeDeadlineSeconds": SANDBOX_LIFETIME_S + 600,
            "terminationGracePeriodSeconds": 5,
            "enableServiceLinks": False,
            "automountServiceAccountToken": False,
            "nodeSelector": {"kubernetes.io/arch": self.arch},
            "containers": [container],
        }
        if self.pull_secret:
            spec["imagePullSecrets"] = [{"name": self.pull_secret}]
        if self.preferred_nodes:
            spec["affinity"] = {"nodeAffinity": {"preferredDuringSchedulingIgnoredDuringExecution": [{
                "weight": 100, "preference": {"matchExpressions": [{
                    "key": "kubernetes.io/hostname", "operator": "In", "values": self.preferred_nodes}]}}]}}
        if with_codex:
            if not self.codex_image:
                raise RuntimeError("E10_CODEX_IMAGE is not set: session pods need the Codex package")
            spec["volumes"] = [{"name": "codex", "emptyDir": {}}]
            spec["initContainers"] = [{
                "name": "codex-pkg", "image": self.codex_image, "imagePullPolicy": "IfNotPresent",
                "command": ["sh", "-c", "cp -a /opt/codex/. /codex/"],
                "volumeMounts": [{"name": "codex", "mountPath": "/codex"}],
                "resources": {"requests": {"cpu": "100m", "memory": "256Mi"},
                              "limits": {"cpu": "100m", "memory": "256Mi"}},
            }]
            container["volumeMounts"] = [{"name": "codex", "mountPath": "/opt/codex", "readOnly": True}]
        metadata: dict = {"name": name,
                          "labels": {"app": "e10cx", "e10cx-role": role, "e10cx-run": self.run_label,
                                     "purpose": self.purpose, "delete-after": self.delete_after}}
        if self.owner_name and self.owner_uid:
            metadata["ownerReferences"] = [{"apiVersion": "v1", "kind": "Pod", "name": self.owner_name,
                                            "uid": self.owner_uid, "blockOwnerDeletion": False}]
        return {"apiVersion": "v1", "kind": "Pod", "metadata": metadata, "spec": spec}

    def create(self, manifest: dict) -> None:
        self._kubectl("create", "-f", "-", input=json.dumps(manifest).encode(), timeout=120)

    def wait_ready(self, name: str) -> None:
        proc = self._kubectl("wait", "--for=condition=Ready", f"pod/{name}",
                             f"--timeout={self.ready_timeout}s", timeout=self.ready_timeout + 60, check=False)
        if proc.returncode != 0:
            status = self._kubectl("get", "pod", name, "-o", "jsonpath={.status}", check=False).stdout
            raise RuntimeError(f"pod {name} not Ready within {self.ready_timeout} s: "
                               f"{status.decode(errors='replace')[:800]}")

    def start(self, name: str, image: str, command: Sequence[str], **kw) -> None:
        """Create the pod and wait until it runs (``docker run -d``)."""
        self.create(self.manifest(name, image, command, **kw))
        try:
            self.wait_ready(name)
        except Exception:
            self.delete(name)
            raise

    def delete(self, name: str) -> None:
        self._kubectl("delete", "pod", name, "--wait=false", "--grace-period=0",
                      "--ignore-not-found", timeout=60, check=False)

    # ------------------------------------------------------------ exec

    def exec_argv(self, name: str, argv: Sequence[str], *, workdir: Optional[str] = None,
                  env: Optional[Dict[str, str]] = None, stdin: bool = False,
                  merge_stderr: bool = False) -> List[str]:
        """The full kubectl command line (for Popen)."""
        return [self.kubectl, "-n", self.namespace, "exec", *(["-i"] if stdin else []), name,
                "-c", "main", "--", *in_dir_argv(argv, workdir, env, merge_stderr)]

    def exec(self, name: str, argv: Sequence[str], *, workdir: Optional[str] = None,
             env: Optional[Dict[str, str]] = None, timeout: int = 300, check: bool = True,
             input: Optional[bytes] = None, merge_stderr: bool = False,
             text: bool = True) -> subprocess.CompletedProcess:
        proc = subprocess.run(self.exec_argv(name, argv, workdir=workdir, env=env, stdin=input is not None,
                                             merge_stderr=merge_stderr),
                              input=input, capture_output=True, timeout=timeout)
        if text:
            proc = subprocess.CompletedProcess(proc.args, proc.returncode,
                                               proc.stdout.decode(errors="replace"),
                                               proc.stderr.decode(errors="replace"))
        if check and proc.returncode != 0:
            err = proc.stderr if text else proc.stderr.decode(errors="replace")
            raise RuntimeError(f"exec {argv[0]} in {name} failed ({proc.returncode}): {err.strip()[:500]}")
        return proc

    def copy_in(self, src: str, name: str, dest: str) -> None:
        """``docker cp src name:dest`` for one file (no tar needed in the image)."""
        data = Path(src).read_bytes()
        self.exec(name, ["sh", "-c", 'mkdir -p "$(dirname "$1")" && cat > "$1"', "e10", dest],
                  input=data, timeout=120)

    def put_archive(self, name: str, path: str, tar_bytes: bytes) -> None:
        """Docker SDK ``put_archive``: extract a tar stream at ``path``."""
        self.exec(name, ["tar", "-x", "-C", path], input=tar_bytes, timeout=120)
