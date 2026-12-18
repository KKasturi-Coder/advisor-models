"""Offline tests of container_backend.py and the Kubernetes path of swesmith_k8s.py
and codex_agent_server.py (E10 on Nautilus).

No cluster, Docker, GPU or network: kubectl is never run. The argv that would
follow ``kubectl exec ... --`` is run with the local shell instead, so the
workdir/env/stderr handling and swebench's own exec_run_with_timeout are
exercised for real.

Run: python -m pytest tests/test_e10_container_backend.py
"""

import io
import json
import os
import subprocess
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from advisor_models.swe_smith import container_backend as cb  # noqa: E402

try:
    from advisor_models.swe_smith import swesmith_k8s as sk
except Exception:  # pragma: no cover
    sk = None

try:
    import swebench.harness.docker_utils as docker_utils  # noqa: F401
    import swesmith.harness.utils  # noqa: F401
    HAVE_SWESMITH = True
except Exception:  # pragma: no cover - depends on the machine
    HAVE_SWESMITH = False

K8S_ENV = {"E10_CONTAINER_BACKEND": "k8s", "E10_K8S_NAMESPACE": "ns-test", "E10_DELETE_AFTER": "2027-01-31"}


class LocalKube(cb.KubeBackend):
    """KubeBackend whose 'pod' is the local machine: exec runs argv here."""

    def __init__(self, root: Path):
        super().__init__()
        self.root = root
        self.created, self.deleted = [], []

    def exec_argv(self, name, argv, *, workdir=None, env=None, stdin=False, merge_stderr=False):
        return cb.in_dir_argv(argv, workdir, env, merge_stderr)

    def start(self, name, image, command, **kw):
        self.created.append((name, image, list(command), kw))

    def delete(self, name):
        self.deleted.append(name)

    def put_archive(self, name, path, tar_bytes):
        with tarfile.open(fileobj=io.BytesIO(tar_bytes)) as t:
            t.extractall(path)


class HelpersTest(unittest.TestCase):
    def test_backend_name(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(cb.backend_name(), "docker")
            self.assertFalse(cb.use_k8s())
        with mock.patch.dict(os.environ, {"E10_CONTAINER_BACKEND": "K8S"}):
            self.assertTrue(cb.use_k8s())
        with mock.patch.dict(os.environ, {"E10_CONTAINER_BACKEND": "podman"}):
            with self.assertRaises(ValueError):
                cb.backend_name()

    def test_pod_name(self):
        self.assertEqual(cb.pod_name("e10cx-sess-1234abcd"), "e10cx-sess-1234abcd")
        raw = "swesmith.eval.eval_1a2b3c4d.jd__tenacity.0d40e76f.lm_rewrite__0siuyh3e"
        name = cb.pod_name(raw)
        self.assertRegex(name, r"^[a-z0-9]([-a-z0-9]*[a-z0-9])?$")
        self.assertLessEqual(len(name), 63)
        other = cb.pod_name(raw.replace("0siuyh3e", "0siuyh3f"))
        self.assertNotEqual(name, other)

    def test_k8s_memory(self):
        self.assertEqual(cb.k8s_memory("10g"), "10Gi")
        self.assertEqual(cb.k8s_memory("512m"), "512Mi")
        self.assertEqual(cb.k8s_memory("4Gi"), "4Gi")

    def run_local(self, argv, input=None):
        return subprocess.run(argv, capture_output=True, input=input)

    def test_in_dir_argv_workdir_env_and_no_reparse(self):
        with tempfile.TemporaryDirectory() as d:
            argv = cb.in_dir_argv(["sh", "-c", 'pwd; echo "$X"; echo "$1"', "s", "a b; $(rm -rf /)"],
                                  workdir=d, env={"X": "v w"})
            out = self.run_local(argv).stdout.decode().splitlines()
        self.assertEqual(Path(out[0]).resolve(), Path(d).resolve())
        self.assertEqual(out[1], "v w")
        self.assertEqual(out[2], "a b; $(rm -rf /)")

    def test_in_dir_argv_merges_stderr_and_keeps_exit_code(self):
        argv = cb.in_dir_argv(["sh", "-c", "echo out; echo err >&2; exit 3"], merge_stderr=True)
        proc = self.run_local(argv)
        self.assertEqual(proc.returncode, 3)
        self.assertEqual(proc.stdout.decode().split(), ["out", "err"])
        self.assertEqual(cb.in_dir_argv(["ls"]), ["ls"])


@mock.patch.dict(os.environ, {**K8S_ENV, "E10_CODEX_IMAGE": "reg/codex:0.164", "E10_OWNER_POD_NAME": "main",
                              "E10_OWNER_POD_UID": "uid-1", "E10_RUN_LABEL": "exp-10_arm-x",
                              "E10_K8S_NODE_AFFINITY": "n1,n2", "E10_K8S_PULL_SECRET": "regcred"})
class ManifestTest(unittest.TestCase):
    def test_session_manifest(self):
        k = cb.KubeBackend()
        m = k.manifest("e10cx-sess-1", "reg/tenacity:e10", ["sleep", "4h"], role="sess", workdir="/testbed",
                       with_codex=True)
        spec, main = m["spec"], m["spec"]["containers"][0]
        self.assertEqual(m["metadata"]["labels"], {"app": "e10cx", "e10cx-role": "sess", "e10cx-run": "exp-10_arm-x",
                                                    "purpose": "e10", "delete-after": "2027-01-31"})
        self.assertEqual(m["metadata"]["ownerReferences"][0]["uid"], "uid-1")
        self.assertEqual(spec["restartPolicy"], "Never")
        self.assertFalse(spec["automountServiceAccountToken"])
        self.assertEqual(spec["nodeSelector"], {"kubernetes.io/arch": "amd64"})
        self.assertEqual(spec["imagePullSecrets"], [{"name": "regcred"}])
        self.assertEqual(main["resources"]["requests"], main["resources"]["limits"])
        self.assertEqual(main["workingDir"], "/testbed")
        self.assertEqual(main["volumeMounts"][0]["mountPath"], "/opt/codex")
        self.assertEqual(spec["initContainers"][0]["image"], "reg/codex:0.164")
        values = spec["affinity"]["nodeAffinity"]["preferredDuringSchedulingIgnoredDuringExecution"][0]
        self.assertEqual(values["preference"]["matchExpressions"][0]["values"], ["n1", "n2"])

    def test_delete_after_is_required(self):
        for bad in ("", "soon"):
            with mock.patch.dict(os.environ, {"E10_DELETE_AFTER": bad}):
                with self.assertRaises(RuntimeError):
                    cb.KubeBackend()

    def test_purpose_label_from_env(self):
        with mock.patch.dict(os.environ, {"E10_PURPOSE": "e10-g1"}):
            self.assertEqual(cb.KubeBackend().purpose, "e10-g1")

    def test_grading_manifest_memory_and_no_codex(self):
        k = cb.KubeBackend()
        m = k.manifest("g", "img", ["tail", "-f", "/dev/null"], role="grade", memory="10Gi")
        self.assertNotIn("initContainers", m["spec"])
        self.assertEqual(m["spec"]["containers"][0]["resources"]["limits"]["memory"], "10Gi")

    def test_exec_argv(self):
        k = cb.KubeBackend()
        argv = k.exec_argv("p", ["git", "status"], workdir="/testbed", stdin=True)
        self.assertEqual(argv[:7], ["kubectl", "-n", "ns-test", "exec", "-i", "p", "-c"])
        self.assertEqual(argv[7:9], ["main", "--"])
        self.assertEqual(argv[-2:], ["git", "status"])

    def test_start_deletes_pod_that_never_gets_ready(self):
        k = cb.KubeBackend()
        calls = []

        inputs = []

        def fake_run(argv, **kw):
            calls.append(argv)
            inputs.append(kw.get("input"))
            rc = 1 if "wait" in argv else 0
            return subprocess.CompletedProcess(argv, rc, b"{}", b"")
        with mock.patch.object(cb.subprocess, "run", fake_run):
            with self.assertRaises(RuntimeError):
                k.start("p", "img", ["sleep", "1"], role="sess")
        verbs = [c[3] for c in calls]
        self.assertEqual(verbs[0], "create")
        self.assertIn("wait", verbs)
        self.assertEqual(verbs[-1], "delete")
        manifest = json.loads(inputs[0])
        self.assertEqual((manifest["kind"], manifest["metadata"]["name"]), ("Pod", "p"))


@unittest.skipIf(sk is None or not HAVE_SWESMITH, "swesmith 0.0.9 / swebench 4.1.0 not installed")
class SwesmithK8sTest(unittest.TestCase):
    def setUp(self):
        env = mock.patch.dict(os.environ, K8S_ENV)
        env.start()
        self.addCleanup(env.stop)
        self.tmp = Path(tempfile.mkdtemp(prefix="e10k8s-"))
        self.kube = LocalKube(self.tmp)
        self.client = sk.KubeClient.__new__(sk.KubeClient)
        self.client.kube = self.kube
        self.client.containers = sk.KubeContainers(self.client)
        self.client.api = sk.KubeApi(self.client)

    def test_code_check_matches_installed_swesmith(self):
        import swebench.harness.docker_utils as du
        import swesmith.harness.utils as um
        sk._check_code(um, du)  # raises if swesmith/swebench changed

    def test_create_start_remove(self):
        c = self.client.containers.create(image="img", name="swesmith.eval.r1.jd__tenacity.0d40e76f.x__y",
                                          user="root", detach=True, command="tail -f /dev/null",
                                          platform="linux/x86_64", mem_limit="10g")
        c.start()
        name, image, command, kw = self.kube.created[0]
        self.assertEqual((image, command, kw["memory"], kw["role"]), ("img", ["tail", "-f", "/dev/null"], "10Gi", "grade"))
        self.assertEqual(name, c.id)
        c.stop(timeout=15)
        c.remove(force=True)
        self.assertEqual(self.kube.deleted, [c.id])

    def test_exec_run_is_docker_like(self):
        c = self.client.containers.create(image="img", command="x")
        r = c.exec_run("sh -c 'echo $Y; pwd; echo e >&2; exit 4'", workdir=str(self.tmp), user="root",
                       environment={"Y": "yy"})
        self.assertEqual(r.exit_code, 4)
        lines = r.output.decode().split()
        self.assertEqual(lines[0], "yy")
        self.assertEqual(Path(lines[1]).resolve(), self.tmp.resolve())
        self.assertEqual(lines[2], "e")
        with self.assertRaises(sk.SwesmithK8sError):
            c.exec_run("true", user="nonroot")

    def test_copy_to_container_and_exec_with_timeout(self):
        from swebench.harness.docker_utils import copy_to_container, exec_run_with_timeout
        c = self.client.containers.create(image="img", command="x")
        src = self.tmp / "eval.sh"
        src.write_text("echo start\necho err >&2\necho done\n")
        dst = self.tmp / "in" / "eval.sh"
        copy_to_container(c, src, dst)
        self.assertEqual(dst.read_text(), src.read_text())
        out, timed_out, _ = exec_run_with_timeout(c, f"/bin/sh {dst}", timeout=30)
        self.assertFalse(timed_out)
        self.assertEqual(out.split(), ["start", "err", "done"])

    def test_exec_run_with_timeout_kills_the_command(self):
        from swebench.harness.docker_utils import exec_run_with_timeout
        c = self.client.containers.create(image="img", command="x")
        marker = self.tmp / "survived"
        out, timed_out, runtime = exec_run_with_timeout(
            c, f"sh -c 'echo begin; sleep 5; touch {marker}'", timeout=1)
        self.assertTrue(timed_out)
        self.assertLess(runtime, 4)
        import time
        time.sleep(5.5)
        self.assertFalse(marker.exists(), "the timed-out command was not killed")

    def test_install_is_noop_on_docker(self):
        with mock.patch.dict(os.environ, {"E10_CONTAINER_BACKEND": "docker"}):
            self.assertFalse(sk.install())


class CodexSessionK8sTest(unittest.TestCase):
    """CodexSession with E10_CONTAINER_BACKEND=k8s: pod, proxy on the pod IP, kubectl exec for Codex."""

    def setUp(self):
        try:
            from advisor_models.swe_smith import codex_agent_server as srv
        except Exception:  # pragma: no cover
            self.skipTest("codex_agent_server imports (Flask, requests) not available")
        self.srv = srv
        env = mock.patch.dict(os.environ, {**K8S_ENV, "E10_PROXY_HOST": "10.1.2.3",
                                           "E10_CODEX_IMAGE": "reg/codex:0.164"})
        env.start()
        self.addCleanup(env.stop)
        self.kube_calls, self.copied, self.popen = [], {}, []
        test = self

        class FakeKube(cb.KubeBackend):
            def start(self, name, image, command, **kw):
                test.kube_calls.append(("start", name, image, list(command), kw))

            def exec(self, name, argv, **kw):
                test.kube_calls.append(("exec", name, tuple(argv), kw.get("workdir")))
                out = "c0ffee\n" if tuple(argv[-2:]) == ("rev-parse", "HEAD") else ""
                return subprocess.CompletedProcess(argv, 0, out, "")

            def copy_in(self, src, name, dest):
                test.copied[dest] = Path(src).read_text()

            def delete(self, name):
                test.kube_calls.append(("delete", name))

        class FakeProc:
            def __init__(self, args, **kw):
                self.args, self.returncode = args, None
                test.popen.append(self)

            def wait(self, timeout=None):
                import time
                time.sleep(timeout or 0)
                raise subprocess.TimeoutExpired(self.args, timeout)

            def poll(self):
                return None

            def kill(self):
                self.returncode = -9

        for target, new in (("KubeBackend", FakeKube), ("resolve_image_name", lambda inst: "reg/tenacity:e10")):
            p = mock.patch.object(srv, target, new)
            p.start()
            self.addCleanup(p.stop)
        p = mock.patch.object(srv.subprocess, "Popen", FakeProc)
        p.start()
        self.addCleanup(p.stop)
        p = mock.patch.object(srv, "CODEX_TIMEOUT_S", 3600)
        p.start()
        self.addCleanup(p.stop)

    def test_session_pod(self):
        tmp = tempfile.mkdtemp()
        inst = {"instance_id": "jd__tenacity.0d40e76f.x__y", "repo": "jd/tenacity",
                "problem_statement": "bug", "image_name": "x86img"}
        s = self.srv.CodexSession("abcdef12-0000-4000-8000-000000000000", inst, "advisor", tmp,
                                  "/nonexistent-codex-pkg", "http://127.0.0.1:8110/v1")
        self.addCleanup(s.cleanup)
        start = self.kube_calls[0]
        self.assertEqual(start[:4], ("start", "e10cx-sess-abcdef12", "reg/tenacity:e10", ["sleep", "4h"]))
        self.assertTrue(start[4]["with_codex"])
        self.assertIn(("exec", "e10cx-sess-abcdef12", ("git", "checkout", "jd__tenacity.0d40e76f.x__y"), None),
                      self.kube_calls)
        self.assertEqual(s.original_commit, "c0ffee")
        self.assertEqual(s.proxy.server_address[0], "0.0.0.0")
        cfg = self.copied["/opt/codexhome/config.toml"]
        self.assertIn(f'base_url = "http://10.1.2.3:{s.proxy.server_address[1]}/v1"', cfg)
        self.assertEqual(self.copied["/etc/codex/requirements.toml"], "[features]\nunified_exec = false\n")
        argv = self.popen[0].args
        self.assertEqual(argv[:4], ["kubectl", "-n", "ns-test", "exec"])
        self.assertIn("e10cx-sess-abcdef12", argv)
        self.assertIn("CODEX_HOME=/opt/codexhome", argv)
        i = argv.index("/opt/codex/bin/codex")
        self.assertEqual(argv[i + 1:i + 3], ["exec", "--json"])
        self.assertTrue(argv[-1].startswith("Please solve this issue: bug\n"))
        s.cleanup()
        self.assertIn(("delete", "e10cx-sess-abcdef12"), self.kube_calls)

    def test_missing_proxy_host_fails_and_cleans_up(self):
        with mock.patch.dict(os.environ, {"E10_PROXY_HOST": ""}):
            with self.assertRaises(RuntimeError):
                self.srv.CodexSession("abcdef12-0000-4000-8000-000000000000",
                                      {"instance_id": "i", "image_name": "x"}, "advisor", None,
                                      "/nonexistent", "http://127.0.0.1:1/v1")
        self.assertIn(("delete", "e10cx-sess-abcdef12"), self.kube_calls)


if __name__ == "__main__":
    unittest.main()
