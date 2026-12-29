"""RunPod's REST API (https://api.runpod.io/v2), as perception uses it: create a pod, read it, delete it, list pods.
(v1, at rest.runpod.io, was retired on 2026-11-15 and its address no longer exists.)

The account key comes from the user's own keys (RUNPOD_API_KEY in ~/.config/hyperstudy/*.env, or the environment) and is
used only on this machine: never written to a file, never sent to a pod. RunPod's own CLI and SkyPilot keep it in
~/.runpod/config.toml, which SkyPilot uploads to every machine it starts (AWS ones too), so that file is not used.
"""

from __future__ import annotations

import http.client
import json
import os
import re
import socket
import urllib.error
import urllib.parse
import urllib.request

API = "https://api.runpod.io/v2"
# Cloudflare in front of the API refuses Python's default User-Agent (error 1010)
USER_AGENT = "hyperstudy-perception"
# a pod perception started: perception-<run>-<node>-<hash>-<attempt>-d<the deadline, as a Unix time>
POD_NAME = re.compile(r"^perception-[a-z0-9-]+-d(\d{9,11})$")


class RunPodError(Exception):
    def __init__(self, status: int, message: str, sent: bool = True):
        """`status`: RunPod's HTTP status, or 0 for no whole answer. `sent`: whether the request may have reached RunPod
        (not when its address could not be found or its connection was refused)."""
        super().__init__(f"RunPod answered {status}: {message}" if status else f"RunPod could not be reached: {message}")
        self.status, self.sent = status, sent

    @property
    def nothing_done(self) -> bool:
        """Whether the request is known to have done nothing: never sent, or a 4xx (not 429, a rate limit in front of it).
        A 5xx, from RunPod or a gateway before it, may come after the work was done; no answer proves nothing either."""
        return not self.sent or (400 <= self.status < 500 and self.status != 429)


class NoRedirects(urllib.request.HTTPRedirectHandler):
    """urllib would send the key on to wherever a redirect points (another host too): the API never redirects."""
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None   # the 3xx is then raised as an HTTPError


OPENER = urllib.request.build_opener(NoRedirects)


def api_base() -> str:
    return os.environ.get("PERCEPTION_RUNPOD_API", API)   # the tests' stand-in server


class RunPod:
    def __init__(self, key: str, base: str | None = None, timeout: float = 60):
        self.key, self.base, self.timeout = key, (base or api_base()).rstrip("/"), timeout

    def call(self, method: str, path: str, body: dict | None = None):
        req = urllib.request.Request(self.base + path, method=method, data=json.dumps(body).encode() if body is not None else None,
                                     headers={"Authorization": f"Bearer {self.key}", "Content-Type": "application/json",
                                              "User-Agent": USER_AGENT})
        try:
            with OPENER.open(req, timeout=self.timeout) as r:
                text = r.read().decode()
        except urllib.error.HTTPError as e:
            try:   # its body may be cut short too: the status is what counts
                detail = e.read().decode(errors="replace").strip()[:1000]   # a schema refusal names the field late
            except (OSError, http.client.HTTPException) as cut:
                detail = f"(its message cut short: {type(cut).__name__})"
            raise RunPodError(e.code, detail) from None
        # no whole answer (a timeout, a connection cut, an answer cut short: http.client's own errors are not OSErrors):
        # the request may or may not have been done, unless it never left (no address, a refused connection)
        except (urllib.error.URLError, OSError, http.client.HTTPException, UnicodeDecodeError) as e:
            reason = getattr(e, "reason", e)
            raise RunPodError(0, f"{type(e).__name__}: {reason}",
                              sent=not isinstance(reason, (socket.gaierror, ConnectionRefusedError))) from None
        try:
            return json.loads(text) if text.strip() else None
        except json.JSONDecodeError:
            raise RunPodError(0, f"an answer that is not JSON: {text[:200]!r}") from None

    def create_pod(self, body: dict) -> dict:
        return self.call("POST", "/pods", body)

    def pod(self, pod_id: str) -> dict | None:
        """The pod, or None once it is gone (404, or still told of as TERMINATED: deleted for good)."""
        try:
            p = self.call("GET", f"/pods/{pod_id}")
        except RunPodError as e:
            if e.status == 404:
                return None
            raise
        return None if (p or {}).get("status") == "TERMINATED" else p

    def delete_pod(self, pod_id: str):
        try:
            self.call("DELETE", f"/pods/{pod_id}")
        except RunPodError as e:
            if e.status != 404:   # already gone
                raise

    def pods(self) -> list[dict]:
        """Every pod the account has: all the pages of the list (1000 pods a page), without those deleted for good. In a
        list a pod has no SSH address (ssh.direct) and no runtime: `pod` gives those."""
        found, cursor = [], None
        while True:
            page = self.call("GET", "/pods" + (f"?cursor={urllib.parse.quote(cursor, safe='')}" if cursor else ""))
            if not isinstance(page, dict) or not isinstance(page.get("pods"), list):
                raise RunPodError(0, f"a list of pods that is not one: {json.dumps(page)[:200]}")
            found += [p for p in page["pods"] if p.get("status") != "TERMINATED"]
            more = page.get("pagination") or {}
            cursor = more.get("nextCursor")
            if not more.get("hasNextPage") or not cursor:
                return found


def ssh_address(pod: dict) -> tuple[str, int] | None:
    """Where a pod's own sshd answers (its 22/tcp, published), once it runs: None until then."""
    if pod.get("status") != "RUNNING":   # an address can outlast a stop: only a running pod's is one to connect to
        return None
    direct = (pod.get("ssh") or {}).get("direct") or {}
    if direct.get("host") and direct.get("port"):
        return str(direct["host"]), int(direct["port"])
    for port in (pod.get("runtime") or {}).get("ports") or []:   # the same mapping, as the pod's runtime reports it
        if port.get("private") == 22 and port.get("ip") and port.get("public"):
            return str(port["ip"]), int(port["public"])
    return None
