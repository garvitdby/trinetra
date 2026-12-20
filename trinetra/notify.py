"""Opt-in phone notifications: ntfy.sh and Telegram. Credentials come from env vars only.

NTFY_TOPIC (+ NTFY_SERVER, NTFY_TOKEN) enables ntfy; TELEGRAM_BOT_TOKEN + TELEGRAM_CHAT_ID
enables Telegram. Sends run on one background thread so the frame loop never waits.
"""

import json
import os
import queue
import threading
import time
import urllib.request
import uuid

DEFAULT_TIMEOUT_S = 10.0


def _ascii(text: str) -> str:
    """HTTP headers must be latin-1 with no control characters; keep them plain ASCII."""
    text = "".join(c if c.isprintable() else " " for c in text)
    return text.encode("ascii", "replace").decode("ascii")


def _post(req: urllib.request.Request, timeout: float) -> None:
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        resp.read()


class NtfySender:
    name = "ntfy"

    def __init__(
        self,
        topic: str,
        server: str = "https://ntfy.sh",
        token: str | None = None,
        timeout: float = DEFAULT_TIMEOUT_S,
    ):
        self.url = f"{server.rstrip('/')}/{topic}"
        self.token = token
        self.timeout = timeout
        self.secrets = [s for s in (topic, token) if s]

    def send(self, text: str, jpeg: bytes | None = None) -> None:
        headers = {"Title": "TriNetra", "Tags": "rotating_light"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        if jpeg:
            headers |= {"Message": _ascii(text), "Filename": "event.jpg"}
            req = urllib.request.Request(self.url, data=jpeg, headers=headers, method="PUT")
        else:
            req = urllib.request.Request(
                self.url, data=text.encode("utf-8"), headers=headers, method="POST"
            )
        _post(req, self.timeout)


class TelegramSender:
    name = "telegram"

    def __init__(self, token: str, chat_id: str, timeout: float = DEFAULT_TIMEOUT_S):
        self.base = f"https://api.telegram.org/bot{token}"
        self.chat_id = chat_id
        self.timeout = timeout
        self.secrets = [token]

    def send(self, text: str, jpeg: bytes | None = None) -> None:
        if jpeg:
            body, ctype = _multipart(
                {"chat_id": self.chat_id, "caption": text}, "photo", "event.jpg", jpeg
            )
            req = urllib.request.Request(
                f"{self.base}/sendPhoto", data=body, headers={"Content-Type": ctype}
            )
        else:
            data = json.dumps({"chat_id": self.chat_id, "text": text}).encode("utf-8")
            req = urllib.request.Request(
                f"{self.base}/sendMessage",
                data=data,
                headers={"Content-Type": "application/json"},
            )
        _post(req, self.timeout)


def _multipart(fields: dict, file_field: str, filename: str, data: bytes) -> tuple[bytes, str]:
    boundary = uuid.uuid4().hex
    parts = []
    for k, v in fields.items():
        parts.append(
            f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode()
        )
    parts.append(
        (
            f"--{boundary}\r\nContent-Disposition: form-data; "
            f'name="{file_field}"; filename="{filename}"\r\n'
            "Content-Type: image/jpeg\r\n\r\n"
        ).encode()
        + data
        + b"\r\n"
    )
    parts.append(f"--{boundary}--\r\n".encode())
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


def senders_from_env(timeout: float = DEFAULT_TIMEOUT_S, env=None) -> list:
    env = os.environ if env is None else env
    senders = []
    if env.get("NTFY_TOPIC"):
        senders.append(
            NtfySender(
                env["NTFY_TOPIC"],
                env.get("NTFY_SERVER") or "https://ntfy.sh",
                env.get("NTFY_TOKEN") or None,
                timeout,
            )
        )
    token, chat = env.get("TELEGRAM_BOT_TOKEN"), env.get("TELEGRAM_CHAT_ID")
    if token and chat:
        senders.append(TelegramSender(token, chat, timeout))
    elif token or chat:
        print("warning: Telegram needs both TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID; skipped")
    return senders


def redact(text: str, secrets: list[str]) -> str:
    for s in secrets:
        if s:
            text = text.replace(s, "***")
    return text


class NotifyQueue:
    """Sends (text, jpeg) to every sender on one daemon thread. Never raises into the caller."""

    def __init__(self, senders: list, maxsize: int = 20, log=print):
        self.senders = senders
        self.log = log
        self.q: queue.Queue = queue.Queue(maxsize=maxsize)
        self.thread = threading.Thread(target=self._run, name="trinetra-notify", daemon=True)
        self.thread.start()

    def send(self, text: str, jpeg: bytes | None = None) -> None:
        while True:
            try:
                self.q.put_nowait((text, jpeg, time.monotonic()))
                return
            except queue.Full:
                try:
                    self.q.get_nowait()  # drop the oldest
                    self.q.task_done()
                    self.log("warning: notification queue full, dropped the oldest")
                except queue.Empty:
                    pass

    def _run(self) -> None:
        while True:
            item = self.q.get()
            try:
                if item is None:
                    return
                text, jpeg, t0 = item
                for s in self.senders:
                    try:
                        s.send(text, jpeg)
                        self.log(f"  notified {s.name} in {time.monotonic() - t0:.1f}s")
                    except Exception as e:  # network errors must never stop the loop
                        msg = redact(f"{type(e).__name__}: {e}", getattr(s, "secrets", []))
                        self.log(f"warning: {s.name} notification failed: {msg}")
            finally:
                self.q.task_done()

    def close(self, timeout: float = 15.0) -> None:
        """Wait up to `timeout` s for queued sends, then stop the worker."""
        deadline = time.monotonic() + timeout
        while self.q.unfinished_tasks and time.monotonic() < deadline:
            time.sleep(0.05)
        try:
            self.q.put_nowait(None)
        except queue.Full:
            pass
        self.thread.join(max(0.0, deadline - time.monotonic()))
