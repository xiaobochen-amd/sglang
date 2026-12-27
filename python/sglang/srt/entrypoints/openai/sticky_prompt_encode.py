r"""Encode a chat prompt in the tokenizer worker that owns its conversation.

With several HTTP tokenizer workers the OS spreads a client's connections over
them, so the turns of one conversation reach different workers, and each
worker's segment cache (``encode_rendered_prompt``) encodes the resent history
again. Each worker serves encodes on an IPC socket, and a long prompt is encoded
by the worker its conversation key picks, so the turns of a conversation share
one cache. Ids do not depend on the worker; any failure encodes locally.

Gated by SGLANG_ENABLE_STICKY_PROMPT_ENCODE.
"""

import atexit
import hashlib
import json
import logging
import os
import tempfile
import threading
import time
from array import array
from glob import glob
from itertools import count
from typing import Optional

import zmq

from sglang.srt.entrypoints.openai.parallel_prompt_encode import encode_rendered_prompt
from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

# Arbitrary: the worker list changes only at startup and when a worker dies.
_PEER_REFRESH_S = 5.0
# Above the encode of a ~2M-token prompt (~2 s at 1 Mtok/s); a peer that does not
# answer in time is skipped until the next refresh.
_CALL_TIMEOUT_MS = 5000

_instances = count()


def conversation_key(messages) -> Optional[bytes]:
    """The first user message is the same in every turn of a conversation and
    differs between conversations that share a system prompt and tools."""
    for message in messages:
        if message.get("role") != "user":
            continue
        content = message.get("content")
        if not isinstance(content, str):
            try:
                content = json.dumps(content, sort_keys=True)
            except TypeError:
                return None
        # A prefix is enough to tell conversations apart.
        return hashlib.blake2b(
            content[: 1 << 16].encode(errors="surrogatepass"), digest_size=8
        ).digest()
    return None


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


class StickyPromptEncoder:
    def __init__(self, tokenizer, run_dir: str):
        self._tokenizer = tokenizer
        self._run_dir = run_dir
        os.makedirs(run_dir, exist_ok=True)
        # <pid>-<instance>.sock; the pid tells a dead worker's leftover socket.
        self._path = os.path.join(run_dir, f"{os.getpid()}-{next(_instances)}.sock")
        self.address = f"ipc://{self._path}"
        self._ctx = zmq.Context()
        server = self._ctx.socket(zmq.REP)
        server.bind(self.address)
        atexit.register(self._unlink)
        threading.Thread(
            target=self._serve, args=(server,), name="sticky-prompt-encode", daemon=True
        ).start()
        self._lock = threading.Lock()
        self._clients = threading.local()
        self._peers = []
        self._skipped = set()
        self._listed_at = float("-inf")

    def encode(self, key: Optional[bytes], text, encode_kwargs) -> list:
        owner = None
        if (
            key is not None
            and isinstance(text, str)
            and len(text) >= envs.SGLANG_PARALLEL_PROMPT_ENCODE_MIN_CHARS.get()
        ):
            owner = self._owner(key)
        if owner is not None and owner != self.address:
            ids = self._remote_encode(owner, text, encode_kwargs)
            if ids is not None:
                return ids
        return encode_rendered_prompt(self._tokenizer, text, encode_kwargs)

    def _owner(self, key: bytes) -> Optional[str]:
        with self._lock:
            now = time.monotonic()
            if now - self._listed_at > _PEER_REFRESH_S:
                self._peers = self._list_peers()
                self._skipped = set()
                self._listed_at = now
            if not self._peers:
                return None
            owner = self._peers[int.from_bytes(key, "little") % len(self._peers)]
            return None if owner in self._skipped else owner

    def _list_peers(self) -> list:
        peers = []
        for path in glob(os.path.join(self._run_dir, "*.sock")):
            pid = os.path.basename(path).split("-", 1)[0]
            if pid.isdigit() and _pid_alive(int(pid)):
                peers.append(f"ipc://{path}")
        return sorted(peers)

    def _remote_encode(self, owner: str, text: str, encode_kwargs) -> Optional[list]:
        clients = self._clients.__dict__
        sock = clients.get(owner)
        if sock is None:
            sock = clients[owner] = self._ctx.socket(zmq.REQ)
            sock.setsockopt(zmq.LINGER, 0)
            sock.setsockopt(zmq.RCVTIMEO, _CALL_TIMEOUT_MS)
            sock.setsockopt(zmq.SNDTIMEO, _CALL_TIMEOUT_MS)
            sock.connect(owner)
        try:
            sock.send_multipart(
                [
                    json.dumps(encode_kwargs).encode(),
                    text.encode(errors="surrogatepass"),
                ]
            )
            (reply,) = sock.recv_multipart()
        except zmq.ZMQError:
            # A REQ socket that missed its reply cannot send again.
            sock.close()
            del clients[owner]
            with self._lock:
                self._skipped.add(owner)
            logger.warning("Prompt encode on %s timed out; encoding locally.", owner)
            return None
        if not reply:
            return None
        ids = array("I")
        ids.frombytes(reply)
        return ids.tolist()

    def _serve(self, server):
        while True:
            frames = server.recv_multipart()
            try:
                kwargs, text = frames
                ids = encode_rendered_prompt(
                    self._tokenizer,
                    text.decode(errors="surrogatepass"),
                    json.loads(kwargs),
                )
                reply = array("I", ids).tobytes()
            except Exception:
                logger.exception("Prompt encode for a peer failed.")
                reply = b""
            server.send_multipart([reply])

    def _unlink(self):
        try:
            os.unlink(self._path)
        except OSError:
            pass


def sticky_prompt_encoder_for(tokenizer) -> Optional[StickyPromptEncoder]:
    """One per tokenizer worker when there are several, else None."""
    from sglang.srt.managers.multi_tokenizer_mixin import get_main_process_id
    from sglang.srt.runtime_context import get_serving

    if (
        tokenizer is None
        or get_serving().tokenizer_worker_num <= 1
        or not envs.SGLANG_ENABLE_STICKY_PROMPT_ENCODE.get()
    ):
        return None
    run_dir = os.path.join(
        tempfile.gettempdir(), f"sglang_prompt_encode_{get_main_process_id()}"
    )
    try:
        return StickyPromptEncoder(tokenizer, run_dir)
    except (OSError, zmq.ZMQError):
        logger.warning("Sticky prompt encode is off: cannot bind in %s.", run_dir)
        return None
