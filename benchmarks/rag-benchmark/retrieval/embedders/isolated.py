"""Process-isolated local embedding to avoid macOS OpenMP runtime conflicts."""

from __future__ import annotations

import atexit
import multiprocessing
import traceback
from typing import Any, Dict, List

from .base import Embedder


def _embedding_worker(connection, kind: str, config: Dict[str, Any]) -> None:
    try:
        if kind == "bge":
            from .bge import BGEEmbedder

            embedder = BGEEmbedder(
                model_name=config.get("model_name", "BAAI/bge-m3"),
                device=config.get("device", "auto"),
                hf_mirror=config.get("hf_mirror", ""),
            )
        elif kind == "m3e":
            from .m3e import M3EEmbedder

            embedder = M3EEmbedder(
                model_name=config.get("model_name", "moka-ai/m3e-large")
            )
        else:
            raise ValueError(f"unsupported isolated embedder: {kind}")

        connection.send(("ready", {"name": embedder.name, "dimension": embedder.dimension}))
        while True:
            command, payload = connection.recv()
            if command == "embed":
                connection.send(("result", embedder.embed(payload)))
            elif command == "embed_query":
                connection.send(("result", embedder.embed_one(payload)))
            elif command == "close":
                return
            else:
                raise ValueError(f"unknown embedding worker command: {command}")
    except BaseException as exc:
        connection.send(
            (
                "error",
                {
                    "type": type(exc).__name__,
                    "message": str(exc),
                    "traceback": traceback.format_exc(),
                },
            )
        )
    finally:
        connection.close()


class IsolatedEmbedder(Embedder):
    """Embedder proxy whose PyTorch model lives in a spawned child process."""

    def __init__(self, kind: str, config: Dict[str, Any]):
        self._kind = kind
        self._config = dict(config)
        self._name = {
            "bge": str(config.get("model_name", "BAAI/bge-m3")).rsplit("/", 1)[-1],
            "m3e": "M3E-large",
        }.get(kind, kind)
        self._dimension = int(config.get("dimension", 1024))
        self._connection = None
        self._process = None
        atexit.register(self.close)

    def _start(self) -> None:
        if self._process is not None and self._process.is_alive():
            return
        context = multiprocessing.get_context("spawn")
        parent, child = context.Pipe()
        process = context.Process(
            target=_embedding_worker,
            args=(child, self._kind, self._config),
            daemon=True,
        )
        process.start()
        child.close()
        self._connection = parent
        self._process = process
        status, payload = parent.recv()
        if status == "error":
            self.close()
            raise RuntimeError(
                f"isolated embedder failed: {payload['type']}: {payload['message']}\n"
                f"{payload['traceback']}"
            )
        self._name = str(payload["name"])
        self._dimension = int(payload["dimension"])

    def _request(self, command: str, payload):
        self._start()
        self._connection.send((command, payload))
        status, result = self._connection.recv()
        if status == "error":
            self.close()
            raise RuntimeError(
                f"isolated embedder failed: {result['type']}: {result['message']}\n"
                f"{result['traceback']}"
            )
        return result

    @property
    def dimension(self) -> int:
        return self._dimension

    @property
    def name(self) -> str:
        return self._name

    def embed(self, texts: List[str]) -> List[List[float]]:
        return self._request("embed", texts)

    def embed_one(self, text: str) -> List[float]:
        return self._request("embed_query", text)

    def close(self) -> None:
        connection = self._connection
        process = self._process
        self._connection = None
        self._process = None
        if connection is not None:
            try:
                if process is not None and process.is_alive():
                    connection.send(("close", None))
            except (BrokenPipeError, EOFError, OSError):
                pass
            connection.close()
        if process is not None:
            process.join(timeout=5)
            if process.is_alive():
                process.terminate()
                process.join(timeout=2)
