from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import sysconfig
import threading
import time
import traceback
from typing import Any


PROTOCOL_VERSION = 1


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("必须是正整数")
    return parsed


def emit(payload: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n")
    sys.stdout.flush()


def vector_file_name(note_path: str) -> str:
    digest = hashlib.sha256(note_path.encode("utf-8")).hexdigest()
    return f"{digest}.f32"


def find_optimum_cli() -> Path:
    scripts = Path(sysconfig.get_path("scripts"))
    names = ["optimum-cli.exe", "optimum-cli"] if os.name == "nt" else ["optimum-cli", "optimum-cli.exe"]
    for name in names:
        candidate = scripts / name
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"未在当前 Conda 环境找到 optimum-cli：{scripts}")


def prepare_model(args: argparse.Namespace) -> int:
    output = Path(args.output).resolve()
    model_xml = output / "openvino_model.xml"
    if model_xml.is_file() and not args.force:
        print(f"model_ready: {output}")
        return 0
    if output.exists() and any(output.iterdir()):
        raise RuntimeError("模型输出目录非空。修复时请先通过插件执行显式备份重建。")
    output.mkdir(parents=True, exist_ok=True)
    cache = Path(args.cache_dir).resolve()
    cache.mkdir(parents=True, exist_ok=True)
    isolated_hf_home = cache / "home"
    isolated_xet_cache = cache / "xet"
    isolated_hf_home.mkdir(parents=True, exist_ok=True)
    isolated_xet_cache.mkdir(parents=True, exist_ok=True)
    download_environment = {
        "HF_HOME": str(isolated_hf_home),
        "HF_HUB_CACHE": str(cache),
        "HF_XET_CACHE": str(isolated_xet_cache),
        "HF_HUB_DISABLE_XET": "1",
        "HF_HUB_DOWNLOAD_TIMEOUT": "600",
        "HF_HUB_ETAG_TIMEOUT": "30",
    }
    os.environ.update(download_environment)
    from huggingface_hub import snapshot_download

    from requests.exceptions import ChunkedEncodingError, ConnectionError, Timeout

    print(f"downloading_model_sequentially: {args.model_id}", flush=True)
    for attempt in range(1, args.download_attempts + 1):
        try:
            model_source = snapshot_download(
                repo_id=args.model_id,
                cache_dir=str(cache),
                allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt", "*.tiktoken"],
                max_workers=1,
            )
            break
        except (ChunkedEncodingError, ConnectionError, Timeout) as error:
            if attempt >= args.download_attempts:
                raise
            print(
                f"download_interrupted: attempt={attempt}/{args.download_attempts}; "
                f"retrying_from_cache_in=3s; error={error}",
                file=sys.stderr,
                flush=True,
            )
            time.sleep(3)
    else:
        raise RuntimeError("模型下载未返回本地快照。")
    print(f"model_download_ready: {model_source}", flush=True)
    command = [
        str(find_optimum_cli()),
        "export",
        "openvino",
        "--model",
        model_source,
        "--task",
        "feature-extraction",
        "--library",
        "transformers",
        "--weight-format",
        "int8",
        "--cache_dir",
        str(cache),
        str(output),
    ]
    print("export_command: " + " ".join(command))
    child_environment = os.environ.copy()
    child_environment.update(download_environment)
    completed = subprocess.run(command, check=False, env=child_environment)
    if completed.returncode != 0:
        raise RuntimeError(f"OpenVINO INT8 模型导出失败，退出代码 {completed.returncode}")
    if not model_xml.is_file():
        raise RuntimeError(f"导出命令成功，但未找到 {model_xml}")
    metadata = {
        "version": 1,
        "model_id": args.model_id,
        "source_revision": Path(model_source).name,
        "weight_format": "int8",
        "task": "feature-extraction",
    }
    (output / "historical-recall-model.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"model_ready: {output}")
    return 0


class EmbeddingRuntime:
    def __init__(self, model_path: Path, max_tokens: int, batch_size: int, dimension: int) -> None:
        import numpy as np
        from transformers import AutoTokenizer
        from optimum.intel import OVModelForFeatureExtraction

        self.np = np
        self.max_tokens = max_tokens
        self.batch_size = batch_size
        self.dimension = dimension
        self.tokenizer = AutoTokenizer.from_pretrained(
            str(model_path),
            padding_side="left",
            fix_mistral_regex=True,
        )
        self.model = OVModelForFeatureExtraction.from_pretrained(
            str(model_path),
            device="CPU",
            compile=True,
            ov_config={"PERFORMANCE_HINT": "LATENCY"},
        )

    def encode(self, texts: list[str]) -> list[Any]:
        vectors: list[Any] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            inputs = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=self.max_tokens,
                return_tensors="np",
            )
            outputs = self.model(**inputs)
            hidden = self._as_numpy(outputs.last_hidden_state)
            mask = self._as_numpy(inputs["attention_mask"])
            if bool(self.np.all(mask[:, -1] == 1)):
                pooled = hidden[:, -1, :]
            else:
                indices = mask.sum(axis=1).astype(self.np.int64) - 1
                pooled = hidden[self.np.arange(hidden.shape[0]), indices]
            if pooled.shape[1] < self.dimension:
                raise RuntimeError(
                    f"模型输出维度 {pooled.shape[1]} 小于配置维度 {self.dimension}"
                )
            pooled = pooled[:, : self.dimension].astype(self.np.float32, copy=False)
            if not bool(self.np.all(self.np.isfinite(pooled))):
                raise RuntimeError("模型生成了非有限向量。")
            norms = self.np.linalg.norm(pooled, axis=1, keepdims=True)
            if not bool(self.np.all(self.np.isfinite(norms))) or bool(self.np.any(norms <= 0)):
                raise RuntimeError("模型生成了范数无效的向量。")
            pooled = pooled / norms
            vectors.extend(pooled)
        return vectors

    def _as_numpy(self, value: Any) -> Any:
        if isinstance(value, self.np.ndarray):
            return value
        if hasattr(value, "detach"):
            return value.detach().cpu().numpy()
        return self.np.asarray(value)


class SemanticServer:
    def __init__(self, args: argparse.Namespace) -> None:
        self.model_path = Path(args.model_path).resolve()
        self.vector_dir = Path(args.vector_dir).resolve()
        self.idle_seconds = args.idle_seconds
        self.max_tokens = args.max_tokens
        self.batch_size = args.batch_size
        self.dimension = args.dimension
        self.input_queue: queue.Queue[str | None] = queue.Queue()
        self.last_activity = time.monotonic()
        self.runtime: EmbeddingRuntime | None = None

    def run(self) -> int:
        if not (self.model_path / "openvino_model.xml").is_file():
            raise FileNotFoundError(f"OpenVINO 模型尚未准备：{self.model_path}")
        self.vector_dir.mkdir(parents=True, exist_ok=True)
        self.runtime = EmbeddingRuntime(
            self.model_path,
            self.max_tokens,
            self.batch_size,
            self.dimension,
        )
        reader = threading.Thread(target=self._read_stdin, name="historical-recall-stdin", daemon=True)
        reader.start()
        emit(
            {
                "event": "ready",
                "protocol": PROTOCOL_VERSION,
                "dimension": self.dimension,
                "idle_seconds": self.idle_seconds,
            }
        )
        while True:
            remaining = self.idle_seconds - (time.monotonic() - self.last_activity)
            if remaining <= 0:
                emit({"event": "idle-timeout"})
                return 0
            try:
                line = self.input_queue.get(timeout=min(1.0, remaining))
            except queue.Empty:
                continue
            if line is None:
                return 0
            self.last_activity = time.monotonic()
            request = self._parse_request(line)
            if request is None:
                continue
            if request.get("op") == "shutdown":
                emit({"id": request.get("id"), "ok": True})
                return 0
            if request.get("op") == "ping":
                emit({"id": request.get("id"), "ok": True})
                continue
            if request.get("op") == "encode":
                self._handle_encode(request)
                self.last_activity = time.monotonic()
                continue
            emit({"id": request.get("id"), "ok": False, "error": "未知操作。"})

    def _read_stdin(self) -> None:
        for line in sys.stdin:
            self.input_queue.put(line)
        self.input_queue.put(None)

    def _parse_request(self, line: str) -> dict[str, Any] | None:
        try:
            value = json.loads(line)
        except json.JSONDecodeError as error:
            emit({"ok": False, "error": f"JSON 请求无效：{error}"})
            return None
        if not isinstance(value, dict) or not value.get("id"):
            emit({"ok": False, "error": "请求必须包含 id。"})
            return None
        return value

    def _handle_encode(self, request: dict[str, Any]) -> None:
        request_id = request.get("id")
        try:
            raw_items = request.get("items")
            if not isinstance(raw_items, list) or not raw_items:
                raise ValueError("encode.items 必须是非空数组。")
            if len(raw_items) > self.batch_size:
                raise ValueError(f"encode.items 超过本地批量上限 {self.batch_size}。")
            items: list[dict[str, str]] = []
            for raw in raw_items:
                if not isinstance(raw, dict):
                    raise ValueError("编码项必须是对象。")
                note_path = raw.get("path")
                semantic_hash = raw.get("semanticHash")
                text = raw.get("text")
                if not all(isinstance(value, str) and value for value in [note_path, semantic_hash, text]):
                    raise ValueError("编码项缺少 path、semanticHash 或 text。")
                items.append({"path": note_path, "semanticHash": semantic_hash, "text": text})
            if self.runtime is None:
                raise RuntimeError("模型尚未加载。")
            vectors = list(self.runtime.encode([item["text"] for item in items]))
            if len(vectors) != len(items):
                raise RuntimeError(f"模型返回 {len(vectors)} 条向量，预期 {len(items)} 条。")
            prepared_vectors: list[Any] = []
            for index, vector in enumerate(vectors):
                value = self.runtime.np.asarray(vector, dtype=self.runtime.np.float32)
                if value.ndim != 1 or value.shape[0] != self.dimension:
                    raise RuntimeError(
                        f"模型第 {index + 1} 条向量维度无效：{value.shape}，预期 ({self.dimension},)"
                    )
                if not bool(self.runtime.np.all(self.runtime.np.isfinite(value))):
                    raise RuntimeError(f"模型第 {index + 1} 条向量包含非有限数值。")
                norm = float(self.runtime.np.linalg.norm(value))
                if not self.runtime.np.isfinite(norm) or norm <= 0:
                    raise RuntimeError(f"模型第 {index + 1} 条向量范数无效。")
                prepared_vectors.append(value / norm)
            results: list[dict[str, Any]] = []
            for item, vector in zip(items, prepared_vectors, strict=True):
                file_name = vector_file_name(item["path"])
                target = self.vector_dir / file_name
                temporary = target.with_suffix(f".f32.{os.getpid()}.tmp")
                vector.astype("<f4", copy=False).tofile(temporary)
                os.replace(temporary, target)
                results.append(
                    {
                        "path": item["path"],
                        "semanticHash": item["semanticHash"],
                        "file": file_name,
                        "dimension": self.dimension,
                    }
                )
            emit({"id": request_id, "ok": True, "results": results})
        except Exception as error:
            traceback.print_exc(file=sys.stderr)
            emit({"id": request_id, "ok": False, "error": str(error)})


def doctor(args: argparse.Namespace) -> int:
    model_path = Path(args.model_path).resolve()
    metadata_path = model_path / "historical-recall-model.json"
    checks = {
        "python": sys.executable,
        "python_version": sys.version.split()[0],
        "model_xml": str(model_path / "openvino_model.xml"),
        "model_ready": (model_path / "openvino_model.xml").is_file(),
        "model_metadata": str(metadata_path),
        "model_metadata_ready": metadata_path.is_file(),
    }
    if metadata_path.is_file():
        checks["model_identity"] = json.loads(metadata_path.read_text(encoding="utf-8"))
    for module in ["numpy", "transformers", "optimum.intel", "openvino", "nncf"]:
        try:
            imported = __import__(module)
            checks[f"module:{module}"] = getattr(imported, "__version__", "installed")
        except Exception as error:
            checks[f"module:{module}"] = f"missing: {error}"
    print(json.dumps(checks, ensure_ascii=False, indent=2))
    return 0 if checks["model_ready"] else 2


def smoke_test(args: argparse.Namespace) -> int:
    model_path = Path(args.model_path).resolve()
    if not (model_path / "openvino_model.xml").is_file():
        raise FileNotFoundError(f"OpenVINO 模型尚未准备：{model_path}")
    runtime = EmbeddingRuntime(
        model_path=model_path,
        max_tokens=args.max_tokens,
        batch_size=1,
        dimension=args.dimension,
    )
    vector = runtime.encode([args.text])[0]
    result = {
        "model_path": str(model_path),
        "dimension": int(vector.shape[0]),
        "norm": float(runtime.np.linalg.norm(vector)),
        "finite": bool(runtime.np.all(runtime.np.isfinite(vector))),
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if result["dimension"] != args.dimension or not result["finite"]:
        return 3
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Historical Recall local embedding sidecar")
    subparsers = parser.add_subparsers(dest="command", required=True)

    serve = subparsers.add_parser("serve")
    serve.add_argument("--model-path", required=True)
    serve.add_argument("--vector-dir", required=True)
    serve.add_argument("--idle-seconds", type=positive_int, default=600)
    serve.add_argument("--max-tokens", type=positive_int, default=2048)
    serve.add_argument("--batch-size", type=positive_int, default=2)
    serve.add_argument("--dimension", type=positive_int, default=2560)

    prepare = subparsers.add_parser("prepare-model")
    prepare.add_argument("--model-id", default="Qwen/Qwen3-Embedding-4B")
    prepare.add_argument("--output", required=True)
    prepare.add_argument("--cache-dir", required=True)
    prepare.add_argument("--download-attempts", type=positive_int, default=5)
    prepare.add_argument("--force", action="store_true")

    check = subparsers.add_parser("doctor")
    check.add_argument("--model-path", required=True)

    smoke = subparsers.add_parser("smoke-test")
    smoke.add_argument("--model-path", required=True)
    smoke.add_argument("--text", default="用于验证本地语义模型的历史笔记回顾。")
    smoke.add_argument("--max-tokens", type=positive_int, default=2048)
    smoke.add_argument("--dimension", type=positive_int, default=2560)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.command == "prepare-model":
        return prepare_model(args)
    if args.command == "doctor":
        return doctor(args)
    if args.command == "smoke-test":
        return smoke_test(args)
    if args.command == "serve":
        return SemanticServer(args).run()
    raise AssertionError(args.command)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(130)
    except Exception as error:
        traceback.print_exc(file=sys.stderr)
        print(f"fatal: {error}", file=sys.stderr)
        raise SystemExit(1)
