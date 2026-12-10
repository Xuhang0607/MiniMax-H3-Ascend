#!/usr/bin/env python3
import argparse
import json
import os
import statistics
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

COMFY_ROOT = "/data/comfy/ComfyUI"
if COMFY_ROOT not in sys.path:
    sys.path.insert(0, COMFY_ROOT)
os.chdir(COMFY_ROOT)

import torch
import utils.extra_config
import folder_paths
import comfy.sd
import comfy.model_management


def _to_cpu(obj):
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu()
    if isinstance(obj, list):
        return [_to_cpu(x) for x in obj]
    if isinstance(obj, tuple):
        return tuple(_to_cpu(x) for x in obj)
    if isinstance(obj, dict):
        return {k: _to_cpu(v) for k, v in obj.items()}
    return obj


class ResidentTEService:
    def __init__(self, clip_name: str, cache_dir: str, max_entries: int, max_bytes: int):
        self.clip_name = clip_name
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.max_entries = max(128, max_entries)
        self.max_bytes = max_bytes

        extra_cfg = Path(COMFY_ROOT) / "extra_model_paths.yaml"
        if extra_cfg.is_file():
            utils.extra_config.load_extra_path_config(str(extra_cfg))

        t0 = time.perf_counter()
        clip_path = folder_paths.get_full_path_or_raise("text_encoders", clip_name)
        self.clip = comfy.sd.load_clip(
            ckpt_paths=[clip_path],
            embedding_directory=folder_paths.get_folder_paths("embeddings"),
            clip_type=comfy.sd.CLIPType.MINIMAX,
            model_options={},
        )
        comfy.model_management.load_models_gpu([self.clip.patcher], force_full_load=True)
        comfy.model_management.synchronize()
        self.load_time_s = time.perf_counter() - t0
        self.device = comfy.model_management.get_torch_device()

        self.encode_lock = threading.Lock()
        self.key_locks_guard = threading.Lock()
        self.key_locks = {}
        self.inflight_keys = set()
        self.stats_lock = threading.Lock()
        self.requests = 0
        self.cache_hits = 0
        self.cache_misses = 0
        self.encode_ms_list = []
        print(f"[TE_SERVER] Loaded {clip_name} on {self.device} in {self.load_time_s:.2f}s", flush=True)

    def _get_key_lock(self, cache_key: str) -> threading.Lock:
        with self.key_locks_guard:
            lk = self.key_locks.get(cache_key)
            if lk is None:
                lk = threading.Lock()
                self.key_locks[cache_key] = lk
            return lk

    def _evict_lru(self, protect_key: str):
        try:
            entries = []
            total_bytes = 0
            for p in self.cache_dir.iterdir():
                if not p.is_file() or not p.name.endswith(".pt") or p.name.startswith("."):
                    continue
                st = p.stat()
                entries.append((st.st_mtime, st.st_size, p))
                total_bytes += st.st_size
            if len(entries) <= self.max_entries and total_bytes <= self.max_bytes:
                return
            entries.sort(key=lambda x: x[0])
            with self.key_locks_guard:
                inflight = set(self.inflight_keys)
            for _, sz, p in entries:
                if len(entries) <= self.max_entries and total_bytes <= self.max_bytes:
                    break
                stem = p.stem
                if stem == protect_key or stem in inflight:
                    continue
                try:
                    p.unlink()
                    total_bytes -= sz
                    entries.pop(0)
                except OSError:
                    pass
        except Exception as e:
            print(f"[TE_SERVER] LRU eviction warning: {e}", flush=True)

    def encode(self, cache_key: str, prompt: str, images_pt: str | None):
        with self.stats_lock:
            self.requests += 1
        cache_path = self.cache_dir / f"{cache_key}.pt"
        lk = self._get_key_lock(cache_key)
        with lk:
            with self.key_locks_guard:
                self.inflight_keys.add(cache_key)
            try:
                if cache_path.is_file():
                    try:
                        os.utime(cache_path, None)
                    except OSError:
                        pass
                    with self.stats_lock:
                        self.cache_hits += 1
                    return {"ok": True, "cache_key": cache_key, "cache_path": str(cache_path), "hit": True, "encode_ms": 0.0}

                images = []
                if images_pt:
                    images = torch.load(images_pt, map_location="cpu", weights_only=False)

                with self.encode_lock:
                    t0 = time.perf_counter()
                    tokens = self.clip.tokenize(prompt, images=images)
                    cond = self.clip.encode_from_tokens_scheduled(tokens)
                    cond_cpu = _to_cpu(cond)
                    comfy.model_management.synchronize()
                    encode_ms = (time.perf_counter() - t0) * 1000.0

                tmp_path = self.cache_dir / f".{cache_key}.tmp.{os.getpid()}.{threading.get_ident()}"
                torch.save(cond_cpu, tmp_path)
                os.replace(tmp_path, cache_path)
                self._evict_lru(cache_key)

                with self.stats_lock:
                    self.cache_misses += 1
                    self.encode_ms_list.append(encode_ms)
                return {"ok": True, "cache_key": cache_key, "cache_path": str(cache_path), "hit": False, "encode_ms": round(encode_ms, 3)}
            finally:
                with self.key_locks_guard:
                    self.inflight_keys.discard(cache_key)

    def hbm_stats(self):
        try:
            alloc = torch.npu.memory_allocated() / (1024 * 1024)
            max_alloc = torch.npu.max_memory_allocated() / (1024 * 1024)
            return round(alloc, 2), round(max_alloc, 2)
        except Exception:
            return 0.0, 0.0

    def stats(self):
        alloc, max_alloc = self.hbm_stats()
        entries = [p for p in self.cache_dir.iterdir() if p.is_file() and p.name.endswith(".pt") and not p.name.startswith(".")]
        total_bytes = sum(p.stat().st_size for p in entries)
        with self.stats_lock:
            ems = list(self.encode_ms_list)
            return {
                "ok": True,
                "device": str(self.device),
                "load_time_s": round(self.load_time_s, 3),
                "requests": self.requests,
                "cache_hits": self.cache_hits,
                "cache_misses": self.cache_misses,
                "encode_count": len(ems),
                "mean_encode_ms": round(statistics.mean(ems), 2) if ems else 0.0,
                "p50_encode_ms": round(statistics.median(ems), 2) if ems else 0.0,
                "max_encode_ms": round(max(ems), 2) if ems else 0.0,
                "hbm_allocated_mib": alloc,
                "peak_hbm_mib": max_alloc,
                "cache_entries": len(entries),
                "cache_bytes": total_bytes,
            }


def make_handler(svc: ResidentTEService):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        def log_message(self, format, *args):
            pass
        def _send_json(self, code: int, data: dict):
            body = json.dumps(data).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        def do_GET(self):
            if self.path == "/health":
                alloc, max_alloc = svc.hbm_stats()
                self._send_json(200, {"ok": True, "ready": True, "device": str(svc.device), "hbm_allocated_mib": alloc, "peak_hbm_mib": max_alloc})
            elif self.path == "/stats":
                self._send_json(200, svc.stats())
            else:
                self._send_json(404, {"ok": False, "error": "not found"})
        def do_POST(self):
            if self.path != "/encode":
                self._send_json(404, {"ok": False, "error": "not found"})
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            try:
                req = json.loads(raw.decode("utf-8"))
                res = svc.encode(req["cache_key"], req["prompt"], req.get("images_pt"))
                self._send_json(200, res)
            except Exception as e:
                self._send_json(500, {"ok": False, "error": f"{type(e).__name__}: {e}"})
    return Handler


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8198)
    ap.add_argument("--clip-name", default="qwen3vl_32b_minimax_h3_int8_convrot.safetensors")
    ap.add_argument("--cache-dir", default=os.environ.get("H3_TE_CACHE_DIR", "/tmp/h3_te_cache"))
    ap.add_argument("--max-entries", type=int, default=256)
    ap.add_argument("--max-bytes", type=int, default=2 * 1024 * 1024 * 1024)
    a = ap.parse_args()
    svc = ResidentTEService(a.clip_name, a.cache_dir, a.max_entries, a.max_bytes)
    srv = ThreadingHTTPServer((a.host, a.port), make_handler(svc))
    print(f"[TE_SERVER] Listening on http://{a.host}:{a.port} cache={a.cache_dir}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
