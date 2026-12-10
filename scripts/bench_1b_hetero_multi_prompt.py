#!/usr/bin/env python3
import argparse, importlib.util, json, os, queue, sys, threading, time, urllib.request, uuid
from pathlib import Path

COMFY_ROOT = "/data/comfy/ComfyUI"
if COMFY_ROOT not in sys.path:
    sys.path.insert(0, COMFY_ROOT)

SPEC = "/data/scripts/41_bench_h3_full.py"

def load41():
    spec = importlib.util.spec_from_file_location("b41", SPEC)
    m = importlib.util.module_from_spec(spec)
    sys.modules["b41"] = m
    spec.loader.exec_module(m)
    return m

def load_image_tensor(path: Path):
    import numpy as np
    import torch
    from PIL import Image, ImageOps
    img = Image.open(path)
    img = ImageOps.exif_transpose(img).convert("RGB")
    arr = np.array(img).astype(np.float32) / 255.0
    return torch.from_numpy(arr)[None, ...]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["dp8", "hetero1b"], required=True)
    ap.add_argument("--dataset", default="/data/reports/phase10_1b_hetero_te/prompts_dataset.json")
    ap.add_argument("--set-name", choices=["set_24", "set_80"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ports", required=True)
    ap.add_argument("--devices", required=True)
    ap.add_argument("--workflow", required=True)
    ap.add_argument("--te-url", default="http://127.0.0.1:8198")
    ap.add_argument("--cache-dir", default="/tmp/h3_te_cache")
    ap.add_argument("--lookahead", type=int, default=4)
    ap.add_argument("--warm-seed", type=int, default=1101)
    ap.add_argument("--skip-warm", action="store_true")
    ap.add_argument("--tag", required=True)
    a = ap.parse_args()

    m = load41()
    outdir = Path(a.out)
    outdir.mkdir(parents=True, exist_ok=True)
    dataset = json.loads(Path(a.dataset).read_text())[a.set_name]
    ports = [int(p) for p in a.ports.split(",")]
    devs = [int(d) for d in a.devices.split(",")]

    base_cfg = m.load_config("/data/scripts/configs/topo_single_ctrl.json")
    base_cfg["workflow"] = a.workflow
    base_cfg["client_id"] = None
    if a.mode == "dp8":
        base_cfg["overrides"] = {"147": {"npu_count": "1"}, "92": {"filename_prefix": f"video/{a.tag}"}}
    else:
        base_cfg["overrides"] = {"92": {"filename_prefix": f"video/{a.tag}"}}
    media_expect = base_cfg.get("media") or {}

    insts = []
    for idx, port in enumerate(ports):
        cfg = json.loads(json.dumps(base_cfg))
        cfg["base_url"] = f"http://127.0.0.1:{port}"
        cid = str(uuid.uuid4())
        cfg["client_id"] = cid
        bk = m.ComfyBackend(cfg, outdir, None)
        bk.media_expect = dict(m.DEFAULT_MEDIA)
        bk.media_expect.update(media_expect)
        ready = bk.wait_ready(timeout=300)
        if ready:
            ws = m.WSClient(f"ws://127.0.0.1:{port}/ws?clientId={cid}", timeout=5.0)
            col = m.ComfyEventCollector(ws, client_id=cid)
            col.start()
            bk.collector = col
        else:
            ws, col = None, None
        insts.append({"worker_id": idx, "port": port, "dev": devs[idx], "backend": bk, "col": col, "ws": ws, "cid": cid, "ready": ready})
    print("[ready]", [(i["port"], i["ready"]) for i in insts], flush=True)
    if not all(i["ready"] for i in insts):
        raise RuntimeError("Not all instances ready!")

    results = {"mode": a.mode, "tag": a.tag, "set_name": a.set_name, "count": len(dataset), "warm_runs": [], "runs": [], "worker_exits": []}

    if not a.skip_warm:
        warm_bucket, warm_lock = [], threading.Lock()
        def run_warm(inst):
            ts = time.time()
            dev_id = inst["dev"]
            try:
                rec = inst["backend"].run_once({"tag": f"{a.tag}_warm0_c{dev_id}", "seed": a.warm_seed})
                tf = time.time()
                rec.update({"worker_id": inst["worker_id"], "dev": dev_id, "port": inst["port"], "phase": "warm", "seed": a.warm_seed, "t_submit_wall": ts, "t_finish_wall": tf})
            except Exception as e:
                tf = time.time()
                rec = {"worker_id": inst["worker_id"], "dev": dev_id, "port": inst["port"], "phase": "warm", "seed": a.warm_seed, "t_submit_wall": ts, "t_finish_wall": tf, "error": f"{type(e).__name__}: {e}"}
            with warm_lock:
                warm_bucket.append(rec)
        t_w0 = time.time()
        w_ths = [threading.Thread(target=run_warm, args=(i,)) for i in insts]
        for t in w_ths: t.start()
        for t in w_ths: t.join()
        w_wall = time.time() - t_w0
        w_ok = sum(1 for r in warm_bucket if "error" not in r)
        results["warm_wall_s"] = round(w_wall, 4)
        results["warm_ok"] = w_ok
        results["warm_runs"] = sorted(warm_bucket, key=lambda x: x["dev"])
        print(f"[warm0] {w_ok}/{len(insts)} ok wall={w_wall:.2f}s", flush=True)
        if w_ok != len(insts):
            Path(outdir / "results.json").write_text(json.dumps(results, indent=2))
            sys.exit(2)

    # Setup Lookahead prewarmer for hetero1b
    stop_prewarm = threading.Event()
    popped_idx_lock = threading.Lock()
    popped_idx = [0]
    prewarm_thread = None
    if a.mode == "hetero1b" and a.lookahead > 0:
        import torch
        from comfy_extras.nodes_minimax_h3 import prepare_h3_te_images, compute_h3_te_cache_key
        ff = load_image_tensor(Path(COMFY_ROOT) / "input/mecha_dragon_lightning.png")
        lf = load_image_tensor(Path(COMFY_ROOT) / "input/red_superboy_on_city_roof.png")
        images = prepare_h3_te_images(864, 480, ff, lf)
        cache_dir = Path(a.cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        prewarm_img_pt = cache_dir / ".prewarm_images.pt"
        torch.save([img.detach().cpu().contiguous() for img in images], prewarm_img_pt)
        prewarm_keys = [compute_h3_te_cache_key(item["prompt"], images) for item in dataset]
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

        def prewarm_loop():
            idx = 0
            n = len(dataset)
            while idx < n and not stop_prewarm.is_set():
                with popped_idx_lock:
                    cur_pop = popped_idx[0]
                if idx >= cur_pop + a.lookahead:
                    time.sleep(0.05)
                    continue
                payload = json.dumps({"cache_key": prewarm_keys[idx], "prompt": dataset[idx]["prompt"], "images_pt": str(prewarm_img_pt)}).encode("utf-8")
                req = urllib.request.Request(f"{a.te_url.rstrip('/')}/encode", data=payload, headers={"Content-Type": "application/json"}, method="POST")
                try:
                    with opener.open(req, timeout=300) as resp:
                        resp.read()
                except Exception as e:
                    print(f"[prewarm] idx={idx} err={e}", flush=True)
                idx += 1

        prewarm_thread = threading.Thread(target=prewarm_loop, daemon=True)

    q = queue.Queue()
    for item in dataset:
        q.put(item)
    run_bucket, run_lock, worker_exits, done_counter = [], threading.Lock(), [], [0]

    def worker_loop(inst):
        wid, dev, port = inst["worker_id"], inst["dev"], inst["port"]
        bk = inst["backend"]
        completed = 0
        while True:
            try:
                item = q.get_nowait()
            except queue.Empty:
                exit_ts = time.time()
                with run_lock:
                    worker_exits.append({"worker_id": wid, "dev": dev, "exit_epoch": exit_ts, "completed": completed})
                break
            with popped_idx_lock:
                popped_idx[0] += 1
            task_idx, seed, prompt_txt = item["idx"], item["seed"], item["prompt"]
            bk.overrides["138"] = {"value": prompt_txt}
            ts = time.time()
            try:
                rec = bk.run_once({"tag": f"{a.tag}_t{task_idx:03d}_c{dev}", "seed": seed})
                tf = time.time()
                rec.update({"worker_id": wid, "dev": dev, "port": port, "task_idx": task_idx, "seed": seed, "t_submit_wall": ts, "t_finish_wall": tf})
                completed += 1
            except Exception as e:
                tf = time.time()
                rec = {"worker_id": wid, "dev": dev, "port": port, "task_idx": task_idx, "seed": seed, "t_submit_wall": ts, "t_finish_wall": tf, "error": f"{type(e).__name__}: {e}"}
            with run_lock:
                run_bucket.append(rec)
                done_counter[0] += 1
                cnt = done_counter[0]
                if cnt % 8 == 0 or cnt == len(dataset):
                    el = tf - t_queue_start
                    srv = rec.get("t_total_server_s")
                    print(f"[progress] {cnt}/{len(dataset)} done elapsed={el:.2f}s rate={cnt*3600.0/el:.2f}/h (last: task={task_idx} card={dev} srv={srv})", flush=True)

    t_queue_start = time.time()
    if prewarm_thread is not None:
        prewarm_thread.start()
    ths = [threading.Thread(target=worker_loop, args=(i,)) for i in insts]
    for t in ths: t.start()
    for t in ths: t.join()
    t_queue_end = time.time()
    stop_prewarm.set()
    if prewarm_thread is not None:
        prewarm_thread.join(timeout=5)

    for i in insts:
        if i["col"]: i["col"].stop()
        if i["ws"]: i["ws"].close()

    t_wall = t_queue_end - t_queue_start
    ok_cnt = sum(1 for r in run_bucket if "error" not in r)
    results.update({"t_queue_start": t_queue_start, "t_queue_end": t_queue_end, "T_wall_s": round(t_wall, 4), "ok_cnt": ok_cnt, "worker_exits": sorted(worker_exits, key=lambda x: x["dev"]), "runs": sorted(run_bucket, key=lambda x: x["task_idx"])})
    Path(outdir / "results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"[DONE] {a.tag} ok={ok_cnt}/{len(dataset)} T_wall={t_wall:.3f}s throughput={ok_cnt*3600.0/t_wall:.2f}/h", flush=True)

if __name__ == "__main__":
    main()
