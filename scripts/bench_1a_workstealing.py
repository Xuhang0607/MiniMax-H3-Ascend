#!/usr/bin/env python3
import argparse, importlib.util, json, queue, sys, threading, time, uuid
from pathlib import Path

SPEC = "/data/scripts/41_bench_h3_full.py"

def load41():
    spec = importlib.util.spec_from_file_location("b41", SPEC)
    m = importlib.util.module_from_spec(spec)
    sys.modules["b41"] = m
    spec.loader.exec_module(m)
    return m

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="/data/scripts/configs/topo_single_ctrl.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ports", default="8190,8191,8192,8193,8194,8195,8196,8197")
    ap.add_argument("--devices", default="0,1,2,3,4,5,6,7")
    ap.add_argument("--warm-seed", type=int, default=1101)
    ap.add_argument("--hot-count", type=int, default=160)
    ap.add_argument("--hot-seed-start", type=int, default=2001)
    ap.add_argument("--tag", default="1a_ws")
    a = ap.parse_args()

    m = load41()
    outdir = Path(a.out)
    outdir.mkdir(parents=True, exist_ok=True)
    ports = [int(p) for p in a.ports.split(",")]
    devs = [int(d) for d in a.devices.split(",")]

    base_cfg = m.load_config(a.config)
    base_cfg["client_id"] = None
    base_cfg["overrides"] = {"147": {"npu_count": "1"}, "92": {"filename_prefix": f"video/{a.tag}"}}
    media_expect = base_cfg.get("media") or {}

    insts = []
    for idx, port in enumerate(ports):
        cfg = json.loads(json.dumps(base_cfg))
        cfg["base_url"] = f"http://127.0.0.1:{port}"
        cid = str(uuid.uuid4())
        cfg["client_id"] = cid
        ws_url = f"ws://127.0.0.1:{port}/ws?clientId={cid}"
        ws = m.WSClient(ws_url, timeout=5.0)
        col = m.ComfyEventCollector(ws, client_id=cid)
        col.start()
        bk = m.ComfyBackend(cfg, outdir, col)
        bk.media_expect = dict(m.DEFAULT_MEDIA)
        bk.media_expect.update(media_expect)
        insts.append({"worker_id": idx, "port": port, "dev": devs[idx], "backend": bk, "col": col, "ws": ws, "cid": cid, "ready": bk.wait_ready(timeout=300)})
    print("[ready]", [(i["port"], i["ready"]) for i in insts], flush=True)
    if not all(i["ready"] for i in insts):
        raise RuntimeError("Not all instances ready!")

    results = {"tag": a.tag, "hot_count": a.hot_count, "hot_seed_start": a.hot_seed_start, "warm_runs": [], "hot_runs": [], "worker_exits": []}

    warm_bucket = []
    warm_lock = threading.Lock()
    def run_warm(inst):
        try:
            ts = time.time()
            dev_id = inst["dev"]
            rec = inst["backend"].run_once({"tag": f"{a.tag}_warm0_c{dev_id}", "seed": a.warm_seed})
            tf = time.time()
            rec.update({"worker_id": inst["worker_id"], "dev": dev_id, "port": inst["port"], "phase": "warm", "seed": a.warm_seed, "t_submit_wall": ts, "t_finish_wall": tf})
        except Exception as e:
            rec = {"worker_id": inst["worker_id"], "dev": inst["dev"], "port": inst["port"], "phase": "warm", "seed": a.warm_seed, "error": f"{type(e).__name__}: {e}"}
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
        json.dump(results, open(outdir / "runs_1a_workstealing.json", "w"), indent=2)
        sys.exit(2)

    q = queue.Queue()
    for task_idx in range(a.hot_count):
        q.put((task_idx, a.hot_seed_start + task_idx))
    hot_bucket, hot_lock, worker_exits, done_counter = [], threading.Lock(), [], [0]

    def worker_loop(inst):
        wid, dev, port = inst["worker_id"], inst["dev"], inst["port"]
        completed = 0
        while True:
            try:
                task_idx, seed = q.get_nowait()
            except queue.Empty:
                exit_ts = time.time()
                with hot_lock:
                    worker_exits.append({"worker_id": wid, "dev": dev, "exit_epoch": exit_ts, "completed": completed})
                break
            ts = time.time()
            try:
                rec = inst["backend"].run_once({"tag": f"{a.tag}_hot_{task_idx:03d}_c{dev}", "seed": seed})
                tf = time.time()
                rec.update({"worker_id": wid, "dev": dev, "port": port, "phase": "hot", "task_idx": task_idx, "seed": seed, "t_submit_wall": ts, "t_finish_wall": tf})
                completed += 1
            except Exception as e:
                tf = time.time()
                rec = {"worker_id": wid, "dev": dev, "port": port, "phase": "hot", "task_idx": task_idx, "seed": seed, "t_submit_wall": ts, "t_finish_wall": tf, "error": f"{type(e).__name__}: {e}"}
            with hot_lock:
                hot_bucket.append(rec)
                done_counter[0] += 1
                cnt = done_counter[0]
                if cnt % 16 == 0 or cnt == a.hot_count:
                    el = tf - t_queue_start
                    srv = rec.get("t_total_server_s")
                    print(f"[progress] {cnt}/{a.hot_count} done elapsed={el:.2f}s rate={cnt*3600.0/el:.2f}/h (last: task={task_idx} card={dev} srv={srv})", flush=True)

    t_queue_start = time.time()
    ths = [threading.Thread(target=worker_loop, args=(i,)) for i in insts]
    for t in ths: t.start()
    for t in ths: t.join()
    t_queue_end = time.time()
    t_wall_160 = t_queue_end - t_queue_start
    hot_ok = sum(1 for r in hot_bucket if "error" not in r)
    results.update({"t_queue_start": t_queue_start, "t_queue_end": t_queue_end, "T_wall160_s": round(t_wall_160, 4), "hot_ok": hot_ok, "worker_exits": sorted(worker_exits, key=lambda x: x["dev"]), "hot_runs": sorted(hot_bucket, key=lambda x: x["task_idx"])})
    json.dump(results, open(outdir / "runs_1a_workstealing.json", "w"), indent=2, ensure_ascii=False)
    print(f"[DONE] hot_ok={hot_ok}/{a.hot_count} T_wall160={t_wall_160:.3f}s throughput={hot_ok*3600.0/t_wall_160:.2f}/h", flush=True)

if __name__ == "__main__":
    main()
