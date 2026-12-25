import json
import os
import subprocess
import sys
import time
import urllib.request
import urllib.error

VC_DIR = r"<RVC_ROOT>\app\vcclient-win-x64-standard-v2.0.78-forge.0.7.1"
MOD_DIR = r"<RVC_ROOT>\my_models"
LOG_DIR = r"<CONVERSATION_ROOT>\scratch\voice_lab"
BASE_URL = "http://127.0.0.1:18888"

NO_PROXY = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def api_json(method, path, body=None, timeout=30):
    data = None
    headers = {}
    if body is not None:
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(BASE_URL + path, data=data, headers=headers, method=method)
    with NO_PROXY.open(req, timeout=timeout) as r:
        txt = r.read().decode("utf-8")
        return json.loads(txt) if txt.strip() else None


def upload_model_multipart(name, model_path, index_path=None, embedder="contentvec", timeout=180):
    try:
        import requests
        sess = requests.Session()
        sess.trust_env = False
        files = {
            "model_file": (os.path.basename(model_path), open(model_path, "rb"), "application/octet-stream"),
        }
        try:
            if index_path:
                files["index_file"] = (os.path.basename(index_path), open(index_path, "rb"), "application/octet-stream")
            data = {"name": name, "embedder": embedder}
            resp = sess.post(BASE_URL + "/api/models", data=data, files=files, timeout=timeout)
            if resp.status_code not in (200, 201):
                raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:500]}")
            return resp.json()
        finally:
            for _, fobj, _ in files.values():
                fobj.close()
    except ImportError:
        boundary = "----VCClientBoundary7MA4YWxkTrZu0gW"
        parts = []
        for field, val in [("name", name), ("embedder", embedder)]:
            parts.append(
                f"--{boundary}\r\nContent-Disposition: form-data; name=\"{field}\"\r\n\r\n{val}\r\n".encode("utf-8")
            )
        for field, fpath in [("model_file", model_path)] + ([("index_file", index_path)] if index_path else []):
            fname = os.path.basename(fpath)
            with open(fpath, "rb") as f:
                blob = f.read()
            parts.append(
                f"--{boundary}\r\nContent-Disposition: form-data; name=\"{field}\"; filename=\"{fname}\"\r\nContent-Type: application/octet-stream\r\n\r\n".encode("utf-8")
                + blob
                + b"\r\n"
            )
        parts.append(f"--{boundary}--\r\n".encode("utf-8"))
        payload = b"".join(parts)
        req = urllib.request.Request(
            BASE_URL + "/api/models",
            data=payload,
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
            method="POST",
        )
        with NO_PROXY.open(req, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))


def start_server(tag):
    out_p = os.path.join(LOG_DIR, f"preconf_{tag}.out.log")
    err_p = os.path.join(LOG_DIR, f"preconf_{tag}.err.log")
    fout = open(out_p, "w", encoding="utf-8")
    ferr = open(err_p, "w", encoding="utf-8")
    proc = subprocess.Popen(
        [os.path.join(VC_DIR, "main.exe")],
        cwd=VC_DIR,
        stdout=fout,
        stderr=ferr,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    for _ in range(25):
        time.sleep(0.8)
        if proc.poll() is not None:
            raise RuntimeError(f"main.exe exited early with {proc.returncode}")
        try:
            api_json("GET", "/api/settings", timeout=2)
            return proc, fout, ferr
        except Exception:
            pass
    proc.terminate()
    raise RuntimeError("main.exe did not become ready in time")


def stop_server(proc, fout, ferr):
    try:
        proc.terminate()
        proc.wait(timeout=5)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass
    subprocess.run(["taskkill", "/F", "/IM", "main.exe"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    fout.close()
    ferr.close()
    time.sleep(0.8)


def main():
    proc, fout, ferr = start_server("setup")
    try:
        print("=== 1. EXISTING MODELS ===", flush=True)
        existing = api_json("GET", "/api/models") or []
        by_name = {m["name"]: m for m in existing}
        print(f"Found {len(existing)} existing models", flush=True)

        targets = [
            {
                "name": "三月七（元气可爱）",
                "model": os.path.join(MOD_DIR, "March7th.pth"),
                "index": os.path.join(MOD_DIR, "March7th.index"),
                "tune": {"pitch_shift": 13, "pitch_estimator": "fcpe", "chunk_sec": 0.2, "index_ratio": 0.35, "formant_shift": 0.0},
            },
            {
                "name": "流萤（温柔甜美）",
                "model": os.path.join(MOD_DIR, "Firefly.pth"),
                "index": None,
                "tune": {"pitch_shift": 12, "pitch_estimator": "fcpe", "chunk_sec": 0.2, "index_ratio": 0.0, "formant_shift": 0.0},
            },
        ]

        print("=== 2. UPLOADING & TUNING MODELS ===", flush=True)
        model_ids = {}
        for t in targets:
            if t["name"] in by_name:
                m = by_name[t["name"]]
                print(f"SKIP upload {t['name']} id={m['id']}", flush=True)
            else:
                t0 = time.time()
                m = upload_model_multipart(t["name"], t["model"], t["index"], embedder="contentvec", timeout=180)
                print(f"UPLOADED {t['name']} id={m['id']} in {time.time()-t0:.1f}s sr={m['sample_rate']} f0={m['supports_f0']} idx={m['has_index']}", flush=True)
            upd = api_json("PUT", f"/api/models/{m['id']}", t["tune"], timeout=30)
            print(f"TUNED {t['name']}: pitch={upd['pitch_shift']} f0={upd['pitch_estimator']} chunk={upd['chunk_sec']} idx={upd['index_ratio']}", flush=True)
            model_ids[t["name"]] = m["id"]

        print("=== 3. AUTO-SELECT BEST GPU COMPUTE DEVICE ===", flush=True)
        try:
            # First select default model so benchmark can test real inference
            api_json("PUT", "/api/settings", {"model_id": model_ids["三月七（元气可爱）"]}, timeout=30)
            sel = api_json("POST", "/api/devices/compute/auto-select", {}, timeout=120)
            print("AUTO_SELECT_RESULT:", json.dumps(sel, ensure_ascii=False), flush=True)
        except Exception as e:
            print("AUTO_SELECT_WARN:", e, flush=True)

        cur_settings = api_json("GET", "/api/settings")
        if cur_settings.get("compute_device_id", 0) == 0:
            devs = api_json("GET", "/api/devices/compute")
            print("COMPUTE_DEVS:", json.dumps(devs, ensure_ascii=False), flush=True)
            pref = next((d["id"] for d in devs if d.get("canonical_id") == "dml:0"), None)
            if pref is None:
                pref = next((d["id"] for d in devs if d.get("provider") == "openvino" and d.get("device_type") == "GPU"), 0)
            if pref != 0:
                api_json("PUT", "/api/settings", {"compute_device_id": pref}, timeout=30)
                print(f"FALLBACK_SELECTED_GPU_ID={pref}", flush=True)

        print("=== 4. PICKING WASAPI AUDIO DEVICES ===", flush=True)
        aud = api_json("GET", "/api/devices/audio")
        wasapi_in = [d for d in aud.get("inputs", []) if d.get("host_api") == "Windows WASAPI"]
        wasapi_out = [d for d in aud.get("outputs", []) if d.get("host_api") == "Windows WASAPI"]
        in_dev = next((d for d in wasapi_in if "<MIC_KEYWORD>" in d.get("name", "")), wasapi_in[0] if wasapi_in else None)
        out_dev = next((d for d in wasapi_out if "耳机" in d.get("name", "")), wasapi_out[0] if wasapi_out else None)
        print("SELECTED_IN:", json.dumps(in_dev, ensure_ascii=False), flush=True)
        print("SELECTED_OUT:", json.dumps(out_dev, ensure_ascii=False), flush=True)

        patch = {
            "model_id": model_ids["三月七（元气可爱）"],
            "input_mode": "server",
            "extra_frame_sec": 0.5,
            "input_gain": 2.0,
            "output_gain": 1.0,
            "enable_high_pass_filter": True,
            "high_pass_filter_cutoff": 95.0,
            "enable_noise_suppression": True,
            "noise_gate": -48.0,
        }
        if in_dev:
            patch["audio_input_device_index"] = in_dev["index"]
        if out_dev:
            patch["audio_output_device_index"] = out_dev["index"]

        saved = api_json("PUT", "/api/settings", patch, timeout=30)
        print("SAVED_SETTINGS:", json.dumps(saved, ensure_ascii=False), flush=True)
    finally:
        stop_server(proc, fout, ferr)

    print("=== 5. VERIFYING PERSISTENCE ACROSS RESTART ===", flush=True)
    proc2, fout2, ferr2 = start_server("verify")
    try:
        v_models = api_json("GET", "/api/models")
        v_settings = api_json("GET", "/api/settings")
        v_devs = api_json("GET", "/api/devices/compute")
        sel_dev = next((d for d in v_devs if d["id"] == v_settings.get("compute_device_id")), None)
        print("PERSISTED_MODELS:", json.dumps([{k: m[k] for k in ("id", "name", "pitch_shift", "pitch_estimator", "chunk_sec", "index_ratio", "has_index")} for m in v_models], ensure_ascii=False), flush=True)
        print("PERSISTED_COMPUTE:", json.dumps(sel_dev, ensure_ascii=False), flush=True)
        print("PERSISTED_SETTINGS_KEY:", json.dumps({k: v_settings.get(k) for k in ("model_id", "input_mode", "compute_device_id", "audio_input_device_index", "audio_output_device_index", "enable_high_pass_filter", "high_pass_filter_cutoff", "enable_noise_suppression", "noise_gate", "input_gain", "output_gain")}, ensure_ascii=False), flush=True)
    finally:
        stop_server(proc2, fout2, ferr2)
    print("ALL_PRECONF_VERIFIED_AND_STOPPED", flush=True)


if __name__ == "__main__":
    main()
