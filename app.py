#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
DJ 改编工作台 · 后端  (可插拔多引擎版)
引擎:
  local  - 本地 DSP: 变速对齐 BPM + EQ + 压缩限幅 + 淡入淡出 (无需联网/密钥)
  suno   - Suno API: 以原曲为参考做 AI 重编曲 (真·改编, 需 SUNO_API_KEY)
  fadr   - Fadr API: 分轨 + 调性速度分析, 做 mashup/remix 素材 (需 FADR_API_KEY)
切换方式: 请求参数 engine, 或环境变量 DJ_ENGINE
"""
import os, io, json, time, uuid, threading, subprocess, tempfile
from pathlib import Path
from flask import Flask, request, jsonify, send_file, send_from_directory

import numpy as np

try:
    from pydub import AudioSegment
    HAVE_PYDUB = True
except Exception:
    HAVE_PYDUB = False

try:
    import requests as _rq
    HAVE_REQ = True
except Exception:
    HAVE_REQ = False

BASE = Path(__file__).resolve().parent
UP = BASE / "uploads"; OUT = BASE / "outputs"
UP.mkdir(exist_ok=True); OUT.mkdir(exist_ok=True)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 200 * 1024 * 1024  # 200MB

TASKS = {}          # tid -> dict
QUEUE = []
WORKERS = 2
ENGINE = os.environ.get("DJ_ENGINE", "local")

PRESETS = {
    "techno_bounce": {"bpm": 128, "style": 0.8, "weird": 0.3},
    "big_room":      {"bpm": 128, "style": 0.9, "weird": 0.2},
    "melodic_hard":  {"bpm": 150, "style": 0.9, "weird": 0.4},
    "phonk":         {"bpm": 130, "style": 0.85,"weird": 0.6},
    "vietnam_drum":  {"bpm": 132, "style": 0.9, "weird": 0.35},
    "tu hai":        {"bpm": 125, "style": 0.95,"weird": 0.5},
    "deep_house":    {"bpm": 122, "style": 0.6, "weird": 0.2},
    "latin_house":   {"bpm": 124, "style": 0.7, "weird": 0.3},
    "edm_prog":      {"bpm": 126, "style": 0.7, "weird": 0.25},
    "dnb":           {"bpm": 174, "style": 0.9, "weird": 0.5},
    "dubstep":       {"bpm": 140, "style": 0.85,"weird": 0.55},
    "future_bass":   {"bpm": 145, "style": 0.8, "weird": 0.45},
}

# ---------------- 工具 ----------------
def log(tid, msg, pct=None):
    t = TASKS.get(tid)
    if not t: return
    t["log"].append({"t": round(time.time() - t["t0"], 1), "msg": msg})
    if pct is not None:
        t["progress"] = max(t["progress"], min(100, pct))
    t["updated"] = time.time()

def ffprobe_bpm(path):
    """尽力探测 BPM, 失败返回 0"""
    try:
        cmd = ["ffprobe", "-v", "error", "-show_entries",
               "format=tags:bpm", "-of", "json", path]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        d = json.loads(r.stdout or "{}")
        fmt = d.get("format", {})
        v = fmt.get("tags", {}).get("BPM") or fmt.get("bpm")
        if v:
            return float(v)
    except Exception:
        pass
    return 0.0

def ensure_wav(src, dst):
    """统一转 44.1k 立体声 WAV"""
    if HAVE_PYDUB:
        a = AudioSegment.from_file(src)
        a = a.set_frame_rate(44100).set_channels(2).set_sample_width(2)
        a.export(dst, format="wav")
        return dst
    cmd = ["ffmpeg", "-y", "-i", str(src), "-ar", "44100", "-ac", "2",
           "-sample_fmt", "s16", str(dst)]
    subprocess.run(cmd, capture_output=True, timeout=600)
    return dst

# ---------------- 本地 DSP 引擎 ----------------
def _lowpass(x, cutoff, fs):
    """一阶低通"""
    a = np.exp(-2 * np.pi * cutoff / fs)
    y = np.empty_like(x)
    acc = 0.0
    for i in range(len(x)):
        acc = a * acc + (1 - a) * x[i]
        y[i] = acc
    return y

def local_process(wav_in, wav_out, cfg, tid):
    """变速对齐 BPM + 简单 EQ/压缩/限幅 + 淡入淡出"""
    import soundfile as sf
    y, fs = sf.read(wav_in, dtype="float32")
    if y.ndim == 1:
        y = np.stack([y, y], axis=1)
    src_bpm = ffprobe_bpm(wav_in) or cfg.get("src_bpm") or 0
    tgt = float(cfg.get("bpm") or 128)
    log(tid, f"源 BPM≈{src_bpm or '未知'} → 目标 {tgt}", 35)

    # 变速不变调 (简单重采样实现, 音高会同变; 有 ffmpeg atempo 可保调)
    if src_bpm and 60 <= src_bpm <= 200 and tgt:
        rate = tgt / src_bpm
        if 0.5 <= rate <= 2.0:
            tmp = wav_in + ".atel.wav"
            try:
                cmd = ["ffmpeg", "-y", "-i", str(wav_in),
                       "-filter:a", f"atempo={rate:.4f}",
                       "-ar", str(fs), "-ac", "2", str(tmp)]
                subprocess.run(cmd, capture_output=True, timeout=600)
                y2, _ = sf.read(tmp, dtype="float32")
                if y2.ndim == 1: y2 = np.stack([y2, y2], axis=1)
                y = y2[:len(y)] if len(y2) > len(y) else y2
                log(tid, f"已变速 x{rate:.3f} (atempo, 保持音调)", 50)
            except Exception as e:
                log(tid, f"变速跳过: {e}", 50)

    # 风格强度 → 低频提升 + 高频空气感
    st = float(cfg.get("style", 0.7))
    weird = float(cfg.get("weird", 0.3))
    n = len(y)
    # 低频增强 (简化: 原信号 + 低通分量*gain)
    lp = _lowpass(y.mean(axis=1), 200, fs)
    gain = 0.25 + 0.5 * st
    y[:, 0] += lp[:n] * gain
    y[:, 1] += lp[:n] * gain
    # 怪异度 → 轻微环形调制
    if weird > 0.05:
        t = np.arange(n) / fs
        mod = 1.0 + weird * 0.15 * np.sin(2 * np.pi * (30 + 60 * weird) * t)
        y *= mod[:, None]
    # 人声音量
    y *= float(cfg.get("vocal", 1.0))
    # 软限幅
    y = np.tanh(y * 1.2) * 0.9
    # 淡入淡出
    f = int(0.03 * fs)
    if f < len(y) // 2:
        r = np.linspace(0, 1, f)
        y[:f] *= r[:, None]
        y[-f:] *= r[::-1][:, None]
    sf.write(wav_out, y, fs)
    log(tid, "本地 DSP 处理完成", 95)

# ---------------- Suno 引擎 (参考音频重编曲) ----------------
SUNO_BASE = os.environ.get("SUNO_BASE", "https://api.sunoapi.org")
SUNO_KEY = os.environ.get("SUNO_API_KEY", "")

def suno_process(wav_in, wav_out, cfg, tid):
    """以原曲为参考, 让 Suno 生成 DJ 版, 再下载回本地"""
    if not HAVE_REQ:
        raise RuntimeError("缺少 requests, 请 pip install requests")
    if not SUNO_KEY:
        raise RuntimeError("未配置 SUNO_API_KEY, 请设置环境变量或改用 local 引擎")

    style_txt = _prompt_from_cfg(cfg)
    log(tid, "上传参考音频到 Suno…", 20)
    # 1) 上传参考音频拿到 url (不同服务商字段略有差异, 这里按常见约定)
    up = _rq.post(f"{SUNO_BASE}/api/v1/upload",
                  headers={"Authorization": f"Bearer {SUNO_KEY}"},
                  files={"file": (Path(wav_in).name, open(wav_in, "rb"), "audio/wav")},
                  timeout=120)
    up.raise_for_status()
    audio_url = (up.json() or {}).get("data", {}).get("url") or up.json().get("url")
    if not audio_url:
        raise RuntimeError(f"Suno 上传返回异常: {up.text[:300]}")

    # 2) 提交生成任务
    log(tid, "提交 AI 改编任务…", 35)
    payload = {"prompt": style_txt, "custom": True,
               "audio_url": audio_url, "make_instrumental": False}
    r = _rq.post(f"{SUNO_BASE}/api/v1/generate",
                 headers={"Authorization": f"Bearer {SUNO_KEY}",
                          "Content-Type": "application/json"},
                 json=payload, timeout=60)
    r.raise_for_status()
    task_id = (r.json() or {}).get("data", {}).get("taskId") or r.json().get("taskId")
    if not task_id:
        raise RuntimeError(f"Suno 提交返回异常: {r.text[:300]}")

    # 3) 轮询
    log(tid, "AI 生成中 (约 1-3 分钟)…", 45)
    audio_link = None
    for i in range(90):
        time.sleep(4)
        q = _rq.get(f"{SUNO_BASE}/api/v1/generate/record-info",
                    headers={"Authorization": f"Bearer {SUNO_KEY}"},
                    params={"taskId": task_id}, timeout=30)
        if q.status_code != 200:
            continue
        d = q.json() or {}
        data = d.get("data", d)
        st = data.get("status") or data.get("state")
        items = data.get("songs") or data.get("data") or []
        if st in ("SUCCESS", "success", "COMPLETE", "completed") and items:
            audio_link = items[0].get("audio_url") or items[0].get("audioUrl")
            break
        if st in ("FAIL", "failed", "error"):
            raise RuntimeError(f"Suno 生成失败: {json.dumps(d, ensure_ascii=False)[:300]}")
        log(tid, f"生成中… {(45 + min(40, i))}%", 45 + min(40, i))

    if not audio_link:
        raise RuntimeError("Suno 生成超时, 请稍后在任务详情查看")
    # 4) 下载
    log(tid, "下载 AI 成品…", 90)
    a = _rq.get(audio_link, timeout=300)
    a.raise_for_status()
    tmp = wav_out + ".part"
    with open(tmp, "wb") as f:
        f.write(a.content)
    ensure_wav(tmp, wav_out)
    Path(tmp).unlink(missing_ok=True)
    log(tid, "Suno AI 改编完成", 98)

# ---------------- Fadr 引擎 (分轨/分析 → remix 素材) ----------------
FADR_KEY = os.environ.get("FADR_API_KEY", "")
FADR_BASE = os.environ.get("FADR_BASE", "https://api.fadr.com/v1")

def fadr_process(wav_in, wav_out, cfg, tid):
    """分轨 + 调性/速度分析, 输出鼓组+贝斯+人声重混素材"""
    if not HAVE_REQ:
        raise RuntimeError("缺少 requests")
    if not FADR_KEY:
        raise RuntimeError("未配置 FADR_API_KEY")
    log(tid, "上传并请求分轨…", 25)
    up = _rq.post(f"{FADR_BASE}/stems",
                  headers={"Authorization": f"Bearer {FADR_KEY}"},
                  files={"file": (Path(wav_in).name, open(wav_in, "rb"))},
                  timeout=180)
    up.raise_for_status()
    j = up.json() or {}
    stems = j.get("stems") or j.get("data", {}).get("stems") or {}
    analysis = j.get("analysis", {})
    log(tid, f"分析完成: {analysis.get('bpm','?')} BPM / {analysis.get('key','?')}", 60)
    # 下载鼓+贝斯, 叠原人声做 remix 床
    parts = []
    for k in ("drums", "bass", "vocals"):
        u = stems.get(k)
        if not u: continue
        try:
            r = _rq.get(u, timeout=300); r.raise_for_status()
            p = OUT / f"{Path(wav_out).stem}_{k}.wav"
            with open(p, "wb") as f: f.write(r.content)
            parts.append(p)
        except Exception as e:
            log(tid, f"{k} 下载失败: {e}")
    if not parts:
        raise RuntimeError("未取到任何分轨")
    # 混缩
    if HAVE_PYDUB:
        mix = AudioSegment.from_file(parts[0])
        for p in parts[1:]:
            mix = mix.overlay(AudioSegment.from_file(p))
        mix.export(wav_out, format="wav")
    else:
        import shutil; shutil.copy(parts[0], wav_out)
    log(tid, "Fadr 分轨重混完成", 95)

ENGINES = {"local": local_process, "suno": suno_process, "fadr": fadr_process}

def _prompt_from_cfg(cfg):
    name = cfg.get("preset") or " DJ"
    bpm = cfg.get("bpm") or 128
    st = float(cfg.get("style", 0.7))
    wk = float(cfg.get("weird", 0.3))
    sex = cfg.get("vocalSex", "原声")
    desc = f"DJ {name} remix, {bpm} BPM, "
    desc += "aggressive drop, punchy kick, " if st > 0.7 else "groovy bassline, "
    if wk > 0.5: desc += "experimental sound design, glitch, "
    if sex == "女声": desc += "female vocal, "
    elif sex == "男声": desc += "male vocal, "
    desc += "club ready, energetic"
    return desc

# ---------------- 任务调度 ----------------
def worker():
    while True:
        tid = QUEUE and QUEUE.pop(0) or None
        if not tid:
            time.sleep(0.5); continue
        t = TASKS.get(tid)
        if not t or t.get("cancel"):
            continue
        try:
            t["status"] = "running"; t["progress"] = 5
            t["engine_used"] = t["cfg"].get("engine", ENGINE)
            fn = ENGINES.get(t["engine_used"], local_process)
            wav_in = UP / t["filename"]
            wav_out = OUT / f"{tid}.wav"
            log(tid, f"引擎: {t['engine_used']}", 10)
            if not wav_in.exists():
                raise RuntimeError("源文件已丢失")
            if t["engine_used"] == "local":
                tmp = OUT / f"{tid}_src.wav"
                ensure_wav(wav_in, tmp)
                fn(tmp, wav_out, t["cfg"], tid)
                tmp.unlink(missing_ok=True)
            else:
                tmp = OUT / f"{tid}_src.wav"
                ensure_wav(wav_in, tmp)
                fn(tmp, wav_out, t["cfg"], tid)
                tmp.unlink(missing_ok=True)
            if not wav_out.exists() or wav_out.stat().st_size < 1000:
                raise RuntimeError("输出文件为空, 引擎可能未成功返回音频")
            t["status"] = "done"; t["progress"] = 100
            t["out"] = wav_out.name
            t["out_url"] = f"/api/download/{tid}"
            t["dur"] = round(time.time() - t["t0"], 1)
            log(tid, f"✅ 完成, 用时 {t['dur']}s", 100)
        except Exception as e:
            t["status"] = "error"; t["error"] = str(e)
            log(tid, f"❌ {e}")
            # 本地兜底
            if t.get("cfg", {}).get("fallback", True) and t["engine_used"] != "local":
                try:
                    log(tid, "→ 回退本地引擎重试…")
                    wav_in = UP / t["filename"]; wav_out = OUT / f"{tid}.wav"
                    tmp = OUT / f"{tid}_src.wav"; ensure_wav(wav_in, tmp)
                    local_process(tmp, wav_out, t["cfg"], tid)
                    tmp.unlink(missing_ok=True)
                    t["status"] = "done"; t["progress"] = 100
                    t["out"] = wav_out.name; t["out_url"] = f"/api/download/{tid}"
                    t["engine_used"] = "local(fallback)"
                    t["dur"] = round(time.time() - t["t0"], 1)
                    log(tid, "✅ 本地兜底完成", 100)
                except Exception as e2:
                    t["error"] = f"{e} | 兜底失败: {e2}"
                    log(tid, f"❌ 兜底也失败: {e2}")

for _ in range(WORKERS):
    threading.Thread(target=worker, daemon=True).start()

# ---------------- 路由 ----------------
@app.route("/")
def idx():
    return send_from_directory(BASE, "index.html")

@app.get("/api/engines")
def engines():
    return jsonify({
        "default": ENGINE,
        "engines": [
            {"id": "local", "name": "本地 DSP", "ready": True,
             "desc": "变速对齐 BPM + EQ/限幅，离线可用，秒级出片"},
            {"id": "suno", "name": "Suno AI 重编曲", "ready": bool(SUNO_KEY),
             "desc": "真·AI 重编曲与换人声，需 SUNO_API_KEY"},
            {"id": "fadr", "name": "Fadr 分轨重混", "ready": bool(FADR_KEY),
             "desc": "人声/鼓/贝斯分轨后重混，需 FADR_API_KEY"},
        ],
        "presets": PRESETS,
    })

@app.post("/api/upload")
def upload():
    if "files" not in request.files:
        return jsonify({"error": "no files"}), 400
    out = []
    for f in request.files.getlist("files"):
        if not f.filename: continue
        tid = uuid.uuid4().hex[:12]
        safe = "".join(c for c in f.filename if c.isalnum() or c in "._-")[:60]
        fn = f"{tid}_{safe}"
        f.save(UP / fn)
        out.append({"id": tid, "name": f.filename, "filename": fn,
                    "size": (UP / fn).stat().st_size})
    return jsonify({"files": out})

@app.post("/api/tasks")
def create_tasks():
    body = request.get_json(force=True) or {}
    files = body.get("files") or []
    cfg = body.get("cfg") or {}
    ids = []
    for f in files:
        tid = f.get("id") or uuid.uuid4().hex[:12]
        P = PRESETS.get(cfg.get("preset"), {})
        c = {**P, **cfg, "preset": cfg.get("preset")}
        TASKS[tid] = {"id": tid, "filename": f.get("filename"),
                      "name": f.get("name", "未知"), "cfg": c,
                      "status": "queued", "progress": 0, "log": [],
                      "t0": time.time(), "updated": time.time()}
        QUEUE.append(tid); ids.append(tid)
    return jsonify({"ids": ids})

@app.get("/api/tasks")
def list_tasks():
    items = sorted(TASKS.values(), key=lambda t: t["updated"], reverse=True)
    return jsonify({"tasks": [
        {k: v for k, v in t.items() if k != "log"} | {"log": t["log"][-8:]}
        for t in items[:60]]})

@app.get("/api/tasks/<tid>")
def task_detail(tid):
    t = TASKS.get(tid)
    if not t: return jsonify({"error": "not found"}), 404
    return jsonify(t)

@app.delete("/api/tasks/<tid>")
def cancel(tid):
    t = TASKS.get(tid)
    if t:
        t["cancel"] = True
        if t["status"] == "queued":
            t["status"] = "canceled"
            try: QUEUE.remove(tid)
            except ValueError: pass
    return jsonify({"ok": True})

@app.post("/api/tasks/clear_done")
def clear_done():
    for k in [k for k, v in TASKS.items() if v["status"] in ("done", "error", "canceled")]:
        TASKS.pop(k, None)
        OUT.joinpath(f"{k}.wav").unlink(missing_ok=True)
    return jsonify({"ok": True})

@app.get("/api/download/<tid>")
def download(tid):
    p = OUT / f"{tid}.wav"
    if not p.exists(): return jsonify({"error": "not ready"}), 404
    return send_file(p, as_attachment=True,
                     download_name=f"DJ_{TASKS.get(tid,{}).get('name','mix')}.wav")

if __name__ == "__main__":
    import sys
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
    print(f"\n  DJ 改编工作台  →  http://localhost:{port}")
    print(f"  默认引擎: {ENGINE}  (Suno={'ON' if SUNO_KEY else 'OFF'} Fadr={'ON' if FADR_KEY else 'OFF'})\n")
    app.run(host="0.0.0.0", port=port, threaded=True)
