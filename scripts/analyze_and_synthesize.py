import json
import os
import time
import numpy as np
import soundfile as sf
import parselmouth
from parselmouth.praat import call
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import signal

from dsp_utils import (
    profile_audio,
    clean_audio,
    broadcast_post,
    world_convert,
    db,
)

BASE = r"<CONVERSATION_ROOT>"
LAB_DIR = os.path.join(BASE, "scratch", "voice_lab")
DEMO_DIR = os.path.join(BASE, "scratch", "voice_demos")
RAW_WAV = os.path.join(LAB_DIR, "raw_48k.wav")
CHART_PATH = os.path.join(BASE, "voice_profile_analysis.png")
METRICS_PATH = os.path.join(LAB_DIR, "metrics.json")


def praat_convert(x, sr, formant_ratio, target_f0_median, range_factor):
    snd = parselmouth.Sound(x.astype(np.float64), sampling_frequency=sr)
    out = call(
        snd,
        "Change gender",
        65.0,
        300.0,
        float(formant_ratio),
        float(target_f0_median),
        float(range_factor),
        1.0,
    )
    y = out.values[0].astype(np.float32)
    if len(y) >= len(x):
        y = y[: len(x)]
    else:
        y = np.pad(y, (0, len(x) - len(y)))
    return y


def measure_f0_contour(x, sr, fmin=65.0, fmax=450.0):
    snd = parselmouth.Sound(x.astype(np.float64), sampling_frequency=sr)
    pitch = snd.to_pitch(time_step=0.02, pitch_floor=fmin, pitch_ceiling=fmax)
    t = pitch.xs()
    f0 = pitch.selected_array["frequency"].astype(np.float64)
    f0[f0 <= 0] = np.nan
    return t, f0


def measure_voiced_median(x, sr, fmin=110.0, fmax=450.0):
    _, f0 = measure_f0_contour(x, sr, fmin=fmin, fmax=fmax)
    v = f0[np.isfinite(f0)]
    if len(v) == 0:
        return 0.0, 0.0, 0.0
    return (
        round(float(np.median(v)), 2),
        round(float(np.percentile(v, 10)), 2),
        round(float(np.percentile(v, 90)), 2),
    )


def avg_voiced_spectrum_db(x, sr, fmin=65.0, fmax=450.0):
    snd = parselmouth.Sound(x.astype(np.float64), sampling_frequency=sr)
    pitch = snd.to_pitch(time_step=0.02, pitch_floor=fmin, pitch_ceiling=fmax)
    times = pitch.xs()
    f0 = pitch.selected_array["frequency"]
    n_fft = 2048
    win = np.hanning(n_fft)
    specs = []
    for t_val, fv in zip(times, f0):
        if fv <= 0:
            continue
        c = int(t_val * sr)
        s = c - n_fft // 2
        e = s + n_fft
        if s < 0 or e > len(x):
            continue
        mag = np.abs(np.fft.rfft(x[s:e] * win))
        specs.append(mag)
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    mean_mag = np.mean(specs, axis=0)
    spec_db = 20.0 * np.log10(np.maximum(mean_mag, 1e-8))
    # Smooth slightly with moving average for readable envelope
    kernel = np.ones(9) / 9.0
    spec_smooth = np.convolve(spec_db, kernel, mode="same")
    # Peak-normalize to 0 dB for clean shape comparison
    mask = (freqs >= 50) & (freqs <= 8000)
    spec_smooth -= np.max(spec_smooth[mask])
    return freqs, spec_smooth


def plot_analysis(raw, cleaned, y1, y2, y3, sr, raw_f0_med):
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11.5, 8.2), dpi=150)
    fig.patch.set_facecolor("#FFFFFF")

    # Panel 1: Voiced F0 contours
    t_c, f_c = measure_f0_contour(cleaned, sr, 65, 300)
    t_1, f_1 = measure_f0_contour(y1, sr, 120, 420)
    t_2, f_2 = measure_f0_contour(y2, sr, 120, 420)
    t_3, f_3 = measure_f0_contour(y3, sr, 120, 420)

    ax1.plot(t_c, f_c, ".", markersize=2.6, color="#3B82F6", alpha=0.85, label=f"原声男声（中位 {raw_f0_med:.0f} Hz）")
    ax1.plot(t_1, f_1, ".", markersize=2.4, color="#EC4899", alpha=0.8, label="01 Praat 清冷御姐（目标 202 Hz）")
    ax1.plot(t_2, f_2, ".", markersize=2.4, color="#F59E0B", alpha=0.75, label="02 Praat 温柔自然（目标 222 Hz）")
    ax1.plot(t_3, f_3, ".", markersize=2.4, color="#10B981", alpha=0.75, label="03 WORLD 轻熟气息（目标 210 Hz）")
    ax1.axhline(120, color="#1D4ED8", linestyle="--", linewidth=0.9, alpha=0.5, label="典型男声基频参考 (120 Hz)")
    ax1.axhline(220, color="#BE185D", linestyle="--", linewidth=0.9, alpha=0.5, label="典型女声基频参考 (220 Hz)")
    ax1.set_title("① 有声段基频（音高 F0）轨迹对比：原声 vs 定制女声预设", fontsize=12.5, fontweight="bold", pad=10)
    ax1.set_xlabel("时间 (秒)", fontsize=10)
    ax1.set_ylabel("基频 F0 (Hz)", fontsize=10)
    ax1.set_ylim(60, 380)
    ax1.set_xlim(0, len(cleaned) / sr)
    ax1.grid(True, linestyle=":", alpha=0.45)
    ax1.legend(loc="upper right", fontsize=8.3, ncol=2, frameon=True)

    # Panel 2: Average voiced spectral envelope
    fr, sr_raw = avg_voiced_spectrum_db(raw, sr, 65, 300)
    _, sr_cln = avg_voiced_spectrum_db(cleaned, sr, 65, 300)
    _, sr_y1 = avg_voiced_spectrum_db(y1, sr, 120, 420)
    _, sr_y3 = avg_voiced_spectrum_db(y3, sr, 120, 420)
    mask = (fr >= 50) & (fr <= 8000)

    ax2.semilogx(fr[mask], sr_raw[mask], color="#94A3B8", linewidth=1.6, linestyle="--", label="原始录音（含低频底噪/近讲轰鸣）")
    ax2.semilogx(fr[mask], sr_cln[mask], color="#3B82F6", linewidth=1.9, label="00 净化后男声（高通+降噪）")
    ax2.semilogx(fr[mask], sr_y1[mask], color="#EC4899", linewidth=1.9, label="01 Praat 清冷御姐（共振峰上移 ×1.16）")
    ax2.semilogx(fr[mask], sr_y3[mask], color="#10B981", linewidth=1.9, label="03 WORLD 轻熟气息（共振峰上移 ×1.18）")
    ax2.set_title("② 平均有声频谱包络对比（50–8000 Hz，峰值归一化）", fontsize=12.5, fontweight="bold", pad=10)
    ax2.set_xlabel("频率 (Hz，对数坐标)", fontsize=10)
    ax2.set_ylabel("相对能量 (dB)", fontsize=10)
    ax2.set_xlim(50, 8000)
    ax2.set_ylim(-55, 4)
    ax2.set_xticks([60, 100, 150, 250, 500, 1000, 2000, 3500, 5000, 8000])
    ax2.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax2.grid(True, which="both", linestyle=":", alpha=0.45)
    ax2.legend(loc="lower left", fontsize=8.8, frameon=True)

    plt.tight_layout(h_pad=2.2)
    plt.savefig(CHART_PATH, dpi=150)
    plt.close(fig)


def main():
    t0 = time.time()
    os.makedirs(DEMO_DIR, exist_ok=True)
    raw, sr = sf.read(RAW_WAV, dtype="float32")
    assert raw.ndim == 1 and sr == 48000, f"Unexpected shape/sr: {raw.shape}, {sr}"

    print("[1/5] Profiling raw audio...")
    raw_profile = profile_audio(raw, sr)
    f0_med_raw = raw_profile["f0_median_hz"]
    print("RAW_PROFILE:", json.dumps(raw_profile, ensure_ascii=False))

    print("[2/5] Studio pre-cleaning...")
    cleaned, clean_info = clean_audio(raw, sr, raw_profile["noise_floor_dbfs"])
    p00 = os.path.join(DEMO_DIR, "00_original_cleaned.wav")
    sf.write(p00, cleaned, sr, subtype="PCM_16")
    print("CLEAN_INFO:", json.dumps(clean_info, ensure_ascii=False))

    print("[3/5] Synthesizing Praat presets...")
    y1 = praat_convert(cleaned, sr, formant_ratio=1.16, target_f0_median=202.0, range_factor=1.08)
    y1 = broadcast_post(y1, sr, mud_freq=250.0, mud_db=-4.0, pres_freq=3400.0, pres_db=2.2,
                        air_freq=9500.0, air_db=1.8, use_reverb=False)
    p01 = os.path.join(DEMO_DIR, "01_dsp_praat_yujie.wav")
    sf.write(p01, y1, sr, subtype="PCM_16")

    y2 = praat_convert(cleaned, sr, formant_ratio=1.20, target_f0_median=222.0, range_factor=1.12)
    y2 = broadcast_post(y2, sr, mud_freq=250.0, mud_db=-4.2, pres_freq=3600.0, pres_db=2.4,
                        air_freq=9500.0, air_db=2.2, use_reverb=True)
    p02 = os.path.join(DEMO_DIR, "02_dsp_praat_wenrou.wav")
    sf.write(p02, y2, sr, subtype="PCM_16")

    print("[4/5] Synthesizing WORLD presets (24kHz core)...")
    t_w = time.time()
    y3 = world_convert(cleaned, sr, f0_med_raw, target_f0=210.0, range_factor=1.10,
                       alpha_v=1.18, alpha_uv=1.07)
    y3 = broadcast_post(y3, sr, mud_freq=250.0, mud_db=-4.0, pres_freq=3400.0, pres_db=2.0,
                        air_freq=9500.0, air_db=1.8, use_reverb=False)
    p03 = os.path.join(DEMO_DIR, "03_dsp_world_qingleng.wav")
    sf.write(p03, y3, sr, subtype="PCM_16")

    y4 = world_convert(cleaned, sr, f0_med_raw, target_f0=244.0, range_factor=1.14,
                       alpha_v=1.23, alpha_uv=1.10)
    y4 = broadcast_post(y4, sr, mud_freq=250.0, mud_db=-4.2, pres_freq=3700.0, pres_db=2.4,
                        air_freq=10000.0, air_db=2.4, use_reverb=True)
    p04 = os.path.join(DEMO_DIR, "04_dsp_world_tianmei.wav")
    sf.write(p04, y4, sr, subtype="PCM_16")
    print(f"WORLD done in {time.time() - t_w:.1f}s")

    print("[5/5] Verifying outputs and plotting chart...")
    outputs = {}
    for name, path, arr, fmin in [
        ("00_original_cleaned", p00, cleaned, 65.0),
        ("01_dsp_praat_yujie", p01, y1, 120.0),
        ("02_dsp_praat_wenrou", p02, y2, 120.0),
        ("03_dsp_world_qingleng", p03, y3, 120.0),
        ("04_dsp_world_tianmei", p04, y4, 120.0),
    ]:
        data, sr_chk = sf.read(path, dtype="float32")
        finite = bool(np.all(np.isfinite(data)))
        pk_db = round(db(np.max(np.abs(data))), 2)
        rms_db = round(db(np.sqrt(np.mean(data ** 2))), 2)
        f0_m, f0_10, f0_90 = measure_voiced_median(data, sr_chk, fmin=fmin, fmax=450.0)
        outputs[name] = {
            "path": path,
            "duration_s": round(len(data) / sr_chk, 3),
            "finite": finite,
            "peak_dbfs": pk_db,
            "overall_rms_dbfs": rms_db,
            "voiced_f0_median_hz": f0_m,
            "voiced_f0_p10_hz": f0_10,
            "voiced_f0_p90_hz": f0_90,
        }

    plot_analysis(raw, cleaned, y1, y2, y3, sr, f0_med_raw)
    metrics = {
        "raw_profile": raw_profile,
        "clean_info": clean_info,
        "outputs": outputs,
        "elapsed_s": round(time.time() - t0, 2),
    }
    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print("DONE_METRICS:", json.dumps(outputs, ensure_ascii=False, indent=2))
    print(f"TOTAL_ELAPSED={time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
