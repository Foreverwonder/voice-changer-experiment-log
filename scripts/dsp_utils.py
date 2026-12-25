import numpy as np
import parselmouth
import pyworld as pw
import noisereduce as nr
from scipy import signal
from pedalboard import (
    Pedalboard,
    HighpassFilter,
    PeakFilter,
    HighShelfFilter,
    Compressor,
    NoiseGate,
    Limiter,
    Reverb,
)


def db(val, eps=1e-12):
    return float(20.0 * np.log10(max(float(val), eps)))


def frame_rms_db(x, sr, win_ms=20.0, hop_ms=10.0):
    win = max(1, int(sr * win_ms / 1000.0))
    hop = max(1, int(sr * hop_ms / 1000.0))
    if len(x) < win:
        return np.array([db(np.sqrt(np.mean(x ** 2)))])
    n_frames = 1 + (len(x) - win) // hop
    out = np.empty(n_frames, dtype=np.float64)
    for i in range(n_frames):
        seg = x[i * hop : i * hop + win]
        out[i] = db(np.sqrt(np.mean(seg ** 2)))
    return out


def profile_audio(x, sr):
    x = np.asarray(x, dtype=np.float64)
    duration = len(x) / sr
    peak_db = db(np.max(np.abs(x)))
    frms = frame_rms_db(x, sr)
    noise_floor_db = float(np.percentile(frms, 10))
    active_mask = frms > max(noise_floor_db + 12.0, -45.0)
    if np.sum(active_mask) < 5:
        active_mask = frms > np.percentile(frms, 50)
    active_rms_db = float(np.mean(frms[active_mask]))

    snd = parselmouth.Sound(x, sampling_frequency=sr)
    pitch = snd.to_pitch(time_step=0.01, pitch_floor=65.0, pitch_ceiling=300.0)
    f0_vals = pitch.selected_array["frequency"]
    f0_times = pitch.xs()
    voiced = f0_vals > 0
    f0_v = f0_vals[voiced]

    formant = snd.to_formant_burg(
        time_step=0.01, max_number_of_formants=5, maximum_formant=5000.0
    )
    f_lists = {1: [], 2: [], 3: [], 4: []}
    for t_val, is_v in zip(f0_times, voiced):
        if not is_v:
            continue
        for k in (1, 2, 3, 4):
            fv = formant.get_value_at_time(k, float(t_val))
            if np.isfinite(fv) and fv > 0:
                f_lists[k].append(float(fv))

    # Welch PSD proximity ratio: <250 Hz vs 250-4000 Hz
    freqs, psd = signal.welch(x, fs=sr, nperseg=min(4096, len(x)))
    e_low = np.trapezoid(psd[(freqs >= 40) & (freqs < 250)], freqs[(freqs >= 40) & (freqs < 250)])
    e_mid = np.trapezoid(psd[(freqs >= 250) & (freqs <= 4000)], freqs[(freqs >= 250) & (freqs <= 4000)])
    prox_ratio_db = float(10.0 * np.log10(max(e_low, 1e-18) / max(e_mid, 1e-18)))

    return {
        "duration_s": round(duration, 3),
        "sample_rate": int(sr),
        "peak_dbfs": round(peak_db, 2),
        "active_rms_dbfs": round(active_rms_db, 2),
        "noise_floor_dbfs": round(noise_floor_db, 2),
        "snr_est_db": round(active_rms_db - noise_floor_db, 2),
        "voiced_ratio": round(float(np.mean(voiced)), 3),
        "f0_median_hz": round(float(np.median(f0_v)), 2),
        "f0_mean_hz": round(float(np.mean(f0_v)), 2),
        "f0_p10_hz": round(float(np.percentile(f0_v, 10)), 2),
        "f0_p90_hz": round(float(np.percentile(f0_v, 90)), 2),
        "f0_min_hz": round(float(np.min(f0_v)), 2),
        "f0_max_hz": round(float(np.max(f0_v)), 2),
        "f1_median_hz": round(float(np.median(f_lists[1])), 1),
        "f2_median_hz": round(float(np.median(f_lists[2])), 1),
        "f3_median_hz": round(float(np.median(f_lists[3])), 1),
        "f4_median_hz": round(float(np.median(f_lists[4])), 1),
        "proximity_low_vs_mid_db": round(prox_ratio_db, 2),
    }


def normalize_active_rms(x, sr, target_rms_db=-19.0, peak_limit_db=-1.5):
    x = np.asarray(x, dtype=np.float64)
    frms = frame_rms_db(x, sr)
    nf = float(np.percentile(frms, 10))
    mask = frms > max(nf + 10.0, -48.0)
    if np.sum(mask) < 5:
        mask = frms > np.percentile(frms, 60)
    cur_rms_db = float(np.mean(frms[mask]))
    gain_db = float(np.clip(target_rms_db - cur_rms_db, -12.0, 20.0))
    y = x * (10.0 ** (gain_db / 20.0))
    # Soft tanh ceiling above 0.70*limit so peaks never clip and NO makeup gain is added
    ceiling = 10.0 ** (peak_limit_db / 20.0)
    peak = float(np.max(np.abs(y)))
    if peak > ceiling:
        # Smooth soft-knee compression on rare spikes, then strict peak scale
        knee = 0.75 * ceiling
        abs_y = np.abs(y)
        over = abs_y > knee
        if np.any(over):
            excess = (abs_y[over] - knee) / max(ceiling - knee, 1e-6)
            compressed = knee + (ceiling - knee) * np.tanh(excess * 0.85)
            y[over] = np.sign(y[over]) * compressed
        peak2 = float(np.max(np.abs(y)))
        if peak2 > ceiling:
            y = y * (ceiling / peak2)
    return y.astype(np.float32), round(gain_db, 2)


def clean_audio(x, sr, raw_noise_floor_db):
    # 1. 85 Hz 4th-order Butterworth high-pass
    sos = signal.butter(4, 85.0, btype="highpass", fs=sr, output="sos")
    x_hp = signal.sosfiltfilt(sos, x.astype(np.float64)).astype(np.float32)

    # 2. Find quietest 1.0s segment for stationary noise profile
    win = int(sr * 1.0)
    hop = int(sr * 0.2)
    best_idx, best_e = 0, float("inf")
    for start in range(0, max(1, len(x_hp) - win), hop):
        seg = x_hp[start : start + win]
        e = float(np.mean(seg ** 2))
        if e < best_e:
            best_e = e
            best_idx = start
    noise_clip = x_hp[best_idx : best_idx + win]

    # 3. Moderate stationary spectral denoise (gentle since raw SNR ~29 dB)
    x_dn = nr.reduce_noise(
        y=x_hp, sr=sr, y_noise=noise_clip, stationary=True, prop_decrease=0.58
    ).astype(np.float32)

    # 4. Gentle dynamic cleanup (clamp threshold safely for soft speech)
    dn_frms = frame_rms_db(x_dn, sr)
    dn_noise_db = float(np.percentile(dn_frms, 10))
    gate_thresh = float(np.clip(min(raw_noise_floor_db, dn_noise_db) + 8.0, -50.0, -36.0))
    gate_board = Pedalboard(
        [NoiseGate(threshold_db=gate_thresh, ratio=2.0, attack_ms=6.0, release_ms=160.0)]
    )
    x_gt = gate_board(x_dn[np.newaxis, :], sr)[0]

    # 5. Normalize active speech RMS to -19 dBFS with strict -1.5 dBFS soft ceiling
    x_out, gain_db = normalize_active_rms(x_gt, sr, target_rms_db=-19.0, peak_limit_db=-1.5)
    clean_info = {
        "hp_hz": 85.0,
        "denoise_prop_decrease": 0.58,
        "noise_clip_start_s": round(best_idx / sr, 2),
        "post_denoise_noise_floor_dbfs": round(dn_noise_db, 2),
        "gate_threshold_db": round(gate_thresh, 2),
        "normalize_gain_db": gain_db,
    }
    return x_out, clean_info


def broadcast_post(x, sr, mud_freq=260.0, mud_db=-4.0, pres_freq=3400.0, pres_db=2.2,
                   air_freq=9500.0, air_db=1.8, use_reverb=False):
    plugins = [
        HighpassFilter(cutoff_frequency_hz=118.0),
        PeakFilter(cutoff_frequency_hz=mud_freq, gain_db=mud_db, q=1.1),
        PeakFilter(cutoff_frequency_hz=pres_freq, gain_db=pres_db, q=1.0),
        PeakFilter(cutoff_frequency_hz=6800.0, gain_db=-2.8, q=2.5),
        HighShelfFilter(cutoff_frequency_hz=air_freq, gain_db=air_db),
        Compressor(threshold_db=-20.0, ratio=2.2, attack_ms=14.0, release_ms=130.0),
    ]
    if use_reverb:
        plugins.append(Reverb(room_size=0.07, damping=0.72, wet_level=0.035, dry_level=0.965))
    board = Pedalboard(plugins)
    y = board(x.astype(np.float32)[np.newaxis, :], sr)[0]
    y, _ = normalize_active_rms(y, sr, target_rms_db=-18.5, peak_limit_db=-1.5)
    return y


def smooth_voiced_f0(f0, kernel=3):
    out = f0.copy()
    n = len(f0)
    i = 0
    while i < n:
        if f0[i] <= 0:
            i += 1
            continue
        j = i
        while j < n and f0[j] > 0:
            j += 1
        if j - i >= kernel:
            out[i:j] = signal.medfilt(f0[i:j], kernel_size=kernel)
        i = j
    return out


def warp_spectral_envelope(sp, freqs, alpha, nyquist):
    src_freqs = freqs / alpha
    cutoff = nyquist / alpha
    # Smooth -18 dB/oct rolloff above nyquist/alpha
    roll = np.ones_like(freqs)
    above = freqs > cutoff
    if np.any(above):
        octs = np.log2(np.maximum(freqs[above], cutoff) / cutoff)
        roll[above] = 10.0 ** (-18.0 * octs / 10.0)
    src_clamped = np.minimum(src_freqs, freqs[-1])
    out = np.empty_like(sp)
    for i in range(sp.shape[0]):
        out[i] = np.interp(src_clamped, freqs, sp[i]) * roll
    return np.maximum(out, 1e-16)


def world_convert(x48, sr48, f0_median_in, target_f0, range_factor, alpha_v, alpha_uv):
    # Downsample to 24kHz for fast, clean F0 extraction & synthesis
    x24 = signal.resample_poly(x48.astype(np.float64), 1, 2)
    x24 = np.ascontiguousarray(x24, dtype=np.float64)
    sr24 = sr48 // 2
    fp = 5.0
    f0, t = pw.harvest(x24, sr24, f0_floor=65.0, f0_ceil=190.0, frame_period=fp)
    f0 = smooth_voiced_f0(f0, kernel=5)
    # Suppress octave-doubling glitches relative to speaker's measured median
    f0_clean = f0.copy()
    hi_err = f0_clean > (f0_median_in * 1.65)
    f0_clean[hi_err] = f0_clean[hi_err] * 0.5
    f0 = smooth_voiced_f0(f0_clean, kernel=3)
    sp = pw.cheaptrick(x24, f0, t, sr24)
    ap = pw.d4c(x24, f0, t, sr24)

    voiced = f0 > 0
    f0_new = np.zeros_like(f0)
    f0_med_est = float(np.median(f0[voiced])) if np.any(voiced) else f0_median_in
    f0_new[voiced] = np.clip(
        target_f0 * ((f0[voiced] / f0_med_est) ** range_factor), 150.0, 320.0
    )

    n_bins = sp.shape[1]
    nyq = sr24 / 2.0
    freqs = np.linspace(0.0, nyq, n_bins)

    sp_v = warp_spectral_envelope(sp[voiced], freqs, alpha_v, nyq) if np.any(voiced) else None
    sp_uv = warp_spectral_envelope(sp[~voiced], freqs, alpha_uv, nyq) if np.any(~voiced) else None
    sp_new = np.empty_like(sp)
    if sp_v is not None:
        sp_new[voiced] = sp_v
    if sp_uv is not None:
        sp_new[~voiced] = sp_uv

    # Keep original aperiodicity gently smoothed — avoids grainy hiss on close-mic breathy speech
    ap_new = np.clip(ap, 0.0, 0.96)

    y24 = pw.synthesize(f0_new, sp_new, ap_new, sr24, frame_period=fp)
    y48 = signal.resample_poly(y24, 2, 1).astype(np.float32)
    if len(y48) >= len(x48):
        y48 = y48[: len(x48)]
    else:
        y48 = np.pad(y48, (0, len(x48) - len(y48)))
    return y48
