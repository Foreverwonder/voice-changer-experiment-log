import json
import os
import sys
import time
import numpy as np
import soundfile as sf
import torch
import torchaudio
import librosa
import yaml
import parselmouth

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TQDM_DISABLE"] = "1"

# Bypass dac/__init__.py (which pulls unused audiotools) so dac.nn.quantize loads cleanly
import importlib.util, types
_dac_spec = importlib.util.find_spec("dac")
_dac_root = os.path.dirname(_dac_spec.origin)
_dac_pkg = types.ModuleType("dac")
_dac_pkg.__path__ = [_dac_root]
_dac_nn = types.ModuleType("dac.nn")
_dac_nn.__path__ = [os.path.join(_dac_root, "nn")]
sys.modules["dac"] = _dac_pkg
sys.modules["dac.nn"] = _dac_nn

BASE = r"<CONVERSATION_ROOT>"
SEED_DIR = os.path.join(BASE, "scratch", "seed_vc")
MOD_DIR = os.path.join(SEED_DIR, "local_models")
LAB_DIR = os.path.join(BASE, "scratch", "voice_lab")
DEMO_DIR = os.path.join(BASE, "scratch", "voice_demos")
LOG_PATH = os.path.join(LAB_DIR, "seedvc_metrics.json")

os.chdir(SEED_DIR)
sys.path.insert(0, SEED_DIR)
sys.path.insert(0, LAB_DIR)

from dsp_utils import normalize_active_rms, db
from modules.commons import build_model, load_checkpoint, recursive_munch
from modules.campplus.DTDNN import CAMPPlus
from modules.bigvgan import bigvgan
from modules.audio import mel_spectrogram
from transformers import AutoFeatureExtractor, WhisperModel
import inference as sv


def measure_voiced_f0(x, sr):
    snd = parselmouth.Sound(x.astype(np.float64), sampling_frequency=sr)
    pitch = snd.to_pitch(time_step=0.02, pitch_floor=110.0, pitch_ceiling=450.0)
    f0 = pitch.selected_array["frequency"]
    v = f0[f0 > 0]
    if len(v) == 0:
        return 0.0, 0.0, 0.0
    return (
        round(float(np.median(v)), 2),
        round(float(np.percentile(v, 10)), 2),
        round(float(np.percentile(v, 90)), 2),
    )


def load_local_bundle():
    device = torch.device("cpu")
    dit_cfg = os.path.join(MOD_DIR, "dit", "config.yml")
    dit_ckpt = os.path.join(MOD_DIR, "dit", "model.pth")
    config = yaml.safe_load(open(dit_cfg, "r", encoding="utf-8"))
    model_params = recursive_munch(config["model_params"])
    model_params.dit_type = "DiT"
    model = build_model(model_params, stage="DiT")
    sr = config["preprocess_params"]["sr"]
    model, _, _, _ = load_checkpoint(
        model, None, dit_ckpt, load_only_params=True, ignore_modules=[], is_distributed=False
    )
    for key in model:
        model[key].eval().to(device)
    model.cfm.estimator.setup_caches(max_batch_size=1, max_seq_length=8192)

    campplus_model = CAMPPlus(feat_dim=80, embedding_size=192)
    campplus_path = os.path.join(MOD_DIR, "campplus", "campplus_cn_common.bin")
    campplus_model.load_state_dict(torch.load(campplus_path, map_location="cpu", weights_only=False))
    campplus_model.eval().to(device)

    bigvgan_dir = os.path.join(MOD_DIR, "bigvgan")
    vocoder_fn = bigvgan.BigVGAN.from_pretrained(bigvgan_dir, use_cuda_kernel=False)
    vocoder_fn.remove_weight_norm()
    vocoder_fn = vocoder_fn.eval().to(device)

    whisper_dir = os.path.join(MOD_DIR, "whisper-small")
    whisper_model = WhisperModel.from_pretrained(whisper_dir, torch_dtype=torch.float32).to(device)
    del whisper_model.decoder
    whisper_fe = AutoFeatureExtractor.from_pretrained(whisper_dir)

    def semantic_fn(waves_16k):
        ori_inputs = whisper_fe(
            [waves_16k.squeeze(0).cpu().numpy()],
            return_tensors="pt",
            return_attention_mask=True,
        )
        ori_feat = whisper_model._mask_input_features(
            ori_inputs.input_features, attention_mask=ori_inputs.attention_mask
        ).to(device)
        with torch.no_grad():
            ori_out = whisper_model.encoder(
                ori_feat.to(whisper_model.encoder.dtype),
                head_mask=None,
                output_attentions=False,
                output_hidden_states=False,
                return_dict=True,
            )
        S_ori = ori_out.last_hidden_state.to(torch.float32)
        return S_ori[:, : waves_16k.size(-1) // 320 + 1]

    mel_fn_args = {
        "n_fft": config["preprocess_params"]["spect_params"]["n_fft"],
        "win_size": config["preprocess_params"]["spect_params"]["win_length"],
        "hop_size": config["preprocess_params"]["spect_params"]["hop_length"],
        "num_mels": config["preprocess_params"]["spect_params"]["n_mels"],
        "sampling_rate": sr,
        "fmin": config["preprocess_params"]["spect_params"].get("fmin", 0),
        "fmax": None if config["preprocess_params"]["spect_params"].get("fmax", "None") == "None" else 8000,
        "center": False,
    }
    to_mel = lambda x: mel_spectrogram(x, **mel_fn_args)
    return model, semantic_fn, vocoder_fn, campplus_model, to_mel, mel_fn_args, device


@torch.no_grad()
def convert_one(bundle, source_path, target_path, out_path,
                diffusion_steps=25, length_adjust=1.0, inference_cfg_rate=0.7):
    model, semantic_fn, vocoder_fn, campplus_model, mel_fn, mel_fn_args, device = bundle
    sr = mel_fn_args["sampling_rate"]
    hop_length = 256
    max_context_window = sr // hop_length * 30
    overlap_frame_len = 16
    overlap_wave_len = overlap_frame_len * hop_length

    source_audio = librosa.load(source_path, sr=sr)[0]
    ref_audio = librosa.load(target_path, sr=sr)[0]
    source_t = torch.tensor(source_audio).unsqueeze(0).float().to(device)
    ref_t = torch.tensor(ref_audio[: sr * 25]).unsqueeze(0).float().to(device)

    t_start = time.time()
    waves_16k = torchaudio.functional.resample(source_t, sr, 16000)
    S_alt = semantic_fn(waves_16k)
    ori_16k = torchaudio.functional.resample(ref_t, sr, 16000)
    S_ori = semantic_fn(ori_16k)

    mel = mel_fn(source_t)
    mel2 = mel_fn(ref_t)
    target_lengths = torch.LongTensor([int(mel.size(2) * length_adjust)]).to(mel.device)
    target2_lengths = torch.LongTensor([mel2.size(2)]).to(mel2.device)

    feat2 = torchaudio.compliance.kaldi.fbank(
        ori_16k, num_mel_bins=80, dither=0, sample_frequency=16000
    )
    feat2 = feat2 - feat2.mean(dim=0, keepdim=True)
    style2 = campplus_model(feat2.unsqueeze(0))

    cond, _, _, _, _ = model.length_regulator(S_alt, ylens=target_lengths, n_quantizers=3, f0=None)
    prompt_cond, _, _, _, _ = model.length_regulator(S_ori, ylens=target2_lengths, n_quantizers=3, f0=None)

    max_source_window = max_context_window - mel2.size(2)
    processed_frames = 0
    chunks = []
    prev_chunk = None
    while processed_frames < cond.size(1):
        chunk_cond = cond[:, processed_frames : processed_frames + max_source_window]
        is_last = processed_frames + max_source_window >= cond.size(1)
        cat_cond = torch.cat([prompt_cond, chunk_cond], dim=1)
        vc_target = model.cfm.inference(
            cat_cond,
            torch.LongTensor([cat_cond.size(1)]).to(mel2.device),
            mel2,
            style2,
            None,
            diffusion_steps,
            inference_cfg_rate=inference_cfg_rate,
        )
        vc_target = vc_target[:, :, mel2.size(-1) :]
        vc_wave = vocoder_fn(vc_target.float()).squeeze()[None, :]
        if processed_frames == 0:
            if is_last:
                chunks.append(vc_wave[0].cpu().numpy())
                break
            chunks.append(vc_wave[0, :-overlap_wave_len].cpu().numpy())
            prev_chunk = vc_wave[0, -overlap_wave_len:]
            processed_frames += vc_target.size(2) - overlap_frame_len
        elif is_last:
            chunks.append(sv.crossfade(prev_chunk.cpu().numpy(), vc_wave[0].cpu().numpy(), overlap_wave_len))
            break
        else:
            chunks.append(sv.crossfade(prev_chunk.cpu().numpy(), vc_wave[0, :-overlap_wave_len].cpu().numpy(), overlap_wave_len))
            prev_chunk = vc_wave[0, -overlap_wave_len:]
            processed_frames += vc_target.size(2) - overlap_frame_len

    wav = np.concatenate(chunks).astype(np.float32)
    elapsed = time.time() - t_start
    wav_norm, gain_db = normalize_active_rms(wav, sr, target_rms_db=-18.0, peak_limit_db=-1.5)
    sf.write(out_path, wav_norm, sr, subtype="PCM_16")
    f0_med, f0_10, f0_90 = measure_voiced_f0(wav_norm, sr)
    return {
        "out_path": out_path,
        "sample_rate": int(sr),
        "duration_s": round(len(wav_norm) / sr, 3),
        "infer_time_s": round(elapsed, 2),
        "rtf": round(elapsed / max(len(wav_norm) / sr, 1e-6), 2),
        "finite": bool(np.all(np.isfinite(wav_norm))),
        "peak_dbfs": round(db(np.max(np.abs(wav_norm))), 2),
        "overall_rms_dbfs": round(db(np.sqrt(np.mean(wav_norm ** 2))), 2),
        "normalize_gain_db": gain_db,
        "voiced_f0_median_hz": f0_med,
        "voiced_f0_p10_hz": f0_10,
        "voiced_f0_p90_hz": f0_90,
    }


def main():
    t0 = time.time()
    print("LOADING_LOCAL_MODELS...", flush=True)
    bundle = load_local_bundle()
    load_s = round(time.time() - t0, 2)
    print(f"LOCAL_MODELS_LOADED in {load_s}s", flush=True)

    src = os.path.join(LAB_DIR, "source_18s.wav")
    jobs = [
        ("05_ai_seedvc_wenrou", os.path.join(LAB_DIR, "ref_female_wenrou.wav"), os.path.join(DEMO_DIR, "05_ai_seedvc_wenrou.wav")),
        ("06_ai_seedvc_yujie", os.path.join(LAB_DIR, "ref_female_yujie.wav"), os.path.join(DEMO_DIR, "06_ai_seedvc_yujie.wav")),
    ]
    results = {"model_load_s": load_s, "diffusion_steps": 25, "cfg_rate": 0.7, "demos": {}}
    for name, ref, out in jobs:
        print(f"RUNNING {name}...", flush=True)
        res = convert_one(bundle, src, ref, out, diffusion_steps=25, length_adjust=1.0, inference_cfg_rate=0.7)
        results["demos"][name] = res
        print(f"DONE {name}:", json.dumps(res, ensure_ascii=False), flush=True)

    with open(LOG_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"ALL_DONE total={time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
