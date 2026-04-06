"""
Step 4: HRTF 卷积渲染 — 将每个 stem 渲染为双耳信号并叠加。

流程：
    1. 对每个 stem，根据空间位置查找最近邻 HRTF（MIT KEMAR）
    2. 将 stem 的左右声道混为 mono（保留空间能量）
    3. 与左/右耳 HRIR 做线性卷积
    4. 应用距离增益
    5. 将所有 stem 的双耳信号叠加，归一化，输出最终 binaural .wav
"""

import numpy as np
import scipy.signal as sps
import soundfile as sf
from pathlib import Path

from music_dulby.hrtf_loader import load_hrir, download_kemar
from music_dulby.step3_positions import get_position, distance_gain


def _to_mono(audio: np.ndarray) -> np.ndarray:
    """stereo [2, T] 或 mono [T] → mono [T]。"""
    if audio.ndim == 2:
        return audio.mean(axis=0)
    return audio


def render_stem_binaural(
    audio: np.ndarray,
    stem_name: str,
    hrtf_sr: int,
    audio_sr: int,
) -> np.ndarray:
    """
    将单个 stem 渲染为双耳信号。

    参数：
        audio:     stem 音频 [2, T] 或 [T]
        stem_name: stem 名称（用于查找位置）
        hrtf_sr:   HRTF 采样率
        audio_sr:  音频采样率

    返回：
        binaural [2, T]
    """
    pos = get_position(stem_name)

    # 方位角转为 KEMAR 约定 [0, 360)，KEMAR 0=正前方顺时针
    az_kemar = pos.azimuth % 360

    hrir_l, hrir_r, sr_hrir = load_hrir(pos.elevation, az_kemar)

    # 如果采样率不一致，重采样 HRIR
    if sr_hrir != audio_sr:
        scale = audio_sr / sr_hrir
        n_new = int(len(hrir_l) * scale)
        hrir_l = sps.resample(hrir_l, n_new)
        hrir_r = sps.resample(hrir_r, n_new)

    mono = _to_mono(audio).astype(np.float64)

    # 线性卷积
    out_l = sps.fftconvolve(mono, hrir_l.astype(np.float64))
    out_r = sps.fftconvolve(mono, hrir_r.astype(np.float64))

    # 对齐长度（取较短的）
    min_len = min(len(out_l), len(out_r))
    out_l = out_l[:min_len]
    out_r = out_r[:min_len]

    # 距离增益
    gain = distance_gain(pos.distance)
    out_l *= gain
    out_r *= gain

    return np.stack([out_l, out_r], axis=0)  # [2, T]


def render_binaural(
    stems: dict[str, tuple[np.ndarray, int]],
    output_path: str,
) -> None:
    """
    将所有 stems 渲染并叠加为最终双耳音频。

    参数：
        stems:       {stem_name: (audio [2,T], sample_rate)}
        output_path: 输出 .wav 路径
    """
    print("[Step 4] 确认 KEMAR HRTF 数据...")
    download_kemar()

    binaural_mix = None
    audio_sr = None

    for stem_name, (audio, sr) in stems.items():
        print(f"[Step 4] 渲染 {stem_name}...")
        audio_sr = sr
        binaural = render_stem_binaural(audio, stem_name, sr, sr)  # hrtf_sr 在内部自适应

        if binaural_mix is None:
            binaural_mix = binaural
        else:
            # 对齐长度再叠加
            t = max(binaural_mix.shape[1], binaural.shape[1])
            mixed = np.zeros((2, t), dtype=np.float64)
            mixed[:, :binaural_mix.shape[1]] += binaural_mix
            mixed[:, :binaural.shape[1]]      += binaural
            binaural_mix = mixed

    if binaural_mix is None:
        raise ValueError("没有可渲染的 stem")

    # 归一化防止削波
    peak = np.abs(binaural_mix).max()
    if peak > 0:
        binaural_mix /= peak
    binaural_mix *= 0.95  # 留 -0.4 dB 余量

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    sf.write(output_path, binaural_mix.T, audio_sr, subtype="PCM_24")
    print(f"[Step 4] 双耳音频已保存: {output_path}")
    print(f"         时长: {binaural_mix.shape[1] / audio_sr:.2f}s  采样率: {audio_sr}Hz")
