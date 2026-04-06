"""
Step 1: DAC 编码 — 使用 Descript Audio Codec 将输入音频编码为离散 tokens，再解码回音频。

作用：通过神经音频 codec 对原始波形进行压缩表示，
      保留音频语义结构的同时降低维度，为后续分离提供更干净的输入。
"""

import torch
import numpy as np
import soundfile as sf
from pathlib import Path


def encode_decode(input_path: str, output_path: str, device: str = "cpu") -> np.ndarray:
    """
    使用 DAC 对输入音频进行 encode → decode（量化重建）。

    参数：
        input_path:  输入 .wav 路径
        output_path: 输出重建 .wav 路径
        device:      'cpu' 或 'cuda'

    返回：
        重建后的音频 numpy array，shape [channels, samples]
    """
    import dac
    from audiotools import AudioSignal

    print(f"[Step 1] 加载 DAC 模型...")
    model_path = dac.utils.download(model_type="44khz")
    model = dac.DAC.load(model_path).to(device)
    model.eval()

    print(f"[Step 1] 读取输入音频: {input_path}")
    signal = AudioSignal(input_path)
    original_sr = signal.sample_rate

    # DAC 要求 44.1kHz
    signal.resample(44100)
    signal = signal.to(device)

    print(f"[Step 1] 编码为离散 tokens...")
    with torch.no_grad():
        x = model.preprocess(signal.audio_data, signal.sample_rate)
        z, codes, latents, _, _ = model.encode(x)
        print(f"         codes shape: {codes.shape}  (codebooks × frames)")

        print(f"[Step 1] 解码重建音频...")
        y = model.decode(z)

    # 转为 numpy [channels, samples]
    audio = y.squeeze(0).cpu().numpy()  # [C, T]

    # 还原采样率
    if original_sr != 44100:
        import scipy.signal as sps
        num_samples = int(audio.shape[1] * original_sr / 44100)
        audio = np.stack([
            sps.resample(audio[c], num_samples) for c in range(audio.shape[0])
        ])

    # 写出
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    sf.write(output_path, audio.T, original_sr, subtype="PCM_24")
    print(f"[Step 1] 重建音频已保存: {output_path}")

    return audio, original_sr
