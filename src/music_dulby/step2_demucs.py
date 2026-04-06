"""
Step 2: HTDemucs 音源分离 — 将立体声分离为 vocals / drums / bass / other 四个 stems。
"""

import torch
import numpy as np
import soundfile as sf
from pathlib import Path


STEM_NAMES = ["drums", "bass", "other", "vocals"]


def separate_stems(input_path: str, output_dir: str, device: str = "cpu") -> dict[str, tuple[np.ndarray, int]]:
    """
    使用 HTDemucs 分离四个 stems。

    参数：
        input_path: 输入 .wav 路径（经 DAC 重建后的音频）
        output_dir: 输出目录，每个 stem 保存为独立 .wav
        device:     'cpu' 或 'cuda'

    返回：
        dict: stem 名 -> (audio_array [2, samples], sample_rate)
    """
    from demucs.pretrained import get_model
    from demucs.apply import apply_model
    import scipy.signal as sps

    print(f"[Step 2] 加载 HTDemucs 模型 (htdemucs)...")
    model = get_model("htdemucs")
    model.eval()
    model.to(device)

    print(f"[Step 2] 读取音频: {input_path}")
    audio_np, sr = sf.read(input_path, always_2d=True)  # [T, C]
    audio_np = audio_np.T.astype(np.float32)             # [C, T]

    # demucs 要求 44100Hz 立体声
    target_sr = model.samplerate
    if sr != target_sr:
        num_samples = int(audio_np.shape[1] * target_sr / sr)
        audio_np = np.stack([
            sps.resample(audio_np[c], num_samples) for c in range(audio_np.shape[0])
        ]).astype(np.float32)
        sr = target_sr

    wav = torch.from_numpy(audio_np)

    if wav.shape[0] == 1:
        wav = wav.repeat(2, 1)  # mono → stereo
    elif wav.shape[0] > 2:
        wav = wav[:2]

    wav = wav.unsqueeze(0).to(device)  # [1, 2, T]

    print(f"[Step 2] 正在分离（这可能需要几分钟）...")
    with torch.no_grad():
        sources = apply_model(model, wav, device=device, progress=True)
        # sources: [1, 4, 2, T]  顺序同 model.sources

    stems = {}
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for i, stem_name in enumerate(model.sources):
        audio = sources[0, i].cpu().numpy()  # [2, T]
        out_path = out_dir / f"{stem_name}.wav"
        sf.write(str(out_path), audio.T, sr, subtype="PCM_24")
        stems[stem_name] = (audio, sr)
        print(f"[Step 2] {stem_name:8s} → {out_path}")

    return stems
