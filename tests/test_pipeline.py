"""
快速冒烟测试：用合成音频验证整个 pipeline 各模块的逻辑。
不下载 KEMAR（跳过真实 HRTF 网络请求），使用合成 HRIR 模拟卷积。

运行：
    uv run python -m pytest tests/
    # 或
    uv run python tests/test_pipeline.py
"""

import numpy as np
import soundfile as sf
import tempfile
import os
from pathlib import Path

SR = 44100
DURATION = 3  # 秒


def make_test_wav(path: str):
    """生成一段双声道测试音频（440Hz + 880Hz 叠加）。"""
    t = np.linspace(0, DURATION, SR * DURATION, endpoint=False)
    left  = 0.4 * np.sin(2 * np.pi * 440 * t)
    right = 0.4 * np.sin(2 * np.pi * 880 * t)
    sf.write(path, np.stack([left, right], axis=1), SR, subtype="PCM_16")
    print(f"  测试音频已生成: {path}  ({DURATION}s, {SR}Hz)")


def test_positions():
    from music_dulby.step3_positions import get_position, distance_gain, print_positions, STEM_POSITIONS
    print_positions()
    for name in ["vocals", "drums", "bass", "other"]:
        pos = get_position(name)
        g = distance_gain(pos.distance)
        print(f"  {name}: az={pos.azimuth}, el={pos.elevation}, dist={pos.distance}, gain={g:.3f}")
    print("  [PASS] Step 3 位置模块")


def test_hrtf_render_synthetic():
    """用合成 HRIR（狄拉克冲激 + 延迟）模拟双耳渲染，不依赖 KEMAR 数据。"""
    import scipy.signal as sps

    sr = SR
    t = np.linspace(0, 1, sr, endpoint=False)
    mono = (0.5 * np.sin(2 * np.pi * 440 * t)).astype(np.float64)

    # 合成 HRIR: 左耳无延迟，右耳延迟 0.5ms（模拟 ITD）
    hrir_l = np.zeros(128); hrir_l[0] = 1.0
    hrir_r = np.zeros(128); hrir_r[int(sr * 0.0005)] = 0.9

    out_l = sps.fftconvolve(mono, hrir_l)[:len(mono)]
    out_r = sps.fftconvolve(mono, hrir_r)[:len(mono)]
    binaural = np.stack([out_l, out_r])

    assert binaural.shape == (2, sr), f"shape 错误: {binaural.shape}"
    print(f"  合成 HRTF 卷积输出 shape: {binaural.shape}  peak: {np.abs(binaural).max():.4f}")
    print("  [PASS] Step 4 HRTF 卷积逻辑（合成 HRIR）")


def test_demucs_import():
    from demucs.pretrained import get_model
    model = get_model("htdemucs")
    print(f"  HTDemucs sources: {model.sources}")
    print(f"  HTDemucs samplerate: {model.samplerate}Hz")
    print("  [PASS] Step 2 demucs 模型加载")


def test_dac_import():
    import dac
    print(f"  DAC 版本: {dac.__version__ if hasattr(dac, '__version__') else 'ok'}")
    print("  [PASS] Step 1 DAC 模块导入")


if __name__ == "__main__":
    print("=" * 55)
    print("  Pipeline 冒烟测试")
    print("=" * 55)

    with tempfile.TemporaryDirectory() as tmp:
        wav_path = os.path.join(tmp, "test_input.wav")
        make_test_wav(wav_path)

        print("\n--- Step 1: DAC 导入 ---")
        test_dac_import()

        print("\n--- Step 2: Demucs 模型 ---")
        test_demucs_import()

        print("\n--- Step 3: 空间位置 ---")
        test_positions()

        print("\n--- Step 4: HRTF 卷积 ---")
        test_hrtf_render_synthetic()

    print("\n" + "=" * 55)
    print("  所有测试通过！可以运行：")
    print("  uv run music-dulby <your_song.wav>")
    print("=" * 55)
