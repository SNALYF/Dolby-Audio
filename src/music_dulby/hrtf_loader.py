"""
MIT KEMAR HRTF 数据加载器

文件格式（compact 版本）：
  - 单个立体声 .wav，channel 0 = 左耳，channel 1 = 右耳
  - 文件名：H{elev}e{az:03d}a.wav
  - 方位角范围：0–180°（KEMAR 左右对称，>180° 时镜像并交换左右耳）
  - 仰角范围：-40° ~ 90°
"""

import os
import zipfile
import numpy as np
import soundfile as sf
import requests
from pathlib import Path

KEMAR_URL = "https://sound.media.mit.edu/resources/KEMAR/compact.zip"
# 数据存放在项目根目录下的 hrtf/kemar/（editable install 下有效）
KEMAR_DIR = Path(__file__).resolve().parent.parent.parent / "hrtf" / "kemar"

VALID_ELEVATIONS = [-40, -30, -20, -10, 0, 10, 20, 30, 40, 50, 60, 70, 80, 90]


def download_kemar(force=False):
    """下载 MIT KEMAR compact 数据集并解压。"""
    KEMAR_DIR.mkdir(parents=True, exist_ok=True)
    marker = KEMAR_DIR / ".downloaded"

    if marker.exists() and not force:
        return

    zip_path = KEMAR_DIR / "compact.zip"
    print("正在下载 MIT KEMAR HRTF 数据集...")
    resp = requests.get(KEMAR_URL, stream=True, timeout=120)
    resp.raise_for_status()

    with open(zip_path, "wb") as f:
        for chunk in resp.iter_content(chunk_size=65536):
            f.write(chunk)

    print("正在解压...")
    with zipfile.ZipFile(zip_path, "r") as z:
        z.extractall(KEMAR_DIR)

    zip_path.unlink()
    marker.touch()
    print(f"KEMAR 数据已保存至 {KEMAR_DIR}")


def _nearest_elevation(elev_deg: float) -> int:
    return min(VALID_ELEVATIONS, key=lambda e: abs(e - elev_deg))


def _list_azimuths(elev: int) -> list[int]:
    """返回某个仰角下所有可用的方位角（度）。"""
    d = KEMAR_DIR / f"elev{elev}"
    azs = []
    for f in sorted(d.glob(f"H{elev}e*a.wav")):
        az_str = f.stem[len(f"H{elev}e"):-1]  # 去掉前缀 H{elev}e 和末尾 a
        try:
            azs.append(int(az_str))
        except ValueError:
            pass
    return sorted(azs)


def load_hrir(elev_deg: float, az_deg: float) -> tuple[np.ndarray, np.ndarray, int]:
    """
    加载最近邻 HRIR。

    参数：
        elev_deg: 仰角（度），范围 [-40, 90]
        az_deg:   方位角（度），范围 [0, 360)，0=正前方，90=右侧

    返回：
        hrir_l, hrir_r: 左/右耳 HRIR [samples]
        sr: 采样率
    """
    elev = _nearest_elevation(elev_deg)

    # KEMAR 只存 0–180°，>180° 时取镜像并交换左右耳
    az_norm = az_deg % 360
    swap_lr = az_norm > 180
    az_lookup = (360 - az_norm) if swap_lr else az_norm

    # 找最近邻方位角
    available = _list_azimuths(elev)
    if not available:
        raise FileNotFoundError(f"KEMAR 目录 elev{elev} 中找不到任何 .wav 文件，请重新下载数据。")

    az = min(available, key=lambda a: abs(a - az_lookup))
    az_str = f"{az:03d}"

    wav_path = KEMAR_DIR / f"elev{elev}" / f"H{elev}e{az_str}a.wav"
    if not wav_path.exists():
        raise FileNotFoundError(f"找不到 KEMAR 文件: {wav_path}")

    data, sr = sf.read(str(wav_path))  # [128, 2]

    if data.ndim == 1:
        # 极少数单声道文件，两耳相同
        hrir_l = hrir_r = data.astype(np.float32)
    else:
        hrir_l = data[:, 0].astype(np.float32)
        hrir_r = data[:, 1].astype(np.float32)

    if swap_lr:
        hrir_l, hrir_r = hrir_r, hrir_l

    return hrir_l, hrir_r, sr
