# Music Dulby

将普通立体声音乐转换为沉浸式双耳音频（Binaural Audio）的处理流水线。

[English Documentation](README.md)

## 概述

Music Dulby 通过以下四个步骤，将二维立体声音频转换为具有空间感的三维双耳音频：

1. **DAC 编解码**（Descript Audio Codec）— 神经编解码器压缩与重建
2. **音源分离**（HTDemucs）— 将音乐拆分为人声、鼓、贝斯、其他四轨
3. **空间定位** — 为每条音轨分配固定的三维空间坐标
4. **HRTF 双耳渲染** — 使用 MIT KEMAR 数据集进行头部相关传递函数卷积

## 流水线示意

```
输入立体声音频
    ↓
[Step 1] DAC 编解码（语义压缩）
    ↓
[Step 2] HTDemucs 音源分离 → vocals / drums / bass / other
    ↓
[Step 3] 空间定位
    人声:  方位角   0°，仰角 +10°，距离 1.5m（正前方，略高）
    鼓:    方位角 180°，仰角   0°，距离 2.0m（正后方）
    贝斯:  方位角   0°，仰角 -10°，距离 1.8m（正前方，略低）
    其他:  方位角 -30°，仰角 +20°，距离 2.5m（左前方，较高）
    ↓
[Step 4] HRTF 双耳渲染（MIT KEMAR）
    ↓
输出双耳音频
```

## 环境要求

- Python ≥ 3.10
- [uv](https://github.com/astral-sh/uv) 包管理器

## 安装

```bash
uv sync
```

首次运行时，HRTF 渲染步骤会自动下载 MIT KEMAR 数据集（约 3MB），保存至 `hrtf/kemar/` 目录。

## 使用方法

```bash
uv run music-dulby <输入文件.wav> [选项]
```

### 参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `input` | — | 输入立体声 `.wav` 文件路径（必填） |
| `--output` | `<input>_binaural.wav` | 输出双耳音频路径 |
| `--workdir` | `./work` | 中间文件存储目录 |
| `--device` | `cpu` | 计算设备：`cpu` 或 `cuda` |
| `--skip-dac` | — | 跳过 DAC 步骤，直接使用原始音频 |

### 示例

```bash
# 基本用法（CPU）
uv run music-dulby song.wav

# 指定输出路径，使用 GPU
uv run music-dulby song.wav --output song_spatial.wav --device cuda

# 跳过 DAC 步骤（速度更快）
uv run music-dulby song.wav --skip-dac
```

## 运行测试

```bash
uv run python -m pytest tests/
```

测试使用合成音频（不需要下载 KEMAR 数据集），验证各步骤模块的基本功能。

## 项目结构

```
Music Dulby/
├── src/
│   └── music_dulby/
│       ├── __init__.py
│       ├── pipeline.py        # 流水线编排与 CLI 入口
│       ├── step1_dac.py       # DAC 编解码
│       ├── step2_demucs.py    # HTDemucs 音源分离
│       ├── step3_positions.py # 空间坐标定义
│       ├── step4_hrtf.py      # HRTF 双耳渲染
│       └── hrtf_loader.py     # MIT KEMAR 数据集加载器
├── tests/
│   └── test_pipeline.py       # 烟雾测试套件
├── .gitignore
├── pyproject.toml             # 项目配置、依赖与脚本入口
├── uv.lock                    # 依赖锁定文件
├── README.md
└── README.zh.md
```

> **运行时目录**（不纳入版本控制）：
> - `hrtf/kemar/` — KEMAR HRTF 数据，首次运行时自动下载
> - `work/` — 流水线运行时生成的中间文件

## 主要依赖

| 库 | 用途 |
|----|------|
| `torch` / `torchaudio` | 深度学习框架与音频处理 |
| `demucs` | HTDemucs 音源分离模型 |
| `descript-audio-codec` | 神经音频编解码器（DAC） |
| `scipy` | FFT 卷积（HRTF 渲染） |
| `soundfile` | WAV 文件读写 |
| `numpy` | 数值计算 |

## 技术细节

- **HRTF 数据**：MIT KEMAR 人体测量模型，仰角范围 -40°～90°，方位角 5° 精度
- **方位角镜像**：KEMAR 仅包含 0°～180° 数据；>180° 角度通过左右声道互换实现镜像
- **最近邻插值**：仰角与方位角均采用最近邻查找
- **距离衰减**：简单 1/r 模型，以 1m 处为参考增益 1.0
- **防削波**：输出前进行峰值归一化，保留 0.95 安全余量
