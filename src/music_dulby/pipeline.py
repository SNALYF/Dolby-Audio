"""
立体声 → 空间双耳音频 Pipeline

用法：
    uv run music-dulby input.wav [--output output_binaural.wav] [--device cpu]
    uv run music-dulby input.wav --skip-dac   # 跳过 DAC 步骤直接用原始音频

四步流程：
    1. DAC 编码/解码（神经 codec 量化重建）
    2. HTDemucs 分离 vocals / drums / bass / other
    3. 固定规则分配 3D 空间位置
    4. HRTF 卷积渲染为双耳信号输出
"""

import argparse
import sys
from pathlib import Path


def parse_args():
    p = argparse.ArgumentParser(description="Stereo → Binaural Audio Pipeline")
    p.add_argument("input", help="输入立体声 .wav 文件路径")
    p.add_argument("--output", default=None, help="输出双耳 .wav 路径（默认：input_binaural.wav）")
    p.add_argument("--workdir", default="./work", help="中间文件目录（默认：./work）")
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda"], help="推理设备")
    p.add_argument("--skip-dac", action="store_true", help="跳过 DAC 步骤，直接用原始音频")
    return p.parse_args()


def main():
    args = parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        print(f"错误：找不到输入文件 {input_path}", file=sys.stderr)
        sys.exit(1)

    workdir = Path(args.workdir)
    workdir.mkdir(parents=True, exist_ok=True)

    output_path = args.output or str(input_path.with_stem(input_path.stem + "_binaural"))

    # 自动回退：CPU-only torch 无法使用 cuda
    import torch
    if args.device == "cuda" and not torch.cuda.is_available():
        print("警告：CUDA 不可用（当前 torch 为 CPU-only 版本），已自动切换到 cpu。")
        args.device = "cpu"

    print("=" * 60)
    print("  立体声 → 空间双耳音频 Pipeline")
    print("=" * 60)
    print(f"  输入:   {input_path}")
    print(f"  输出:   {output_path}")
    print(f"  设备:   {args.device}")
    print(f"  DAC:    {'跳过' if args.skip_dac else '启用'}")
    print("=" * 60)

    # ── Step 1: DAC ──────────────────────────────────────────────
    if args.skip_dac:
        dac_output = str(input_path)
        print("\n[Step 1] 已跳过 DAC，使用原始音频。")
    else:
        dac_output = str(workdir / "dac_reconstructed.wav")
        from music_dulby.step1_dac import encode_decode
        encode_decode(str(input_path), dac_output, device=args.device)

    # ── Step 2: HTDemucs 分离 ─────────────────────────────────────
    stems_dir = str(workdir / "stems")
    from music_dulby.step2_demucs import separate_stems
    stems = separate_stems(dac_output, stems_dir, device=args.device)

    # ── Step 3: 空间位置（打印信息，实际在 step4 使用）─────────────
    from music_dulby.step3_positions import print_positions
    print_positions()

    # ── Step 4: HRTF 卷积渲染 ─────────────────────────────────────
    from music_dulby.step4_hrtf import render_binaural
    render_binaural(stems, output_path)

    print("\n" + "=" * 60)
    print(f"  完成！双耳音频：{output_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
