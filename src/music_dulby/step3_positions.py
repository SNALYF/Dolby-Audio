"""
Step 3: 固定规则空间位置分配

为每个 stem 分配固定的 3D 空间位置：
    - azimuth   方位角（度）：0=正前方，90=右，180/−180=正后方，−90=左
    - elevation 仰角（度）：0=水平，正值=上方，负值=下方
    - distance  距离（米）：影响音量衰减

设计意图：
    vocals  → 正前方、略高（主唱聚焦）
    drums   → 后方偏宽（环绕感）
    bass    → 正前方偏低（低频重心）
    other   → 左前方偏高（伴奏空间感）
"""

from dataclasses import dataclass

@dataclass
class SpatialPosition:
    azimuth:   float   # 度，[−180, 180]
    elevation: float   # 度，[−40, 90]（受 KEMAR 数据范围限制）
    distance:  float   # 米，> 0


# 固定位置表
STEM_POSITIONS: dict[str, SpatialPosition] = {
    "vocals": SpatialPosition(azimuth=0,    elevation=10,  distance=1.5),
    "drums":  SpatialPosition(azimuth=180,  elevation=0,   distance=2.0),
    "bass":   SpatialPosition(azimuth=0,    elevation=-10, distance=1.8),
    "other":  SpatialPosition(azimuth=-30,  elevation=20,  distance=2.5),
}


def get_position(stem_name: str) -> SpatialPosition:
    """返回给定 stem 的空间位置（不存在则使用正前方默认值）。"""
    return STEM_POSITIONS.get(stem_name, SpatialPosition(0, 0, 2.0))


def distance_gain(distance: float) -> float:
    """基于距离的简单 1/r 增益衰减（归一化到 1m = 1.0）。"""
    return 1.0 / max(distance, 0.1)


def print_positions():
    print("\n[Step 3] Stem 空间位置分配：")
    print(f"  {'Stem':8s}  {'Azimuth':>10s}  {'Elevation':>10s}  {'Distance':>10s}")
    print("  " + "-" * 46)
    for name, pos in STEM_POSITIONS.items():
        print(f"  {name:8s}  {pos.azimuth:>9.1f}°  {pos.elevation:>9.1f}°  {pos.distance:>9.1f}m")
    print()
