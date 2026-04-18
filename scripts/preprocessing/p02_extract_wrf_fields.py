import os
import sys
from pathlib import Path
import numpy as np
from netCDF4 import Dataset

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from project_config import PATHS, ensure_dir

# 原始数据
INPUT_DIR = str(PATHS["wrf_raw_input_dir"])

# 提取后存放
OUTPUT_DIR = str(ensure_dir(PATHS["wrf_extracted_dir"]))

FILES_TO_PROCESS = [
    "wrfout_d01_2025-09-17_18:00:00",
    "wrfout_d02_2025-09-17_18:00:00"
]

# 保留变量列表
KEEP_VARS = [
    # 基础坐标与时间
    "Times", "XLAT", "XLONG", "XLAT_U", "XLONG_U", "XLAT_V", "XLONG_V",

    # 静态地形
    "HGT", "MAPFAC_M", "MAPFAC_U", "MAPFAC_V",

    # 地表/2D 气象变量
    "T2", "U10", "V10", "PSFC", "PBLH", "RAINC", "RAINNC",

    # 3D 气象变量
    "P", "PB",  # 气压
    "PH", "PHB",  # 位势高度 (Z)
    "T",  # 位温
    "QVAPOR",  # 水汽
    "U", "V", "W",  # 3D 风场

    # 化学物种
    "o3",

    # IPR 过程分析变量
    "CHEM_O3", "ADVH_O3", "ADVZ_O3", "VMIX_O3", "CONV_O3"
]


def extract_file(filename):
    src_path = os.path.join(INPUT_DIR, filename)
    dst_path = os.path.join(OUTPUT_DIR, filename)

    print(f"正在处理: {filename}")
    print(f"输入: {src_path}")
    print(f"输出: {dst_path}")

    if not os.path.exists(src_path):
        print(f"错误: 找不到输入文件 {src_path}，跳过。")
        return

    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
        print(f"创建输出目录: {OUTPUT_DIR}")

    with Dataset(src_path, 'r') as src, Dataset(dst_path, 'w') as dst:

        # 复制全局属性
        dst.setncatts(src.__dict__)

        # 复制维度
        for name, dimension in src.dimensions.items():
            dst.createDimension(
                name, (len(dimension) if not dimension.isunlimited() else None))

        # 筛选并复制变量
        src_vars = src.variables.keys()
        src_vars_lower = {v.lower(): v for v in src_vars}

        count = 0
        for target_var in KEEP_VARS:
            target_lower = target_var.lower()

            if target_lower in src_vars_lower:
                real_name = src_vars_lower[target_lower]
                x = src.variables[real_name]

                # 获取 _FillValue
                fill_value = getattr(x, "_FillValue", None)

                # 创建变量并开启压缩
                dst_var = dst.createVariable(
                    real_name, x.datatype, x.dimensions,
                    zlib=True, complevel=4,
                    fill_value=fill_value
                )

                # 复制属性和数据
                dst_var.setncatts(x.__dict__)
                dst_var[:] = x[:]

                print(f"  [OK] 保留: {real_name:<10} 维度: {x.shape}")
                count += 1
            else:
                # IPR 变量在 d01 中可能不存在
                if "O3" in target_var.upper() and "_" in target_var:
                    pass
                else:
                    print(f"源文件中未找到: {target_var}")

        print(f"\n完成！共提取 {count} 个变量。")

if __name__ == "__main__":
    for f in FILES_TO_PROCESS:
        extract_file(f)
    print("\n已完成tiqu")
