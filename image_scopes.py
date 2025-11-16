#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
对单张图片做颜色分析：
- RGB + Luma 直方图
- Luma 波形图
- RGB Parade 波形图
- Rec.709 YCbCr 矢量示波器
- 打印整体颜色倾向（亮度、饱和度、冷暖）

依赖:
    pip install numpy pillow matplotlib
"""

from pathlib import Path

import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

# 防止弹出 GUI 窗口
plt.switch_backend("Agg")

# ===== 在这里设置输入图片路径 =====
# 可以写成 "xxx.jpg" 或者 "images/xxx.png"
IMAGE_PATH = "./output/fingerprint.png"

# 输出文件夹：当前目录下的 output_scopes
OUTPUT_DIR = Path("output_scopes")


# === 基础工具 ===

def load_image(path: Path) -> np.ndarray:
    """读取图片，返回 float32 的 RGB 数组，范围 [0,1]，形状 (H, W, 3)。"""
    img = Image.open(path).convert("RGB")
    arr = np.asarray(img).astype(np.float32) / 255.0
    return arr


def rgb_to_y(img: np.ndarray) -> np.ndarray:
    """RGB -> Rec.709 Luma Y'（0~1）。"""
    r = img[..., 0]
    g = img[..., 1]
    b = img[..., 2]
    y = 0.2126 * r + 0.7152 * g + 0.0722 * b
    return y


def rgb_to_ycbcr_bt709(img: np.ndarray):
    """RGB -> Y, Cb, Cr（Rec.709 近似），各通道大致在 [-0.5, 0.5] 范围内。"""
    r = img[..., 0]
    g = img[..., 1]
    b = img[..., 2]

    y = 0.2126 * r + 0.7152 * g + 0.0722 * b
    cb = -0.1146 * r - 0.3854 * g + 0.5 * b
    cr = 0.5 * r - 0.4542 * g - 0.0458 * b
    return y, cb, cr


# === 直方图 ===

def save_histograms(img: np.ndarray, out_dir: Path):
    """保存 RGB 和 Luma 直方图到 out_dir/histogram.png。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    y = rgb_to_y(img)
    pixels = img.reshape(-1, 3)
    y_flat = y.flatten()

    plt.figure(figsize=(8, 6))
    # RGB 直方图
    plt.subplot(2, 1, 1)
    plt.title("RGB Histograms")
    plt.hist(pixels[:, 0], bins=256, range=(0, 1), histtype="step", label="R")
    plt.hist(pixels[:, 1], bins=256, range=(0, 1), histtype="step", label="G")
    plt.hist(pixels[:, 2], bins=256, range=(0, 1), histtype="step", label="B")
    plt.legend(loc="upper right")
    plt.xlabel("Value (0–1)")
    plt.ylabel("Count")

    # Luma 直方图
    plt.subplot(2, 1, 2)
    plt.title("Luma (Y') Histogram - Rec.709")
    plt.hist(y_flat, bins=256, range=(0, 1), histtype="stepfilled", alpha=0.7)
    plt.xlabel("Y'")
    plt.ylabel("Count")

    plt.tight_layout()
    out_path = out_dir / "histogram.png"
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"[+] 已保存直方图: {out_path}")


# === 波形图 ===

def save_waveform_luma(img: np.ndarray, out_dir: Path, height: int = 512):
    """
    保存 Luma 波形图: out_dir/waveform_luma.png
    横轴 = 图像 X 方向，纵轴 = 亮度（0 底部, 1 顶部）。
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    h, w, _ = img.shape
    y = rgb_to_y(img)  # (H, W)

    # 为避免像素太多，适当在 X 方向抽样
    max_width = 1024
    if w > max_width:
        step = w // max_width
        y = y[:, ::step]
        w = y.shape[1]

    wave_h = height
    wave = np.zeros((wave_h, w), dtype=np.float32)

    ys = (y * (wave_h - 1)).astype(np.int32)
    xs = np.arange(w, dtype=np.int32)[None, :].repeat(ys.shape[0], axis=0)

    ys_flat = ys.flatten()
    xs_flat = xs.flatten()

    np.add.at(wave, (wave_h - 1 - ys_flat, xs_flat), 1.0)

    wave = np.log1p(wave)
    wave /= wave.max() + 1e-6

    plt.figure(figsize=(10, 4))
    plt.imshow(wave, cmap="gray", origin="lower", aspect="auto")
    plt.title("Luma Waveform (Rec.709)")
    plt.xlabel("Image X")
    plt.ylabel("Luma Y'")
    plt.tight_layout()
    out_path = out_dir / "waveform_luma.png"
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"[+] 已保存 Luma 波形图: {out_path}")


def save_waveform_rgb(img: np.ndarray, out_dir: Path, height: int = 512):
    """
    保存 RGB Parade 波形图: out_dir/waveform_rgb.png
    将图像拆成 R/G/B 三段并列显示。
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    h, w, _ = img.shape

    max_width = 1024
    if w > max_width:
        step = w // max_width
        img_small = img[:, ::step, :]
        w = img_small.shape[1]
    else:
        img_small = img

    wave_h = height
    parade_w = w * 3
    wave = np.zeros((wave_h, parade_w), dtype=np.float32)

    channels = [img_small[..., i] for i in range(3)]
    for idx, ch in enumerate(channels):
        ys = (ch * (wave_h - 1)).astype(np.int32)
        xs = np.arange(w, dtype=np.int32)[None, :].repeat(ys.shape[0], axis=0)
        ys_flat = ys.flatten()
        xs_flat = xs.flatten() + idx * w
        np.add.at(wave, (wave_h - 1 - ys_flat, xs_flat), 1.0)

    wave = np.log1p(wave)
    wave /= wave.max() + 1e-6

    plt.figure(figsize=(12, 4))
    plt.imshow(wave, cmap="gray", origin="lower", aspect="auto")
    plt.title("RGB Parade Waveform")
    plt.xlabel("R | G | B")
    plt.ylabel("Signal Level")
    plt.tight_layout()
    out_path = out_dir / "waveform_rgb.png"
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"[+] 已保存 RGB 波形图: {out_path}")


# === 矢量示波器 ===

def save_vectorscope(img: np.ndarray, out_dir: Path, bins: int = 512):
    """
    保存 Rec.709 风格的 YCbCr 矢量示波器: out_dir/vectorscope.png
    横轴 = Cr，纵轴 = Cb。
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    _, cb, cr = rgb_to_ycbcr_bt709(img)

    cb_flat = cb.flatten()
    cr_flat = cr.flatten()

    max_samples = 300_000
    if cb_flat.size > max_samples:
        idx = np.random.choice(cb_flat.size, size=max_samples, replace=False)
        cb_flat = cb_flat[idx]
        cr_flat = cr_flat[idx]

    hist2d, xedges, yedges = np.histogram2d(
        cr_flat, cb_flat,
        bins=bins,
        range=[[-0.5, 0.5], [-0.5, 0.5]]
    )

    hist2d = np.log1p(hist2d)
    hist2d /= hist2d.max() + 1e-6

    plt.figure(figsize=(6, 6))
    plt.imshow(
        hist2d.T,
        extent=[-0.5, 0.5, -0.5, 0.5],
        origin="lower",
        cmap="gray",
        aspect="equal"
    )
    plt.title("Vectorscope (Cb vs Cr, BT.709)")
    plt.xlabel("Cr (R-Y)")
    plt.ylabel("Cb (B-Y)")

    circle = plt.Circle((0, 0), 0.5, edgecolor="white", facecolor="none", linewidth=0.5)
    plt.gca().add_patch(circle)

    plt.tight_layout()
    out_path = out_dir / "vectorscope.png"
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"[+] 已保存矢量示波器图: {out_path}")


# === 颜色倾向分析 ===

def analyze_color_tendencies(img: np.ndarray):
    """返回整体颜色统计与倾向。"""
    y = rgb_to_y(img)
    avg_y = float(y.mean())

    mean_rgb = img.mean(axis=(0, 1))
    mean_r, mean_g, mean_b = [float(x) for x in mean_rgb]

    r = img[..., 0]
    g = img[..., 1]
    b = img[..., 2]
    sat_proxy = np.sqrt(((r - y) ** 2 + (g - y) ** 2 + (b - y) ** 2) / 3.0)
    avg_sat = float(sat_proxy.mean())

    warm_cool_index = float((r - b).mean())

    if warm_cool_index > 0.03:
        temp_desc = "整体偏暖（偏红/偏黄）"
    elif warm_cool_index < -0.03:
        temp_desc = "整体偏冷（偏蓝/偏青）"
    else:
        temp_desc = "整体色温较中性"

    if avg_sat > 0.15:
        sat_desc = "颜色较鲜艳（饱和度偏高）"
    elif avg_sat < 0.07:
        sat_desc = "颜色较素雅（偏灰、低饱和）"
    else:
        sat_desc = "饱和度中等"

    if avg_y > 0.65:
        bright_desc = "整体偏亮"
    elif avg_y < 0.35:
        bright_desc = "整体偏暗"
    else:
        bright_desc = "整体亮度中等"

    return {
        "avg_y": avg_y,
        "mean_r": mean_r,
        "mean_g": mean_g,
        "mean_b": mean_b,
        "avg_sat": avg_sat,
        "warm_cool_index": warm_cool_index,
        "temp_desc": temp_desc,
        "sat_desc": sat_desc,
        "bright_desc": bright_desc,
    }


def print_color_report(stats: dict, image_path: Path):
    """在终端打印人类可读的颜色分析报告。"""
    print("\n========== 颜色分析报告 ==========")
    print(f"图像文件: {image_path}")
    print("-----------------------------------")
    print(f"平均亮度 Y': {stats['avg_y']:.3f}  (0=全黑, 1=全白)")
    print(
        f"平均 RGB: R={stats['mean_r']:.3f}, G={stats['mean_g']:.3f}, "
        f"B={stats['mean_b']:.3f}"
    )
    print(f"饱和度指标(0~≈0.5): {stats['avg_sat']:.3f}")
    print(f"冷暖指标 R-B: {stats['warm_cool_index']:.3f}")
    print("-----------------------------------")
    print(f"- 亮度判断: {stats['bright_desc']}")
    print(f"- 色温判断: {stats['temp_desc']}")
    print(f"- 饱和判断: {stats['sat_desc']}")
    print("===================================\n")


# === 主流程（不再使用命令行参数） ===

def main():
    image_path = Path(IMAGE_PATH)

    if not image_path.exists():
        raise FileNotFoundError(f"找不到图片文件: {image_path.resolve()}")

    print(f"[+] 正在分析图像: {image_path}")
    img = load_image(image_path)

    save_histograms(img, OUTPUT_DIR)
    save_waveform_luma(img, OUTPUT_DIR)
    save_waveform_rgb(img, OUTPUT_DIR)
    save_vectorscope(img, OUTPUT_DIR)

    stats = analyze_color_tendencies(img)
    print_color_report(stats, image_path)


if __name__ == "__main__":
    main()