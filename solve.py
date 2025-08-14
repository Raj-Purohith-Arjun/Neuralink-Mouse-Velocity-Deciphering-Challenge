#!/usr/bin/env python3
"""
Neuralink Mouse Velocity Deciphering Task
Reconstructs ASCII text from mouse displacement data with stroke segmentation.
"""

import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter
import subprocess
import os
import sys

# Stroke segmentation parameters
TARGET_MIN_STROKES = 5
TARGET_MAX_STROKES = 20
MAX_TUNING_ITER = 20
MIN_LOW_SPEED_SAMPLES = 5
PERCENTILE_THRESHOLD = 25

def load_data(csv_path):
    df = pd.read_csv(csv_path)
    return df['velocity_x'].values, df['velocity_y'].values

def integrate_positions(velocity_x, velocity_y):
    x, y = [0.0], [0.0]
    for i in range(len(velocity_x)):
        x.append(x[-1] + velocity_x[i])
        y.append(y[-1] + velocity_y[i])
    return np.array(x), np.array(y)

def normalize_and_orient(x, y, target_size=1000):
    x, y = x - np.min(x), y - np.min(y)
    max_dim = max(np.max(x), np.max(y))
    if max_dim > 0:
        scale = target_size / max_dim
        x, y = x * scale, y * scale
    y = -y + np.max(-y)
    return x, y

def smooth_trajectory(x, y, window_length=7, polyorder=3):
    if len(x) < window_length:
        return x, y
    if window_length % 2 == 0:
        window_length += 1
    try:
        return savgol_filter(x, window_length, polyorder), savgol_filter(y, window_length, polyorder)
    except:
        return x, y

def segment_strokes(x, y, speed_threshold, min_samples=MIN_LOW_SPEED_SAMPLES):
    dx, dy = np.diff(x), np.diff(y)
    speed = np.sqrt(dx**2 + dy**2)
    low_speed = speed < speed_threshold
    strokes, current_stroke, low_count = [], [0], 0

    for i in range(len(speed)):
        if low_speed[i]:
            low_count += 1
        else:
            low_count = 0
        if low_count >= min_samples and len(current_stroke) > 1:
            strokes.append(np.array(current_stroke))
            current_stroke, low_count = [i + 1], 0
        else:
            current_stroke.append(i + 1)

    if current_stroke:
        strokes.append(np.array(current_stroke))
    return [s for s in strokes if len(s) > min_samples] or [np.arange(len(x))]

def adaptive_stroke_segmentation(x, y, target_min=TARGET_MIN_STROKES, target_max=TARGET_MAX_STROKES):
    speed = np.sqrt(np.diff(x)**2 + np.diff(y)**2)
    threshold = np.percentile(speed, PERCENTILE_THRESHOLD)
    for _ in range(MAX_TUNING_ITER):
        strokes = segment_strokes(x, y, threshold)
        if target_min <= len(strokes) <= target_max:
            break
        threshold *= 0.85 if len(strokes) < target_min else 1.15
    return strokes

def create_visualization(x, y, strokes, folder='images', filename='reconstruction.png'):
    os.makedirs(folder, exist_ok=True)
    plt.figure(figsize=(12, 8), dpi=150)
    for i, stroke in enumerate(strokes):
        if len(stroke) > 1:
            plt.scatter(x[stroke], y[stroke], c=np.linspace(0,1,len(stroke)), cmap='viridis', s=10, alpha=0.8)
            plt.plot(x[stroke[0]], y[stroke[0]], 'go', markersize=6)
            plt.plot(x[stroke[-1]], y[stroke[-1]], 'ro', markersize=6)
    plt.plot(x, y, 'k-', alpha=0.3, linewidth=1)
    plt.axis('equal')
    plt.axis('off')
    plt.tight_layout()
    plt.savefig(os.path.join(folder, filename), bbox_inches='tight', pad_inches=0.1)
    plt.close()

def create_stroke_visualization(x, y, strokes, folder='images', filename='strokes.png'):
    os.makedirs(folder, exist_ok=True)
    n = min(len(strokes), 50)
    cols = min(6, n)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(2*cols, 2*rows), dpi=100)
    axes = axes.flatten() if isinstance(axes, np.ndarray) else [axes]

    for i in range(n):
        stroke = strokes[i]
        ax = axes[i]
        if len(stroke) > 1:
            ax.plot(x[stroke], y[stroke], 'b-', linewidth=1)
            ax.plot(x[stroke[0]], y[stroke[0]], 'go', markersize=3)
            ax.plot(x[stroke[-1]], y[stroke[-1]], 'ro', markersize=3)
        ax.set_aspect('equal')
        ax.axis('off')
        ax.set_title(f'S{i+1}', fontsize=8)

    for ax in axes[n:]:
        ax.axis('off')

    plt.tight_layout()
    plt.savefig(os.path.join(folder, filename), bbox_inches='tight', pad_inches=0.1)
    plt.close()

def check_answer(guess):
    try:
        result = subprocess.run(['python', 'check_answer.py', guess], capture_output=True, text=True)
        print(result.stdout.strip())
        return "True" in result.stdout
    except FileNotFoundError:
        print("check_answer.py not found")
        return False

def main():
    parser = argparse.ArgumentParser(description='Reconstruct ASCII text from mouse velocity data')
    parser.add_argument('--input', default='mouse_data.csv', help='Input CSV file path')
    parser.add_argument('--guess', help='Text guess to validate')
    args = parser.parse_args()

    velocity_x, velocity_y = load_data(args.input)
    x, y = integrate_positions(velocity_x, velocity_y)
    x, y = normalize_and_orient(x, y)
    x, y = smooth_trajectory(x, y)
    strokes = adaptive_stroke_segmentation(x, y)
    print(f"Detected {len(strokes)} strokes")

    create_visualization(x, y, strokes)
    create_stroke_visualization(x, y, strokes)
    print("Images saved in 'images/' folder")

    if args.guess:
        correct = check_answer(args.guess)
        print("Correct" if correct else "Incorrect")
    else:
        print("Run `python check_answer.py YOUR_GUESS` to verify.")

if __name__ == "__main__":
    main()
