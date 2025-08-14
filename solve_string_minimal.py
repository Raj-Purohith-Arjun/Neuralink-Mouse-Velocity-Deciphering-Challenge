#!/usr/bin/env python3
"""
Minimal Neuralink Mouse Velocity Deciphering Task
Deciphers ASCII text from mouse displacement data and saves basic visualizations.
"""

import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import subprocess
import os
import sys

def load_data(csv_path):
    df = pd.read_csv(csv_path)
    return df['velocity_x'].values, df['velocity_y'].values

def integrate_positions(velocity_x, velocity_y):
    x = np.cumsum(np.insert(velocity_x, 0, 0.0))
    y = np.cumsum(np.insert(velocity_y, 0, 0.0))
    return x, y

def normalize_positions(x, y):
    x = x - np.min(x)
    y = y - np.min(y)
    return x, y

def save_basic_visualization(x, y, folder='images', filename='reconstruction.png'):
    os.makedirs(folder, exist_ok=True)
    plt.figure(figsize=(10, 6), dpi=150)
    plt.plot(x, y, 'k-', linewidth=1)
    plt.axis('equal')
    plt.axis('off')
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
    parser = argparse.ArgumentParser(description='Minimal ASCII text reconstruction from mouse data')
    parser.add_argument('--input', default='mouse_data.csv', help='Input CSV file path')
    parser.add_argument('--guess', help='Text guess to validate')
    args = parser.parse_args()

    try:
        velocity_x, velocity_y = load_data(args.input)
        print(f"Loaded {len(velocity_x)} data points")
        x, y = integrate_positions(velocity_x, velocity_y)
        x, y = normalize_positions(x, y)

        save_basic_visualization(x, y)
        print("Image saved in 'images/' folder")

        if args.guess:
            correct = check_answer(args.guess)
            print("Correct" if correct else "Incorrect")
        else:
            print("Run `python check_answer.py YOUR_GUESS` to verify.")
    except Exception as e:
        print(f"Error processing data: {e}", file=sys.stderr)
        sys.exit(1)

if __name__ == "__main__":
    main()
