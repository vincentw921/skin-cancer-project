import re
import matplotlib.pyplot as plt

import numpy as np
from scipy.interpolate import make_interp_spline

def parse_log_file(path):
    """
    Parse all lines matching: [epoch <int>] done: loss <float>
    Returns two lists: epochs, losses
    """
    pattern = re.compile(r"\[epoch\s+(\d+)\]\s+done:\s+loss\s+([0-9.]+)")

    epochs = []
    losses = []

    with open(path, "r") as f:
        for line in f:
            match = pattern.search(line)
            if match:
                epoch = int(match.group(1))
                loss = float(match.group(2))
                epochs.append(epoch)
                losses.append(loss)

    return epochs, losses


def plot_losses(epochs, losses):
    x = np.array(epochs)
    y = np.array(losses)

    # Interpolate for smooth curve
    x_smooth = np.linspace(x.min(), x.max(), 300)
    spline = make_interp_spline(x, y, k=3)
    y_smooth = spline(x_smooth)

    plt.figure(figsize=(8, 5))
    plt.plot(x_smooth, y_smooth, linewidth=2)
    plt.title("Training Loss Across Epochs (Smooth)")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("log_graph.jpg")

log_file = "unet_diffusion_log.txt"   # change if needed

epochs, losses = parse_log_file(log_file)

if not epochs:
    print("No valid lines found in log file.")
else:
    plot_losses(epochs, losses)
