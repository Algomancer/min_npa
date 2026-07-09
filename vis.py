
"""Visualization utilities: panels, scatters, loss curves, videos, montages."""

import csv
import subprocess

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import PIL.Image
import PIL.ImageDraw
import torch


def to_uint8(img):
    # (H, W, 3) or (H, W) float in [0, 1] -> uint8
    if torch.is_tensor(img):
        img = img.detach().float().clamp(0.0, 1.0).cpu().numpy()
    else:
        img = np.clip(img, 0.0, 1.0)
    return (img * 255).astype(np.uint8)


def save_image(img, path):
    PIL.Image.fromarray(to_uint8(img)).save(path)


def preview_panel(target_color, target_density, gen_color, gen_density, path):
    # 2x2 [target | generated] panel: color (3, H, W) top, density (1, H, W) below.
    peak = max(target_density.max().item(), gen_density.max().item(), 1e-8)
    top = torch.cat([target_color, gen_color], dim=-1)
    bottom = (torch.cat([target_density, gen_density], dim=-1) / peak).expand(3, -1, -1)
    save_image(torch.cat([top, bottom], dim=-2).permute(1, 2, 0), path)


def scatter_plot(x, colors, path, lim=1.0, title=None):
    # x: (N, 2) positions, colors: (N, 3) in [0, 1]
    x = x.detach().cpu().numpy()
    colors = colors.detach().float().clamp(0.0, 1.0).cpu().numpy()
    fig, ax = plt.subplots(figsize=(5, 5), dpi=100)
    ax.set_facecolor("black")
    ax.scatter(x[:, 0], x[:, 1], c=colors, s=2.0, linewidths=0)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.tick_params(colors="gray", labelsize=7)
    if title:
        ax.set_title(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _ema(v, beta=0.95):
    out, m = np.empty_like(v), v[0]
    for i, val in enumerate(v):
        m = beta * m + (1.0 - beta) * val
        out[i] = m
    return out


def loss_curves(csv_path, path):
    # Total loss (log scale, raw + EMA) and per-term EMA curves from log.csv.
    with open(csv_path) as f:
        rows = list(csv.DictReader(f))
    if len(rows) < 2:
        return
    get = lambda k: np.array([float(r[k]) for r in rows])
    epoch, loss = get("epoch"), get("loss")

    fig, axes = plt.subplots(2, 1, figsize=(7, 8), dpi=100, sharex=True)
    axes[0].plot(epoch, loss, ".", ms=2, alpha=0.25, color="tab:blue")
    axes[0].plot(epoch, _ema(loss), color="tab:blue", lw=1.5, label="loss (EMA)")
    axes[0].set_yscale("log")
    axes[0].set_ylabel("total loss")
    axes[0].legend(fontsize=8)
    axes[0].set_title(f"epoch {int(epoch[-1])} | loss {loss[-1]:.4f} "
                      f"| lr {float(rows[-1]['lr']):.2e}", fontsize=9)

    for term, color in [("density", "tab:red"), ("color", "tab:green"),
                        ("overflow", "tab:orange"), ("bound", "tab:purple")]:
        v = get(term)
        if (v > 0).any():
            axes[1].plot(epoch, _ema(v), lw=1.2, label=term, color=color)
    axes[1].set_yscale("log")
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("loss terms (EMA)")
    axes[1].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def save_video(frames, path, fps=30):
    # frames: list of uint8 (H, W, 3) -> H.264 mp4 via ffmpeg
    h, w = frames[0].shape[:2]
    cmd = ["ffmpeg", "-y", "-loglevel", "error",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
           "-r", str(fps), "-i", "-",
           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", path]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for frame in frames:
        proc.stdin.write(frame.tobytes())
    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError(f"ffmpeg failed writing {path}")


def contact_sheet(frames, labels, path, cols=6, pad=2):
    # Labeled montage; frames: list of uint8 (H, W, 3), labels: list of str.
    rows = (len(frames) + cols - 1) // cols
    h, w = frames[0].shape[:2]
    sheet = PIL.Image.new("RGB", (cols * (w + pad) - pad, rows * (h + pad) - pad),
                          (24, 24, 24))
    for i, (frame, label) in enumerate(zip(frames, labels)):
        tile = PIL.Image.fromarray(frame)
        PIL.ImageDraw.Draw(tile).text((4, 2), label, fill=(255, 255, 255))
        sheet.paste(tile, ((i % cols) * (w + pad), (i // cols) * (h + pad)))
    sheet.save(path)
