"""Neural Particle Automata: growing a 2D morphology.

Kim, Pajouheshgar, Süsstrunk, Jakob, Park. "Neural Particle Automata:
Learning Self-Organizing Particle Dynamics." SIGGRAPH 2026, arXiv:2601.16096.

Each cell is a particle with a continuous position and a state vector. A
shared MLP maps an SPH perception of the particle's eps-neighborhood to a
position update dx and state update ds. Trained through the rollout with a
splatting loss, a disc of seeded particles grows into a target image and
regenerates when damaged.

The kernels (SPH perception, the fused training step, CUDA-graph rollouts)
live in kernels.py; plotting lives in vis.py. Run `python train.py` and
watch OUT_DIR.
"""

import io
import itertools
import math
import os
import shutil
import time
import urllib.request

import numpy as np
import PIL.Image
import torch

import vis
from kernels import fused_step, graphed_rollout, sph_perception


# --- config ---
DEVICE = torch.device("cuda")
RNG_SEED = 42
OUT_DIR = "out"

TARGET = "🦎"          # Single emoji, image path, or URL
NUM_POINTS = 4096      # Target point count (sets the raster resolution)
THRESHOLD = 0.05       # Alpha threshold for solid target pixels

NUM_PARTICLES = 4096
STATE_DIMS = 16
HIDDEN_DIMS = 128
EPS = 0.1              # Perception radius
ALPHA = 0.5            # Scale factor for dx: |dx| < ALPHA * EPS
SEED_SIGMA = 0.2       # Seed disc radius
GRAFT_PATH = None      # Optional checkpoint to warm-start from

EPOCHS = 4000
BATCH_SIZE = 4
POOL_SIZE = 512
STEP_RANGE = (32, 96)  # Rollout length sampled uniformly per epoch
UPDATE_PROB = 0.5      # Per-particle probability of applying each update
BRUSH_SIZE = 0.1       # Radius of the random state-erasing brush
INJECT_SEED_INTERVAL = 16
LR = 5e-4
MILESTONES = (1500, 3000)

SUMMARY_INTERVAL = 50
VIZ_INTERVAL = 250
VIDEO_INTERVAL = 1000
CKPT_INTERVAL = 500
EVAL_FRAMES = 300


class NPA(torch.nn.Module):
    def __init__(
        self,
        state_dims=16,    # Number of state channels per particle
        hidden_dims=128,  # Hidden neurons in the adaptation MLP
        eps0=0.1,         # Perception radius used during training
        alpha=1.0,        # Scale factor for dx
    ):
        super().__init__()
        self.state_dims = state_dims
        self._eps0 = eps0    # Python floats: avoid GPU syncs in the hot path
        self._alpha = alpha
        self.register_buffer("eps0", torch.tensor([eps0]))
        self.register_buffer("alpha", torch.tensor([alpha]))

        perception_dims = 2 * state_dims + 2 * state_dims + 2  # [S, ~S, gradS, gradRho]
        self.model = torch.nn.Sequential(
            torch.nn.Linear(perception_dims, hidden_dims),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden_dims, 2 + state_dims, bias=False),
        )
        torch.nn.init.xavier_uniform_(self.model[0].weight, gain=0.1)
        torch.nn.init.xavier_uniform_(self.model[2].weight, gain=0.1)

    def _log_normalize(self, v):
        # Rescale vectors (last dim) to log(1 + |v|) magnitude, keeping direction.
        norm = torch.log(1.0 + v.norm(dim=-1, keepdim=True))
        return norm * torch.nn.functional.normalize(v, dim=-1)

    def perceive(self, x, s, eps):
        # Positions are detached: the learning signal reaches them only through
        # the dx head, never through the neighborhood geometry.
        B, N, C = s.shape
        blur_s, grad_s, grad_rho = sph_perception(x.detach(), s, eps)

        # coef corrects perception when rolling out at an eps other than eps0
        # (gradS ~ 1/length, gradRho ~ 1/length^3); 1/N makes gradRho
        # invariant to the particle count.
        coef = eps / self.eps0
        grad_s = self._log_normalize(grad_s * coef)
        grad_rho = self._log_normalize(grad_rho * coef**3 / N)
        return torch.cat([s, blur_s, grad_s.reshape(B, N, -1), grad_rho], dim=-1)

    def forward(self, x, s, eps=None):
        eps = self._eps0 if eps is None else eps
        y = self.model(self.perceive(x, s, eps))  # (B, N, 2 + C)
        dx = y[..., :2]
        dx = self.alpha * dx * eps / (1.0 + dx.norm(dim=-1, keepdim=True))
        return dx, y[..., 2:]

    def normalize_grads(self):
        # Sanitize and L2-normalize each parameter's gradient independently.
        for p in self.parameters():
            if p.grad is not None:
                p.grad.nan_to_num_(nan=0.0, posinf=0.0, neginf=0.0)
                p.grad /= p.grad.norm() + 1e-8


def spatial_sort(x, s, eps):
    # Reorder particles by eps-cell. The dynamics are permutation-equivariant
    # and every consumer (loss, pool, rendering) is order-invariant, so no
    # unsort is needed; the spatially coherent order is what lets perception's
    # AABB tile culling prune far tiles.
    with torch.no_grad():
        cell = torch.floor(x / eps).long()  # (B, N, 2)
        perm = (cell[..., 0] * (1 << 20) + cell[..., 1]).argsort(dim=1)
    x = x.gather(1, perm.unsqueeze(-1).expand_as(x))
    s = s.gather(1, perm.unsqueeze(-1).expand_as(s))
    return x, s


_step_seed = itertools.count(RNG_SEED)


def step_euler(model, x, s, update_prob=0.5):
    # One Euler update through the fused op (kernels.py): each particle
    # fires independently with prob update_prob via an in-kernel philox mask.
    return fused_step(model, x, s, update_prob, next(_step_seed))


def rollout(model, x, s, n_steps, update_prob=0.5, sort_interval=4):
    # Returns evolved particles and the accumulated mean |dx| (differentiable).
    # Sorting is amortized: |dx| < alpha*eps/2 per step, so spatial coherence
    # (and with it the culling's pruning rate) decays slowly between sorts;
    # correctness never depends on order.
    if torch.is_grad_enabled() and x.is_cuda and x.shape[0] == BATCH_SIZE:
        return graphed_rollout(model, x, s, n_steps, update_prob,
                               sort_interval, spatial_sort)
    sum_dx = torch.zeros((), device=x.device)
    for t in range(n_steps):
        if t % sort_interval == 0:
            x, s = spatial_sort(x, s, model._eps0)
        x, s, dx_norm = step_euler(model, x, s, update_prob)
        sum_dx = sum_dx + dx_norm
    return x, s, sum_dx


class Pool:
    # Persisted-rollout pool: evolved states are written back after each epoch
    # so the model learns to maintain the grown shape, not just reach it.
    def __init__(
        self,
        device,
        pool_size=512,
        num_particles=4096,
        state_dims=16,
        sigma=0.2,  # Seed disc radius
    ):
        self.device = device
        self.pool_size = pool_size
        self.num_particles = num_particles
        self.state_dims = state_dims
        self.sigma = sigma
        self.pool_x, self.pool_s = self.seed(pool_size)

    @torch.no_grad()
    def seed(self, n):
        # Positions uniform over a disc of radius sigma, states zero.
        theta = torch.rand(n, self.num_particles, 1, device=self.device) * 2 * math.pi
        r = torch.rand(n, self.num_particles, 1, device=self.device).sqrt() * self.sigma
        x = torch.cat([r * torch.cos(theta), r * torch.sin(theta)], dim=-1)
        s = torch.zeros(n, self.num_particles, self.state_dims, device=self.device)
        return x, s

    @torch.no_grad()
    def sample(self, batch_size, replace_seed=False):
        # If replace_seed, slot 0 of the batch becomes a fresh seed.
        idx = torch.randperm(self.pool_size, device=self.device)[:batch_size]
        x, s = self.pool_x[idx], self.pool_s[idx]
        if replace_seed:
            x[:1], s[:1] = self.seed(1)
        return x, s, idx

    @torch.no_grad()
    def update(self, x, s, idx):
        self.pool_x[idx] = x.detach()
        self.pool_s[idx] = s.detach()


# --- target loading ---

def fetch_target_image(target, cache_dir):
    # Single emoji char (via Noto Emoji, cached), URL, or file path -> PIL image.
    if len(target) == 1:
        code = "_".join(f"{ord(c):04x}" for c in target)
        path = os.path.join(cache_dir, f"emoji_u{code}.png")
        if not os.path.exists(path):
            url = ("https://raw.githubusercontent.com/googlefonts/noto-emoji/"
                   f"main/png/512/emoji_u{code}.png")
            req = urllib.request.Request(url, headers={"User-Agent": "npa"})
            with urllib.request.urlopen(req) as r, open(path, "wb") as f:
                f.write(r.read())
        target = path
    if target.startswith(("http:", "https:")):
        req = urllib.request.Request(target, headers={"User-Agent": "npa"})
        with urllib.request.urlopen(req) as r:
            return PIL.Image.open(io.BytesIO(r.read())).copy()
    return PIL.Image.open(target)


def rasterize(img, size):
    # Downscale to <= size x size, return float32 RGBA array (H, W, 4) in [0, 1].
    img = img.copy()
    if img.mode == "L":
        img = img.convert("RGB")
    img.thumbnail((size, size), PIL.Image.LANCZOS)
    arr = np.float32(img) / 255.0
    if arr.shape[-1] == 3:
        arr = np.pad(arr, [(0, 0), (0, 0), (0, 1)], constant_values=1.0)
    return arr


@torch.no_grad()
def build_target(target, device, cache_dir, threshold=0.05, num_points=4096):
    """Convert the target into a colored point cloud over [-1, 1]^2.

    Resolution is chosen by fixed-point iteration so the number of solid
    pixels (alpha > threshold) is close to num_points.
    """
    src = fetch_target_image(target, cache_dir)
    H = 128
    for _ in range(5):
        arr = rasterize(src, H)
        solid = max(int((arr[..., 3] >= threshold).sum()), 1)
        H = int(round(math.sqrt(num_points / solid) * H))
    arr = rasterize(src, H)

    # (row, col) -> (x, y-up) so image space matches world space.
    img = torch.from_numpy(arr.transpose(1, 0, 2)[:, ::-1].copy()).to(device)
    W_, H_ = img.shape[0], img.shape[1]
    ij = torch.stack(
        torch.meshgrid(torch.arange(W_, device=device),
                       torch.arange(H_, device=device), indexing="ij"), dim=-1)
    shape = torch.tensor([W_, H_], device=device)
    pos = -1.0 + 2.0 * (ij + 0.5) / shape  # Pixel-center world coordinates

    solid = img[..., 3] > threshold
    print(f"Target '{target}': raster {W_}x{H_}, {int(solid.sum())} points")
    return {
        "positions": pos[solid].float(),  # (P, 2)
        "colors": img[..., :3][solid].float(),  # (P, 3)
        "pixel_size": 2.0 / W_,
    }


# --- differentiable splatting and loss ---

def splat_particles(x, color, img_size=256, sigma=1.0, pixel_size=2.0 / 128.0):
    """Splat particles into (B, img_size, img_size, 4) rgb + density images.

    x: (B, N, 2) world positions in [-1, 1] (y up); color: (B, N, 3) in [0, 1].
    sigma is in target-pixel units; each particle deposits constant total
    mass, so density is comparable across resolutions and particle counts.
    """
    B, N, _ = x.shape
    pos = (x + 1.0) / 2.0 * (img_size - 1)
    pos = torch.stack([pos[..., 0], (img_size - 1) - pos[..., 1]], dim=-1)  # Flip y

    sigma = sigma * img_size * pixel_size / 2.0
    radius = max(1, math.ceil(5 * float(sigma)))
    P2 = (2 * radius + 1) ** 2

    offs = torch.arange(-radius, radius + 1, device=x.device)
    yy, xx = torch.meshgrid(offs, offs, indexing="ij")
    dx, dy = xx.reshape(-1), yy.reshape(-1)  # (P2,)

    base = torch.floor(pos)
    frac = pos - base  # Subpixel offset (B, N, 2)
    x_idx = base[..., 0].long()[..., None] + dx  # (B, N, P2)
    y_idx = base[..., 1].long()[..., None] + dy
    valid = (x_idx >= 0) & (x_idx < img_size) & (y_idx >= 0) & (y_idx < img_size)

    g = torch.exp(-((dx - frac[..., 0:1]) ** 2 + (dy - frac[..., 1:2]) ** 2)
                  / (2 * sigma * sigma))  # (B, N, P2)
    g = g / (1e-8 + g.sum(dim=-1, keepdim=True))  # Unit mass per particle
    g = g * (img_size * pixel_size / 2.0) ** 2.0

    hw = img_size * img_size
    batch_off = torch.arange(B, device=x.device)[:, None, None] * hw
    flat_idx = (batch_off + y_idx * img_size + x_idx)[valid]  # (K,)
    w = g[valid]
    c = color[:, :, None, :].expand(-1, -1, P2, -1)[valid]  # (K, 3)

    density = torch.zeros(B * hw, 1, device=x.device)
    rgb = torch.zeros(B * hw, 3, device=x.device)
    density.scatter_add_(0, flat_idx[:, None], w[:, None])
    rgb.scatter_add_(0, flat_idx[:, None].expand(-1, 3), c * w[:, None])
    return torch.cat([rgb, density], dim=1).view(B, img_size, img_size, 4)


def l1l2(x):
    return x.abs() + x**2


class GrowingLoss:
    def __init__(
        self,
        target,
        splat_weight=2.0,
        density_weight=1.0,
        color_weight=5.0,
        displacement_weight=0.01,  # Penalizes total motion: smooth trajectories
        overflow_weight=100.0,     # Keeps states inside [-1, 1]
        bound_weight=100.0,        # Keeps positions inside [-1, 1]
        grid_size=256,
        splat_sigma=1.0,
    ):
        self.splat_weight = splat_weight
        self.density_weight = density_weight
        self.color_weight = color_weight
        self.displacement_weight = displacement_weight
        self.overflow_weight = overflow_weight
        self.bound_weight = bound_weight
        self.splat_kwargs = {"img_size": grid_size, "sigma": splat_sigma,
                             "pixel_size": target["pixel_size"]}
        self.target_points = target["positions"].shape[0]
        self.target_center = target["positions"].mean(dim=0)
        with torch.no_grad():
            self.target_color, self.target_density = self.splat_batch(
                target["positions"][None], target["colors"][None])

    def splat_batch(self, x, color):
        # (B, N, 2), (B, N, 3) -> color (B, 3, H, W), density (B, 1, H, W)
        img = splat_particles(x, color, **self.splat_kwargs)
        img = img * (self.target_points / x.shape[1])
        img = img.permute(0, 3, 1, 2)
        return img[:, :3], img[:, 3:]

    def render(self, x, s):
        # The shape is learned up to translation: center the cloud on the
        # target. The last 3 state channels encode RGB - 0.5.
        x = x - x.mean(dim=1, keepdim=True) + self.target_center
        return self.splat_batch(x, s[..., -3:] + 0.5)

    def __call__(self, x, s, sum_dx):
        img_color, img_density = self.render(x, s)

        # Color supervision is down-weighted where the density is still wrong,
        # so it only kicks in once particles are roughly in place.
        density_diff = l1l2(img_density - self.target_density)  # (B, 1, H, W)
        density_loss = density_diff.mean()
        color_loss = (l1l2(img_color - self.target_color)
                      * torch.exp(-density_diff).detach()).mean()

        overflow = (s - s.clamp(-1.0, 1.0)).abs().mean()
        bound = (x - x.clamp(-1.0, 1.0)).abs().mean()
        loss = (
            self.splat_weight * (self.color_weight * color_loss
                                 + self.density_weight * density_loss)
            + self.displacement_weight * sum_dx
            + self.overflow_weight * overflow
            + self.bound_weight * bound
        )
        info = {
            "loss": loss.item(),
            "density": density_loss.item(),
            "color": color_loss.item(),
            "sum_dx": float(sum_dx.detach()),
            "overflow": overflow.item(),
            "bound": bound.item(),
        }
        return loss, info


# --- training ---

@torch.no_grad()
def save_training_visuals(epoch, loss_fn, x, s):
    # Epoch-tagged preview + scatter, with *_latest.png copies for a watcher.
    img_color, img_density = loss_fn.render(x[:1], s[:1])
    preview = os.path.join(OUT_DIR, f"preview_{epoch:05d}.png")
    scatter = os.path.join(OUT_DIR, f"scatter_{epoch:05d}.png")
    vis.preview_panel(loss_fn.target_color[0], loss_fn.target_density[0],
                      img_color[0], img_density[0], preview)
    vis.scatter_plot(x[0], s[0, :, -3:] + 0.5, scatter, title=f"epoch {epoch}")
    shutil.copyfile(preview, os.path.join(OUT_DIR, "preview_latest.png"))
    shutil.copyfile(scatter, os.path.join(OUT_DIR, "scatter_latest.png"))


def train(model, loss_fn, pool):
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.0,
                                  fused=True)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer, milestones=MILESTONES, gamma=0.3)
    log_path = os.path.join(OUT_DIR, "log.txt")
    csv_path = os.path.join(OUT_DIR, "log.csv")
    ckpt_dir = os.path.join(OUT_DIR, "ckpt")
    os.makedirs(ckpt_dir, exist_ok=True)
    with open(csv_path, "w") as f:
        f.write("epoch,steps,loss,density,color,sum_dx,overflow,bound,lr,sec\n")

    t_start = time.time()
    for epoch in range(EPOCHS + 1):
        t0 = time.time()
        with torch.no_grad():
            replace = (epoch % INJECT_SEED_INTERVAL) == 0
            x, s, idx = pool.sample(BATCH_SIZE, replace_seed=replace)

            # Erase the state in a random disc so regeneration is learned.
            B, N, _ = x.shape
            center = x[torch.arange(B), torch.randint(N, (B,), device=DEVICE)]
            hit = (x - center.unsqueeze(1)).norm(dim=-1) < BRUSH_SIZE
            s = s.masked_fill(hit.unsqueeze(-1), 0.0)

        n_steps = int(np.random.randint(*STEP_RANGE))
        x, s, sum_dx = rollout(model, x, s, n_steps, UPDATE_PROB)

        loss, info = loss_fn(x, s, sum_dx)
        if not torch.isfinite(loss):
            raise ValueError(f"Loss is not finite at epoch {epoch}.")
        loss.backward()
        model.normalize_grads()
        optimizer.step()
        optimizer.zero_grad()
        scheduler.step()
        pool.update(x, s, idx)

        lr = scheduler.get_last_lr()[0]
        sec = time.time() - t0
        with open(csv_path, "a") as f:
            f.write(f"{epoch},{n_steps},{info['loss']:.6f},{info['density']:.6f},"
                    f"{info['color']:.6f},{info['sum_dx']:.4f},{info['overflow']:.6f},"
                    f"{info['bound']:.6f},{lr:.6e},{sec:.3f}\n")

        if epoch % SUMMARY_INTERVAL == 0:
            eta_min = (time.time() - t_start) / (epoch + 1) * (EPOCHS - epoch) / 60
            line = (f"epoch {epoch:5d}/{EPOCHS} | steps {n_steps:3d} "
                    f"| loss {info['loss']:.4f} "
                    f"(density {info['density']:.4f} color {info['color']:.4f} "
                    f"dx {info['sum_dx']:.2f} overflow {info['overflow']:.4f} "
                    f"bound {info['bound']:.4f}) | lr {lr:.2e} "
                    f"| {sec:.2f}s/it | ETA {eta_min:.1f}m")
            print(line, flush=True)
            with open(log_path, "a") as f:
                f.write(line + "\n")

        if epoch % VIZ_INTERVAL == 0:
            save_training_visuals(epoch, loss_fn, x, s)
            vis.loss_curves(csv_path, os.path.join(OUT_DIR, "loss_curve.png"))

        if VIDEO_INTERVAL and epoch > 0 and epoch % VIDEO_INTERVAL == 0:
            frames, _ = growth_rollout_frames(model, pool)
            vis.save_video(frames, os.path.join(OUT_DIR, f"rollout_{epoch:05d}.mp4"))

        if CKPT_INTERVAL and epoch > 0 and epoch % CKPT_INTERVAL == 0:
            torch.save(model.state_dict(),
                       os.path.join(ckpt_dir, f"model_{epoch:05d}.pth"))

    torch.save(model.state_dict(), os.path.join(OUT_DIR, "model.pth"))
    print(f"Saved model to {os.path.join(OUT_DIR, 'model.pth')}")


# --- evaluation ---

@torch.no_grad()
def render_frame(x, s, img_size=256):
    img = splat_particles(x[:1], s[:1, :, -3:] + 0.5, img_size=img_size, sigma=0.5)
    return (img[0, ..., :3].clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)


@torch.no_grad()
def growth_rollout_frames(model, pool, num_frames=EVAL_FRAMES):
    # Grow one fresh seed. Steps per frame double every 30 frames (capped at
    # 8): slow to show growth, then fast to show persistence (~2000 steps).
    x, s = pool.seed(1)
    frames, step_counts, total = [render_frame(x, s)], [0], 0
    for k in range(num_frames):
        n = min(2 ** (k // 30), 8)
        x, s, _ = rollout(model, x, s, n, UPDATE_PROB)
        total += n
        frames.append(render_frame(x, s))
        step_counts.append(total)
    return frames, step_counts


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    torch.manual_seed(RNG_SEED)
    np.random.seed(RNG_SEED)

    target = build_target(TARGET, DEVICE, OUT_DIR, THRESHOLD, NUM_POINTS)
    model = NPA(STATE_DIMS, HIDDEN_DIMS, eps0=EPS, alpha=ALPHA).to(DEVICE)
    if GRAFT_PATH is not None:
        model.load_state_dict(torch.load(GRAFT_PATH, map_location=DEVICE))
        print(f"Grafted model from {GRAFT_PATH}")
    loss_fn = GrowingLoss(target)
    pool = Pool(DEVICE, POOL_SIZE, NUM_PARTICLES, STATE_DIMS, SEED_SIGMA)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters())}")

    if EPOCHS > 0:
        train(model, loss_fn, pool)

    frames, step_counts = growth_rollout_frames(model, pool)
    vis.save_video(frames, os.path.join(OUT_DIR, "growing.mp4"))
    PIL.Image.fromarray(frames[-1]).save(os.path.join(OUT_DIR, "growing_final.png"))
    sheet = np.linspace(0, len(frames) - 1, 12).round().astype(int)
    vis.contact_sheet([frames[i] for i in sheet],
                      [f"step {step_counts[i]}" for i in sheet],
                      os.path.join(OUT_DIR, "growth_sheet.png"))
    print(f"Saved growing.mp4, growing_final.png, growth_sheet.png to {OUT_DIR}")


if __name__ == "__main__":
    main()
