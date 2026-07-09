
"""Triton kernels and the fused NPA training step.
"""

import math

import torch
import triton
import triton.language as tl

BI = 32    # particles per program block
BJ = 64    # neighbor tile size == AABB culling granularity
HP = 128   # MLP hidden width (must equal the model's hidden_dims)
YP = 32    # padded MLP output width (2 + C = 18)


def poly6_normalization(eps):
    return 4.0 / (math.pi * eps**8)


def spiky_normalization(eps):
    return 10.0 / (math.pi * eps**5)


# --- tile bounding boxes ---

@triton.jit
def _aabb_kernel(x_ptr, out_ptr, N, n_tiles, T: tl.constexpr):
    b = tl.program_id(0)
    t = tl.program_id(1)
    off = t * T + tl.arange(0, T)
    m = off < N
    x0 = tl.load(x_ptr + b * N * 2 + off * 2 + 0, mask=m, other=0.0)
    x1 = tl.load(x_ptr + b * N * 2 + off * 2 + 1, mask=m, other=0.0)
    base = out_ptr + (b * n_tiles + t) * 4
    tl.store(base + 0, tl.min(tl.where(m, x0, float("inf"))))
    tl.store(base + 1, tl.min(tl.where(m, x1, float("inf"))))
    tl.store(base + 2, tl.max(tl.where(m, x0, float("-inf"))))
    tl.store(base + 3, tl.max(tl.where(m, x1, float("-inf"))))


def _tile_aabbs(x, T=BJ):
    # (B, nT, 4) per-tile [min0, min1, max0, max1], one kernel launch.
    B, N, _ = x.shape
    n_tiles = triton.cdiv(N, T)
    out = torch.empty(B, n_tiles, 4, device=x.device, dtype=torch.float32)
    _aabb_kernel[(B, n_tiles)](x, out, N, n_tiles, T=T, num_warps=2)
    return out


@triton.jit
def _block_aabb(x0, x1, m):
    bmin0 = tl.min(tl.where(m, x0, float("inf")))
    bmax0 = tl.max(tl.where(m, x0, float("-inf")))
    bmin1 = tl.min(tl.where(m, x1, float("inf")))
    bmax1 = tl.max(tl.where(m, x1, float("-inf")))
    return bmin0, bmax0, bmin1, bmax1


@triton.jit
def _tile_gap2(aabb_ptr, bmin0, bmax0, bmin1, bmax1):
    # Squared distance between a j-tile's AABB and the block's AABB.
    jmin0 = tl.load(aabb_ptr + 0)
    jmin1 = tl.load(aabb_ptr + 1)
    jmax0 = tl.load(aabb_ptr + 2)
    jmax1 = tl.load(aabb_ptr + 3)
    d0 = tl.maximum(tl.maximum(jmin0 - bmax0, bmin0 - jmax0), 0.0)
    d1 = tl.maximum(tl.maximum(jmin1 - bmax1, bmin1 - jmax1), 0.0)
    return d0 * d0 + d1 * d1


# --- perception ---

@triton.jit
def _density_kernel(
    x_ptr, aabb_ptr, vol_ptr,
    N, n_tiles, eps, cp,
    BLK: tl.constexpr, T: tl.constexpr,
):
    b = tl.program_id(0)
    off_i = tl.program_id(1) * BLK + tl.arange(0, BLK)
    m_i = off_i < N

    xb = x_ptr + b * N * 2
    xi0 = tl.load(xb + off_i * 2 + 0, mask=m_i, other=1.0e9)
    xi1 = tl.load(xb + off_i * 2 + 1, mask=m_i, other=1.0e9)
    bmin0, bmax0, bmin1, bmax1 = _block_aabb(xi0, xi1, m_i)

    eps2 = eps * eps
    acc = tl.zeros([BLK], dtype=tl.float32)
    for jt in range(0, n_tiles):
        gap2 = _tile_gap2(aabb_ptr + (b * n_tiles + jt) * 4,
                          bmin0, bmax0, bmin1, bmax1)
        if gap2 < eps2:
            off_j = jt * T + tl.arange(0, T)
            xj0 = tl.load(xb + off_j * 2 + 0, mask=off_j < N, other=-1.0e9)
            xj1 = tl.load(xb + off_j * 2 + 1, mask=off_j < N, other=-1.0e9)

            r0 = xj0[None, :] - xi0[:, None]
            r1 = xj1[None, :] - xi1[:, None]
            u = eps2 - (r0 * r0 + r1 * r1)
            u = tl.where(u > 0.0, u, 0.0)
            acc += tl.sum(u * u * u, axis=1)

    # Store the specific volume 1/rho directly (rho is never needed alone).
    tl.store(vol_ptr + b * N + off_i, 1.0 / (cp * acc), mask=m_i)


@triton.jit
def _accumulate_pairs(
    x_ptr, s_ptr, vol_ptr, aabb_ptr,
    b, xi0, xi1, m_i, cc, m_c,
    N, C, n_tiles, eps,
    T: tl.constexpr, BC: tl.constexpr, BLK: tl.constexpr,
):
    # The culled pair loop shared by both perception kernels: accumulates
    # every neighbor sum for a block of particles i.
    bmin0, bmax0, bmin1, bmax1 = _block_aabb(xi0, xi1, m_i)
    xb = x_ptr + b * N * 2
    sb = s_ptr + b * N * C
    vb = vol_ptr + b * N

    blur = tl.zeros([BLK, BC], dtype=tl.float32)  # sum_j (v_j w_ij) s_j
    t1_0 = tl.zeros([BLK, BC], dtype=tl.float32)  # sum_j (v_j s_j) gw_ij, per axis
    t1_1 = tl.zeros([BLK, BC], dtype=tl.float32)
    sgw0 = tl.zeros([BLK], dtype=tl.float32)      # S_i = sum_j v_j gw_ij
    sgw1 = tl.zeros([BLK], dtype=tl.float32)
    gr0 = tl.zeros([BLK], dtype=tl.float32)       # sum_j gw_ij
    gr1 = tl.zeros([BLK], dtype=tl.float32)
    m00 = tl.zeros([BLK], dtype=tl.float32)       # M_i = sum_j v_j r_ij (x) gw_ij
    m01 = tl.zeros([BLK], dtype=tl.float32)
    m11 = tl.zeros([BLK], dtype=tl.float32)

    eps2 = eps * eps
    for jt in range(0, n_tiles):
        gap2 = _tile_gap2(aabb_ptr + (b * n_tiles + jt) * 4,
                          bmin0, bmax0, bmin1, bmax1)
        if gap2 < eps2:
            off_j = jt * T + tl.arange(0, T)
            m_j = off_j < N
            xj0 = tl.load(xb + off_j * 2 + 0, mask=m_j, other=-1.0e9)
            xj1 = tl.load(xb + off_j * 2 + 1, mask=m_j, other=-1.0e9)
            v_j = tl.load(vb + off_j, mask=m_j, other=0.0)
            s_j = tl.load(sb + off_j[:, None] * C + cc[None, :],
                          mask=m_j[:, None] & m_c[None, :], other=0.0)

            r0 = xj0[None, :] - xi0[:, None]  # r_ij = x_j - x_i   (BLK, T)
            r1 = xj1[None, :] - xi1[:, None]
            r2 = r0 * r0 + r1 * r1

            u = eps2 - r2  # Poly6, self term included
            u = tl.where(u > 0.0, u, 0.0)
            w = u * u * u

            d = tl.sqrt(r2 + 1e-12)  # Spiky gradient, 0 < |r| < eps
            e = eps - d
            e = tl.where(e > 0.0, e, 0.0)
            mag = 3.0 * e * e / d
            mag = tl.where((r2 < eps2) & (r2 > 0.0), mag, 0.0)
            gw0 = mag * r0
            gw1 = mag * r1

            blur += tl.dot(w * v_j[None, :], s_j, input_precision="tf32")
            vs = s_j * v_j[:, None]
            t1_0 += tl.dot(gw0, vs, input_precision="tf32")
            t1_1 += tl.dot(gw1, vs, input_precision="tf32")

            gv0 = gw0 * v_j[None, :]
            gv1 = gw1 * v_j[None, :]
            sgw0 += tl.sum(gv0, axis=1)
            sgw1 += tl.sum(gv1, axis=1)
            gr0 += tl.sum(gw0, axis=1)
            gr1 += tl.sum(gw1, axis=1)
            m00 += tl.sum(r0 * gv0, axis=1)
            m01 += tl.sum(r0 * gv1, axis=1)
            m11 += tl.sum(r1 * gv1, axis=1)

    return blur, t1_0, t1_1, sgw0, sgw1, gr0, gr1, m00, m01, m11


@triton.jit
def _renormalize(t1_0, t1_1, s_i, sgw0, sgw1, m00, m01, m11, cs):
    # grad_s = grad0 @ M^-1, exact 2x2 inverse, identity fallback near singular.
    g0 = cs * (t1_0 - s_i * sgw0[:, None])
    g1 = cs * (t1_1 - s_i * sgw1[:, None])
    m00, m01, m11 = cs * m00, cs * m01, cs * m11
    det = m00 * m11 - m01 * m01
    near = tl.abs(det) < 1e-3
    det = tl.where(near, 1.0, det)
    i00 = (m11 / det)[:, None]
    i01 = (-m01 / det)[:, None]
    i11 = (m00 / det)[:, None]
    h0 = tl.where(near[:, None], g0, g0 * i00 + g1 * i01)
    h1 = tl.where(near[:, None], g1, g0 * i01 + g1 * i11)
    return h0, h1


@triton.jit
def _perception_kernel(
    x_ptr, s_ptr, vol_ptr, aabb_ptr,
    blur_ptr, grads_ptr, grho_ptr, sgw_ptr,
    N, C, n_tiles, eps, cp, cs,
    BLK: tl.constexpr, T: tl.constexpr, BC: tl.constexpr,
):
    b = tl.program_id(0)
    off_i = tl.program_id(1) * BLK + tl.arange(0, BLK)
    m_i = off_i < N
    cc = tl.arange(0, BC)
    m_c = cc < C
    xi0 = tl.load(x_ptr + b * N * 2 + off_i * 2 + 0, mask=m_i, other=1.0e9)
    xi1 = tl.load(x_ptr + b * N * 2 + off_i * 2 + 1, mask=m_i, other=1.0e9)
    s_i = tl.load(s_ptr + b * N * C + off_i[:, None] * C + cc[None, :],
                  mask=m_i[:, None] & m_c[None, :], other=0.0)

    (blur, t1_0, t1_1, sgw0, sgw1, gr0, gr1, m00, m01, m11) = _accumulate_pairs(
        x_ptr, s_ptr, vol_ptr, aabb_ptr, b, xi0, xi1, m_i, cc, m_c,
        N, C, n_tiles, eps, T=T, BC=BC, BLK=BLK)
    h0, h1 = _renormalize(t1_0, t1_1, s_i, sgw0, sgw1, m00, m01, m11, cs)

    mc = m_i[:, None] & m_c[None, :]
    tl.store(blur_ptr + b * N * C + off_i[:, None] * C + cc[None, :],
             cp * blur, mask=mc)
    gb = grads_ptr + b * N * C * 2
    tl.store(gb + (off_i[:, None] * C + cc[None, :]) * 2 + 0, h0, mask=mc)
    tl.store(gb + (off_i[:, None] * C + cc[None, :]) * 2 + 1, h1, mask=mc)
    tl.store(grho_ptr + (b * N + off_i) * 2 + 0, cs * gr0, mask=m_i)
    tl.store(grho_ptr + (b * N + off_i) * 2 + 1, cs * gr1, mask=m_i)
    tl.store(sgw_ptr + (b * N + off_i) * 2 + 0, sgw0, mask=m_i)  # Unnormalized
    tl.store(sgw_ptr + (b * N + off_i) * 2 + 1, sgw1, mask=m_i)


@triton.jit
def _perception_z_kernel(
    x_ptr, s_ptr, vol_ptr, aabb_ptr,
    z_ptr, raws_ptr, sgw_ptr,
    N, C, n_tiles, eps, cp, cs, coef_s, coef_r,
    BLK: tl.constexpr, T: tl.constexpr, BC: tl.constexpr,
):
    # Perception with the full MLP input z (planar layout) emitted directly,
    # plus the pre-log-normalize grad_s (raws) for the backward Jacobian.
    b = tl.program_id(0)
    off_i = tl.program_id(1) * BLK + tl.arange(0, BLK)
    m_i = off_i < N
    cc = tl.arange(0, BC)
    m_c = cc < C
    xi0 = tl.load(x_ptr + b * N * 2 + off_i * 2 + 0, mask=m_i, other=1.0e9)
    xi1 = tl.load(x_ptr + b * N * 2 + off_i * 2 + 1, mask=m_i, other=1.0e9)
    s_i = tl.load(s_ptr + b * N * C + off_i[:, None] * C + cc[None, :],
                  mask=m_i[:, None] & m_c[None, :], other=0.0)

    (blur, t1_0, t1_1, sgw0, sgw1, gr0, gr1, m00, m01, m11) = _accumulate_pairs(
        x_ptr, s_ptr, vol_ptr, aabb_ptr, b, xi0, xi1, m_i, cc, m_c,
        N, C, n_tiles, eps, T=T, BC=BC, BLK=BLK)
    h0, h1 = _renormalize(t1_0, t1_1, s_i, sgw0, sgw1, m00, m01, m11, cs)

    # log-normalize grad_s per channel 2-vector; save the pre-LN v for bwd
    v0 = coef_s * h0
    v1 = coef_s * h1
    nrm = tl.sqrt(v0 * v0 + v1 * v1)
    g = tl.log(1.0 + nrm) / tl.maximum(nrm, 1e-12)
    r0v = coef_r * cs * gr0
    r1v = coef_r * cs * gr1
    rn = tl.sqrt(r0v * r0v + r1v * r1v)
    rg = tl.log(1.0 + rn) / tl.maximum(rn, 1e-12)

    mc = m_i[:, None] & m_c[None, :]
    ZD = 4 * C + 2
    zr = z_ptr + (b * N + off_i[:, None]) * ZD + cc[None, :]
    tl.store(zr, s_i, mask=mc)
    tl.store(zr + C, cp * blur, mask=mc)
    tl.store(zr + 2 * C, g * v0, mask=mc)
    tl.store(zr + 3 * C, g * v1, mask=mc)
    zs = z_ptr + (b * N + off_i) * ZD + 4 * C
    tl.store(zs + 0, rg * r0v, mask=m_i)
    tl.store(zs + 1, rg * r1v, mask=m_i)
    rr = raws_ptr + ((b * N + off_i[:, None]) * C + cc[None, :]) * 2
    tl.store(rr + 0, v0, mask=mc)
    tl.store(rr + 1, v1, mask=mc)
    tl.store(sgw_ptr + (b * N + off_i) * 2 + 0, sgw0, mask=m_i)
    tl.store(sgw_ptr + (b * N + off_i) * 2 + 1, sgw1, mask=m_i)


@triton.jit
def _perception_bwd_kernel(
    x_ptr, vol_ptr, dblur_ptr, dgrad_ptr, sgw_ptr, aabb_ptr,
    ds_ptr,
    N, C, n_tiles, eps, cp, cs,
    BLK: tl.constexpr, T: tl.constexpr, BC: tl.constexpr,
):
    # dL/ds for a block of particles p, streaming over the particles n whose
    # perception p contributed to. r below is r_pn, so gw_np = -gw(r_pn).
    b = tl.program_id(0)
    off_p = tl.program_id(1) * BLK + tl.arange(0, BLK)
    m_p = off_p < N
    cc = tl.arange(0, BC)
    m_c = cc < C
    mc = m_p[:, None] & m_c[None, :]

    xb = x_ptr + b * N * 2
    db_b = dblur_ptr + b * N * C
    dg_b = dgrad_ptr + b * N * C * 2
    xp0 = tl.load(xb + off_p * 2 + 0, mask=m_p, other=1.0e9)
    xp1 = tl.load(xb + off_p * 2 + 1, mask=m_p, other=1.0e9)
    bmin0, bmax0, bmin1, bmax1 = _block_aabb(xp0, xp1, m_p)

    accA = tl.zeros([BLK, BC], dtype=tl.float32)  # sum_n w_pn dB_n
    accC = tl.zeros([BLK, BC], dtype=tl.float32)  # sum_n dG_n . gw_pn

    eps2 = eps * eps
    for nt in range(0, n_tiles):
        gap2 = _tile_gap2(aabb_ptr + (b * n_tiles + nt) * 4,
                          bmin0, bmax0, bmin1, bmax1)
        if gap2 < eps2:
            off_n = nt * T + tl.arange(0, T)
            m_n = off_n < N
            m_nc = m_n[:, None] & m_c[None, :]
            xn0 = tl.load(xb + off_n * 2 + 0, mask=m_n, other=-1.0e9)
            xn1 = tl.load(xb + off_n * 2 + 1, mask=m_n, other=-1.0e9)
            dB = tl.load(db_b + off_n[:, None] * C + cc[None, :],
                         mask=m_nc, other=0.0)
            dG0 = tl.load(dg_b + (off_n[:, None] * C + cc[None, :]) * 2 + 0,
                          mask=m_nc, other=0.0)
            dG1 = tl.load(dg_b + (off_n[:, None] * C + cc[None, :]) * 2 + 1,
                          mask=m_nc, other=0.0)

            r0 = xn0[None, :] - xp0[:, None]
            r1 = xn1[None, :] - xp1[:, None]
            r2 = r0 * r0 + r1 * r1

            u = eps2 - r2
            u = tl.where(u > 0.0, u, 0.0)
            w = u * u * u

            d = tl.sqrt(r2 + 1e-12)
            e = eps - d
            e = tl.where(e > 0.0, e, 0.0)
            mag = 3.0 * e * e / d
            mag = tl.where((r2 < eps2) & (r2 > 0.0), mag, 0.0)

            accA += tl.dot(w, dB, input_precision="tf32")
            accC += tl.dot(mag * r0, dG0, input_precision="tf32")
            accC += tl.dot(mag * r1, dG1, input_precision="tf32")

    v_p = tl.load(vol_ptr + b * N + off_p, mask=m_p, other=0.0)
    S0 = tl.load(sgw_ptr + (b * N + off_p) * 2 + 0, mask=m_p, other=0.0)
    S1 = tl.load(sgw_ptr + (b * N + off_p) * 2 + 1, mask=m_p, other=0.0)
    dGp0 = tl.load(dg_b + (off_p[:, None] * C + cc[None, :]) * 2 + 0,
                   mask=mc, other=0.0)
    dGp1 = tl.load(dg_b + (off_p[:, None] * C + cc[None, :]) * 2 + 1,
                   mask=mc, other=0.0)

    ds = cp * v_p[:, None] * accA \
        - cs * v_p[:, None] * accC \
        - cs * (dGp0 * S0[:, None] + dGp1 * S1[:, None])
    tl.store(ds_ptr + b * N * C + off_p[:, None] * C + cc[None, :], ds, mask=mc)


def sph_perception(x, s, eps):
    """(B, N, 2) positions, (B, N, C) states -> blur (B, N, C),
    grad_s (B, N, C, 2), grad_rho (B, N, 2). Positions must be detached.

    Exact for any particle order; keep particles roughly cell-sorted (see
    train.spatial_sort) so the AABB tile culling actually prunes.
    """
    if x.requires_grad:
        raise ValueError("positions must be detached before perception")
    return _SphPerception.apply(x.contiguous(), s.contiguous(), float(eps))


class _SphPerception(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, s, eps):
        B, N, C = s.shape
        BC = max(16, triton.next_power_of_2(C))
        cp, cs = poly6_normalization(eps), spiky_normalization(eps)
        aabb = _tile_aabbs(x)
        n_tiles = aabb.shape[1]

        vol = torch.empty(B, N, device=x.device, dtype=torch.float32)
        _density_kernel[(B, triton.cdiv(N, 128))](
            x, aabb, vol, N, n_tiles, eps, cp, BLK=128, T=BJ, num_warps=4)

        blur = torch.empty(B, N, C, device=x.device, dtype=torch.float32)
        grad_s = torch.empty(B, N, C, 2, device=x.device, dtype=torch.float32)
        grad_rho = torch.empty(B, N, 2, device=x.device, dtype=torch.float32)
        sgw = torch.empty(B, N, 2, device=x.device, dtype=torch.float32)
        _perception_kernel[(B, triton.cdiv(N, BI))](
            x, s, vol, aabb, blur, grad_s, grad_rho, sgw,
            N, C, n_tiles, eps, cp, cs, BLK=BI, T=BJ, BC=BC, num_warps=4)
        ctx.save_for_backward(x, vol, sgw, aabb)
        ctx.consts = (eps, C)
        return blur, grad_s, grad_rho

    @staticmethod
    def backward(ctx, d_blur, d_grad, d_grho):
        x, vol, sgw, aabb = ctx.saved_tensors
        eps, C = ctx.consts
        B, N = vol.shape
        if d_blur is None:
            d_blur = x.new_zeros(B, N, C)
        if d_grad is None:
            d_grad = x.new_zeros(B, N, C, 2)
        ds = torch.empty(B, N, C, device=x.device, dtype=torch.float32)
        _perception_bwd_kernel[(B, triton.cdiv(N, BI))](
            x, vol, d_blur.contiguous(), d_grad.contiguous(), sgw, aabb, ds,
            N, C, aabb.shape[1], eps,
            poly6_normalization(eps), spiky_normalization(eps),
            BLK=BI, T=BJ, BC=max(16, triton.next_power_of_2(C)), num_warps=4)
        return None, ds, None


# --- fused training step ---

@triton.jit
def _kmap(kk, C):
    # Planar z column -> checkpoint (interleaved) column for W1 loads.
    return tl.where(kk < 2 * C, kk,
                    tl.where(kk < 3 * C, 2 * C + 2 * (kk - 2 * C),
                             tl.where(kk < 4 * C, 2 * C + 2 * (kk - 3 * C) + 1,
                                      kk)))


@triton.jit
def _update_kernel(
    x_ptr, s_ptr, y_ptr, x1_ptr, s1_ptr, mask_ptr, dxn_ptr, seed_ptr,
    N, C, a, p,
    BLK: tl.constexpr, YPAD: tl.constexpr,
):
    # y = [y_dx (2) | y_ds (C)] -> bounded dx, philox mask, Euler update.
    seed = tl.load(seed_ptr)
    b = tl.program_id(0)
    off = tl.program_id(1) * BLK + tl.arange(0, BLK)
    m = off < N
    oo = tl.arange(0, YPAD)
    mo = oo < C + 2

    y = tl.load(y_ptr + (b * N + off[:, None]) * (C + 2) + oo[None, :],
                mask=m[:, None] & mo[None, :], other=0.0)
    y0 = tl.sum(tl.where(oo[None, :] == 0, y, 0.0), axis=1)
    y1 = tl.sum(tl.where(oo[None, :] == 1, y, 0.0), axis=1)
    n = tl.sqrt(y0 * y0 + y1 * y1)
    scale = a / (1.0 + n)
    dx0 = y0 * scale
    dx1 = y1 * scale
    tl.atomic_add(dxn_ptr, tl.sum(tl.where(m, n * scale, 0.0)))

    fire = (tl.rand(seed, b * N + off) < p).to(tl.float32)
    tl.store(mask_ptr + b * N + off, fire, mask=m)
    xr = x_ptr + (b * N + off) * 2
    tl.store(x1_ptr + (b * N + off) * 2 + 0,
             tl.load(xr + 0, mask=m, other=0.0) + dx0 * fire, mask=m)
    tl.store(x1_ptr + (b * N + off) * 2 + 1,
             tl.load(xr + 1, mask=m, other=0.0) + dx1 * fire, mask=m)

    # s1 = s + y_ds * fire (pointer-shifted: y column o holds ds channel o-2)
    ms = m[:, None] & (oo[None, :] >= 2) & mo[None, :]
    s_y = tl.load(s_ptr + (b * N + off[:, None]) * C + (oo[None, :] - 2),
                  mask=ms, other=0.0)
    tl.store(s1_ptr + (b * N + off[:, None]) * C + (oo[None, :] - 2),
             s_y + y * fire[:, None], mask=ms)


@triton.jit
def _update_bwd_kernel(
    dx1g_ptr, ds1g_ptr, ddxn_ptr, mask_ptr, y_ptr,
    dy_ptr,
    N, C, a, inv_bn,
    BLK: tl.constexpr, YPAD: tl.constexpr,
):
    # Assemble dL/dy: masked ds path plus the transposed dx-bound Jacobian
    # J^T u = a [u/(1+n) - y (y.u)/(n (1+n)^2)] and the mean-|dx| term.
    b = tl.program_id(0)
    off = tl.program_id(1) * BLK + tl.arange(0, BLK)
    m = off < N
    oo = tl.arange(0, YPAD)
    mo = oo < C + 2

    ddxn = tl.load(ddxn_ptr)
    fire = tl.load(mask_ptr + b * N + off, mask=m, other=0.0)
    y = tl.load(y_ptr + (b * N + off[:, None]) * (C + 2) + oo[None, :],
                mask=m[:, None] & mo[None, :], other=0.0)
    y0 = tl.sum(tl.where(oo[None, :] == 0, y, 0.0), axis=1)
    y1 = tl.sum(tl.where(oo[None, :] == 1, y, 0.0), axis=1)
    g0 = tl.load(dx1g_ptr + (b * N + off) * 2 + 0, mask=m, other=0.0)
    g1 = tl.load(dx1g_ptr + (b * N + off) * 2 + 1, mask=m, other=0.0)

    n = tl.sqrt(y0 * y0 + y1 * y1)
    ns = tl.maximum(n, 1e-12)
    scale = a / (1.0 + n)
    dx0 = y0 * scale
    dx1 = y1 * scale
    dnorm = n * scale
    dsafe = tl.maximum(dnorm, 1e-12)
    u0 = g0 * fire + ddxn * inv_bn * dx0 / dsafe
    u1 = g1 * fire + ddxn * inv_bn * dx1 / dsafe
    yu = y0 * u0 + y1 * u1
    quad = a * yu / (ns * (1.0 + n) * (1.0 + n))
    dy0 = scale * u0 - quad * y0
    dy1 = scale * u1 - quad * y1

    ms = m[:, None] & (oo[None, :] >= 2) & mo[None, :]
    ds1 = tl.load(ds1g_ptr + (b * N + off[:, None]) * C + (oo[None, :] - 2),
                  mask=ms, other=0.0)
    dy = ds1 * fire[:, None]
    dy += tl.where(oo[None, :] == 0, dy0[:, None], 0.0)
    dy += tl.where(oo[None, :] == 1, dy1[:, None], 0.0)
    tl.store(dy_ptr + (b * N + off[:, None]) * (C + 2) + oo[None, :],
             tl.where(mo[None, :], dy, 0.0), mask=m[:, None] & mo[None, :])


@triton.jit
def _split_ln_bwd_kernel(
    dz_ptr, raws_ptr, ds1g_ptr,
    dsdir_ptr, dblur_ptr, dgrad_ptr,
    N, C, coef_s,
    BLK: tl.constexpr, BC: tl.constexpr,
):
    # Split dz (planar) and apply the log-normalize Jacobian to the grad_s
    # branch: J u = g u + (g'(n)/n) (v.u) v, with v the saved pre-LN vector.
    b = tl.program_id(0)
    off = tl.program_id(1) * BLK + tl.arange(0, BLK)
    m = off < N
    cc = tl.arange(0, BC)
    mc = m[:, None] & (cc[None, :] < C)
    ZD = 4 * C + 2

    zrow = dz_ptr + (b * N + off[:, None]) * ZD + cc[None, :]
    ds1 = tl.load(ds1g_ptr + (b * N + off[:, None]) * C + cc[None, :],
                  mask=mc, other=0.0)
    # s1 identity path + z's raw-state columns
    tl.store(dsdir_ptr + (b * N + off[:, None]) * C + cc[None, :],
             ds1 + tl.load(zrow, mask=mc, other=0.0), mask=mc)
    tl.store(dblur_ptr + (b * N + off[:, None]) * C + cc[None, :],
             tl.load(zrow + C, mask=mc, other=0.0), mask=mc)

    u0 = tl.load(zrow + 2 * C, mask=mc, other=0.0)
    u1 = tl.load(zrow + 3 * C, mask=mc, other=0.0)
    rr = raws_ptr + ((b * N + off[:, None]) * C + cc[None, :]) * 2
    v0 = tl.load(rr + 0, mask=mc, other=0.0)
    v1 = tl.load(rr + 1, mask=mc, other=0.0)

    n = tl.sqrt(v0 * v0 + v1 * v1)
    ns = tl.maximum(n, 1e-12)
    g = tl.log(1.0 + n) / ns
    gp = (n / (1.0 + n) - tl.log(1.0 + n)) / (ns * ns)
    vu = v0 * u0 + v1 * u1
    dv0 = coef_s * (g * u0 + gp / ns * vu * v0)
    dv1 = coef_s * (g * u1 + gp / ns * vu * v1)
    gr = dgrad_ptr + ((b * N + off[:, None]) * C + cc[None, :]) * 2
    tl.store(gr + 0, dv0, mask=mc)
    tl.store(gr + 1, dv1, mask=mc)


_KMAP_CACHE = {}


def _kmaps(C, device):
    # km[k] = checkpoint column of planar column k; inv is its inverse.
    if C not in _KMAP_CACHE:
        ZD = 4 * C + 2
        km = []
        for k in range(ZD):
            if k < 2 * C:
                km.append(k)
            elif k < 3 * C:
                km.append(2 * C + 2 * (k - 2 * C))
            elif k < 4 * C:
                km.append(2 * C + 2 * (k - 3 * C) + 1)
            else:
                km.append(k)
        inv = [0] * ZD
        for k, r in enumerate(km):
            inv[r] = k
        _KMAP_CACHE[C] = (torch.tensor(km, device=device),
                          torch.tensor(inv, device=device))
    return _KMAP_CACHE[C]


def _kmap_forward(C, device):
    return _kmaps(C, device)[0]


def _kmap_inverse(C, device):
    return _kmaps(C, device)[1]


def _forward_impl(x, s, w1, b1, w2, eps, coef_s, coef_r, a, p, seed):
    x, s = x.contiguous(), s.contiguous()
    B, N, C = s.shape
    BC = max(16, triton.next_power_of_2(C))
    cp, cs = poly6_normalization(eps), spiky_normalization(eps)

    aabb = _tile_aabbs(x)
    n_tiles = aabb.shape[1]
    vol = torch.empty(B, N, device=x.device, dtype=torch.float32)
    _density_kernel[(B, triton.cdiv(N, 128))](
        x, aabb, vol, N, n_tiles, eps, cp, BLK=128, T=BJ, num_warps=4)

    z = torch.empty(B, N, 4 * C + 2, device=x.device, dtype=torch.float32)
    raws = torch.empty(B, N, C, 2, device=x.device, dtype=torch.float32)
    sgw = torch.empty(B, N, 2, device=x.device, dtype=torch.float32)
    _perception_z_kernel[(B, triton.cdiv(N, BI))](
        x, s, vol, aabb, z, raws, sgw, N, C, n_tiles, eps, cp, cs,
        coef_s, coef_r, BLK=BI, T=BJ, BC=BC, num_warps=4)

    w1p = w1.index_select(1, _kmap_forward(C, x.device))  # planar columns
    zf = z.reshape(-1, 4 * C + 2)
    h = torch.addmm(b1, zf, w1p.T).relu_()
    y = (h @ w2.T).view(B, N, C + 2)

    x1 = torch.empty_like(x)
    s1 = torch.empty_like(s)
    mask = torch.empty(B, N, device=x.device, dtype=torch.float32)
    dxn = torch.zeros((), device=x.device, dtype=torch.float32)
    seed_t = seed if torch.is_tensor(seed) else torch.full(
        (), seed, device=x.device, dtype=torch.int64)
    _update_kernel[(B, triton.cdiv(N, 128))](
        x, s, y, x1, s1, mask, dxn, seed_t, N, C, a, p,
        BLK=128, YPAD=YP, num_warps=4)
    return (x1, s1, dxn / (B * N), z, h.view(B, N, HP), y,
            vol, sgw, aabb, raws, mask)


class _FusedStep(torch.autograd.Function):
    # Plain autograd.Function: nothing here needs dynamo tracing, and unlike
    # torch.library ops it can save intermediates without emitting them as
    # differentiable outputs (whose zero-grads would be materialized each
    # backward).

    @staticmethod
    def forward(ctx, x, s, w1, b1, w2, eps, coef_s, coef_r, a, p, seed):
        (x1, s1, dxn, z, h, y, vol, sgw, aabb, raws,
         mask) = _forward_impl(x, s, w1, b1, w2, eps, coef_s, coef_r, a, p, seed)
        ctx.save_for_backward(x, w1, w2, z, h, y, vol, sgw, aabb, raws, mask)
        ctx.consts = (eps, coef_s, a, s.shape[-1])
        return x1, s1, dxn

    @staticmethod
    def backward(ctx, dx1g, ds1g, ddxn):
        x, w1, w2, z, h, y, vol, sgw, aabb, raws, mask = ctx.saved_tensors
        eps, coef_s, a, C = ctx.consts
        B, N = mask.shape
        BC = max(16, triton.next_power_of_2(C))
        ZD = 4 * C + 2
        if dx1g is None:
            dx1g = x.new_zeros(B, N, 2)
        if ds1g is None:
            ds1g = x.new_zeros(B, N, C)
        if ddxn is None:
            ddxn = x.new_zeros(())
        dx1g, ds1g = dx1g.contiguous(), ds1g.contiguous()

        dy = torch.empty(B, N, C + 2, device=x.device, dtype=torch.float32)
        _update_bwd_kernel[(B, triton.cdiv(N, 128))](
            dx1g, ds1g, ddxn, mask, y, dy, N, C, a, 1.0 / (B * N),
            BLK=128, YPAD=YP, num_warps=4)

        # MLP backward via cuBLAS
        dyf = dy.reshape(-1, C + 2)
        hf = h.reshape(-1, HP)
        dpre = (dyf @ w2) * (hf > 0)
        w1p = w1.index_select(1, _kmap_forward(C, x.device))
        dz = (dpre @ w1p).view(B, N, ZD).contiguous()

        dsdir = torch.empty(B, N, C, device=x.device, dtype=torch.float32)
        dblur = torch.empty(B, N, C, device=x.device, dtype=torch.float32)
        dgrad = torch.empty(B, N, C, 2, device=x.device, dtype=torch.float32)
        _split_ln_bwd_kernel[(B, triton.cdiv(N, 128))](
            dz, raws, ds1g, dsdir, dblur, dgrad, N, C, coef_s,
            BLK=128, BC=BC, num_warps=4)

        ds_pairs = torch.empty(B, N, C, device=x.device, dtype=torch.float32)
        _perception_bwd_kernel[(B, triton.cdiv(N, BI))](
            x, vol, dblur, dgrad, sgw, aabb, ds_pairs,
            N, C, aabb.shape[1], eps,
            poly6_normalization(eps), spiky_normalization(eps),
            BLK=BI, T=BJ, BC=BC, num_warps=4)

        dw1 = (dpre.T @ z.reshape(-1, ZD))[:, _kmap_inverse(C, x.device)]
        db1 = dpre.sum(0)
        dw2 = dyf.T @ hf
        return (dx1g, dsdir + ds_pairs, dw1, db1, dw2,
                None, None, None, None, None, None)



def fused_step(model, x, s, update_prob, seed):
    """One NPA step through the fused op. Returns (x1, s1, dx_norm_mean)."""
    eps = model._eps0
    coef = 1.0  # eps == eps0 in training and eval rollouts
    return _FusedStep.apply(
        x.contiguous(), s.contiguous(), model.model[0].weight,
        model.model[0].bias, model.model[2].weight, eps, coef,
        coef**3 / x.shape[1], model._alpha * eps, update_prob, seed)


class _Instance:
    __slots__ = ("fwd", "bwd", "xin", "sin", "x1", "s1", "dxn", "chained",
                 "dx1g", "ds1g", "ddxn", "ds_out", "dw1", "db1", "dw2")


class GraphedStepPool:
    """CUDA-graph instances of the fused step, one per rollout position.

    Instance t is captured reading instance t-1's output buffers directly
    (no copies mid-chain); sort-boundary instances own input statics that
    the autograd Function copies into. Each instance's backward graph writes
    its own input- and parameter-gradient statics, which Function.backward
    returns so autograd performs the cross-step accumulation itself. A
    shared device seed tensor advances inside every captured forward, so
    replays draw fresh stochastic masks.
    """

    def __init__(self, model, x, s, update_prob, n_steps, sort_interval):
        eps, a = model._eps0, model._alpha * model._eps0
        w1 = model.model[0].weight
        b1 = model.model[0].bias
        w2 = model.model[2].weight
        B, N, C = s.shape
        self.seed = torch.zeros((), device=x.device, dtype=torch.int64)
        self.instances = []
        torch.cuda.synchronize()
        for t in range(n_steps):
            inst = _Instance()
            inst.chained = t % sort_interval != 0
            if inst.chained:
                xin, sin = self.instances[-1].x1, self.instances[-1].s1
            else:
                xin, sin = torch.empty_like(x), torch.empty_like(s)
            inst.xin, inst.sin = xin, sin

            def fwd_body():
                out = _forward_impl(xin, sin, w1, b1, w2, eps, 1.0, 1.0 / N,
                                    a, update_prob, self.seed)
                self.seed += 1
                return out

            for _ in range(3):  # warmup on a side stream
                s_side = torch.cuda.Stream()
                s_side.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(s_side):
                    saved = fwd_body()
                torch.cuda.current_stream().wait_stream(s_side)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                saved = fwd_body()
            inst.fwd = g
            (inst.x1, inst.s1, inst.dxn, z, h, y, vol, sgw, aabb, raws,
             mask) = saved

            inst.dx1g = torch.zeros_like(x)
            inst.ds1g = torch.zeros_like(s)
            inst.ddxn = torch.zeros((), device=x.device)

            def bwd_body():
                dy = torch.empty(B, N, C + 2, device=x.device)
                _update_bwd_kernel[(B, triton.cdiv(N, 128))](
                    inst.dx1g, inst.ds1g, inst.ddxn, mask, y, dy,
                    N, C, a, 1.0 / (B * N), BLK=128, YPAD=YP, num_warps=4)
                dyf = dy.reshape(-1, C + 2)
                hf = h.reshape(-1, HP)
                dpre = (dyf @ w2) * (hf > 0)
                w1p = w1.index_select(1, _kmap_forward(C, x.device))
                dz = (dpre @ w1p).view(B, N, 4 * C + 2).contiguous()
                dsdir = torch.empty(B, N, C, device=x.device)
                dblur = torch.empty(B, N, C, device=x.device)
                dgrad = torch.empty(B, N, C, 2, device=x.device)
                _split_ln_bwd_kernel[(B, triton.cdiv(N, 128))](
                    dz, raws, inst.ds1g, dsdir, dblur, dgrad, N, C, 1.0,
                    BLK=128, BC=max(16, triton.next_power_of_2(C)), num_warps=4)
                ds_pairs = torch.empty(B, N, C, device=x.device)
                _perception_bwd_kernel[(B, triton.cdiv(N, BI))](
                    inst.xin, vol, dblur, dgrad, sgw, aabb, ds_pairs,
                    N, C, aabb.shape[1], eps,
                    poly6_normalization(eps), spiky_normalization(eps),
                    BLK=BI, T=BJ,
                    BC=max(16, triton.next_power_of_2(C)), num_warps=4)
                return (dsdir + ds_pairs,
                        (dpre.T @ z.reshape(-1, 4 * C + 2))[
                            :, _kmap_inverse(C, x.device)],
                        dpre.sum(0), dyf.T @ hf)

            for _ in range(3):
                s_side = torch.cuda.Stream()
                s_side.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(s_side):
                    grads = bwd_body()
                torch.cuda.current_stream().wait_stream(s_side)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                grads = bwd_body()
            inst.bwd = g
            inst.ds_out, inst.dw1, inst.db1, inst.dw2 = grads
            self.instances.append(inst)
        torch.cuda.synchronize()


class _GraphedStep(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inst, x, s, w1, b1, w2):
        if not inst.chained:
            inst.xin.copy_(x)
            inst.sin.copy_(s)
        inst.fwd.replay()
        ctx.inst = inst
        return inst.x1, inst.s1, inst.dxn

    @staticmethod
    def backward(ctx, dx1g, ds1g, ddxn):
        inst = ctx.inst
        inst.dx1g.copy_(dx1g)
        inst.ds1g.copy_(ds1g)
        inst.ddxn.copy_(ddxn)
        inst.bwd.replay()
        return None, dx1g, inst.ds_out, inst.dw1, inst.db1, inst.dw2


_POOL = None
_POOL_KEY = None


def graphed_rollout(model, x, s, n_steps, update_prob, sort_interval,
                    spatial_sort):
    """Rollout via CUDA-graph replays. Caller gates on grad mode/shape."""
    global _POOL, _POOL_KEY
    key = (id(model.model[0].weight), x.shape, update_prob, sort_interval)
    if _POOL_KEY != key or len(_POOL.instances) < n_steps:
        _POOL = GraphedStepPool(model, x, s, update_prob,
                                max(n_steps, 96), sort_interval)
        _POOL_KEY = key
    w1 = model.model[0].weight
    b1 = model.model[0].bias
    w2 = model.model[2].weight
    sum_dx = torch.zeros((), device=x.device)
    for t in range(n_steps):
        if t % sort_interval == 0:
            x, s = spatial_sort(x, s, model._eps0)
        x, s, dxn = _GraphedStep.apply(_POOL.instances[t], x, s, w1, b1, w2)
        sum_dx = sum_dx + dxn
    return x, s, sum_dx
