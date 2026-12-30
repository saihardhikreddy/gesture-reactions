"""Animated full-screen reaction effects drawn onto BGR video frames with OpenCV.

The look follows Apple's video-call Reactions: glossy 3D sprites, springy
motion, additive glow and a light colour grade on the scene behind.

Everything that is expensive (3D shading, supersampling, blur) happens once
when a sprite is first needed and is cached per frame height, so drawing an
effect only blends small pre-rendered images and a few cheap full-frame passes.
Call ``EffectPlayer.preload(w, h)`` at startup to build every sprite up front.
"""

from __future__ import annotations

import math
import random
import re

import cv2
import numpy as np

from gestures import (
    ALL_REACTIONS,
    REACTION_BALLOONS,
    REACTION_CONFETTI,
    REACTION_FIREWORKS,
    REACTION_HEARTS,
    REACTION_LASERS,
    REACTION_RAIN,
    REACTION_THUMBS_DOWN,
    REACTION_THUMBS_UP,
)

# ---------------------------------------------------------------- easing


def clamp01(x: float) -> float:
    return 0.0 if x < 0 else 1.0 if x > 1 else x


def lerp(a: float, b: float, t: float) -> float:
    """Linear interpolation between a and b with normalized weight t."""
    return a + (b - a) * t


def smoothstep(x: float) -> float:
    x = clamp01(x)
    return x * x * (3 - 2 * x)


def ease_out_cubic(x: float) -> float:
    return 1 - (1 - clamp01(x)) ** 3


def ease_in_cubic(x: float) -> float:
    return clamp01(x) ** 3


def ease_in_out_sine(x: float) -> float:
    return 0.5 - 0.5 * math.cos(math.pi * clamp01(x))


def ease_out_back(x: float, overshoot: float = 1.70158) -> float:
    """Ease out that shoots past 1 and settles back."""
    x = clamp01(x) - 1
    return 1 + (overshoot + 1) * x ** 3 + overshoot * x ** 2


def spring(t: float, frequency: float = 2.0, damping: float = 6.0) -> float:
    """Damped spring going from 0 to 1 over time t (seconds): overshoots, wobbles, settles."""
    if t <= 0:
        return 0.0
    return 1 - math.exp(-damping * t) * math.cos(2 * math.pi * frequency * t)


def fade(t: float, duration: float, fade_in: float, fade_out: float) -> float:
    """0..1 intensity that eases in at the start and out at the end."""
    a = smoothstep(t / fade_in) if fade_in > 0 else 1.0
    b = smoothstep((duration - t) / fade_out) if fade_out > 0 else 1.0
    return min(a, b) if t < duration else 0.0


# ---------------------------------------------------------------- compositing


def _region(shape, x0: int, y0: int, w: int, h: int):
    """Frame and sprite slices for a w*h sprite placed at (x0, y0), or None if off-screen."""
    fh, fw = shape[:2]
    fx0, fy0 = max(x0, 0), max(y0, 0)
    fx1, fy1 = min(x0 + w, fw), min(y0 + h, fh)
    if fx0 >= fx1 or fy0 >= fy1:
        return None
    return ((slice(fy0, fy1), slice(fx0, fx1)),
            (slice(fy0 - y0, fy1 - y0), slice(fx0 - x0, fx1 - x0)))


def transform(sprite: np.ndarray, scale=1.0, angle=0.0, sx=1.0):
    """Resize (sx squashes horizontally) and rotate (degrees, counter-clockwise) a
    sprite in a single warp."""
    h, w = sprite.shape[:2]
    if w * scale * sx < 1 or h * scale < 1:
        return None
    if abs(angle) <= 0.3:
        if abs(scale - 1) < 1e-3 and abs(sx - 1) < 1e-3:
            return sprite
        interp = cv2.INTER_AREA if scale < 0.5 else cv2.INTER_LINEAR
        return cv2.resize(sprite, (max(1, round(w * scale * sx)), max(1, round(h * scale))),
                          interpolation=interp)
    r = math.radians(angle)
    c, s = math.cos(r), math.sin(r)
    a, b = scale * sx, scale
    # Forward map: scale about the centre, then rotate (y points down, so negate the sine).
    m = np.array([[a * c, b * s, 0.0], [-a * s, b * c, 0.0]], np.float32)
    nw = int(abs(a * c) * w + abs(b * s) * h) + 2
    nh = int(abs(a * s) * w + abs(b * c) * h) + 2
    m[:, 2] = (nw / 2, nh / 2) - m[:, :2] @ np.array([w / 2, h / 2], np.float32)
    return cv2.warpAffine(sprite, m, (nw, nh), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=0)


_PLANES: dict[int, tuple] = {}
_CACHED_IDS: set[int] = set()  # long-lived sprites, whose split planes are worth keeping


def _planes(sprite: np.ndarray):
    """Colour and 3-channel alpha of a BGRA sprite; kept for cached (untransformed) sprites."""
    hit = _PLANES.get(id(sprite))
    if hit is not None and hit[0] is sprite:
        return hit[1], hit[2]
    b, g, r, a = cv2.split(sprite)
    planes = cv2.merge([b, g, r]), cv2.merge([a, a, a])
    if id(sprite) in _CACHED_IDS:
        _PLANES[id(sprite)] = (sprite, *planes)
    return planes


def blit(frame: np.ndarray, sprite: np.ndarray, cx: float, cy: float,
         scale=1.0, alpha=1.0, angle=0.0, sx=1.0):
    """Alpha-composite a premultiplied BGRA sprite centred at (cx, cy)."""
    if alpha <= 0.004:
        return
    sp = transform(sprite, scale, angle, sx)
    if sp is None:
        return
    h, w = sp.shape[:2]
    r = _region(frame.shape, int(round(cx - w / 2)), int(round(cy - h / 2)), w, h)
    if r is None:
        return
    dst, src = r
    rgb, a3 = _planes(sp)
    rgb, a3 = rgb[src], a3[src]
    roi = frame[dst]
    covered = cv2.multiply(roi, a3, scale=alpha / 255)
    if alpha < 0.996:
        rgb = cv2.convertScaleAbs(rgb, alpha=alpha)
    frame[dst] = cv2.add(cv2.subtract(roi, covered), rgb)


def add_light(frame: np.ndarray, sprite: np.ndarray, cx: float, cy: float, gain=1.0, scale=1.0):
    """Additively blend a BGR light sprite (black = no light) centred at (cx, cy)."""
    if gain <= 0.004:
        return
    sp = transform(sprite, scale)
    if sp is None:
        return
    h, w = sp.shape[:2]
    r = _region(frame.shape, int(round(cx - w / 2)), int(round(cy - h / 2)), w, h)
    if r is None:
        return
    dst, src = r
    frame[dst] = cv2.addWeighted(frame[dst], 1.0, sp[src], gain, 0)


def add_layer(frame: np.ndarray, layer: np.ndarray, gain=1.0, bloom=0.0, bloom_size=0.012):
    """Additively blend a light layer (any resolution) onto the frame, with optional bloom.

    The bloom is blurred at 1/8 of the frame size, so it costs well under a millisecond.
    """
    if gain <= 0.004:
        return
    fh, fw = frame.shape[:2]
    if bloom > 0:
        sw, sh = max(1, fw // 8), max(1, fh // 8)
        small = cv2.resize(layer, (sw, sh), interpolation=cv2.INTER_AREA)
        sigma = max(0.8, bloom_size * fh / 8)
        near = cv2.GaussianBlur(small, (0, 0), sigma)
        far = cv2.GaussianBlur(small, (0, 0), sigma * 3.5)
        halo = cv2.addWeighted(near, bloom, far, bloom * 0.9, 0)
        lh, lw = layer.shape[:2]
        layer = cv2.add(layer, cv2.resize(halo, (lw, lh), interpolation=cv2.INTER_LINEAR))
    if layer.shape[:2] != (fh, fw):
        layer = cv2.resize(layer, (fw, fh), interpolation=cv2.INTER_LINEAR)
    cv2.addWeighted(frame, 1.0, layer, gain, 0, dst=frame)


_VIGNETTES: dict[tuple[int, int], np.ndarray] = {}


def _vignette(w: int, h: int) -> np.ndarray:
    """How much each pixel darkens at full vignette strength (0 centre .. 255 corners)."""
    key = (w, h)
    if key not in _VIGNETTES:
        y = np.linspace(-1, 1, h, dtype=np.float32)[:, None]
        x = np.linspace(-1, 1, w, dtype=np.float32)[None, :]
        d = np.sqrt(x * x * 0.8 + y * y) / math.sqrt(1.8)
        v = np.clip((d - 0.25) / 0.75, 0, 1) ** 1.5
        v8 = (v * 255).astype(np.uint8)
        _VIGNETTES[key] = cv2.merge([v8, v8, v8])
    return _VIGNETTES[key]


_LUMA = np.array([0.114, 0.587, 0.299], np.float32)  # BGR


def grade(frame: np.ndarray, amount: float, gain=(1.0, 1.0, 1.0), lift=(0, 0, 0),
          contrast=1.0, desaturate=0.0, vignette=0.0):
    """Colour-grade the whole frame in place: per-channel gain/lift (BGR), contrast,
    desaturation and a vignette, all scaled by ``amount`` (0..1) so it can fade.

    Gain, lift, contrast and desaturation are one 3x4 colour matrix, so the
    grade costs a single pass (plus one for the vignette)."""
    if amount <= 0.004:
        return
    mix = (1 - desaturate) * np.eye(3, dtype=np.float32) + desaturate * np.tile(_LUMA, (3, 1))
    g = np.asarray(gain, np.float32)
    m = g[:, None] * contrast * mix
    offset = g * 128 * (1 - contrast) + np.asarray(lift, np.float32)
    m = (1 - amount) * np.eye(3, dtype=np.float32) + amount * m
    cv2.transform(frame, np.hstack([m, (amount * offset)[:, None]]), dst=frame)
    if vignette > 0:
        dark = cv2.multiply(frame, _vignette(frame.shape[1], frame.shape[0]),
                            scale=vignette * amount / 255)
        cv2.subtract(frame, dark, dst=frame)


# ---------------------------------------------------------------- sprite shading

_SPRITES: dict[tuple, np.ndarray] = {}


def cached(key: tuple, build):
    """Return the sprite stored under key, building it on first use."""
    sprite = _SPRITES.get(key)
    if sprite is None:
        sprite = _SPRITES[key] = build()
        _CACHED_IDS.add(id(sprite))
    return sprite


def _norm(v):
    v = np.asarray(v, np.float32)
    return v / np.linalg.norm(v)


def inflate(mask: np.ndarray, color: np.ndarray, bevel=1.0, ambient=0.45, diffuse=0.7,
            specular=0.8, shininess=30.0, rim=0.3, light=(-0.45, -0.75, 0.6)) -> np.ndarray:
    """Shade a flat shape as if it were a puffy 3D object.

    mask: HxW float 0..1. color: HxWx3 float 0..1 (BGR). The shape's distance
    to its edge becomes a rounded height map (bevel 1 = full dome, smaller =
    flat top with rounded edges), whose normals are lit with diffuse, specular
    and rim terms. Returns HxWx3 float BGR.
    """
    dist = cv2.distanceTransform((mask > 0.5).astype(np.uint8), cv2.DIST_L2, 5)
    radius = max(1.0, float(dist.max()) * bevel)
    t = np.clip(dist / radius, 0, 1)
    height = np.sqrt(1 - (1 - t) ** 2) * radius
    height = cv2.GaussianBlur(height, (0, 0), max(1.0, radius * 0.08))
    gx = cv2.Sobel(height, cv2.CV_32F, 1, 0, ksize=3) / 8
    gy = cv2.Sobel(height, cv2.CV_32F, 0, 1, ksize=3) / 8
    nz = 1 / np.sqrt(gx * gx + gy * gy + 1)
    nx, ny = -gx * nz, -gy * nz
    lx, ly, lz = _norm(light)
    hx, hy, hz = _norm((lx, ly, lz + 1))
    lambert = np.clip(nx * lx + ny * ly + nz * lz, 0, 1)
    spec = np.clip(nx * hx + ny * hy + nz * hz, 0, 1) ** shininess
    fresnel = (1 - nz) ** 2
    shade = (ambient + diffuse * lambert)[..., None]
    out = color * shade + (specular * spec)[..., None] + (rim * fresnel)[..., None] * (0.5 + color)
    return np.clip(out, 0, 1)


def soft_ellipse(shape, cx, cy, rx, ry, angle=0.0, blur=0.0) -> np.ndarray:
    """HxW float mask with a filled, optionally feathered ellipse."""
    m = np.zeros(shape[:2], np.float32)
    cv2.ellipse(m, (int(cx), int(cy)), (max(1, int(rx)), max(1, int(ry))), angle, 0, 360, 1.0,
                -1, cv2.LINE_AA)
    if blur > 0:
        m = cv2.GaussianBlur(m, (0, 0), blur)
    return m


def finish_sprite(color: np.ndarray, alpha: np.ndarray, ss: int, shadow=0.0,
                  shadow_offset=0.06, shadow_blur=0.05, blur=0.0, glow=None) -> np.ndarray:
    """Premultiply, add a soft drop shadow (and optional outer glow), then
    downsample a supersampled render by ``ss`` into a uint8 BGRA sprite."""
    h, w = alpha.shape
    rgb = color * alpha[..., None]
    a = alpha.copy()
    if glow is not None:
        gcolor, gstrength, gsize = glow
        g = cv2.GaussianBlur(alpha, (0, 0), gsize * h) * gstrength
        rgb = rgb + np.asarray(gcolor, np.float32) * (g * (1 - a))[..., None]
        a = a + g * (1 - a)
    if shadow > 0:
        dy = int(shadow_offset * h)
        sh = np.zeros_like(alpha)
        sh[dy:] = alpha[: h - dy]
        sh = cv2.GaussianBlur(sh, (0, 0), shadow_blur * h) * shadow
        a = a + sh * (1 - a)
    out = np.dstack([rgb, a])
    if blur > 0:
        out = cv2.GaussianBlur(out, (0, 0), blur * h)
    out = cv2.resize(out, (max(1, w // ss), max(1, h // ss)), interpolation=cv2.INTER_AREA)
    return (np.clip(out, 0, 1) * 255 + 0.5).astype(np.uint8)


def glow_dot(size: int, color=(255, 255, 255), falloff=2.5) -> np.ndarray:
    """BGR light sprite: a soft round glow for additive blending."""
    def build():
        r = np.linspace(-1, 1, size, dtype=np.float32)
        d2 = r[None, :] ** 2 + r[:, None] ** 2
        v = np.exp(-d2 * falloff * 2) * np.clip(1 - d2, 0, 1)
        return (v[..., None] * np.asarray(color, np.float32)).clip(0, 255).astype(np.uint8)
    return cached(("glow", size, tuple(color), falloff), build)


def sparkle(size: int, color=(255, 250, 240)) -> np.ndarray:
    """BGR light sprite: a four-pointed twinkle star with a soft core."""
    def build():
        r = np.linspace(-1, 1, size, dtype=np.float32)
        x, y = r[None, :], r[:, None]
        d2 = x * x + y * y
        rays = (np.exp(-(y * y) / 0.0012) * np.clip(1 - np.abs(x), 0, 1) ** 2.5
                + np.exp(-(x * x) / 0.0012) * np.clip(1 - np.abs(y), 0, 1) ** 2.5)
        v = rays + np.exp(-d2 / 0.006) + 0.35 * np.exp(-d2 / 0.05)
        return (np.clip(v, 0, 1)[..., None] * np.asarray(color, np.float32)).astype(np.uint8)
    return cached(("sparkle", size, tuple(color)), build)


# -- shapes


def heart_points(cx, cy, size, n=160) -> np.ndarray:
    """Outline of a plump heart, size = width in pixels."""
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    x = 16 * np.sin(t) ** 3
    y = -(13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t) - np.cos(4 * t))
    pts = np.stack([x, y + 2.5], axis=1) * (size / 34.0)
    return pts + (cx, cy)


def heart_sprite(size: int, blur=0.0) -> np.ndarray:
    """Glossy red 3D heart, about size px wide."""
    def build():
        ss = 3
        s = size * ss
        pad = int(s * 0.12)
        cw = s + 2 * pad
        mask = np.zeros((cw, cw), np.float32)
        pts = heart_points(cw / 2, cw / 2, s)
        cv2.fillPoly(mask, [(pts * 16).astype(np.int32)], 1.0, cv2.LINE_AA, shift=4)
        yy = np.linspace(0, 1, cw, dtype=np.float32)[:, None, None]
        top = np.array([110, 80, 255], np.float32) / 255     # BGR: warm pink-red
        bottom = np.array([70, 20, 215], np.float32) / 255   # deeper crimson
        color = np.broadcast_to(top + (bottom - top) * yy, (cw, cw, 3)).copy()
        rgb = inflate(mask, color, bevel=1.0, ambient=0.5, diffuse=0.62, specular=0.55,
                      shininess=24, rim=0.25)
        # The soft "window" reflection on the left lobe that makes it look glossy.
        hl = soft_ellipse(mask.shape, cw / 2 - s * 0.2, cw / 2 - s * 0.14, s * 0.11, s * 0.06,
                          -35, blur=s * 0.012)
        rgb = rgb + (hl * mask * 0.75)[..., None] * (1 - rgb)
        return finish_sprite(rgb, mask, ss, shadow=0.0, blur=blur,
                             glow=((0.45, 0.35, 1.0), 0.3, 0.03))
    return cached(("heart", size, blur), build)


def balloon_sprite(size: int, color, blur=0.0) -> np.ndarray:
    """Shiny latex balloon with knot, size = balloon width in px (sprite is taller)."""
    def build():
        ss = 2
        r = size * ss / 2
        cw, ch = int(r * 2.3), int(r * 3.0)
        cx, cy = cw / 2, ch * 0.45
        t = np.linspace(0, 2 * np.pi, 180, endpoint=False)
        sy = np.sin(t)
        x = cx + r * np.cos(t) * (1 - 0.13 * np.clip(sy, 0, 1) ** 1.5)
        y = cy + r * 1.16 * sy
        mask = np.zeros((ch, cw), np.float32)
        cv2.fillPoly(mask, [(np.stack([x, y], 1) * 16).astype(np.int32)], 1.0, cv2.LINE_AA, shift=4)
        knot_y = cy + r * 1.16
        knot = np.array([[cx - r * 0.13, knot_y + r * 0.17], [cx + r * 0.13, knot_y + r * 0.17],
                         [cx + r * 0.05, knot_y - r * 0.03], [cx - r * 0.05, knot_y - r * 0.03]])
        cv2.fillPoly(mask, [(knot * 16).astype(np.int32)], 1.0, cv2.LINE_AA, shift=4)
        base = np.asarray(color, np.float32) / 255
        col = np.broadcast_to(base, (ch, cw, 3)).copy()
        rgb = inflate(mask, col, bevel=1.0, ambient=0.42, diffuse=0.7, specular=0.9,
                      shininess=45, rim=0.18)
        # Light passing through the latex: a brighter, saturated glow lower right.
        through = soft_ellipse(mask.shape, cx + r * 0.3, cy + r * 0.55, r * 0.5, r * 0.4,
                               0, blur=r * 0.3)
        rgb = rgb + (through * mask * 0.35)[..., None] * base
        win = soft_ellipse(mask.shape, cx - r * 0.42, cy - r * 0.5, r * 0.2, r * 0.32, 25,
                           blur=r * 0.05)
        rgb = rgb + (win * mask * 0.6)[..., None] * (1 - rgb)
        return finish_sprite(np.clip(rgb, 0, 1), mask * 0.96, ss, blur=blur)
    return cached(("balloon", size, tuple(color), blur), build)


def _fbm(h: int, w: int, rng: random.Random, octaves=4) -> np.ndarray:
    """Smooth value noise in 0..1, for natural-looking texture."""
    out = np.zeros((h, w), np.float32)
    amp, total = 1.0, 0.0
    for o in range(octaves):
        gh, gw = 3 * 2 ** o + 1, int(3 * 2 ** o * w / max(h, 1)) + 1
        grid = np.array([[rng.random() for _ in range(gw)] for _ in range(gh)], np.float32)
        out += cv2.resize(grid, (w, h), interpolation=cv2.INTER_CUBIC) * amp
        total += amp
        amp *= 0.5
    return np.clip(out / total, 0, 1)


def cloud_sprite(width: int, height: int, seed=11) -> np.ndarray:
    """A dark rain-cloud ceiling, width x height px, with a soft, billowing underside.

    The cloud is a density field (overlapping puffs times noise). Each pixel is
    lit by how much cloud lies between it and the light above, so the
    underside darkens and thin edges stay bright and wispy."""
    def build():
        ss = 2
        w, h = width * ss, height * ss
        rng = random.Random(seed)
        mask = np.zeros((h, w), np.float32)
        mask[: int(h * 0.22)] = 1
        highlight = np.zeros((h, w), np.float32)
        n = max(8, int(w / (h * 0.16)))
        puffs = [((i + rng.uniform(0.0, 1.0)) / n * 1.1 * w - 0.05 * w, rng.uniform(0.24, 0.36) * h,
                  rng.uniform(0.13, 0.2) * h) for i in range(n)]  # big billows, evenly spread
        puffs += [(rng.uniform(-0.05, 1.05) * w, rng.uniform(0.44, 0.54) * h, rng.uniform(0.05, 0.1) * h)
                  for _ in range(40)]  # smaller lumps along the underside
        for x, y, r in puffs:
            if r < 0.11 * h and mask[max(0, int(y - r * 0.9)), min(w - 1, max(0, int(x)))] < 0.5:
                continue  # only add lumps that hang from the cloud above
            cv2.circle(mask, (int(x), int(y)), int(r), 1.0, -1, cv2.LINE_AA)
            # Each billow catches light on its upper left.
            cv2.circle(highlight, (int(x - r * 0.3), int(y - r * 0.3)), int(r * 0.45), 1.0, -1)
        highlight = cv2.GaussianBlur(highlight, (0, 0), h * 0.045)
        density = cv2.GaussianBlur(mask, (0, 0), h * 0.012) * (0.75 + 0.5 * _fbm(h, w, rng))
        # Light from above and a little from the left: integrate density along that path.
        reach = int(h * 0.07)
        col = np.cumsum(density, axis=0)
        above = col - np.vstack([np.zeros((reach, w), np.float32), col[:-reach]])
        rowc = np.cumsum(density, axis=1)
        left = rowc - np.hstack([np.zeros((h, reach), np.float32), rowc[:, :-reach]])
        lit = np.exp(-(above * 1.0 + left * 0.4) / reach * 1.4)
        lit = cv2.GaussianBlur(lit, (0, 0), h * 0.006)
        yy = np.linspace(0, 1, h, dtype=np.float32)[:, None]
        lit = lit * 0.8 + 0.25 * (1 - yy)  # some sky light from above everywhere
        dark = np.array([70, 65, 63], np.float32) / 255     # BGR
        bright = np.array([185, 178, 175], np.float32) / 255
        texture = 0.92 + 0.16 * _fbm(h, w, rng)
        lit = np.clip(lit + 0.22 * highlight * mask, 0, 1.1)
        color = (dark + (bright - dark) * lit[..., None]) * texture[..., None]
        alpha = np.clip(density * 1.4, 0, 1) ** 0.8 * 0.96
        return finish_sprite(np.clip(color, 0, 1), alpha, ss)
    return cached(("cloud", width, height, seed), build)


# -- emoji (vector paths, shaded at load time)

# Thumbs-up artwork from Twemoji (https://github.com/jdecked/twemoji),
# Copyright Twitter, Inc and other contributors, licensed CC-BY 4.0
# (https://creativecommons.org/licenses/by/4.0/). Changed here: rendered with
# 3D shading and a drop shadow; thumbs-down is the same drawing flipped.
_THUMB_PATHS = [
    ((94, 219, 255),  # BGR of #FFDB5E
     "M34.956 17.916c0-.503-.12-.975-.321-1.404-1.341-4.326-7.619-4.01-16.549-4.221-1.493-.035"
     "-.639-1.798-.115-5.668.341-2.517-1.282-6.382-4.01-6.382-4.498 0-.171 3.548-4.148 12.322"
     "-2.125 4.688-6.875 2.062-6.875 6.771v10.719c0 1.833.18 3.595 2.758 3.885C8.195 34.219 "
     "7.633 36 11.238 36h18.044c1.838 0 3.333-1.496 3.333-3.334 0-.762-.267-1.456-.698-2.018 "
     "1.02-.571 1.72-1.649 1.72-2.899 0-.76-.266-1.454-.696-2.015 1.023-.57 1.725-1.649 "
     "1.725-2.901 0-.909-.368-1.733-.961-2.336.757-.611 1.251-1.535 1.251-2.581z"),
    ((71, 149, 238),  # BGR of #EE9547
     "M23.02 21.249h8.604c1.17 0 2.268-.626 2.866-1.633.246-.415.109-.952-.307-1.199-.415-.247"
     "-.952-.108-1.199.307-.283.479-.806.775-1.361.775h-8.81c-.873 0-1.583-.71-1.583-1.583s.71"
     "-1.583 1.583-1.583H28.7c.483 0 .875-.392.875-.875s-.392-.875-.875-.875h-5.888c-1.838 0"
     "-3.333 1.495-3.333 3.333 0 1.025.475 1.932 1.205 2.544-.615.605-.998 1.445-.998 2.373 0 "
     "1.028.478 1.938 1.212 2.549-.611.604-.99 1.441-.99 2.367 0 1.12.559 2.108 1.409 2.713"
     "-.524.589-.852 1.356-.852 2.204 0 1.838 1.495 3.333 3.333 3.333h5.484c1.17 0 2.269-.625 "
     "2.867-1.632.247-.415.11-.952-.305-1.199-.416-.245-.953-.11-1.199.305-.285.479-.808.776"
     "-1.363.776h-5.484c-.873 0-1.583-.71-1.583-1.583s.71-1.583 1.583-1.583h6.506c1.17 0 "
     "2.27-.626 2.867-1.633.247-.416.11-.953-.305-1.199-.419-.251-.954-.11-1.199.305-.289.487"
     "-.799.777-1.363.777h-7.063c-.873 0-1.583-.711-1.583-1.584s.71-1.583 1.583-1.583h8.091c1.17"
     " 0 2.269-.625 2.867-1.632.247-.415.11-.952-.305-1.199-.417-.246-.953-.11-1.199.305-.289"
     ".486-.799.776-1.363.776H23.02c-.873 0-1.583-.71-1.583-1.583s.709-1.584 1.583-1.584z"),
]

_SVG_TOKEN = re.compile(r"[MmLlHhVvCcSsZz]|[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")


def svg_path_polygons(d: str, steps=10) -> list[np.ndarray]:
    """Flatten an SVG path (M L H V C S Z, absolute and relative) into closed polygons."""
    tokens = _SVG_TOKEN.findall(d)
    polys, cur = [], []
    x = y = sx = sy = 0.0
    last_ctrl = None
    cmd = None
    i = 0

    def num():
        nonlocal i
        i += 1
        return float(tokens[i - 1])

    def cubic(p0, p1, p2, p3):
        t = np.linspace(0, 1, steps + 1)[1:, None]
        return ((1 - t) ** 3 * p0 + 3 * (1 - t) ** 2 * t * p1 + 3 * (1 - t) * t ** 2 * p2
                + t ** 3 * p3)

    while i < len(tokens):
        if tokens[i].isalpha():
            cmd = tokens[i]
            i += 1
            if cmd in "Zz":
                if cur:
                    polys.append(np.array(cur))
                cur, (x, y) = [], (sx, sy)
                continue
        rel = cmd.islower()
        c = cmd.upper()
        if not cur and c != "M":
            # A drawing command straight after Z starts a new subpath at the closed one's start
            # point (SVG spec); without it that point was missing from the next polygon.
            cur = [(x, y)]
        ox, oy = (x, y) if rel else (0.0, 0.0)
        if c == "M":
            if cur:
                polys.append(np.array(cur))
            x, y = ox + num(), oy + num()
            sx, sy = x, y
            cur = [(x, y)]
            cmd = "l" if rel else "L"
            last_ctrl = None
        elif c == "L":
            x, y = ox + num(), oy + num()
            cur.append((x, y))
            last_ctrl = None
        elif c == "H":
            x = (x if rel else 0.0) + num()
            cur.append((x, y))
            last_ctrl = None
        elif c == "V":
            y = (y if rel else 0.0) + num()
            cur.append((x, y))
            last_ctrl = None
        elif c in "CS":
            p0 = np.array([x, y])
            if c == "C":
                p1 = np.array([ox + num(), oy + num()])
            else:
                p1 = 2 * p0 - last_ctrl if last_ctrl is not None else p0
            p2 = np.array([ox + num(), oy + num()])
            p3 = np.array([ox + num(), oy + num()])
            cur.extend(map(tuple, cubic(p0, p1, p2, p3)))
            last_ctrl = p2
            x, y = p3
        else:
            raise ValueError(f"unsupported SVG path command {cmd!r}")
    if cur:
        polys.append(np.array(cur))
    return polys


def thumb_sprite(size: int, up=True) -> np.ndarray:
    """3D-shaded thumbs up/down emoji, size px square."""
    def build():
        ss = 3
        s = size * ss
        pad = int(s * 0.12)
        cw = s + 2 * pad
        k = s / 36.0
        color = np.zeros((cw, cw, 3), np.float32)
        mask = np.zeros((cw, cw), np.float32)
        for bgr, d in _THUMB_PATHS:
            polys = []
            for p in svg_path_polygons(d):
                if not up:
                    p = np.stack([p[:, 0], 36 - p[:, 1]], 1)
                polys.append(((p * k + pad) * 16).astype(np.int32))
            layer = np.zeros((cw, cw), np.float32)
            cv2.fillPoly(layer, polys, 1.0, cv2.LINE_AA, shift=4)
            color = color * (1 - layer[..., None]) + (np.array(bgr, np.float32) / 255) * layer[..., None]
            mask = np.maximum(mask, layer)
        # Slight warm-to-amber gradient for depth before lighting.
        yy = np.linspace(0, 1, cw, dtype=np.float32)[:, None, None]
        color = color * (1.04 - 0.12 * yy)
        rgb = inflate(mask, color, bevel=0.28, ambient=0.66, diffuse=0.42, specular=0.45,
                      shininess=18, rim=0.12)
        return finish_sprite(rgb, mask, ss, shadow=0.35, shadow_offset=0.035, shadow_blur=0.03)
    return cached(("thumb", size, up), build)


def glass_bubble_sprites(size: int):
    """(disc mask, gloss overlay, drop shadow) for a frosted-glass bubble size px wide."""
    def build_mask():
        ss = 3
        s = size * ss
        m = np.zeros((s, s), np.float32)
        cv2.circle(m, (s // 2 * 16, s // 2 * 16), (s // 2 - ss) * 16, 1.0, -1, cv2.LINE_AA, shift=4)
        return cv2.resize(m, (size, size), interpolation=cv2.INTER_AREA)

    def build_gloss():
        ss = 3
        s = size * ss
        c = s / 2
        r = s / 2 - ss
        yy, xx = np.mgrid[0:s, 0:s].astype(np.float32)
        d = np.sqrt((xx - c) ** 2 + (yy - c) ** 2) / r
        inside = np.clip((1 - d) * r / 1.5, 0, 1)
        # Bright rim, strongest at the top left where the light comes from.
        ang = np.arctan2(yy - c, xx - c)
        facing = 0.55 + 0.45 * np.cos(ang + 2.3)
        rim = np.exp(-((1 - d) * r / (s * 0.012)) ** 2) * inside * (0.35 + 0.65 * facing)
        # Inner shading at the bottom edge gives the glass some thickness.
        inner = np.clip((d - 0.75) / 0.25, 0, 1) ** 2 * np.clip((yy - c) / r, 0, 1) * inside
        # Curved top reflection.
        top = soft_ellipse((s, s), c, c - r * 0.52, r * 0.62, r * 0.36, 0, blur=s * 0.03)
        top *= np.clip(1 - (yy - (c - r * 0.85)) / (r * 0.7), 0, 1) ** 1.3 * inside
        white = np.clip(rim * 0.9 + top * 0.42, 0, 1)
        shade = inner * 0.18
        a = np.clip(white + shade, 0, 1)
        rgb = np.where(a[..., None] > 0, (white / np.maximum(a, 1e-4))[..., None], 0) * np.ones(3)
        return finish_sprite(rgb.astype(np.float32), a, ss)

    def build_shadow():
        s = int(size * 1.4)
        m = soft_ellipse((s, s), s / 2, s / 2, size * 0.46, size * 0.46, 0, blur=size * 0.07)
        return finish_sprite(np.zeros((s, s, 3), np.float32), m * 0.42, 1)

    return (cached(("bubble_mask", size), build_mask),
            cached(("bubble_gloss", size), build_gloss),
            cached(("bubble_shadow", size), build_shadow))


# ---------------------------------------------------------------- base effect


class Effect:
    duration = 3.2
    fade_in = 0.25
    fade_out = 0.6

    def __init__(self, w: int, h: int, seed: int | None = None):
        self.w, self.h = w, h
        self.t = 0.0
        self.rng = random.Random(seed)

    @property
    def alive(self) -> bool:
        return self.t < self.duration

    @property
    def envelope(self) -> float:
        """0..1 intensity: eases in at the start and out at the end."""
        return fade(self.t, self.duration, self.fade_in, self.fade_out)

    def update(self, dt: float):
        self.t += dt

    def draw(self, frame: np.ndarray):
        raise NotImplementedError


# ---------------------------------------------------------------- thumbs


class ThumbEffect(Effect):
    """A frosted-glass bubble springs in with a glossy 3D thumb, floats, then pops away."""

    duration = 2.8
    fade_in = 0.0
    fade_out = 0.45

    def __init__(self, w, h, up: bool, seed=None):
        super().__init__(w, h, seed)
        self.up = up
        self.size = int(h * 0.46) // 2 * 2
        self.mask, self.gloss, self.shadow = glass_bubble_sprites(self.size)
        self.emoji = thumb_sprite(int(self.size * 0.7), up)
        # Up and to the side of the face, like a speech bubble.
        self.cx, self.cy = w * 0.5 + min(w * 0.27, h * 0.5), h * 0.38
        self.star = sparkle(max(8, int(h * 0.12)))
        rng = self.rng
        self.glints = [(a + rng.uniform(-0.2, 0.2), rng.uniform(0.62, 0.8), rng.uniform(0.6, 1.0),
                        rng.uniform(0.0, 0.12))
                       for a in np.linspace(0, 2 * math.pi, 7, endpoint=False)]

    def _bubble(self, frame, cx, cy, d, alpha):
        """Frosted glass: blurred, brightened background inside a disc, plus a gloss rim."""
        d = int(d) // 2 * 2
        if d < 6:
            return
        x0, y0 = int(cx - d / 2), int(cy - d / 2)
        r = _region(frame.shape, x0, y0, d, d)
        if r is None:
            return
        dst, src = r
        patch = frame[dst]
        ph, pw = patch.shape[:2]
        small = cv2.resize(patch, (max(1, pw // 6), max(1, ph // 6)), interpolation=cv2.INTER_AREA)
        small = cv2.GaussianBlur(small, (0, 0), 1.6)
        frosted = cv2.resize(small, (pw, ph), interpolation=cv2.INTER_LINEAR)
        # Lighten toward a faint tint: 70% blurred scene + 30% tint, as one colour matrix.
        tint = np.array((255, 244, 238) if self.up else (240, 240, 244), np.float32)
        frosted = cv2.transform(frosted, np.hstack([np.eye(3, dtype=np.float32) * 0.7, tint[:, None] * 0.3]))
        m = cv2.resize(self.mask, (d, d), interpolation=cv2.INTER_LINEAR)[src] * alpha
        frame[dst] = cv2.blendLinear(frosted, patch, np.ascontiguousarray(m), 1 - m)
        blit(frame, self.gloss, cx, cy, d / self.size, alpha)

    def draw(self, frame):
        t, h = self.t, self.h
        out = clamp01((t - (self.duration - self.fade_out)) / self.fade_out)
        alpha = 1 - ease_in_cubic(out) if out > 0 else 1.0
        exit_scale = 1 + 0.12 * ease_in_cubic(out) if self.up else 1 - 0.15 * ease_in_cubic(out)
        drift = ease_in_out_sine(t / self.duration)
        cx = self.cx
        cy = self.cy - drift * h * 0.05 if self.up else self.cy + drift * h * 0.03
        cy += math.sin(t * 2.6) * h * 0.006

        bubble = spring(t, 1.7, 5.5) * exit_scale
        blit(frame, self.shadow, cx, cy + self.size * 0.08 * bubble, bubble, 0.85 * alpha)
        self._bubble(frame, cx, cy, self.size * bubble, alpha)

        pop = spring(t - 0.08, 1.9, 5.0) * exit_scale
        if self.up:
            angle = 16 * math.exp(-3.5 * t) * math.sin(2 * math.pi * 1.6 * t)
        else:
            angle = -10 * math.exp(-3.0 * t) * math.sin(2 * math.pi * 2.2 * t)
        blit(frame, self.emoji, cx, cy, pop, alpha, angle)

        if self.up:  # a quick ring of glints as it lands
            for a, dist, size, delay in self.glints:
                p = (t - 0.12 - delay) / 0.55
                if 0 < p < 1:
                    rr = self.size * (dist + 0.25 * ease_out_cubic(p))
                    g = math.sin(math.pi * p) * alpha
                    add_light(frame, self.star, cx + math.cos(a) * rr, cy + math.sin(a) * rr,
                              g, size * (0.5 + 0.5 * math.sin(math.pi * p)))


# ---------------------------------------------------------------- fireworks


FIREWORK_COLORS = [  # (main, accent) BGR
    ((80, 200, 255), (200, 240, 255)),   # gold
    ((200, 90, 255), (255, 200, 255)),   # pink
    ((255, 170, 60), (255, 240, 200)),   # blue
    ((110, 255, 120), (220, 255, 220)),  # green
    ((90, 90, 255), (180, 200, 255)),    # red
    ((255, 110, 200), (255, 220, 240)),  # violet
]


class FireworksEffect(Effect):
    """Rockets rise and burst into glowing particles with sparkling trails over a dimmed scene."""

    duration = 4.4
    fade_in = 0.35
    fade_out = 0.9

    def __init__(self, w, h, seed=None):
        super().__init__(w, h, seed)
        rng = self.rng
        self.lw, self.lh = w // 2, h // 2  # light work happens at half resolution
        self.trail = np.zeros((self.lh, self.lw, 3), np.uint8)
        # Light sprites are drawn into the half-size layer, so build them at half size.
        self.flash_size = max(8, int(h * 0.22))
        for main, _ in FIREWORK_COLORS:
            glow_dot(self.flash_size, main, 3.0)
        self.star = sparkle(max(8, int(h * 0.02)))
        self.rockets = []
        t = 0.05
        for i in range(8):
            x = rng.uniform(0.15, 0.85) * w
            self.rockets.append({
                "t0": t, "fly": rng.uniform(0.45, 0.65),
                "x0": x + rng.uniform(-0.05, 0.05) * w, "x1": x,
                "y1": rng.uniform(0.15, 0.42) * h, "burst": False,
                "colors": rng.choice(FIREWORK_COLORS),
            })
            t += rng.uniform(0.22, 0.42)
        # Particle state as arrays: x, y, vx, vy, age, life, r, g, b, accent
        self.p = np.zeros((0, 10), np.float32)
        self.flashes = []

    def _burst(self, x, y, colors):
        rng = self.rng
        n = 100
        speed = rng.uniform(0.7, 0.9) * self.h
        # Points on a sphere shell seen from the front; skip the poles so the
        # centre doesn't fill in.
        z = np.array([rng.uniform(-0.8, 0.8) for _ in range(n)], np.float32)
        a = np.array([rng.uniform(0, 2 * math.pi) for _ in range(n)], np.float32)
        s = np.sqrt(1 - z * z) * speed * np.array([rng.uniform(0.92, 1.0) for _ in range(n)])
        main, accent = np.array(colors[0], np.float32), np.array(colors[1], np.float32)
        is_acc = np.array([rng.random() < 0.25 for _ in range(n)], np.float32)
        col = main[None] * (1 - is_acc[:, None]) + accent[None] * is_acc[:, None]
        life = np.array([rng.uniform(1.2, 1.8) for _ in range(n)], np.float32)
        new = np.column_stack([np.full(n, x), np.full(n, y), np.cos(a) * s, np.sin(a) * s,
                               np.zeros(n), life, col, is_acc]).astype(np.float32)
        self.p = np.vstack([self.p, new])
        self.flashes.append([x, y, 0.0, colors[0]])

    def update(self, dt):
        super().update(dt)
        for r in self.rockets:
            if not r["burst"] and self.t >= r["t0"] + r["fly"]:
                r["burst"] = True
                self._burst(r["x1"], r["y1"], r["colors"])
        if len(self.p):
            p = self.p
            drag = math.exp(-2.6 * dt)
            p[:, 2] *= drag
            p[:, 3] = p[:, 3] * drag + 0.16 * self.h * dt
            p[:, 0] += p[:, 2] * dt
            p[:, 1] += p[:, 3] * dt
            p[:, 4] += dt
            self.p = p[p[:, 4] < p[:, 5]]
        for f in self.flashes:
            f[2] += dt
        self.flashes = [f for f in self.flashes if f[2] < 0.5]

    def draw(self, frame):
        e = self.envelope
        grade(frame, e, gain=(0.62, 0.55, 0.55), lift=(16, 4, 0), desaturate=0.2, vignette=0.45)
        cv2.multiply(self.trail, (0.8, 0.8, 0.8, 0), dst=self.trail)
        sx, sy = self.lw / self.w, self.lh / self.h
        layer = self.trail
        for r in self.rockets:  # rising rockets: a bright head with a tapering tail
            p = (self.t - r["t0"]) / r["fly"]
            if 0 <= p < 1:
                pts = []
                for j in range(7):
                    q = ease_out_cubic(max(0.0, p - j * 0.025))
                    pts.append((lerp(r["x0"], r["x1"], q) * sx * 4,
                                lerp(self.h * 1.02, r["y1"], q) * sy * 4))
                fade_top = 1 - 0.5 * p
                for j in range(6):
                    v = (1 - j / 6) * fade_top
                    c = tuple(min(255.0, float(ch * v * 0.45 + 40 * v)) for ch in r["colors"][1])
                    cv2.line(layer, tuple(map(int, pts[j])), tuple(map(int, pts[j + 1])), c,
                             2 if j < 2 else 1, cv2.LINE_AA, shift=2)
        rad = max(4, int(self.lh * 0.006 * 4))
        if len(self.p):
            p = self.p
            f = p[:, 4] / p[:, 5]
            bright = (1 - f) ** 1.3 * 0.8 * np.clip(p[:, 4] / 0.1, 0, 1)  # ignite, don't pop in
            flicker = np.array([self.rng.random() for _ in range(len(p))], np.float32)
            bright = np.where(f > 0.55, bright * (0.35 + 0.65 * flicker), bright)  # crackle
            hot = (45 * bright * (1 - f))[:, None]  # young sparks burn white-hot
            cols = np.minimum(p[:, 6:9] * bright[:, None] + hot, 255).tolist()
            pts = (p[:, :2] * (sx * 4, sy * 4)).astype(np.int32).tolist()
            for (x, y), c in zip(pts, cols):
                cv2.circle(layer, (x, y), rad, c, -1, cv2.LINE_AA, shift=2)
        light = layer.copy()
        for x, y, age, color in self.flashes:  # brief coloured flash lighting the sky
            add_light(light, glow_dot(self.flash_size, color, 3.0), x * sx, y * sy,
                      0.45 * math.exp(-age * 10))
        # A few twinkling stars on top of the oldest sparks.
        for x, y, _, _, age, life, *_ in self.p[::9]:
            f = age / life
            if 0.35 < f < 0.9 and self.rng.random() < 0.5:
                add_light(light, self.star, x * sx, y * sy, 0.8 * (1 - f))
        add_layer(frame, light, gain=e, bloom=1.1, bloom_size=0.012)


# ---------------------------------------------------------------- rain


class RainEffect(Effect):
    """A dark cloud rolls in, the room turns grey-blue and rain streaks down with splashes."""

    duration = 4.4
    fade_in = 0.45
    fade_out = 0.9

    def __init__(self, w, h, seed=None):
        super().__init__(w, h, seed)
        rng = self.rng
        self.cloud = cloud_sprite(int(w * 1.1), int(h * 0.56))
        n = int(260 * (w * h) / (1280 * 720)) + 30
        self.slant = 0.12
        d = np.array([rng.random() for _ in range(n)], np.float32)  # depth 0 far .. 1 near
        self.depth = d
        self.x = np.array([rng.uniform(-0.05, 1.1) * w for _ in range(n)], np.float32)
        self.y = np.array([rng.uniform(-1.1, 0.0) * h for _ in range(n)], np.float32)
        self.v = (1.3 + 1.2 * d) * h * np.array([rng.uniform(0.9, 1.1) for _ in range(n)], np.float32)
        self.len = (0.035 + 0.06 * d) * h
        self.splashes = []

    def update(self, dt):
        super().update(dt)
        self.y += self.v * dt
        self.x -= self.v * self.slant * dt
        ground = self.h * (0.86 + 0.12 * self.depth)
        hit = self.y > ground
        for i in np.nonzero(hit & (self.depth > 0.7))[0][:6]:
            self.splashes.append([float(self.x[i]), float(ground[i]), 0.0, float(self.depth[i])])
        if self.t < self.duration - 1.0:
            idx = np.nonzero(hit)[0]
            self.y[idx] = self.h * 0.2 - self.rng.random() * self.h * 0.2
            self.x[idx] = np.array([self.rng.uniform(-0.05, 1.15) * self.w for _ in idx], np.float32)
        else:
            self.y[hit] = self.h * 3  # let the last drops fall away
        for s in self.splashes:
            s[2] += dt
        self.splashes = [s for s in self.splashes if s[2] < 0.3]

    def draw(self, frame):
        e = self.envelope
        grade(frame, e, gain=(0.88, 0.76, 0.7), lift=(14, 6, 0), contrast=0.9, desaturate=0.6,
              vignette=0.4)
        layer = np.zeros_like(frame)
        for x, y, ln, d in zip(self.x, self.y, self.len, self.depth):
            if y < -ln or y > self.h * 1.1:
                continue
            v = float(60 + 110 * d)
            x1, y1 = x + ln * self.slant, y - ln          # tail
            xm, ym = x + ln * self.slant * 0.5, y - ln * 0.5
            thick = 1 if d < 0.75 else 2
            cv2.line(layer, (int(x1 * 4), int(y1 * 4)), (int(xm * 4), int(ym * 4)),
                     (v * 0.45, v * 0.44, v * 0.42), thick, cv2.LINE_AA, shift=2)
            cv2.line(layer, (int(xm * 4), int(ym * 4)), (int(x * 4), int(y * 4)),
                     (v, v * 0.97, v * 0.93), thick, cv2.LINE_AA, shift=2)
        for x, y, age, d in self.splashes:
            f = age / 0.3
            rx, ry = self.h * (0.008 + 0.02 * f) * (0.5 + d), self.h * (0.003 + 0.006 * f) * (0.5 + d)
            v = 140 * (1 - f)
            cv2.ellipse(layer, (int(x * 4), int(y * 4)), (int(rx * 4), int(ry * 4)), 0, 180, 360,
                        (v, v, v), 1, cv2.LINE_AA, shift=2)
        add_layer(frame, layer, gain=0.7 * e)
        # The cloud rolls in from the top with a soft ease and drifts a little.
        drop = ease_out_cubic(self.t / 1.0)
        ch = self.cloud.shape[0]
        y = lerp(-ch * 0.5, ch * 0.5 - self.h * 0.03, drop)
        x = self.w / 2 + math.sin(self.t * 0.5) * self.w * 0.012
        blit(frame, self.cloud, x, y, 1.0, e)


# ---------------------------------------------------------------- balloons


BALLOON_COLORS = [  # BGR
    (60, 50, 235), (235, 140, 40), (40, 200, 255), (90, 200, 60),
    (210, 80, 170), (40, 140, 255), (200, 110, 255), (220, 200, 60),
]


class BalloonsEffect(Effect):
    """Shiny balloons on swaying strings rise from the bottom, nearer ones bigger and faster."""

    duration = 4.5
    fade_in = 0.0
    fade_out = 0.5

    LAYERS = [(0.13, 0.008, 0.36, 5), (0.2, 0.0, 0.48, 7), (0.3, 0.01, 0.62, 3)]

    def __init__(self, w, h, seed=None):
        super().__init__(w, h, seed)
        rng = self.rng
        self.balloons = []
        colors = BALLOON_COLORS[:]
        rng.shuffle(colors)
        k = 0
        for layer, (s, blur, speed, n) in enumerate(self.LAYERS):
            size = int(h * s)
            for i in range(n):
                color = colors[k % len(colors)]
                k += 1
                self.balloons.append({
                    "layer": layer,
                    "size": size,
                    "sprite": balloon_sprite(size, color, blur),
                    "x": (i + rng.uniform(0.15, 0.85)) / n * w,
                    "y0": h + size * 0.7,
                    "t0": rng.uniform(0, 1.3) + (0.25 if layer == 2 else 0),
                    "v": speed * h * rng.uniform(0.85, 1.1),
                    "acc": speed * h * 0.15,
                    "sway": rng.uniform(0.25, 0.45) * size,
                    "freq": rng.uniform(0.35, 0.6),
                    "phase": rng.uniform(0, 2 * math.pi),
                    "string": (200, 200, 205) if layer else (150, 150, 155),
                })
        self.balloons.sort(key=lambda b: b["layer"])

    def draw(self, frame):
        e = self.envelope
        for b in self.balloons:
            tau = self.t - b["t0"]
            if tau <= 0:
                continue
            size = b["size"]
            y = b["y0"] - b["v"] * tau - 0.5 * b["acc"] * tau * tau
            if y < -size * 3:
                continue
            w = 2 * math.pi * b["freq"]
            x = b["x"] + math.sin(tau * w + b["phase"]) * b["sway"]
            vx = math.cos(tau * w + b["phase"]) * b["sway"] * w
            angle = max(-14.0, min(14.0, vx / size * 22))  # leans into the sway
            # String hangs from the knot and trails the sway with a lag.
            r = math.radians(angle)
            kx = x - math.sin(r) * size * 0.66
            ky = y + math.cos(r) * size * 0.66
            pts = []
            n = 14
            for j in range(n + 1):
                f = j / n
                lag = math.sin((tau - f * 0.45) * w + b["phase"]) - math.sin(tau * w + b["phase"])
                pts.append((kx - lag * b["sway"] * f * 0.9 + math.sin(f * 7 + tau * 3) * size * 0.04 * f,
                            ky + f * size * 1.6))
            cv2.polylines(frame, [(np.array(pts) * 4).astype(np.int32)], False, b["string"],
                          max(1, int(size / 90)), cv2.LINE_AA, shift=2)
            off = size * 0.075  # sprite centre sits a little below the balloon's centre
            blit(frame, b["sprite"], x - math.sin(r) * off, y + math.cos(r) * off, 1.0, e, angle)


# ---------------------------------------------------------------- confetti


CONFETTI_COLORS = [  # BGR
    (70, 70, 255), (40, 190, 255), (70, 220, 100), (255, 170, 40),
    (230, 90, 220), (60, 230, 255), (255, 120, 120), (180, 110, 255),
]


class ConfettiEffect(Effect):
    """Paper confetti tumbles down from the top, flipping in 3D as it flutters."""

    duration = 4.6
    fade_in = 0.0
    fade_out = 0.6

    def __init__(self, w, h, seed=None):
        super().__init__(w, h, seed)
        rng = self.rng
        n = int(320 * (w * h) / (1280 * 720)) + 40
        self.pieces = []
        for _ in range(n):
            depth = rng.random()  # 0 far .. 1 near
            size = h * (0.014 + 0.02 * depth) * rng.uniform(0.85, 1.15)
            color = np.array(rng.choice(CONFETTI_COLORS), np.float32)
            self.pieces.append({
                "x": rng.uniform(-0.05, 1.05) * w,
                "y": -rng.uniform(0.02, 1.25) * h,
                "vy": rng.uniform(0.1, 0.3) * h,
                "term": h * (0.28 + 0.2 * depth) * rng.uniform(0.85, 1.15),
                "drift": rng.uniform(-0.03, 0.03) * w,
                "flutter": rng.uniform(0.01, 0.03) * w,
                "ffreq": rng.uniform(1.2, 2.4),
                "angle": rng.uniform(0, 2 * math.pi),
                "spin": rng.uniform(-4, 4),
                "flip": rng.uniform(0, 2 * math.pi),
                "fspeed": rng.uniform(5, 11) * rng.choice((-1, 1)),
                "phase": rng.uniform(0, 2 * math.pi),
                "w": size * rng.uniform(1.6, 2.2),
                "h": size,
                "round": rng.random() < 0.18,
                "color": color * (0.72 + 0.28 * depth),
                "x0": 0.0,
                "depth": depth,
            })
        self.pieces.sort(key=lambda p: p["depth"])

    def update(self, dt):
        super().update(dt)
        k = min(1.0, 1.6 * dt)
        for p in self.pieces:
            p["vy"] += (p["term"] - p["vy"]) * k
            p["y"] += p["vy"] * dt
            p["x0"] += p["drift"] * dt
            p["angle"] += p["spin"] * dt
            p["flip"] += p["fspeed"] * dt

    def draw(self, frame):
        e = self.envelope
        target = frame if e >= 0.999 else frame.copy()
        h = self.h
        for p in self.pieces:
            y = p["y"]
            if y < -h * 0.05 or y > h * 1.05:
                continue
            x = p["x"] + p["x0"] + math.sin(self.t * p["ffreq"] * math.pi + p["phase"]) * p["flutter"]
            c = math.cos(p["flip"])
            facing = abs(c)
            # Front catches the light, the back is a touch darker; a glint when face-on.
            shade = (0.5 + 0.5 * facing) * (1.0 if c >= 0 else 0.82) + 0.25 * facing ** 12
            color = tuple(float(v) for v in np.minimum(p["color"] * shade, 255))
            ca, sa = math.cos(p["angle"]), math.sin(p["angle"])
            hw, hh = p["w"] / 2 * max(facing, 0.08), p["h"] / 2
            if p["round"]:
                cv2.ellipse(target, (int(x * 4), int(y * 4)),
                            (max(1, int(hh * 4 * max(facing, 0.12))), max(1, int(hh * 4))),
                            math.degrees(p["angle"]), 0, 360, color, -1, cv2.LINE_AA, shift=2)
                continue
            pts = np.array([[-hw, -hh], [hw, -hh], [hw, hh], [-hw, hh]], np.float32)
            pts = pts @ np.array([[ca, sa], [-sa, ca]], np.float32) + (x, y)
            cv2.fillPoly(target, [(pts * 4).astype(np.int32)], color, cv2.LINE_AA, shift=2)
        if target is not frame:
            cv2.addWeighted(target, e, frame, 1 - e, 0, dst=frame)


# ---------------------------------------------------------------- lasers


LASER_COLORS = [  # BGR
    (90, 255, 40), (255, 140, 30), (255, 60, 230), (60, 60, 255), (255, 230, 60), (90, 255, 40),
]


class LasersEffect(Effect):
    """Coloured laser beams sweep up from behind you, glowing in the haze, over a darkened room."""

    duration = 4.2
    fade_in = 0.35
    fade_out = 0.8

    def __init__(self, w, h, seed=None):
        super().__init__(w, h, seed)
        rng = self.rng
        self.lw, self.lh = w // 2, h // 2
        self.flare_size = max(8, int(h * 0.15))  # drawn into the half-size layer
        for color in LASER_COLORS:
            glow_dot(self.flare_size, color, 2.2)
        self.beams = []
        origins = [(0.18, 1.04), (0.38, 1.06), (0.62, 1.06), (0.82, 1.04), (-0.02, 0.95), (1.02, 0.95)]
        for i, (ox, oy) in enumerate(origins):
            color = LASER_COLORS[i % len(LASER_COLORS)]
            for j in range(2 if i < 4 else 1):
                base = -math.pi / 2 + (ox - 0.5) * 1.2
                self.beams.append({
                    "origin": (ox * w, oy * h),
                    "color": np.array(color, np.float32),
                    "base": base + (j - 0.5) * 0.5,
                    "amp": rng.uniform(0.35, 0.6),
                    "speed": rng.uniform(1.3, 2.3) * rng.choice((-1, 1)),
                    "phase": rng.uniform(0, 2 * math.pi),
                    "start": 0.06 * len(self.beams) + rng.uniform(0, 0.05),
                })

    def draw(self, frame):
        e = self.envelope
        grade(frame, e, gain=(0.55, 0.42, 0.48), lift=(14, 0, 8), contrast=1.05, desaturate=0.3,
              vignette=0.5)
        layer = np.zeros((self.lh, self.lw, 3), np.uint8)
        sx, sy = self.lw / self.w, self.lh / self.h
        length = math.hypot(self.lw, self.lh) * 1.3
        for b in self.beams:
            on = smoothstep((self.t - b["start"]) / 0.25)
            if on <= 0:
                continue
            ang = b["base"] + b["amp"] * math.sin(self.t * b["speed"] + b["phase"])
            flick = 0.88 + 0.12 * math.sin(self.t * 31 + b["phase"] * 7)
            ox, oy = b["origin"][0] * sx, b["origin"][1] * sy
            dx, dy = math.cos(ang), math.sin(ang)
            ex, ey = ox + dx * length, oy + dy * length
            spread = self.lh * 0.03
            nx, ny = -dy * spread, dx * spread
            cone = np.array([[ox, oy], [ex + nx, ey + ny], [ex - nx, ey - ny]], np.float32)
            col = b["color"] * on * flick
            cv2.fillPoly(layer, [(cone * 4).astype(np.int32)], tuple(float(c) for c in col * 0.22),
                         cv2.LINE_AA, shift=2)
            p0, p1 = (int(ox * 4), int(oy * 4)), (int(ex * 4), int(ey * 4))
            cv2.line(layer, p0, p1, tuple(float(c) for c in col * 0.8), 3, cv2.LINE_AA, shift=2)
            core = np.minimum(col * 0.4 + 150 * on * flick, 255)
            cv2.line(layer, p0, p1, tuple(float(c) for c in core), 1, cv2.LINE_AA, shift=2)
        light = layer
        for b in self.beams[::2]:
            on = smoothstep((self.t - b["start"]) / 0.25)
            ox, oy = b["origin"][0] * sx, b["origin"][1] * sy
            add_light(light, glow_dot(self.flare_size, tuple(int(c) for c in b["color"]), 2.2),
                      ox, oy, 0.7 * on)
        add_layer(frame, light, gain=e, bloom=1.6, bloom_size=0.016)


# ---------------------------------------------------------------- hearts


class HeartsEffect(Effect):
    """Glossy 3D hearts pop up from the bottom and float away, with depth of field."""

    duration = 4.0
    fade_in = 0.3
    fade_out = 0.8

    # (relative size, blur, speed in heights/s, opacity, count)
    LAYERS = [(0.09, 0.006, 0.26, 0.8, 11), (0.17, 0.0, 0.36, 1.0, 14), (0.3, 0.012, 0.5, 0.95, 4)]

    def __init__(self, w, h, seed=None):
        super().__init__(w, h, seed)
        rng = self.rng
        self.sprites = [heart_sprite(int(h * s), blur) for s, blur, *_ in self.LAYERS]
        self.hearts = []
        for layer, (s, _, speed, opacity, n) in enumerate(self.LAYERS):
            for i in range(n):
                self.hearts.append({
                    "layer": layer,
                    "x": (i + rng.uniform(0.1, 0.9)) / n * w,
                    "y0": h + h * s * 0.7,
                    "t0": rng.uniform(0, 1.9),
                    "v": speed * h * rng.uniform(0.85, 1.15),
                    "scale": rng.uniform(0.75, 1.0),
                    "sway": rng.uniform(0.02, 0.05) * w,
                    "freq": rng.uniform(0.6, 1.1),
                    "phase": rng.uniform(0, 2 * math.pi),
                    "tilt": rng.uniform(-14, 14),
                    "opacity": opacity,
                })
        self.hearts.sort(key=lambda d: d["layer"])

    def draw(self, frame):
        e = self.envelope
        grade(frame, e, gain=(0.97, 0.94, 1.05), lift=(8, 0, 14), vignette=0.3)
        for d in self.hearts:
            tau = self.t - d["t0"]
            if tau <= 0:
                continue
            y = d["y0"] - d["v"] * tau - d["v"] * 0.35 * (1 - math.exp(-4 * tau))
            if y < -self.h * 0.3:
                continue
            x = d["x"] + math.sin(tau * d["freq"] * 2 * math.pi * 0.5 + d["phase"]) * d["sway"]
            scale = d["scale"] * spring(tau, 1.5, 6.0) * (1 + 0.04 * math.sin(tau * 9 + d["phase"]))
            angle = d["tilt"] + 8 * math.sin(tau * 1.7 + d["phase"])
            top_fade = smoothstep((y + self.h * 0.1) / (self.h * 0.35))
            blit(frame, self.sprites[d["layer"]], x, y, scale, d["opacity"] * e * top_fade, angle)


# ---------------------------------------------------------------- manager


def make_effect(name: str, w: int, h: int, seed: int | None = None) -> Effect:
    """Build the effect for a reaction name. An unknown name raises ValueError naming the
    valid ones (it used to be a bare KeyError with just the bad name)."""
    builders = {
        REACTION_THUMBS_UP: lambda: ThumbEffect(w, h, up=True, seed=seed),
        REACTION_THUMBS_DOWN: lambda: ThumbEffect(w, h, up=False, seed=seed),
        REACTION_FIREWORKS: lambda: FireworksEffect(w, h, seed=seed),
        REACTION_RAIN: lambda: RainEffect(w, h, seed=seed),
        REACTION_BALLOONS: lambda: BalloonsEffect(w, h, seed=seed),
        REACTION_CONFETTI: lambda: ConfettiEffect(w, h, seed=seed),
        REACTION_LASERS: lambda: LasersEffect(w, h, seed=seed),
        REACTION_HEARTS: lambda: HeartsEffect(w, h, seed=seed),
    }
    if name not in builders:
        raise ValueError(f"unknown reaction {name!r}; expected one of: {', '.join(ALL_REACTIONS)}")
    return builders[name]()


class EffectPlayer:
    """Holds the currently running effects and draws them every frame."""

    def __init__(self):
        self.effects: list[Effect] = []

    def preload(self, w: int, h: int):
        """Build every effect's sprites now, so the first reaction doesn't stutter."""
        for name in ALL_REACTIONS:
            # Draw one frame too, so OpenCV's code paths are warm before the first real one.
            fx = make_effect(name, w, h)
            fx.update(0.5)
            fx.draw(np.zeros((h, w, 3), np.uint8))
        _vignette(w, h)

    def trigger(self, name: str, w: int, h: int) -> bool:
        """Start a reaction. Returns False if the same one is already playing: holding or
        mashing a key (1-8) used to stack a copy per press, each drawing every frame, so
        a few presses slowed the video to a crawl."""
        if name in self.playing:
            return False
        fx = make_effect(name, w, h)
        fx.reaction = name
        self.effects.append(fx)
        return True

    @property
    def playing(self) -> set:
        """Names of the reactions on screen now."""
        return {getattr(fx, "reaction", None) for fx in self.effects} - {None}

    @property
    def busy(self) -> bool:
        return bool(self.effects)

    # Longest step one frame may advance an effect. After a stall (the camera can pause for up
    # to 2 s before the app gives up on it, or a laptop hangs for a moment) the next frame's dt
    # covered the whole gap, so a reaction that had just started jumped to its end and vanished
    # unseen, and particles flew off in one step. Slow machines (3 fps, dt 0.33 s) are not affected.
    MAX_STEP = 0.5

    def render(self, frame: np.ndarray, dt: float):
        dt = min(max(dt, 0.0), self.MAX_STEP)
        for fx in self.effects:
            fx.update(dt)
            fx.draw(frame)
        self.effects = [fx for fx in self.effects if fx.alive]
