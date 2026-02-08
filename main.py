"""
NURBS/Bezier Surface Video Warping Engine
==========================================
Replicates the fabric.js + verb-nurbs-web warping pipeline in pure Python,
with support for video objects inside artboard containers.

Reads a fabric.js project JSON, downloads source videos, warps each frame
using Bezier surface control points, composites all layers onto the artboard
canvas, and outputs the final stitched video.

Usage:
    python main.py --json design.json --output result.mp4

The JSON is expected to contain an artboard with children that are video
objects, each having warpCoords (NxN control point grids) and a videoSrc URL.
"""

import json
import sys
import os
import argparse
import urllib.request
import numpy as np
import cv2
from typing import List, Tuple, Optional
from dataclasses import dataclass, field
from scipy.special import comb


# =============================================================================
# Bezier Surface Evaluation
# =============================================================================

def bernstein_basis(n: int, i: int, t: np.ndarray) -> np.ndarray:
    """Evaluate Bernstein basis polynomial B_{i,n}(t)."""
    return comb(n, i, exact=True) * (t ** i) * ((1.0 - t) ** (n - i))


def evaluate_bezier_surface(
    control_points: np.ndarray,
    num_u: int = 31,
    num_v: int = 31
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Evaluate a Bezier surface on a uniform grid.

    Parameters
    ----------
    control_points : np.ndarray, shape (M, N, 2 or 3)
        Grid of control points. M rows (u-direction), N columns (v-direction).
    num_u, num_v : int
        Number of evaluation points in each direction.

    Returns
    -------
    points : (num_u * num_v, 2) evaluated surface points [x, y]
    uvs : (num_u * num_v, 2) corresponding UV coordinates in [0, 1]
    faces : ((num_u-1)*(num_v-1)*2, 3) triangle face indices
    """
    cp = np.array(control_points, dtype=np.float64)
    M = cp.shape[0]
    N = cp.shape[1]
    degree_u = M - 1
    degree_v = N - 1

    u_vals = np.linspace(0, 1, num_u)
    v_vals = np.linspace(0, 1, num_v)

    Bu = np.zeros((num_u, M))
    for i in range(M):
        Bu[:, i] = bernstein_basis(degree_u, i, u_vals)

    Bv = np.zeros((num_v, N))
    for j in range(N):
        Bv[:, j] = bernstein_basis(degree_v, j, v_vals)

    # S(u,v) = sum_i sum_j B_i(u) * B_j(v) * P[i,j]
    surface = np.einsum('ui,vj,ijd->uvd', Bu, Bv, cp[:, :, :2])

    U, V = np.meshgrid(u_vals, v_vals, indexing='ij')
    uvs = np.stack([U, V], axis=-1).reshape(-1, 2)
    points = surface.reshape(-1, 2)

    faces = []
    for i in range(num_u - 1):
        for j in range(num_v - 1):
            idx00 = i * num_v + j
            idx10 = (i + 1) * num_v + j
            idx01 = i * num_v + (j + 1)
            idx11 = (i + 1) * num_v + (j + 1)
            faces.append([idx00, idx10, idx11])
            faces.append([idx00, idx01, idx11])
    faces = np.array(faces, dtype=np.int32)

    return points, uvs, faces


# =============================================================================
# Warp Map Precomputation & Application
# =============================================================================

def barycentric_coords(px, py, x0, y0, x1, y1, x2, y2):
    """Compute barycentric coordinates for arrays of points relative to a triangle."""
    denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
    if abs(denom) < 1e-10:
        return np.full_like(px, -1.0), np.full_like(px, -1.0), np.full_like(px, -1.0)
    w0 = ((y1 - y2) * (px - x2) + (x2 - x1) * (py - y2)) / denom
    w1 = ((y2 - y0) * (px - x2) + (x0 - x2) * (py - y2)) / denom
    w2 = 1.0 - w0 - w1
    return w0, w1, w2


def precompute_warp_maps(
    control_points: np.ndarray,
    tess_density: int,
    src_w: int,
    src_h: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """
    Precompute remap tables for a warp. These can be reused across video frames
    since the control points don't change.

    Returns
    -------
    map_x, map_y : float32 arrays for cv2.remap
    alpha_mask : uint8 mask of pixels inside the mesh
    bounds : dict with minX, minY, maxX, maxY, width, height
    """
    points, uvs, faces = evaluate_bezier_surface(
        control_points, tess_density, tess_density
    )

    min_x = points[:, 0].min()
    min_y = points[:, 1].min()
    max_x = points[:, 0].max()
    max_y = points[:, 1].max()

    out_w = int(np.ceil(max_x - min_x))
    out_h = int(np.ceil(max_y - min_y))

    bounds = {
        'minX': min_x, 'minY': min_y,
        'maxX': max_x, 'maxY': max_y,
        'width': out_w, 'height': out_h,
    }

    map_x = np.full((out_h, out_w), -1, dtype=np.float32)
    map_y = np.full((out_h, out_w), -1, dtype=np.float32)
    alpha_mask = np.zeros((out_h, out_w), dtype=np.uint8)

    pts = points.copy()
    pts[:, 0] -= min_x
    pts[:, 1] -= min_y

    for face in faces:
        v0, v1, v2 = face
        x0, y0 = pts[v0]
        x1, y1 = pts[v1]
        x2, y2 = pts[v2]

        bb_min_x = max(0, int(np.floor(min(x0, x1, x2))))
        bb_max_x = min(out_w - 1, int(np.ceil(max(x0, x1, x2))))
        bb_min_y = max(0, int(np.floor(min(y0, y1, y2))))
        bb_max_y = min(out_h - 1, int(np.ceil(max(y0, y1, y2))))

        if bb_min_x > bb_max_x or bb_min_y > bb_max_y:
            continue

        px_range = np.arange(bb_min_x, bb_max_x + 1, dtype=np.float64)
        py_range = np.arange(bb_min_y, bb_max_y + 1, dtype=np.float64)
        px_grid, py_grid = np.meshgrid(px_range, py_range)
        px_flat = px_grid.ravel()
        py_flat = py_grid.ravel()

        w0, w1, w2 = barycentric_coords(px_flat, py_flat, x0, y0, x1, y1, x2, y2)

        eps = -1e-4
        mask = (w0 >= eps) & (w1 >= eps) & (w2 >= eps)
        if not np.any(mask):
            continue

        u0, v0_uv = uvs[v0]
        u1, v1_uv = uvs[v1]
        u2, v2_uv = uvs[v2]

        tex_u = w0[mask] * u0 + w1[mask] * u1 + w2[mask] * u2
        tex_v = w0[mask] * v0_uv + w1[mask] * v1_uv + w2[mask] * v2_uv

        out_x = px_flat[mask].astype(np.int32)
        out_y = py_flat[mask].astype(np.int32)

        map_x[out_y, out_x] = (tex_u * (src_w - 1)).astype(np.float32)
        map_y[out_y, out_x] = (tex_v * (src_h - 1)).astype(np.float32)
        alpha_mask[out_y, out_x] = 255

    return map_x, map_y, alpha_mask, bounds


def apply_warp_frame(
    frame: np.ndarray,
    map_x: np.ndarray,
    map_y: np.ndarray,
    alpha_mask: np.ndarray
) -> np.ndarray:
    """Apply precomputed warp maps to a single video frame. Returns BGRA."""
    if frame.shape[2] == 3:
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2BGRA)

    remapped = cv2.remap(
        frame, map_x, map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0, 0)
    )
    remapped[:, :, 3] = np.minimum(remapped[:, :, 3], alpha_mask)
    return remapped


# =============================================================================
# Data Classes
# =============================================================================

@dataclass
class VideoWarpObject:
    """Parsed video warp object from the fabric.js JSON."""
    obj_id: str
    title: str
    left: float
    top: float
    width: int
    height: int
    scale_x: float
    scale_y: float
    angle: float
    control_points: np.ndarray
    video_src: str
    z_index: int = 0


@dataclass
class Artboard:
    """Parsed artboard container from the fabric.js JSON."""
    obj_id: str
    left: float
    top: float
    width: int
    height: int
    title: str
    children: List[VideoWarpObject] = field(default_factory=list)


# =============================================================================
# Video Warp Engine
# =============================================================================

class VideoWarpEngine:
    """
    Engine that parses a fabric.js project containing an artboard with
    video children, downloads source videos, warps every frame using
    Bezier control points, composites the layers, and writes an output video.
    """

    def __init__(self, tessellation_density: int = 31):
        self.tess_density = tessellation_density

    def parse_project(self, json_path: str) -> Artboard:
        """Parse fabric.js project JSON and extract artboard with video objects."""
        with open(json_path, 'r') as f:
            project = json.load(f)

        for obj_str in project.get('objects', []):
            obj = json.loads(obj_str) if isinstance(obj_str, str) else obj_str

            if obj.get('type') != 'artboard':
                continue

            artboard = Artboard(
                obj_id=obj.get('_id', ''),
                left=obj.get('left', 0),
                top=obj.get('top', 0),
                width=obj.get('width', 0),
                height=obj.get('height', 0),
                title=obj.get('title', ''),
            )

            for child in obj.get('children', []):
                # Extract warp coordinates
                coords = child.get('warpCoords')
                if coords is None:
                    for filt in child.get('filters', []):
                        if filt.get('type') == 'Nurbs':
                            coords = filt.get('coordinates')
                            break

                if coords is None:
                    continue

                video_src = child.get('videoSrc', '')
                if not video_src:
                    continue

                video_obj = VideoWarpObject(
                    obj_id=child.get('_id', ''),
                    title=child.get('title', ''),
                    left=child.get('left', 0),
                    top=child.get('top', 0),
                    width=child.get('width', 0),
                    height=child.get('height', 0),
                    scale_x=child.get('scaleX', 1),
                    scale_y=child.get('scaleY', 1),
                    angle=child.get('angle', 0),
                    control_points=np.array(coords, dtype=np.float64),
                    video_src=video_src,
                    z_index=child.get('zIndex', 0),
                )
                artboard.children.append(video_obj)

            # Sort children by z_index for correct layering
            artboard.children.sort(key=lambda c: c.z_index)
            return artboard

        raise ValueError("No artboard found in project JSON")

    @staticmethod
    def download_video(url: str, output_dir: str, filename: str) -> str:
        """Download a video file from a URL. Skips if already exists."""
        filepath = os.path.join(output_dir, filename)
        if os.path.exists(filepath):
            print(f"  Already downloaded: {filepath}")
            return filepath

        print(f"  Downloading: {url}")
        urllib.request.urlretrieve(url, filepath)
        print(f"  Saved: {filepath}")
        return filepath

    def process(
        self,
        json_path: str,
        output_path: str,
        video_dir: str = "videos",
        fps: int = 30,
    ):
        """
        Full pipeline: parse JSON -> download videos -> precompute warps ->
        process frames -> composite -> write output video.
        """
        # --- Parse project ---
        artboard = self.parse_project(json_path)
        print(f"Artboard: '{artboard.title}' {artboard.width}x{artboard.height}")
        print(f"  Position: ({artboard.left}, {artboard.top})")
        print(f"  Video layers: {len(artboard.children)}")

        if not artboard.children:
            print("No video objects found. Nothing to do.")
            return

        os.makedirs(video_dir, exist_ok=True)

        # --- Download videos and open captures ---
        captures: List[cv2.VideoCapture] = []
        for vobj in artboard.children:
            print(f"\n[{vobj.title}] {vobj.width}x{vobj.height} "
                  f"scale={vobj.scale_x}x{vobj.scale_y} "
                  f"pos=({vobj.left}, {vobj.top}) "
                  f"grid={vobj.control_points.shape[0]}x{vobj.control_points.shape[1]}")

            ext = os.path.splitext(vobj.video_src.split('?')[0])[-1] or '.mp4'
            filename = f"{vobj.title}{ext}"
            vpath = self.download_video(vobj.video_src, video_dir, filename)

            cap = cv2.VideoCapture(vpath)
            if not cap.isOpened():
                raise RuntimeError(f"Cannot open video: {vpath}")
            captures.append(cap)

        # --- Determine output frame count ---
        frame_counts = []
        for i, cap in enumerate(captures):
            fc = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            vfps = cap.get(cv2.CAP_PROP_FPS)
            print(f"  {artboard.children[i].title}: {fc} frames @ {vfps:.1f} fps")
            frame_counts.append(fc)

        total_frames = min(frame_counts)
        print(f"\nOutput will have {total_frames} frames @ {fps} fps "
              f"({total_frames / fps:.1f}s)")

        # --- Precompute warp maps (once per layer) ---
        print("\nPrecomputing warp maps...")
        warp_layers = []
        for vobj in artboard.children:
            map_x, map_y, alpha_mask, bounds = precompute_warp_maps(
                vobj.control_points, self.tess_density,
                vobj.width, vobj.height
            )

            # Object center is at (left, top) in canvas space.
            # Warp bounds are in local space (relative to center).
            # Canvas position of warped image top-left corner:
            canvas_x = vobj.left + bounds['minX'] * vobj.scale_x
            canvas_y = vobj.top + bounds['minY'] * vobj.scale_y
            # Convert to artboard-relative coordinates:
            art_x = int(round(canvas_x - artboard.left))
            art_y = int(round(canvas_y - artboard.top))

            scaled_w = max(1, int(bounds['width'] * vobj.scale_x))
            scaled_h = max(1, int(bounds['height'] * vobj.scale_y))

            print(f"  {vobj.title}: warped {bounds['width']}x{bounds['height']} "
                  f"-> scaled {scaled_w}x{scaled_h} "
                  f"@ artboard ({art_x}, {art_y})")

            warp_layers.append({
                'map_x': map_x,
                'map_y': map_y,
                'alpha_mask': alpha_mask,
                'bounds': bounds,
                'art_x': art_x,
                'art_y': art_y,
                'scaled_w': scaled_w,
                'scaled_h': scaled_h,
                'obj': vobj,
            })

        # --- Set up output video writer ---
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out_w, out_h = artboard.width, artboard.height
        writer = cv2.VideoWriter(output_path, fourcc, fps, (out_w, out_h))
        if not writer.isOpened():
            raise RuntimeError(f"Cannot create video writer for: {output_path}")

        # --- Process frames ---
        print(f"\nProcessing {total_frames} frames into {out_w}x{out_h} canvas...")
        bg_color = (247, 247, 247)  # BGR background from project JSON

        for frame_idx in range(total_frames):
            if frame_idx % fps == 0:
                elapsed_sec = frame_idx // fps
                print(f"  Frame {frame_idx}/{total_frames} "
                      f"({elapsed_sec}s / {total_frames // fps}s)")

            # Start with background canvas (BGR, 3-channel for video output)
            canvas = np.full((out_h, out_w, 3), bg_color, dtype=np.uint8)

            for i, layer in enumerate(warp_layers):
                ret, frame = captures[i].read()
                if not ret:
                    # Video ended early; use a black frame
                    frame = np.zeros(
                        (layer['obj'].height, layer['obj'].width, 3),
                        dtype=np.uint8
                    )

                vobj = layer['obj']

                # Resize frame to match the object's declared dimensions
                if frame.shape[1] != vobj.width or frame.shape[0] != vobj.height:
                    frame = cv2.resize(frame, (vobj.width, vobj.height))

                # Apply the precomputed warp
                warped = apply_warp_frame(
                    frame, layer['map_x'], layer['map_y'], layer['alpha_mask']
                )

                # Scale the warped result to match object's scaleX/scaleY
                if (layer['scaled_w'] != warped.shape[1]
                        or layer['scaled_h'] != warped.shape[0]):
                    warped = cv2.resize(
                        warped,
                        (layer['scaled_w'], layer['scaled_h']),
                        interpolation=cv2.INTER_LINEAR
                    )

                # Alpha-composite onto the artboard canvas
                ax, ay = layer['art_x'], layer['art_y']
                wh, ww = warped.shape[:2]

                # Compute clipped copy region
                src_x0 = max(0, -ax)
                src_y0 = max(0, -ay)
                dst_x0 = max(0, ax)
                dst_y0 = max(0, ay)
                copy_w = min(ww - src_x0, out_w - dst_x0)
                copy_h = min(wh - src_y0, out_h - dst_y0)

                if copy_w <= 0 or copy_h <= 0:
                    continue

                src_x1 = src_x0 + copy_w
                src_y1 = src_y0 + copy_h
                dst_x1 = dst_x0 + copy_w
                dst_y1 = dst_y0 + copy_h

                roi = warped[src_y0:src_y1, src_x0:src_x1]
                alpha = roi[:, :, 3:4].astype(np.float32) / 255.0

                bg_region = canvas[dst_y0:dst_y1, dst_x0:dst_x1].astype(np.float32)
                fg = roi[:, :, :3].astype(np.float32)

                blended = fg * alpha + bg_region * (1.0 - alpha)
                canvas[dst_y0:dst_y1, dst_x0:dst_x1] = blended.astype(np.uint8)

            writer.write(canvas)

        # --- Cleanup ---
        writer.release()
        for cap in captures:
            cap.release()

        print(f"\nDone! Saved: {output_path} "
              f"({out_w}x{out_h}, {total_frames} frames @ {fps} fps)")


# =============================================================================
# CLI Entry Point
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='NURBS/Bezier Video Warp Engine - '
                    'Replicates fabric.js NURBS warping for video layers'
    )
    parser.add_argument('--json', type=str, required=True,
                        help='Path to fabric.js project JSON (e.g., design.json)')
    parser.add_argument('--output', type=str, default='warped_output.mp4',
                        help='Output video path (default: warped_output.mp4)')
    parser.add_argument('--video-dir', type=str, default='videos',
                        help='Directory to cache downloaded videos (default: videos)')
    parser.add_argument('--density', type=int, default=31,
                        help='Tessellation density per direction (default: 31)')
    parser.add_argument('--fps', type=int, default=30,
                        help='Output video FPS (default: 30)')

    args = parser.parse_args()

    engine = VideoWarpEngine(tessellation_density=args.density)
    engine.process(
        json_path=args.json,
        output_path=args.output,
        video_dir=args.video_dir,
        fps=args.fps,
    )


if __name__ == '__main__':
    main()
