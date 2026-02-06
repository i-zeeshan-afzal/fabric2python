"""
NURBS/Bezier Surface Image Warping Engine
==========================================
Replicates the fabric.js + verb-nurbs-web WebGL warping pipeline in pure Python.

The original JS pipeline:
  1. Takes a 5x5 grid of 3D control points (NURBS surface)
  2. Creates a NURBS surface via verb-nurbs-web (byKnotsControlPointsWeights)
  3. Tessellates the surface into triangles
  4. Renders the source image texture-mapped onto the mesh via WebGL shaders

This Python version replaces that with:
  1. Bezier surface evaluation (the knot vectors make it equivalent to a degree-4 Bezier)
  2. Triangle rasterization with barycentric interpolation (software renderer)
  3. OpenCV for image I/O and final compositing

Usage:
    python nurbs_warp.py --json project.json --images img1.png img2.png img3.png --output result.png

Or as a library:
    from nurbs_warp import NurbsWarpEngine
    engine = NurbsWarpEngine()
    warped = engine.warp_image(source_image, control_points_5x5)
"""

import json
import sys
import argparse
import numpy as np
import cv2
from typing import List, Tuple, Optional
from dataclasses import dataclass, field
from scipy.special import comb


# =============================================================================
# Bezier Surface Evaluation
# =============================================================================
# With degree = (n_control_points - 1) = 4 and knot vector [0,0,0,0,0, 1,1,1,1,1],
# the NURBS surface is exactly a degree-4 Bezier surface.
# Bernstein basis: B_{i,n}(t) = C(n,i) * t^i * (1-t)^(n-i)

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
        Grid of control points. M columns (u-direction), N rows (v-direction).
        Each point is [x, y] or [x, y, z].
    num_u, num_v : int
        Number of evaluation points in each direction.

    Returns
    -------
    points : np.ndarray, shape (num_u * num_v, 2)
        Evaluated surface points [x, y].
    uvs : np.ndarray, shape (num_u * num_v, 2)
        Corresponding UV coordinates in [0, 1].
    faces : np.ndarray, shape ((num_u-1)*(num_v-1)*2, 3)
        Triangle face indices.
    """
    cp = np.array(control_points, dtype=np.float64)
    M = cp.shape[0]  # columns / u-direction control points
    N = cp.shape[1]  # rows / v-direction control points
    degree_u = M - 1
    degree_v = N - 1

    u_vals = np.linspace(0, 1, num_u)
    v_vals = np.linspace(0, 1, num_v)

    # Precompute Bernstein basis values
    Bu = np.zeros((num_u, M))
    for i in range(M):
        Bu[:, i] = bernstein_basis(degree_u, i, u_vals)

    Bv = np.zeros((num_v, N))
    for j in range(N):
        Bv[:, j] = bernstein_basis(degree_v, j, v_vals)

    # Evaluate surface: S(u,v) = sum_i sum_j B_i(u) * B_j(v) * P[i,j]
    # Output shape: (num_u, num_v, 2)
    # Using einsum for efficiency:
    #   Bu[u, i] * Bv[v, j] * cp[i, j, d] -> result[u, v, d]
    surface = np.einsum('ui,vj,ijd->uvd', Bu, Bv, cp[:, :, :2])

    # Build UV coordinates
    U, V = np.meshgrid(u_vals, v_vals, indexing='ij')
    uvs = np.stack([U, V], axis=-1).reshape(-1, 2)

    # Build points
    points = surface.reshape(-1, 2)

    # Build triangle faces (2 triangles per quad)
    faces = []
    for i in range(num_u - 1):
        for j in range(num_v - 1):
            idx00 = i * num_v + j
            idx10 = (i + 1) * num_v + j
            idx01 = i * num_v + (j + 1)
            idx11 = (i + 1) * num_v + (j + 1)
            # Triangle 1: top-left
            faces.append([idx00, idx10, idx11])
            # Triangle 2: bottom-right
            faces.append([idx00, idx01, idx11])
    faces = np.array(faces, dtype=np.int32)

    return points, uvs, faces


# =============================================================================
# Software Triangle Rasterizer with Texture Mapping
# =============================================================================

def barycentric_coords(
    px: np.ndarray, py: np.ndarray,
    x0: float, y0: float,
    x1: float, y1: float,
    x2: float, y2: float
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute barycentric coordinates for arrays of points relative to a triangle."""
    denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
    if abs(denom) < 1e-10:
        return np.full_like(px, -1.0), np.full_like(px, -1.0), np.full_like(px, -1.0)

    w0 = ((y1 - y2) * (px - x2) + (x2 - x1) * (py - y2)) / denom
    w1 = ((y2 - y0) * (px - x2) + (x0 - x2) * (py - y2)) / denom
    w2 = 1.0 - w0 - w1
    return w0, w1, w2


def rasterize_textured_mesh(
    output_shape: Tuple[int, int],
    points: np.ndarray,
    uvs: np.ndarray,
    faces: np.ndarray,
    source_image: np.ndarray,
    offset: Tuple[float, float] = (0.0, 0.0)
) -> np.ndarray:
    """
    Software-render a textured triangle mesh onto an output image.

    Parameters
    ----------
    output_shape : (height, width)
        Output canvas size.
    points : (N, 2)
        Vertex positions in output space.
    uvs : (N, 2)
        UV coordinates per vertex, range [0, 1].
    faces : (F, 3)
        Triangle indices.
    source_image : np.ndarray
        Source texture image (H, W, 4) BGRA or (H, W, 3) BGR.
    offset : (ox, oy)
        Offset to apply to vertex positions (for centering).

    Returns
    -------
    output : np.ndarray, shape (height, width, 4) BGRA
    """
    h_out, w_out = output_shape
    src_h, src_w = source_image.shape[:2]

    # Ensure source has alpha channel
    if source_image.shape[2] == 3:
        source_image = cv2.cvtColor(source_image, cv2.COLOR_BGR2BGRA)

    output = np.zeros((h_out, w_out, 4), dtype=np.uint8)

    # Offset points
    pts = points.copy()
    pts[:, 0] -= offset[0]
    pts[:, 1] -= offset[1]

    for face in faces:
        v0, v1, v2 = face
        x0, y0 = pts[v0]
        x1, y1 = pts[v1]
        x2, y2 = pts[v2]

        # Bounding box (clipped to output)
        min_x = max(0, int(np.floor(min(x0, x1, x2))))
        max_x = min(w_out - 1, int(np.ceil(max(x0, x1, x2))))
        min_y = max(0, int(np.floor(min(y0, y1, y2))))
        max_y = min(h_out - 1, int(np.ceil(max(y0, y1, y2))))

        if min_x > max_x or min_y > max_y:
            continue

        # Generate pixel coordinates in bounding box
        px_range = np.arange(min_x, max_x + 1, dtype=np.float64)
        py_range = np.arange(min_y, max_y + 1, dtype=np.float64)
        px_grid, py_grid = np.meshgrid(px_range, py_range)
        px_flat = px_grid.ravel()
        py_flat = py_grid.ravel()

        # Barycentric coordinates
        w0, w1, w2 = barycentric_coords(px_flat, py_flat, x0, y0, x1, y1, x2, y2)

        # Inside-triangle test (with small epsilon for edge cases)
        eps = -1e-4
        mask = (w0 >= eps) & (w1 >= eps) & (w2 >= eps)

        if not np.any(mask):
            continue

        # Interpolate UVs
        u0, v0_uv = uvs[v0]
        u1, v1_uv = uvs[v1]
        u2, v2_uv = uvs[v2]

        tex_u = w0[mask] * u0 + w1[mask] * u1 + w2[mask] * u2
        tex_v = w0[mask] * v0_uv + w1[mask] * v1_uv + w2[mask] * v2_uv

        # Map UV [0,1] to source pixel coordinates
        src_x = np.clip(tex_u * (src_w - 1), 0, src_w - 1).astype(np.int32)
        src_y = np.clip(tex_v * (src_h - 1), 0, src_h - 1).astype(np.int32)

        # Output pixel coordinates
        out_x = px_flat[mask].astype(np.int32)
        out_y = py_flat[mask].astype(np.int32)

        # Sample and write
        output[out_y, out_x] = source_image[src_y, src_x]

    return output


def rasterize_textured_mesh_fast(
    output_shape: Tuple[int, int],
    points: np.ndarray,
    uvs: np.ndarray,
    faces: np.ndarray,
    source_image: np.ndarray,
    offset: Tuple[float, float] = (0.0, 0.0)
) -> np.ndarray:
    """
    Faster approach: build remap tables from the mesh, then use cv2.remap.

    Instead of rasterizing each triangle, we invert the mapping by evaluating
    the surface densely and building a source-coordinate lookup for each output pixel.
    """
    h_out, w_out = output_shape
    src_h, src_w = source_image.shape[:2]

    if source_image.shape[2] == 3:
        source_image = cv2.cvtColor(source_image, cv2.COLOR_BGR2BGRA)

    # Build remap tables
    map_x = np.full((h_out, w_out), -1, dtype=np.float32)
    map_y = np.full((h_out, w_out), -1, dtype=np.float32)
    alpha_mask = np.zeros((h_out, w_out), dtype=np.uint8)

    pts = points.copy()
    pts[:, 0] -= offset[0]
    pts[:, 1] -= offset[1]

    for face in faces:
        v0, v1, v2 = face
        x0, y0 = pts[v0]
        x1, y1 = pts[v1]
        x2, y2 = pts[v2]

        min_x = max(0, int(np.floor(min(x0, x1, x2))))
        max_x = min(w_out - 1, int(np.ceil(max(x0, x1, x2))))
        min_y = max(0, int(np.floor(min(y0, y1, y2))))
        max_y = min(h_out - 1, int(np.ceil(max(y0, y1, y2))))

        if min_x > max_x or min_y > max_y:
            continue

        px_range = np.arange(min_x, max_x + 1, dtype=np.float64)
        py_range = np.arange(min_y, max_y + 1, dtype=np.float64)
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

    # Use cv2.remap for bilinear interpolation
    remapped = cv2.remap(
        source_image, map_x, map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0, 0)
    )

    # Apply alpha mask (only pixels inside mesh)
    remapped[:, :, 3] = np.minimum(remapped[:, :, 3], alpha_mask)

    return remapped


# =============================================================================
# Main Warp Engine
# =============================================================================

@dataclass
class WarpObject:
    """Parsed warp object from the fabric.js JSON."""
    obj_id: str
    left: float
    top: float
    width: int
    height: int
    scale_x: float
    scale_y: float
    angle: float
    control_points: np.ndarray  # shape (5, 5, 3)
    src: str = ""


class NurbsWarpEngine:
    """
    Engine that replicates the fabric.js NURBS warp pipeline.

    The original JS code uses verb-nurbs-web to create a NURBS surface from
    5x5 control points with degree 4 and Bezier knot vectors, then tessellates
    it and renders via WebGL. This class does the same using Bezier math and
    software rasterization.
    """

    def __init__(self, tessellation_density: int = 31):
        """
        Parameters
        ----------
        tessellation_density : int
            Number of evaluation points per direction (matches minDivsU/V + 1).
            The JS code uses 30 divisions = 31 points.
        """
        self.tess_density = tessellation_density

    def parse_project(self, json_path: str) -> List[WarpObject]:
        """Parse a fabric.js project JSON and extract warp objects."""
        with open(json_path, 'r') as f:
            project = json.load(f)

        objects = []
        for obj_str in project.get('objects', []):
            obj = json.loads(obj_str) if isinstance(obj_str, str) else obj_str

            # Extract warp coordinates from the Nurbs filter
            coords = obj.get('warpCoords')
            if coords is None:
                # Try from filters
                for filt in obj.get('filters', []):
                    if filt.get('type') == 'Nurbs':
                        coords = filt.get('coordinates')
                        break

            if coords is None:
                continue

            warp_obj = WarpObject(
                obj_id=obj.get('_id', ''),
                left=obj.get('left', 0),
                top=obj.get('top', 0),
                width=obj.get('width', 0),
                height=obj.get('height', 0),
                scale_x=obj.get('scaleX', 1),
                scale_y=obj.get('scaleY', 1),
                angle=obj.get('angle', 0),
                control_points=np.array(coords, dtype=np.float64),
                src=obj.get('src', '')
            )
            objects.append(warp_obj)

        return objects

    def warp_image(
        self,
        source_image: np.ndarray,
        control_points: np.ndarray,
        pixel_ratio: float = 1.0
    ) -> Tuple[np.ndarray, dict]:
        """
        Warp a single image using NURBS/Bezier control points.

        Parameters
        ----------
        source_image : np.ndarray
            Source image (H, W, 3) or (H, W, 4).
        control_points : np.ndarray, shape (5, 5, 3) or (5, 5, 2)
            The 5x5 grid of control points. These are in image-local coords
            where (0,0) is the image center.
        pixel_ratio : float
            Device pixel ratio scaling (default 1.0 for Python).

        Returns
        -------
        warped_image : np.ndarray (H, W, 4) BGRA
        bounds : dict with keys minX, minY, maxX, maxY, width, height
        """
        cp = control_points.copy() * pixel_ratio

        # Evaluate Bezier surface
        points, uvs, faces = evaluate_bezier_surface(
            cp, self.tess_density, self.tess_density
        )

        # Compute output bounds
        min_x = points[:, 0].min()
        min_y = points[:, 1].min()
        max_x = points[:, 0].max()
        max_y = points[:, 1].max()

        out_w = int(np.ceil(max_x - min_x))
        out_h = int(np.ceil(max_y - min_y))

        bounds = {
            'minX': min_x, 'minY': min_y,
            'maxX': max_x, 'maxY': max_y,
            'width': out_w, 'height': out_h
        }

        # Rasterize with texture mapping
        warped = rasterize_textured_mesh_fast(
            output_shape=(out_h, out_w),
            points=points,
            uvs=uvs,
            faces=faces,
            source_image=source_image,
            offset=(min_x, min_y)
        )

        return warped, bounds

    def composite_warped_images(
        self,
        warped_images: List[Tuple[np.ndarray, dict, WarpObject]],
        background_color: Tuple[int, int, int, int] = (247, 247, 247, 255),
        canvas_size: Optional[Tuple[int, int]] = None
    ) -> np.ndarray:
        """
        Composite multiple warped images onto a single canvas.

        Parameters
        ----------
        warped_images : list of (warped_img, bounds, warp_obj)
        background_color : BGRA tuple
        canvas_size : optional (width, height), auto-calculated if None

        Returns
        -------
        composite : np.ndarray (H, W, 4)
        """
        # Compute global bounds considering object positions and scales
        global_min_x = float('inf')
        global_min_y = float('inf')
        global_max_x = float('-inf')
        global_max_y = float('-inf')

        placement_info = []
        for warped_img, bounds, wobj in warped_images:
            # The warped image bounds are in local coordinates (relative to image center)
            # Object position (left, top) is the canvas position of the center
            # Scale applies to the whole thing
            # After warping, the bounds tell us the local extent

            # Center of the warped region in local coords
            local_cx = (bounds['minX'] + bounds['maxX']) / 2
            local_cy = (bounds['minY'] + bounds['maxY']) / 2

            # Place on canvas: the object's left/top is the center position
            # Warped image pixel (0,0) corresponds to (bounds.minX, bounds.minY) in local
            # The center of the original object is at local (0,0)
            # So pixel (px, py) in warped image = local (bounds.minX + px, bounds.minY + py)
            # Canvas position = left + local * scale

            canvas_x = wobj.left + bounds['minX'] * wobj.scale_x
            canvas_y = wobj.top + bounds['minY'] * wobj.scale_y
            canvas_w = bounds['width'] * wobj.scale_x
            canvas_h = bounds['height'] * wobj.scale_y

            global_min_x = min(global_min_x, canvas_x)
            global_min_y = min(global_min_y, canvas_y)
            global_max_x = max(global_max_x, canvas_x + canvas_w)
            global_max_y = max(global_max_y, canvas_y + canvas_h)

            placement_info.append((canvas_x, canvas_y, canvas_w, canvas_h))

        if canvas_size:
            cw, ch = canvas_size
        else:
            cw = int(np.ceil(global_max_x - global_min_x)) + 20  # padding
            ch = int(np.ceil(global_max_y - global_min_y)) + 20

        # Create canvas
        canvas = np.zeros((ch, cw, 4), dtype=np.uint8)
        canvas[:, :] = background_color

        # Composite each warped image
        for idx, (warped_img, bounds, wobj) in enumerate(warped_images):
            cx, cy, cw_img, ch_img = placement_info[idx]

            # Offset relative to canvas origin
            ox = int(cx - global_min_x) + 10  # padding offset
            oy = int(cy - global_min_y) + 10

            # Scale the warped image
            scaled_w = max(1, int(cw_img))
            scaled_h = max(1, int(ch_img))
            scaled = cv2.resize(warped_img, (scaled_w, scaled_h), interpolation=cv2.INTER_LINEAR)

            # Clip to canvas bounds
            src_x0 = max(0, -ox)
            src_y0 = max(0, -oy)
            dst_x0 = max(0, ox)
            dst_y0 = max(0, oy)
            src_x1 = min(scaled_w, canvas.shape[1] - ox) if ox >= 0 else min(scaled_w, canvas.shape[1])
            src_y1 = min(scaled_h, canvas.shape[0] - oy) if oy >= 0 else min(scaled_h, canvas.shape[0])
            dst_x1 = dst_x0 + (src_x1 - src_x0)
            dst_y1 = dst_y0 + (src_y1 - src_y0)

            if src_x1 <= src_x0 or src_y1 <= src_y0:
                continue

            # Alpha composite
            roi = scaled[src_y0:src_y1, src_x0:src_x1]
            alpha = roi[:, :, 3:4].astype(np.float32) / 255.0

            bg = canvas[dst_y0:dst_y1, dst_x0:dst_x1].astype(np.float32)
            fg = roi.astype(np.float32)

            blended = fg * alpha + bg * (1.0 - alpha)
            canvas[dst_y0:dst_y1, dst_x0:dst_x1] = blended.astype(np.uint8)

        return canvas


# =============================================================================
# Visualization / Debug Helpers
# =============================================================================

def visualize_mesh(
    control_points: np.ndarray,
    tess_density: int = 31,
    image_size: Tuple[int, int] = (800, 800)
) -> np.ndarray:
    """Draw the tessellated mesh for debugging."""
    points, uvs, faces = evaluate_bezier_surface(control_points, tess_density, tess_density)

    min_x, min_y = points.min(axis=0)
    max_x, max_y = points.max(axis=0)
    range_x = max_x - min_x
    range_y = max_y - min_y

    h, w = image_size
    margin = 30

    def to_px(pt):
        x = margin + (pt[0] - min_x) / range_x * (w - 2 * margin)
        y = margin + (pt[1] - min_y) / range_y * (h - 2 * margin)
        return (int(x), int(y))

    canvas = np.ones((h, w, 3), dtype=np.uint8) * 240

    # Draw triangles
    for face in faces:
        p0 = to_px(points[face[0]])
        p1 = to_px(points[face[1]])
        p2 = to_px(points[face[2]])
        cv2.line(canvas, p0, p1, (180, 180, 180), 1, cv2.LINE_AA)
        cv2.line(canvas, p1, p2, (180, 180, 180), 1, cv2.LINE_AA)
        cv2.line(canvas, p2, p0, (180, 180, 180), 1, cv2.LINE_AA)

    # Draw control points
    for i in range(control_points.shape[0]):
        for j in range(control_points.shape[1]):
            pt = to_px(control_points[i, j])
            cv2.circle(canvas, pt, 5, (0, 0, 255), -1, cv2.LINE_AA)
            # Connect control point grid
            if i > 0:
                prev = to_px(control_points[i - 1, j])
                cv2.line(canvas, prev, pt, (0, 0, 200), 1, cv2.LINE_AA)
            if j > 0:
                prev = to_px(control_points[i, j - 1])
                cv2.line(canvas, prev, pt, (0, 0, 200), 1, cv2.LINE_AA)

    return canvas


def create_test_image(width: int, height: int) -> np.ndarray:
    """Create a colorful test/checkerboard image for testing warps."""
    img = np.zeros((height, width, 4), dtype=np.uint8)
    img[:, :, 3] = 255  # full alpha

    # Checkerboard with color gradient
    block = 40
    for y in range(0, height, block):
        for x in range(0, width, block):
            cy = y // block
            cx = x // block
            if (cy + cx) % 2 == 0:
                r = int(255 * x / width)
                g = int(255 * y / height)
                b = 128
            else:
                r = 255
                g = 255
                b = 255

            y1 = min(y + block, height)
            x1 = min(x + block, width)
            img[y:y1, x:x1, 0] = b  # BGR order
            img[y:y1, x:x1, 1] = g
            img[y:y1, x:x1, 2] = r

    # Draw border
    cv2.rectangle(img, (0, 0), (width - 1, height - 1), (0, 0, 0, 255), 3)
    # Draw cross
    cv2.line(img, (0, 0), (width, height), (0, 100, 255, 255), 2)
    cv2.line(img, (width, 0), (0, height), (0, 100, 255, 255), 2)

    return img


# =============================================================================
# CLI Entry Point
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description='NURBS/Bezier Image Warp Engine')
    parser.add_argument('--json', type=str, required=True,
                        help='Path to fabric.js project JSON (e.g., cows.txt)')
    parser.add_argument('--images', nargs='*', default=[],
                        help='Source images for each object (in order)')
    parser.add_argument('--output', type=str, default='warped_output.png',
                        help='Output image path')
    parser.add_argument('--density', type=int, default=31,
                        help='Tessellation density (default: 31)')
    parser.add_argument('--debug', action='store_true',
                        help='Save debug mesh visualizations')
    parser.add_argument('--test', action='store_true',
                        help='Use test images if no source images provided')

    args = parser.parse_args()

    engine = NurbsWarpEngine(tessellation_density=args.density)
    warp_objects = engine.parse_project(args.json)

    print(f"Found {len(warp_objects)} warp objects in project")

    warped_results = []
    for idx, wobj in enumerate(warp_objects):
        print(f"\nObject {idx + 1} ({wobj.obj_id}):")
        print(f"  Size: {wobj.width}x{wobj.height}, Scale: {wobj.scale_x}x{wobj.scale_y}")
        print(f"  Position: ({wobj.left}, {wobj.top})")
        print(f"  Control points shape: {wobj.control_points.shape}")

        # Load or create source image
        if idx < len(args.images):
            src = cv2.imread(args.images[idx], cv2.IMREAD_UNCHANGED)
            if src is None:
                print(f"  WARNING: Could not load {args.images[idx]}, using test image")
                src = create_test_image(wobj.width, wobj.height)
        elif args.test or not args.images:
            src = create_test_image(wobj.width, wobj.height)
            print(f"  Using test image ({wobj.width}x{wobj.height})")
        else:
            print(f"  No image provided, skipping")
            continue

        # Debug: save mesh visualization
        if args.debug:
            mesh_vis = visualize_mesh(wobj.control_points)
            debug_path = f"debug_mesh_{idx}.png"
            cv2.imwrite(debug_path, mesh_vis)
            print(f"  Saved mesh visualization: {debug_path}")

        # Warp the image
        warped, bounds = engine.warp_image(src, wobj.control_points)
        print(f"  Warped size: {bounds['width']}x{bounds['height']}")
        print(f"  Bounds: x=[{bounds['minX']:.0f}, {bounds['maxX']:.0f}], "
              f"y=[{bounds['minY']:.0f}, {bounds['maxY']:.0f}]")

        # Save individual warped image
        if args.debug:
            cv2.imwrite(f"debug_warped_{idx}.png", warped)
            print(f"  Saved warped image: debug_warped_{idx}.png")

        warped_results.append((warped, bounds, wobj))

    # Composite all warped images
    if warped_results:
        print(f"\nCompositing {len(warped_results)} warped images...")
        composite = engine.composite_warped_images(warped_results)
        cv2.imwrite(args.output, composite)
        print(f"Saved composite: {args.output} ({composite.shape[1]}x{composite.shape[0]})")

    return composite if warped_results else None


if __name__ == '__main__':
    main()