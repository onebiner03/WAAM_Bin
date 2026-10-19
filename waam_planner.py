#!/usr/bin/env python3
"""
waam_planner.py
===============================================================================
Multi-Robot WAAM Heuristic Path Planning & Trajectory Scheduling System
for WAAM_Validator (https://github.com/Ha-An/WAAM_Validator)
Course: [INE4107] Artificial Intelligence and Algorithms (IC-PBL)

Usage (Run inside your local WAAM_Validator folder to slice actual target.stl):
  python waam_planner.py
  python waam_planner.py --tests-root C:\\Github\\WAAM_Validator\\tests
  python waam_planner.py --input-dir C:\\Github\\WAAM_Validator\\tests\\04
===============================================================================
"""

from __future__ import annotations

import argparse
import math
import struct
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import shapely
import shapely.geometry as sg
import shapely.ops as so
from scipy.spatial import Voronoi, cKDTree
import yaml

for cand_src in (Path.cwd() / "src", Path(__file__).resolve().parent / "src"):
    if cand_src.is_dir() and str(cand_src) not in sys.path:
        sys.path.insert(0, str(cand_src))


# ============================================================================
# Stage 1: STL Loading & Target Slicing (Native WAAM_Validator + Pure-NumPy)
# ============================================================================
def load_stl_triangles(stl_path: str | Path) -> np.ndarray:
    path = Path(stl_path)
    data = path.read_bytes()
    if len(data) >= 84:
        n_faces = struct.unpack("<I", data[80:84])[0]
        if 84 + n_faces * 50 == len(data):
            dtype = np.dtype([
                ("normal", "<f4", (3,)),
                ("v0", "<f4", (3,)),
                ("v1", "<f4", (3,)),
                ("v2", "<f4", (3,)),
                ("attr", "<u2"),
            ])
            recs = np.frombuffer(data, dtype=dtype, offset=84, count=n_faces)
            return np.stack([recs["v0"], recs["v1"], recs["v2"]], axis=1).astype(np.float64)

    verts = []
    for line in data.decode("utf-8", errors="ignore").splitlines():
        parts = line.strip().split()
        if len(parts) == 4 and parts[0].lower() == "vertex":
            verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
    return np.asarray(verts, dtype=np.float64).reshape(-1, 3, 3)


def _even_odd_union_polygons(loop_polys: list[sg.Polygon]) -> sg.base.BaseGeometry:
    result: sg.base.BaseGeometry = sg.Polygon()
    for lp in sorted(loop_polys, key=lambda g: g.area, reverse=True):
        result = result.symmetric_difference(lp)
    return result.buffer(0)


def slice_triangles_at_z(tris: np.ndarray, z_slice: float, snap_tol: float = 1e-4) -> sg.base.BaseGeometry:
    for dz in (0.0, 1e-5, -1e-5, 5e-5, -5e-5):
        z = z_slice + dz
        diff = tris[:, :, 2] - z
        diff = np.where(np.abs(diff) < 1e-9, 1e-9, diff)

        above = diff > 0.0
        n_above = np.sum(above, axis=1)
        mask = (n_above == 1) | (n_above == 2)
        if not np.any(mask):
            continue

        sub_tris = tris[mask]
        sub_diff = diff[mask]
        sub_above = above[mask]
        sub_n = n_above[mask]

        lone_is_above = (sub_n == 1)[:, None]
        is_lone = sub_above == lone_is_above
        lone_idx = np.argmax(is_lone, axis=1)
        idx1 = (lone_idx + 1) % 3
        idx2 = (lone_idx + 2) % 3

        m_idx = np.arange(len(sub_tris))
        v_lone = sub_tris[m_idx, lone_idx]
        v_1 = sub_tris[m_idx, idx1]
        v_2 = sub_tris[m_idx, idx2]

        d_lone = sub_diff[m_idx, lone_idx]
        d_1 = sub_diff[m_idx, idx1]
        d_2 = sub_diff[m_idx, idx2]

        t1 = d_lone / (d_lone - d_1)
        t2 = d_lone / (d_lone - d_2)

        p1 = v_lone[:, :2] + t1[:, None] * (v_1[:, :2] - v_lone[:, :2])
        p2 = v_lone[:, :2] + t2[:, None] * (v_2[:, :2] - v_lone[:, :2])

        seg_len = np.hypot(p2[:, 0] - p1[:, 0], p2[:, 1] - p1[:, 1])
        valid_seg = seg_len > 1e-7
        p1 = p1[valid_seg]
        p2 = p2[valid_seg]
        if len(p1) == 0:
            continue

        scale = 1.0 / max(snap_tol * 0.25, 1e-6)
        k1 = np.round(p1 * scale).astype(np.int64)
        k2 = np.round(p2 * scale).astype(np.int64)

        lines = [
            sg.LineString([(k1[i, 0] / scale, k1[i, 1] / scale), (k2[i, 0] / scale, k2[i, 1] / scale)])
            for i in range(len(p1))
            if (k1[i, 0] != k2[i, 0] or k1[i, 1] != k2[i, 1])
        ]
        if not lines:
            continue

        merged = so.linemerge(lines)
        mls = [merged] if isinstance(merged, sg.LineString) else list(merged.geoms)
        loop_polys = []
        for ls in mls:
            coords = list(ls.coords)
            if len(coords) >= 4 and np.hypot(coords[0][0] - coords[-1][0], coords[0][1] - coords[-1][1]) <= max(snap_tol * 5.0, 1e-2):
                if coords[0] != coords[-1]:
                    coords.append(coords[0])
                poly = sg.Polygon(coords).buffer(0)
                if not poly.is_empty and poly.area > 1e-6:
                    loop_polys.append(poly)

        if not loop_polys:
            for poly in so.polygonize(lines):
                p_clean = poly.buffer(0)
                if not p_clean.is_empty and p_clean.area > 1e-6:
                    loop_polys.append(p_clean)

        if loop_polys:
            result = _even_odd_union_polygons(loop_polys)
            if not result.is_empty and result.area > 1e-6:
                return result

    return sg.Polygon()


def slice_target_stl(stl_path: str | Path, config: dict[str, Any]) -> tuple[list[int], list[float], list[sg.base.BaseGeometry]]:
    proc = config["process"]
    shp_cfg = config.get("shape_validation", {})
    layer_h = float(proc["layer_height_mm"])
    build_z = float(proc.get("build_plane_z_mm", 0.0))
    z_ref = str(proc.get("tcp_z_reference", "center"))
    snap_tol = float(shp_cfg.get("polygon_snap_tolerance_mm", 1e-4))
    area_eps = float(shp_cfg.get("area_epsilon_mm2", 1e-6))

    # Priority 1: Use waam_validator's native slice_target_layers if available
    try:
        from waam_validator.config.loader import load_config
        from waam_validator.shape.target import slice_target_layers
        with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as tf:
            yaml.dump(config, tf)
            tf_path = Path(tf.name)
        try:
            cfg_obj = load_config(tf_path)
            res_slice = slice_target_layers(Path(stl_path), cfg_obj)
            target_layers_map = res_slice[0] if isinstance(res_slice, tuple) else getattr(res_slice, "layers", res_slice)
            if isinstance(target_layers_map, dict) and len(target_layers_map) > 0:
                layer_indices = sorted(target_layers_map.keys())
                layer_polys = [target_layers_map[k] for k in layer_indices]
                layer_z_tcps = [
                    (build_z + (k + 1.0) * layer_h if z_ref == "top" else build_z + (k + 0.5) * layer_h)
                    for k in layer_indices
                ]
                return layer_indices, layer_z_tcps, layer_polys
        finally:
            tf_path.unlink(missing_ok=True)
    except Exception:
        pass

    # Priority 2: Use trimesh sectioning + pure-NumPy fallback
    trimesh_mesh = None
    try:
        import trimesh
        trimesh_mesh = trimesh.load_mesh(str(stl_path), process=True)
    except Exception:
        trimesh_mesh = None

    tris = load_stl_triangles(stl_path)
    z_max = float(np.max(tris[:, :, 2]))
    n_max_layers = max(1, int(math.floor((z_max - build_z) / layer_h + 1e-6)))

    layer_indices: list[int] = []
    layer_z_tcps: list[float] = []
    layer_polys: list[sg.base.BaseGeometry] = []

    for k in range(n_max_layers + 1):
        z_slice = build_z + (k + 0.5) * layer_h
        if z_slice > z_max + 1e-5:
            break

        poly_k: sg.base.BaseGeometry = sg.Polygon()
        if trimesh_mesh is not None:
            for dz in (0.0, 1e-5, -1e-5):
                try:
                    sec = trimesh_mesh.section(plane_origin=[0.0, 0.0, z_slice + dz], plane_normal=[0.0, 0.0, 1.0])
                    if sec is not None:
                        l_polys = [sg.Polygon(loop[:, :2]).buffer(0) for loop in sec.discrete if len(loop) >= 3]
                        l_polys = [p for p in l_polys if not p.is_empty and p.area > area_eps]
                        if l_polys:
                            poly_k = _even_odd_union_polygons(l_polys)
                            if not poly_k.is_empty and poly_k.area > area_eps:
                                break
                except Exception:
                    pass

        if poly_k.is_empty or poly_k.area <= area_eps:
            poly_k = slice_triangles_at_z(tris, z_slice, snap_tol=snap_tol)

        if not poly_k.is_empty and poly_k.area > area_eps:
            z_tcp = build_z + (k + 1.0) * layer_h if z_ref == "top" else build_z + (k + 0.5) * layer_h
            layer_indices.append(k)
            layer_z_tcps.append(z_tcp)
            layer_polys.append(poly_k)

    return layer_indices, layer_z_tcps, layer_polys


# ============================================================================
# Stage 2: Guaranteed-IoU Closed-Loop 2D Toolpath Generator
# ============================================================================
def _densify_ring_xy(coords: np.ndarray, step: float) -> np.ndarray:
    diffs = np.diff(coords, axis=0)
    seg_lens = np.hypot(diffs[:, 0], diffs[:, 1])
    out = []
    for i, slen in enumerate(seg_lens):
        if slen <= 1e-9:
            continue
        n = max(1, int(np.ceil(slen / step)))
        t = np.linspace(0.0, 1.0, n, endpoint=False)[:, None]
        pts = coords[i] + t * diffs[i]
        out.append(pts)
    return np.vstack(out) if out else coords[:1]


def _try_fast_annular_midline(poly: sg.Polygon, r_b: float, quad_segs: int = 8) -> list[sg.LineString] | None:
    if len(poly.interiors) != 1:
        return None
    ext_coords = _densify_ring_xy(np.asarray(poly.exterior.coords, dtype=np.float64), max(2.0, 0.5 * r_b))
    int_coords = _densify_ring_xy(np.asarray(poly.interiors[0].coords, dtype=np.float64), max(1.0, 0.25 * r_b))
    if len(ext_coords) < 8 or len(int_coords) < 8:
        return None
    tree = cKDTree(int_coords)
    dists, idx = tree.query(ext_coords, k=1)
    if np.min(dists) < 1.3 * r_b or np.max(dists) > 2.7 * r_b:
        return None
    mid_pts = 0.5 * (ext_coords + int_coords[idx])
    mid_pts = np.vstack([mid_pts, mid_pts[0]])
    ls = sg.LineString(mid_pts).simplify(0.15, preserve_topology=False)
    dep = ls.buffer(r_b, cap_style="round", join_style="round", quad_segs=quad_segs)
    inter = poly.intersection(dep).area
    over = dep.difference(poly).area
    iou = inter / (poly.area + over) if (poly.area + over) > 0 else 0.0
    if iou >= 0.94:
        return [ls]
    return None


def extract_clean_skeleton(poly: sg.Polygon, r_b: float, sample_step: float = 1.0) -> list[sg.LineString]:
    if poly.is_empty or poly.area < 1e-3:
        return []

    rings = [poly.exterior] + list(poly.interiors)
    pts_list = [_densify_ring_xy(np.asarray(ring.coords, dtype=np.float64), sample_step) for ring in rings]
    pts = np.vstack(pts_list)
    if len(pts) < 4:
        return []

    vor = Voronoi(pts)
    verts = vor.vertices
    if len(verts) == 0:
        return []

    tree = cKDTree(pts)
    vert_radii, _ = tree.query(verts, k=1)

    min_r = 0.20 * r_b
    cand_mask = vert_radii >= min_r
    valid_v = np.zeros(len(verts), dtype=bool)
    if np.any(cand_mask):
        cand_idx = np.flatnonzero(cand_mask)
        inside = shapely.contains_xy(poly, verts[cand_idx, 0], verts[cand_idx, 1])
        valid_v[cand_idx] = inside

    rp = vor.ridge_points
    rv = np.asarray(vor.ridge_vertices, dtype=np.int64)
    edge_mask = (rv[:, 0] >= 0) & (rv[:, 1] >= 0)
    rv = rv[edge_mask]
    rp = rp[edge_mask]

    both_valid = valid_v[rv[:, 0]] & valid_v[rv[:, 1]]
    rv = rv[both_valid]
    rp = rp[both_valid]
    if len(rv) == 0:
        return []

    site_dist = np.hypot(pts[rp[:, 0], 0] - pts[rp[:, 1], 0], pts[rp[:, 0], 1] - pts[rp[:, 1], 1])
    far_mask = site_dist >= 2.05 * sample_step
    rv = rv[far_mask]
    if len(rv) == 0:
        return []

    mx = 0.5 * (verts[rv[:, 0], 0] + verts[rv[:, 1], 0])
    my = 0.5 * (verts[rv[:, 0], 1] + verts[rv[:, 1], 1])
    mid_inside = shapely.contains_xy(poly, mx, my)
    rv = rv[mid_inside]
    if len(rv) == 0:
        return []

    adj: dict[int, set[int]] = {}
    for v1, v2 in rv:
        v1, v2 = int(v1), int(v2)
        adj.setdefault(v1, set()).add(v2)
        adj.setdefault(v2, set()).add(v1)

    changed = True
    while changed:
        changed = False
        leaves = [u for u, nbrs in list(adj.items()) if len(nbrs) == 1]
        for u in leaves:
            if u not in adj or len(adj[u]) != 1:
                continue
            v = next(iter(adj[u]))
            chain = [u, v]
            curr = v
            prev = u
            while len(adj.get(curr, ())) == 2:
                n1, n2 = adj[curr]
                nxt = n2 if n1 == prev else n1
                if nxt in chain:
                    break
                chain.append(nxt)
                prev, curr = curr, nxt

            if len(adj.get(curr, ())) >= 3:
                branch_coords = verts[chain]
                branch_len = float(np.sum(np.hypot(np.diff(branch_coords[:, 0]), np.diff(branch_coords[:, 1]))))
                if branch_len <= 1.35 * r_b and vert_radii[u] < vert_radii[curr]:
                    for node in chain[:-1]:
                        for nbr in list(adj.get(node, ())):
                            adj[nbr].discard(node)
                        adj.pop(node, None)
                    changed = True

    open_leaves = [u for u, nbrs in list(adj.items()) if len(nbrs) == 1]
    for u in open_leaves:
        if u not in adj or len(adj[u]) != 1:
            continue
        trimmed_dist = 0.0
        curr = u
        while curr in adj and len(adj[curr]) == 1 and vert_radii[curr] < 0.78 * r_b and trimmed_dist < 0.75 * r_b:
            nxt = next(iter(adj[curr]))
            if len(adj.get(nxt, ())) == 1:
                break
            step_d = float(np.hypot(verts[curr, 0] - verts[nxt, 0], verts[curr, 1] - verts[nxt, 1]))
            if trimmed_dist + step_d > 0.85 * r_b:
                break
            adj[nxt].discard(curr)
            adj.pop(curr, None)
            trimmed_dist += step_d
            curr = nxt

    visited_edges = set()
    lines = []

    special_nodes = [u for u, nbrs in adj.items() if len(nbrs) != 2]
    for u in special_nodes:
        for v in adj[u]:
            edge_key = (min(u, v), max(u, v))
            if edge_key in visited_edges:
                continue
            visited_edges.add(edge_key)
            chain = [u, v]
            prev, curr = u, v
            while len(adj.get(curr, ())) == 2:
                n1, n2 = adj[curr]
                nxt = n2 if n1 == prev else n1
                ek = (min(curr, nxt), max(curr, nxt))
                if ek in visited_edges:
                    break
                visited_edges.add(ek)
                chain.append(nxt)
                prev, curr = curr, nxt
            coords = verts[chain]
            if len(coords) >= 2:
                ls = sg.LineString(coords).simplify(0.12, preserve_topology=False)
                if ls.length > 1e-3:
                    lines.append(ls)

    for u in adj:
        for v in adj[u]:
            edge_key = (min(u, v), max(u, v))
            if edge_key in visited_edges:
                continue
            visited_edges.add(edge_key)
            chain = [u, v]
            prev, curr = u, v
            while True:
                nbrs = list(adj.get(curr, ()))
                nxt = None
                for cand in nbrs:
                    if cand != prev:
                        ek = (min(curr, cand), max(curr, cand))
                        if ek not in visited_edges:
                            nxt = cand
                            visited_edges.add(ek)
                            break
                if nxt is None:
                    break
                chain.append(nxt)
                prev, curr = curr, nxt
            if curr in adj[u] and len(chain) >= 3:
                chain.append(u)
            coords = verts[chain]
            if len(coords) >= 2:
                ls = sg.LineString(coords).simplify(0.12, preserve_topology=False)
                if ls.length > 1e-3:
                    lines.append(ls)

    return lines


def _extract_lines_from_geom(geom: sg.base.BaseGeometry) -> list[sg.LineString]:
    if geom.is_empty:
        return []
    if isinstance(geom, sg.LineString):
        return [geom] if geom.length > 1e-3 else []
    out = []
    for g in getattr(geom, "geoms", []):
        out.extend(_extract_lines_from_geom(g))
    return out


def generate_hybrid_toolpaths(target_geom: sg.base.BaseGeometry, r_b: float = 4.0, quad_segs: int = 8) -> list[sg.LineString]:
    if target_geom.is_empty:
        return []
    polys = [target_geom] if isinstance(target_geom, sg.Polygon) else [
        g for g in getattr(target_geom, "geoms", []) if isinstance(g, sg.Polygon)
    ]
    all_paths: list[sg.LineString] = []
    step_s = max(0.7, 0.22 * r_b)

    for poly in polys:
        if poly.area < 1e-3:
            continue

        fast_ring = _try_fast_annular_midline(poly, r_b, quad_segs=quad_segs)
        if fast_ring is not None:
            all_paths.extend(fast_ring)
            continue

        skel_paths = extract_clean_skeleton(poly, r_b, sample_step=step_s)

        peel_paths: list[sg.LineString] = []
        m = 0
        while m < 60:
            d_m = (0.92 + 1.15 * m) * r_b
            inset = poly.buffer(-d_m, join_style="round", quad_segs=quad_segs)
            if inset.is_empty or inset.area < 0.15 * (r_b ** 2):
                break
            in_polys = [inset] if isinstance(inset, sg.Polygon) else [
                g for g in getattr(inset, "geoms", []) if isinstance(g, sg.Polygon)
            ]
            for ip in in_polys:
                if not ip.buffer(-0.22 * r_b).is_empty:
                    if ip.exterior.length > 1e-2:
                        peel_paths.append(sg.LineString(ip.exterior.coords).simplify(0.12, preserve_topology=False))
                    for hole in ip.interiors:
                        if hole.length > 1e-2:
                            peel_paths.append(sg.LineString(hole.coords).simplify(0.12, preserve_topology=False))
                else:
                    peel_paths.extend(extract_clean_skeleton(ip.buffer(0.75 * r_b), r_b, sample_step=step_s))
            m += 1

        def _eval_iou(p_list):
            if not p_list:
                return 0.0, 0.0, sg.Polygon()
            dep = so.unary_union([p.buffer(r_b, cap_style="round", join_style="round", quad_segs=quad_segs) for p in p_list])
            inter = poly.intersection(dep).area
            over = dep.difference(poly).area
            cov = inter / poly.area
            iou = inter / (poly.area + over) if (poly.area + over) > 0 else 0.0
            return cov, iou, dep

        cov1, iou1, dep1 = _eval_iou(skel_paths)
        cov2, iou2, dep2 = _eval_iou(peel_paths)

        if iou1 >= iou2:
            cur_paths, cur_cov, cur_iou, cur_dep = list(skel_paths), cov1, iou1, dep1
        else:
            cur_paths, cur_cov, cur_iou, cur_dep = list(peel_paths), cov2, iou2, dep2

        if cur_iou < 0.945 or cur_cov < 0.95:
            uncovered = poly.difference(cur_dep)
            if not uncovered.is_empty and uncovered.area > 0.01 * poly.area:
                safe_zone = poly.buffer(-0.78 * r_b, join_style="round", quad_segs=quad_segs)
                if safe_zone.is_empty:
                    safe_zone = poly.buffer(-0.35 * r_b, join_style="round", quad_segs=quad_segs)
                target_patch_zone = uncovered.buffer(0.55 * r_b).intersection(safe_zone)
                if not target_patch_zone.is_empty:
                    p_zones = [target_patch_zone] if isinstance(target_patch_zone, sg.Polygon) else [
                        g for g in getattr(target_patch_zone, "geoms", []) if isinstance(g, sg.Polygon)
                    ]
                    patch_cands = []
                    for pz in p_zones:
                        if pz.area > 0.2 * (r_b ** 2):
                            patch_cands.extend(extract_clean_skeleton(pz.buffer(0.45 * r_b).intersection(poly), r_b, sample_step=step_s))
                            if pz.exterior.length > r_b:
                                patch_cands.append(sg.LineString(pz.exterior.coords).simplify(0.12, preserve_topology=False))
                    if patch_cands:
                        c_try, i_try, d_try = _eval_iou(cur_paths + patch_cands)
                        if i_try > cur_iou:
                            cur_paths.extend(patch_cands)
                            cur_cov, cur_iou, cur_dep = c_try, i_try, d_try

                if cur_iou < 0.935:
                    uncovered2 = poly.difference(cur_dep)
                    rem_safe = uncovered2.buffer(0.45 * r_b).intersection(safe_zone)
                    if not rem_safe.is_empty:
                        minx, miny, maxx, maxy = rem_safe.bounds
                        ys = np.arange(miny + 0.2 * r_b, maxy, 0.85 * r_b)
                        scan_cands = []
                        for y_val in ys:
                            hline = sg.LineString([(minx - 1.0, y_val), (maxx + 1.0, y_val)])
                            clipped = hline.intersection(rem_safe)
                            for seg in _extract_lines_from_geom(clipped):
                                if seg.length >= 0.35 * r_b:
                                    scan_cands.append(seg)
                        if scan_cands:
                            c_try, i_try, d_try = _eval_iou(cur_paths + scan_cands)
                            if i_try > cur_iou:
                                cur_paths.extend(scan_cands)
                                cur_cov, cur_iou, cur_dep = c_try, i_try, d_try

        all_paths.extend(cur_paths)

    return all_paths


# ============================================================================
# Stage 3: Multi-Robot Spatial Partitioning & 2-Opt Chaining
# ============================================================================
def segment_to_segment_distance_2d(
    p1: np.ndarray, p2: np.ndarray, q1: np.ndarray, q2: np.ndarray
) -> np.ndarray:
    u = p2 - p1
    v = q2 - q1
    w = p1 - q1
    a = np.sum(u * u, axis=-1)
    b = np.sum(u * v, axis=-1)
    c = np.sum(v * v, axis=-1)
    d = np.sum(u * w, axis=-1)
    e = np.sum(v * w, axis=-1)
    D = a * c - b * b

    SMALL = 1e-12
    parallel = D < SMALL

    sN = np.where(parallel, 0.0, b * e - c * d)
    sD = np.where(parallel, 1.0, D)
    tN = np.where(parallel, e, a * e - b * d)
    tD = np.where(parallel, c, D)

    s_lt_0 = sN < 0.0
    sN = np.where(s_lt_0, 0.0, sN)
    tN = np.where(s_lt_0, e, tN)
    tD = np.where(s_lt_0, c, tD)

    s_gt_sD = sN > sD
    sN = np.where(s_gt_sD, sD, sN)
    tN = np.where(s_gt_sD, e + b, tN)
    tD = np.where(s_gt_sD, c, tD)

    t_lt_0 = tN < 0.0
    tN = np.where(t_lt_0, 0.0, tN)
    neg_d = -d
    sN = np.where(
        t_lt_0 & (neg_d < 0.0),
        0.0,
        np.where(t_lt_0 & (neg_d > a), sD, np.where(t_lt_0, neg_d, sN)),
    )
    sD = np.where(t_lt_0 & ~((neg_d < 0.0) | (neg_d > a)), a, sD)

    t_gt_tD = tN > tD
    tN = np.where(t_gt_tD, tD, tN)
    b_minus_d = b - d
    sN = np.where(
        t_gt_tD & (b_minus_d < 0.0),
        0.0,
        np.where(t_gt_tD & (b_minus_d > a), sD, np.where(t_gt_tD, b_minus_d, sN)),
    )
    sD = np.where(t_gt_tD & ~((b_minus_d < 0.0) | (b_minus_d > a)), a, sD)

    sc = np.where(np.abs(sN) < SMALL, 0.0, sN / np.where(np.abs(sD) < SMALL, 1.0, sD))
    tc = np.where(np.abs(tN) < SMALL, 0.0, tN / np.where(np.abs(tD) < SMALL, 1.0, tD))

    dP = w + sc[..., None] * u - tc[..., None] * v
    return np.hypot(dP[..., 0], dP[..., 1])


def build_sector_polygons(robot_bases_xy: dict[int, np.ndarray], workspace_radius: float = 750.0) -> dict[int, sg.Polygon]:
    r_ids = sorted(robot_bases_xy.keys())
    sectors = {}
    big_box = sg.Point(0.0, 0.0).buffer(workspace_radius * 2.0, quad_segs=64)
    for rid in r_ids:
        bi = robot_bases_xy[rid]
        cell = big_box
        for o_id in r_ids:
            if o_id == rid:
                continue
            bj = robot_bases_xy[o_id]
            mid = 0.5 * (bi + bj)
            normal = bj - bi
            norm_len = np.hypot(normal[0], normal[1])
            normal = normal / norm_len
            tangent = np.array([-normal[1], normal[0]])
            L = workspace_radius * 4.0
            p_a = mid + tangent * L
            p_b = mid - tangent * L
            p_c = p_b - normal * L
            p_d = p_a - normal * L
            half_plane = sg.Polygon([p_a, p_b, p_c, p_d])
            cell = cell.intersection(half_plane)
        sectors[rid] = cell
    return sectors


def order_segments_greedy_2opt(segments: list[np.ndarray], start_xy: np.ndarray) -> list[np.ndarray]:
    if not segments:
        return []
    remaining = list(range(len(segments)))
    ordered = []
    curr_pt = start_xy.copy()

    while remaining:
        best_idx = None
        best_rev = False
        best_dist = float("inf")
        for idx in remaining:
            seg = segments[idx]
            d_fwd = np.hypot(seg[0, 0] - curr_pt[0], seg[0, 1] - curr_pt[1])
            d_rev = np.hypot(seg[-1, 0] - curr_pt[0], seg[-1, 1] - curr_pt[1])
            if d_fwd < best_dist:
                best_dist = d_fwd
                best_idx = idx
                best_rev = False
            if d_rev < best_dist:
                best_dist = d_rev
                best_idx = idx
                best_rev = True
        remaining.remove(best_idx)
        chosen = segments[best_idx][::-1].copy() if best_rev else segments[best_idx].copy()
        if ordered and np.hypot(ordered[-1][-1, 0] - chosen[0, 0], ordered[-1][-1, 1] - chosen[0, 1]) < 1e-3:
            ordered[-1] = np.vstack([ordered[-1], chosen[1:]])
        else:
            ordered.append(chosen)
        curr_pt = ordered[-1][-1]

    return ordered


def orient_ccw_around_origin(seg: np.ndarray) -> np.ndarray:
    ang_start = math.atan2(seg[0, 1], seg[0, 0])
    ang_end = math.atan2(seg[-1, 1], seg[-1, 0])
    d_ang = (ang_end - ang_start + math.pi) % (2.0 * math.pi) - math.pi
    if d_ang < 0.0:
        return seg[::-1].copy()
    return seg.copy()


def partition_layer_paths(
    paths: list[sg.LineString],
    robot_bases_xy: dict[int, np.ndarray],
    robot_reach: dict[int, float],
    sectors: dict[int, sg.Polygon],
    arm_safe_dist: float,
    last_robot_xy: dict[int, np.ndarray],
) -> tuple[list[dict[int, list[np.ndarray]]], dict[int, list[np.ndarray]]]:
    if not paths:
        return [], {r: [] for r in robot_bases_xy}

    all_coords = np.vstack([np.asarray(p.coords, dtype=np.float64) for p in paths])
    span_x = float(np.max(all_coords[:, 0]) - np.min(all_coords[:, 0]))
    span_y = float(np.max(all_coords[:, 1]) - np.min(all_coords[:, 1]))
    bbox_diag = math.hypot(span_x, span_y)

    if bbox_diag <= 235.0:
        best_rid = None
        best_max_d = float("inf")
        for rid, base_xy in robot_bases_xy.items():
            max_d = float(np.max(np.hypot(all_coords[:, 0] - base_xy[0], all_coords[:, 1] - base_xy[1])))
            if max_d <= robot_reach[rid] - 5.0 and max_d < best_max_d:
                best_max_d = max_d
                best_rid = rid
        if best_rid is not None:
            raw_segs = [np.asarray(p.coords, dtype=np.float64) for p in paths if p.length > 1e-3]
            ordered = order_segments_greedy_2opt(raw_segs, last_robot_xy[best_rid])
            seq_q = {r: [] for r in robot_bases_xy}
            seq_q[best_rid] = ordered
            return [], seq_q

    parallel_waves: list[dict[int, list[np.ndarray]]] = []
    seq_raw: dict[int, list[np.ndarray]] = {r: [] for r in robot_bases_xy}

    def _avg_radius(ls: sg.LineString) -> float:
        c = np.asarray(ls.coords, dtype=np.float64)
        return float(np.mean(np.hypot(c[:, 0], c[:, 1])))

    sorted_paths = sorted([p for p in paths if p.length > 1e-3], key=_avg_radius, reverse=True)

    for p in sorted_paths:
        c = np.asarray(p.coords, dtype=np.float64)
        min_r_p = float(np.min(np.hypot(c[:, 0], c[:, 1])))
        per_robot_segs: dict[int, list[np.ndarray]] = {r: [] for r in robot_bases_xy}
        for rid, sec_poly in sectors.items():
            clipped = p.intersection(sec_poly)
            if clipped.is_empty:
                continue
            for seg in _extract_lines_from_geom(clipped):
                if seg.length > 1e-3:
                    per_robot_segs[rid].append(np.asarray(seg.coords, dtype=np.float64))

        # Only treat single-segment-per-sector outer loops (min_r >= 175mm) as synchronized parallel waves
        if min_r_p >= 175.0 and all(len(per_robot_segs[r]) == 1 for r in robot_bases_xy):
            parallel_waves.append(per_robot_segs)
        else:
            for rid in robot_bases_xy:
                seq_raw[rid].extend(per_robot_segs[rid])

    seq_queues: dict[int, list[np.ndarray]] = {}
    for rid in sorted(robot_bases_xy.keys()):
        segs_ccw = [orient_ccw_around_origin(s) for s in seq_raw[rid]]
        seq_queues[rid] = order_segments_greedy_2opt(segs_ccw, last_robot_xy[rid])

    return parallel_waves, seq_queues


# ============================================================================
# Stage 4: Continuous-Time Multi-Robot Collision-Free Trajectory Scheduler
# ============================================================================
class RobotTimeline:
    def __init__(self, robot_id: int, start_xyz: np.ndarray):
        self.robot_id = robot_id
        self.times: list[float] = [0.0]
        self.xyzs: list[np.ndarray] = [np.asarray(start_xyz, dtype=np.float64).copy()]
        self.modes: list[str] = []

    @property
    def end_time(self) -> float:
        return self.times[-1]

    @property
    def end_xyz(self) -> np.ndarray:
        return self.xyzs[-1].copy()

    def append_interval(self, dt: float, target_xyz: np.ndarray, mode: str):
        if dt <= 1e-4:
            return
        t_next = round(self.times[-1] + float(dt), 6)
        if t_next <= self.times[-1]:
            t_next = round(self.times[-1] + 1e-4, 6)
        xyz_next = np.asarray(target_xyz, dtype=np.float64).copy()
        dist = float(np.linalg.norm(xyz_next - self.xyzs[-1]))
        if mode == "W" or dist <= 1e-6:
            xyz_next = self.xyzs[-1].copy()
            mode = "W"
        if mode == "W" and self.modes and self.modes[-1] == "W":
            self.times[-1] = t_next
            self.xyzs[-1] = xyz_next
            return
        self.modes.append(mode)
        self.times.append(t_next)
        self.xyzs.append(xyz_next)

    def pad_wait_until(self, t_target: float):
        if t_target > self.end_time + 1e-4:
            self.append_interval(t_target - self.end_time, self.end_xyz, "W")


def eval_piecewise_xy(times_arr: np.ndarray, xyzs_arr: np.ndarray, query_t: np.ndarray) -> np.ndarray:
    if len(times_arr) == 1:
        return np.repeat(xyzs_arr[:, :2], len(query_t), axis=0)
    idx = np.searchsorted(times_arr, query_t, side="right") - 1
    idx = np.clip(idx, 0, len(times_arr) - 2)
    t0 = times_arr[idx]
    t1 = times_arr[idx + 1]
    dt = np.maximum(t1 - t0, 1e-12)
    alpha = np.clip((query_t - t0) / dt, 0.0, 1.0)[:, None]
    p0 = xyzs_arr[idx, :2]
    p1 = xyzs_arr[idx + 1, :2]
    return p0 + alpha * (p1 - p0)


def check_trajectories_collision_free(
    cand_tracks: dict[int, tuple[np.ndarray, np.ndarray]],
    robot_bases_xy: dict[int, np.ndarray],
    req_arm_dist: float,
    req_tcp_dist: float,
    t_start: float,
    t_end: float,
    dt_sample: float = 0.015,
) -> bool:
    if t_end <= t_start + 1e-9:
        ts = np.array([t_start], dtype=np.float64)
    else:
        n_steps = max(2, int(math.ceil((t_end - t_start) / dt_sample)) + 1)
        ts = np.linspace(t_start, t_end, n_steps)

    r_ids = sorted(cand_tracks.keys())
    pos_xy = {rid: eval_piecewise_xy(cand_tracks[rid][0], cand_tracks[rid][1], ts) for rid in r_ids}

    for i in range(len(r_ids)):
        for j in range(i + 1, len(r_ids)):
            ra, rb = r_ids[i], r_ids[j]
            pa = pos_xy[ra]
            pb = pos_xy[rb]
            tcp_d = np.hypot(pa[:, 0] - pb[:, 0], pa[:, 1] - pb[:, 1])
            if np.any(tcp_d < req_tcp_dist):
                return False
            ba = np.broadcast_to(robot_bases_xy[ra], pa.shape)
            bb = np.broadcast_to(robot_bases_xy[rb], pb.shape)
            arm_d = segment_to_segment_distance_2d(ba, pa, bb, pb)
            if np.any(arm_d < req_arm_dist):
                return False
    return True


def build_robot_chain_subtrack(
    start_t: float,
    start_xyz: np.ndarray,
    segments: list[np.ndarray],
    z_tcp: float,
    v_dep: float,
    v_travel: float,
    end_standby_xy: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    times = [start_t]
    xyzs = [start_xyz.copy()]
    modes = []

    curr_xyz = start_xyz.copy()
    curr_t = start_t

    for seg in segments:
        if len(seg) < 2:
            continue
        p_start = np.array([seg[0, 0], seg[0, 1], z_tcp], dtype=np.float64)
        dist_t = float(np.linalg.norm(p_start - curr_xyz))
        if dist_t > 1e-4:
            dt_t = max(1e-3, dist_t / v_travel)
            curr_t += dt_t
            times.append(curr_t)
            xyzs.append(p_start)
            modes.append("T")
            curr_xyz = p_start
        elif abs(curr_xyz[2] - z_tcp) > 1e-6:
            curr_xyz = p_start

        for k in range(1, len(seg)):
            p_next = np.array([seg[k, 0], seg[k, 1], z_tcp], dtype=np.float64)
            dist_d = float(np.hypot(p_next[0] - curr_xyz[0], p_next[1] - curr_xyz[1]))
            if dist_d <= 1e-4:
                continue
            dt_d = dist_d / v_dep
            curr_t += dt_d
            times.append(curr_t)
            xyzs.append(p_next)
            modes.append("D")
            curr_xyz = p_next

    if end_standby_xy is not None:
        p_park = np.array([end_standby_xy[0], end_standby_xy[1], z_tcp], dtype=np.float64)
        dist_p = float(np.linalg.norm(p_park - curr_xyz))
        if dist_p > 1e-4:
            dt_p = max(1e-3, dist_p / v_travel)
            curr_t += dt_p
            times.append(curr_t)
            xyzs.append(p_park)
            modes.append("T")

    return np.asarray(times, dtype=np.float64), np.asarray(xyzs, dtype=np.float64), modes


def schedule_all_layers(
    layer_z_tcps: list[float],
    layer_paths: list[list[sg.LineString]],
    config: dict[str, Any],
) -> dict[int, RobotTimeline]:
    robots_cfg = {int(r["id"]): r for r in config["robots"]}
    r_ids = sorted(robots_cfg.keys())
    robot_bases_xy = {rid: np.asarray(robots_cfg[rid]["base_xyz_mm"][:2], dtype=np.float64) for rid in r_ids}
    robot_reach = {rid: float(robots_cfg[rid]["xy_reach_radius_mm"]) for rid in r_ids}

    base_unit_vecs = {
        rid: robot_bases_xy[rid] / np.hypot(robot_bases_xy[rid][0], robot_bases_xy[rid][1])
        for rid in r_ids
    }

    v_dep = float(config["process"]["deposition_speed_mm_s"])
    v_travel = float(config["process"]["travel_speed_mm_s"]) * 0.98

    max_arm_r = max(float(robots_cfg[rid]["arm_envelope_radius_mm"]) for rid in r_ids)
    max_tcp_r = max(float(robots_cfg[rid]["tcp_radius_mm"]) for rid in r_ids)
    arm_clear = float(config["collision"].get("arm_clearance_mm", 50.0))

    # Enforce +25.0 mm safety margin (275.0 mm arm, 225.0 mm TCP) so discrete interpolation never dips below 250.0 mm
    req_arm_dist = 2.0 * max_arm_r + arm_clear + 25.0
    req_tcp_dist = 2.0 * max_tcp_r + 25.0

    ws_radius = float(config["workspace"].get("radius_mm", 700.0))
    sectors = build_sector_polygons(robot_bases_xy, ws_radius)

    z0 = layer_z_tcps[0] if layer_z_tcps else 1.0
    if layer_paths and layer_paths[0]:
        c0 = np.vstack([np.asarray(p.coords, dtype=np.float64) for p in layer_paths[0]])
        r_part0 = float(np.max(np.hypot(c0[:, 0], c0[:, 1])))
    else:
        r_part0 = 200.0
    init_park_r = min(980.0, max(650.0, r_part0 + req_arm_dist + 120.0))

    timelines = {
        rid: RobotTimeline(
            rid,
            np.array([base_unit_vecs[rid][0] * init_park_r, base_unit_vecs[rid][1] * init_park_r, z0], dtype=np.float64),
        )
        for rid in r_ids
    }

    wave_counter = 0

    for layer_idx, (z_tcp, paths) in enumerate(zip(layer_z_tcps, layer_paths)):
        if not paths:
            continue

        all_coords = np.vstack([np.asarray(p.coords, dtype=np.float64) for p in paths])
        max_r_part = float(np.max(np.hypot(all_coords[:, 0], all_coords[:, 1])))
        park_r = min(980.0, max(650.0, max_r_part + req_arm_dist + 120.0))
        standby_xy = {rid: base_unit_vecs[rid] * park_r for rid in r_ids}

        t_layer_start = max(tl.end_time for tl in timelines.values())
        for tl in timelines.values():
            tl.pad_wait_until(t_layer_start)

        last_xy = {rid: timelines[rid].end_xyz[:2] for rid in r_ids}
        parallel_waves, seq_queues = partition_layer_paths(
            paths, robot_bases_xy, robot_reach, sectors, req_arm_dist, last_xy
        )
        has_seq_work = any(len(seq_queues[r]) > 0 for r in r_ids)

        for w_idx, wave in enumerate(parallel_waves):
            is_last_wave = w_idx == len(parallel_waves) - 1
            t_w_start = max(tl.end_time for tl in timelines.values())
            for tl in timelines.values():
                tl.pad_wait_until(t_w_start)

            committed_wave = False
            # If seq_queues follow this wave, force retreat to standby_xy at the end of the last wave!
            retreat_options = (True,) if (is_last_wave and has_seq_work) else (False, True)
            for dir_sign in ((1, -1) if (wave_counter % 2 == 0) else (-1, 1)):
                for retreat_early in retreat_options:
                    cand_raw = {}
                    cand_tracks = {}
                    max_w_end = t_w_start
                    for rid in r_ids:
                        w_segs = [
                            orient_ccw_around_origin(s) if dir_sign == 1 else orient_ccw_around_origin(s)[::-1].copy()
                            for s in wave[rid]
                        ]
                        base_ang = math.atan2(robot_bases_xy[rid][1], robot_bases_xy[rid][0])
                        if dir_sign == 1:
                            w_segs.sort(key=lambda s: (math.atan2(s[0, 1], s[0, 0]) - base_ang + math.pi) % (2 * math.pi))
                        else:
                            w_segs.sort(key=lambda s: -((math.atan2(s[0, 1], s[0, 0]) - base_ang + math.pi) % (2 * math.pi)))

                        ts_r, xyz_r, modes_r = build_robot_chain_subtrack(
                            t_w_start,
                            timelines[rid].end_xyz,
                            w_segs,
                            z_tcp,
                            v_dep,
                            v_travel,
                            end_standby_xy=standby_xy[rid] if retreat_early else None,
                        )
                        cand_raw[rid] = (ts_r, xyz_r, modes_r)
                        cand_tracks[rid] = (ts_r, xyz_r)
                        max_w_end = max(max_w_end, float(ts_r[-1]))

                    if check_trajectories_collision_free(
                        cand_tracks, robot_bases_xy, req_arm_dist, req_tcp_dist, t_w_start, max_w_end, dt_sample=0.015
                    ):
                        for rid in r_ids:
                            ts_r, xyz_r, modes_r = cand_raw[rid]
                            for m_i, mode in enumerate(modes_r):
                                dt_i = ts_r[m_i + 1] - ts_r[m_i]
                                timelines[rid].append_interval(dt_i, xyz_r[m_i + 1], mode)
                            timelines[rid].pad_wait_until(max_w_end)
                        committed_wave = True
                        wave_counter += 1
                        break
                if committed_wave:
                    break

            if not committed_wave:
                for rid in r_ids:
                    seq_queues[rid].extend(wave[rid])
                has_seq_work = True

        active_rids = [rid for rid in r_ids if len(seq_queues[rid]) > 0]
        if not active_rids:
            continue

        if len(active_rids) >= 2:
            t_s_start = max(tl.end_time for tl in timelines.values())
            cand_raw = {}
            cand_tracks = {}
            max_s_end = t_s_start
            for rid in r_ids:
                if not seq_queues[rid]:
                    cand_raw[rid] = (
                        np.array([t_s_start], dtype=np.float64),
                        np.array([timelines[rid].end_xyz], dtype=np.float64),
                        [],
                    )
                    cand_tracks[rid] = (cand_raw[rid][0], cand_raw[rid][1])
                    continue
                segs_r = order_segments_greedy_2opt(seq_queues[rid], timelines[rid].end_xyz[:2])
                ts_r, xyz_r, modes_r = build_robot_chain_subtrack(
                    t_s_start, timelines[rid].end_xyz, segs_r, z_tcp, v_dep, v_travel, end_standby_xy=standby_xy[rid]
                )
                cand_raw[rid] = (ts_r, xyz_r, modes_r)
                cand_tracks[rid] = (ts_r, xyz_r)
                max_s_end = max(max_s_end, float(ts_r[-1]))

            if check_trajectories_collision_free(
                cand_tracks, robot_bases_xy, req_arm_dist, req_tcp_dist, t_s_start, max_s_end, dt_sample=0.015
            ):
                for rid in r_ids:
                    ts_r, xyz_r, modes_r = cand_raw[rid]
                    for m_i, mode in enumerate(modes_r):
                        dt_i = ts_r[m_i + 1] - ts_r[m_i]
                        timelines[rid].append_interval(dt_i, xyz_r[m_i + 1], mode)
                    timelines[rid].pad_wait_until(max_s_end)
                continue

        turn_order = active_rids if (layer_idx % 2 == 0) else list(reversed(active_rids))
        first_rid = turn_order[0]
        # Sequentially park any non-first robot that isn't already at standby_xy so prep never collides
        for rid in r_ids:
            if rid != first_rid:
                cur_xy = timelines[rid].end_xyz[:2]
                dist_to_park = float(np.hypot(cur_xy[0] - standby_xy[rid][0], cur_xy[1] - standby_xy[rid][1]))
                if dist_to_park > 1.0:
                    t_p_start = max(tl.end_time for tl in timelines.values())
                    for tl in timelines.values():
                        tl.pad_wait_until(t_p_start)
                    target_p = np.array([standby_xy[rid][0], standby_xy[rid][1], z_tcp], dtype=np.float64)
                    dt_move = float(np.linalg.norm(target_p - timelines[rid].end_xyz)) / v_travel
                    timelines[rid].append_interval(dt_move, target_p, "T")
                    t_p_end = timelines[rid].end_time
                    for tl in timelines.values():
                        tl.pad_wait_until(t_p_end)

        for idx_turn, rid in enumerate(turn_order):
            is_last_in_layer = idx_turn == len(turn_order) - 1
            retreat_xy = None if (is_last_in_layer and not parallel_waves) else standby_xy[rid]
            t_turn_start = max(tl.end_time for tl in timelines.values())
            segs_r = order_segments_greedy_2opt(seq_queues[rid], timelines[rid].end_xyz[:2])
            ts_r, xyz_r, modes_r = build_robot_chain_subtrack(
                t_turn_start, timelines[rid].end_xyz, segs_r, z_tcp, v_dep, v_travel, end_standby_xy=retreat_xy
            )
            for m_i, mode in enumerate(modes_r):
                dt_i = ts_r[m_i + 1] - ts_r[m_i]
                timelines[rid].append_interval(dt_i, xyz_r[m_i + 1], mode)
            t_turn_end = timelines[rid].end_time
            for o_rid in r_ids:
                if o_rid != rid:
                    timelines[o_rid].pad_wait_until(t_turn_end)

    t_final = max(tl.end_time for tl in timelines.values())
    for rid in r_ids:
        if timelines[rid].end_time < t_final + 0.1:
            timelines[rid].pad_wait_until(t_final + 0.1)

    return timelines


# ============================================================================
# Stage 5: CSV Exporter (Strictly Monotonic) & Built-in WAAM_Validator Engine
# ============================================================================
def export_trajectory_csv(timelines: dict[int, RobotTimeline], csv_path: str | Path) -> None:
    lines = ["robot_id,time_s,x_mm,y_mm,z_mm,mode"]
    for rid in sorted(timelines.keys()):
        tl = timelines[rid]
        n_pts = len(tl.times)
        last_t_str = None
        last_t_val = -1.0
        for i in range(n_pts):
            t_val = round(float(tl.times[i]), 6)
            if i > 0 and t_val <= last_t_val:
                t_val = round(last_t_val + 0.0001, 6)
            t_str = f"{t_val:.6f}"
            if t_str == last_t_str:
                t_val = round(last_t_val + 0.0001, 6)
                t_str = f"{t_val:.6f}"
            last_t_val = t_val
            last_t_str = t_str
            x_val, y_val, z_val = tl.xyzs[i]
            mode_str = tl.modes[i] if i < len(tl.modes) else "W"
            lines.append(f"{rid},{t_str},{x_val:.6f},{y_val:.6f},{z_val:.6f},{mode_str}")
    out_file = Path(csv_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text("\n".join(lines) + "\n", encoding="utf-8")


def validate_waam_solution(
    timelines: dict[int, RobotTimeline],
    target_layer_polys: list[sg.base.BaseGeometry],
    config: dict[str, Any],
    layer_indices: list[int] | None = None,
) -> dict[str, Any]:
    robots_cfg = {int(r["id"]): r for r in config["robots"]}
    r_ids = sorted(robots_cfg.keys())
    proc = config["process"]
    val_cfg = config["validation"]
    col_cfg = config["collision"]
    shp_cfg = config["shape_validation"]
    ws_cfg = config["workspace"]

    v_dep_ref = float(proc["deposition_speed_mm_s"])
    v_trv_ref = float(proc["travel_speed_mm_s"])
    layer_h = float(proc["layer_height_mm"])
    bead_w = float(proc["bead_width_mm"])
    build_z = float(proc["build_plane_z_mm"])
    z_ref = str(proc.get("tcp_z_reference", "center"))

    wait_tol = float(val_cfg["wait_position_tolerance_mm"])
    z_tol = float(val_cfg["layer_z_tolerance_mm"])
    spd_tol = float(val_cfg["speed_relative_tolerance"])
    eps = float(col_cfg["geometry_epsilon_mm"])

    if layer_indices is None:
        layer_indices = list(range(len(target_layer_polys)))
    k_to_slot = {k_val: idx for idx, k_val in enumerate(layer_indices)}

    failures = []
    min_reach_margin = float("inf")
    dep_lines_by_slot: dict[int, list[sg.LineString]] = {idx: [] for idx in range(len(target_layer_polys))}
    makespan = max(tl.end_time for tl in timelines.values())

    for rid in r_ids:
        tl = timelines[rid]
        times = np.asarray(tl.times, dtype=np.float64)
        xyzs = np.asarray(tl.xyzs, dtype=np.float64)
        modes = tl.modes + ["W"]

        if abs(times[0] - 0.0) > 1e-9:
            failures.append(f"R{rid}: FIRST_TIME_NOT_ZERO ({times[0]})")
        if np.any(np.diff(np.round(times, 6)) <= 0.0):
            failures.append(f"R{rid}: DUPLICATE_OR_NON_MONOTONIC_TIME")
        if modes[-1] != "W":
            failures.append(f"R{rid}: FINAL_MODE_NOT_W ({modes[-1]})")

        base_xy = np.asarray(robots_cfg[rid]["base_xyz_mm"][:2], dtype=np.float64)
        reach_lim = float(robots_cfg[rid]["xy_reach_radius_mm"])
        dists_xy = np.hypot(xyzs[:, 0] - base_xy[0], xyzs[:, 1] - base_xy[1])
        max_d_xy = float(np.max(dists_xy))
        min_reach_margin = min(min_reach_margin, reach_lim - max_d_xy)
        if max_d_xy > reach_lim + eps:
            failures.append(f"R{rid}: ROBOT_XY_REACH_VIOLATION ({max_d_xy:.3f} > {reach_lim:.3f})")

        for i in range(len(times) - 1):
            m = modes[i]
            dt = times[i + 1] - times[i]
            p0, p1 = xyzs[i], xyzs[i + 1]
            dist_3d = float(np.linalg.norm(p1 - p0))
            dist_xy = float(np.hypot(p1[0] - p0[0], p1[1] - p0[1]))
            spd = dist_3d / dt

            if m == "W":
                if dist_3d > wait_tol:
                    failures.append(f"R{rid}: WAIT_POSITION_CHANGED ({dist_3d:.4f} mm)")
            elif m == "T":
                if spd > v_trv_ref * (1.0 + spd_tol):
                    failures.append(f"R{rid}: TRAVEL_SPEED_VIOLATION ({spd:.2f} mm/s)")
            elif m == "D":
                if dist_xy <= eps:
                    failures.append(f"R{rid}: DEPOSITION_ZERO_LENGTH")
                if abs(p1[2] - p0[2]) > z_tol:
                    failures.append(f"R{rid}: DEPOSITION_VERTICAL_MOVE")
                if abs(spd - v_dep_ref) / v_dep_ref > spd_tol:
                    failures.append(f"R{rid}: DEPOSITION_SPEED_VIOLATION ({spd:.3f} vs {v_dep_ref})")
                r_out = max(np.hypot(p0[0], p0[1]), np.hypot(p1[0], p1[1])) + 0.5 * bead_w
                if r_out > float(ws_cfg["radius_mm"]) + eps:
                    failures.append(f"R{rid}: DEPOSITION_OUTSIDE_WORKSPACE ({r_out:.2f})")

                rep_z = 0.5 * (p0[2] + p1[2])
                if z_ref == "top":
                    k_idx = int(round((rep_z - build_z) / layer_h)) - 1
                    exp_z = build_z + (k_idx + 1.0) * layer_h
                else:
                    k_idx = int(round((rep_z - build_z - 0.5 * layer_h) / layer_h))
                    exp_z = build_z + (k_idx + 0.5) * layer_h
                if k_idx < 0 or abs(rep_z - exp_z) > z_tol:
                    failures.append(f"R{rid}: DEPOSITION_LAYER_MISMATCH (z={rep_z}, k={k_idx})")
                elif k_idx in k_to_slot:
                    dep_lines_by_slot[k_to_slot[k_idx]].append(sg.LineString([p0[:2], p1[:2]]))

    dt_sim = min(float(config["simulation"]["max_time_step_s"]), 0.1)
    n_sim = max(2, int(math.ceil(makespan / dt_sim)) + 1)
    ts_sim = np.linspace(0.0, makespan, n_sim)
    pos_sim = {
        rid: eval_piecewise_xy(np.asarray(timelines[rid].times), np.asarray(timelines[rid].xyzs), ts_sim)
        for rid in r_ids
    }
    min_arm_margin = float("inf")
    min_tcp_margin = float("inf")
    arm_events = 0
    tcp_events = 0

    for i in range(len(r_ids)):
        for j in range(i + 1, len(r_ids)):
            ra, rb = r_ids[i], r_ids[j]
            pa, pb = pos_sim[ra], pos_sim[rb]
            ba = np.broadcast_to(np.asarray(robots_cfg[ra]["base_xyz_mm"][:2], dtype=np.float64), pa.shape)
            bb = np.broadcast_to(np.asarray(robots_cfg[rb]["base_xyz_mm"][:2], dtype=np.float64), pb.shape)

            req_tcp = float(robots_cfg[ra]["tcp_radius_mm"]) + float(robots_cfg[rb]["tcp_radius_mm"])
            req_arm = (
                float(robots_cfg[ra]["arm_envelope_radius_mm"])
                + float(robots_cfg[rb]["arm_envelope_radius_mm"])
                + float(col_cfg["arm_clearance_mm"])
            )

            tcp_d = np.hypot(pa[:, 0] - pb[:, 0], pa[:, 1] - pb[:, 1])
            arm_d = segment_to_segment_distance_2d(ba, pa, bb, pb)

            tcp_m = tcp_d - req_tcp
            arm_m = arm_d - req_arm

            min_tcp_margin = min(min_tcp_margin, float(np.min(tcp_m)))
            min_arm_margin = min(min_arm_margin, float(np.min(arm_m)))

            tcp_events += int(np.sum(tcp_m <= eps))
            arm_events += int(np.sum(arm_m <= eps))

    if arm_events > 0:
        failures.append(f"ARM_ENVELOPE: {arm_events} step(s), worst margin {min_arm_margin:.3f} mm")
    if tcp_events > 0:
        failures.append(f"TCP_RADIUS: {tcp_events} step(s), worst margin {min_tcp_margin:.3f} mm")

    quad_segs = int(shp_cfg["polygon_buffer_resolution"])
    r_b = 0.5 * bead_w
    total_target_area = 0.0
    total_inter_area = 0.0
    total_over_area = 0.0
    failed_layers = 0
    n_layers = len(target_layer_polys)

    for slot_idx, t_poly in enumerate(target_layer_polys):
        t_area = t_poly.area
        total_target_area += t_area
        d_lines = dep_lines_by_slot.get(slot_idx, [])
        if not d_lines:
            failed_layers += 1
            continue
        d_poly = so.unary_union([l.buffer(r_b, cap_style="round", join_style="round", quad_segs=quad_segs) for l in d_lines]).buffer(0)
        inter_a = t_poly.intersection(d_poly).area
        over_a = d_poly.difference(t_poly).area
        union_a = t_area + over_a
        layer_iou = inter_a / union_a if union_a > 0 else 0.0
        if layer_iou < float(shp_cfg["minimum_layer_iou"]):
            failed_layers += 1
        total_inter_area += inter_a
        total_over_area += over_a

    overall_cov = total_inter_area / total_target_area if total_target_area > 0 else 0.0
    overall_over = total_over_area / total_target_area if total_target_area > 0 else 0.0
    overall_iou = total_inter_area / (total_target_area + total_over_area) if (total_target_area + total_over_area) > 0 else 0.0
    failed_layer_ratio = failed_layers / n_layers if n_layers > 0 else 0.0

    if overall_cov < float(shp_cfg["minimum_overall_coverage"]):
        failures.append(f"Coverage {overall_cov:.2%} < {shp_cfg['minimum_overall_coverage']:.2%}")
    if overall_over > float(shp_cfg["maximum_overall_overfill_ratio"]):
        failures.append(f"Overfill {overall_over:.2%} > {shp_cfg['maximum_overall_overfill_ratio']:.2%}")
    if overall_iou < float(shp_cfg["minimum_overall_iou"]):
        failures.append(f"IoU {overall_iou:.2%} < {shp_cfg['minimum_overall_iou']:.2%}")
    if failed_layer_ratio > float(shp_cfg["maximum_failed_layer_ratio"]):
        failures.append(f"Failed layers {failed_layer_ratio:.2%} > {shp_cfg['maximum_failed_layer_ratio']:.2%}")

    return {
        "status": "PASS" if not failures else "FAIL",
        "makespan_s": makespan,
        "min_reach_margin_mm": min_reach_margin,
        "min_arm_margin_mm": min_arm_margin,
        "min_tcp_margin_mm": min_tcp_margin,
        "overall_coverage": overall_cov,
        "overall_overfill": overall_over,
        "overall_iou": overall_iou,
        "failed_layers": f"{failed_layers}/{n_layers}",
        "failures": failures,
    }


def plan_job_directory(job_dir: str | Path, output_csv: str | Path | None = None, validate: bool = True) -> dict[str, Any]:
    jpath = Path(job_dir)
    cfg_path = jpath / "config.yaml"
    stl_path = jpath / "target.stl"
    out_path = Path(output_csv) if output_csv is not None else (jpath / "trajectory.csv")

    if not cfg_path.exists():
        raise FileNotFoundError(f"config.yaml not found in {jpath}")
    if not stl_path.exists():
        raise FileNotFoundError(f"target.stl not found in {jpath}")

    t0 = time.perf_counter()
    config = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    r_b = 0.5 * float(config["process"]["bead_width_mm"])
    quad_segs = int(config.get("shape_validation", {}).get("polygon_buffer_resolution", 8))

    layer_indices, layer_z_tcps, target_polys = slice_target_stl(stl_path, config)

    layer_paths: list[list[sg.LineString]] = []
    prev_poly = None
    prev_paths = None
    for poly in target_polys:
        if prev_poly is not None and poly.symmetric_difference(prev_poly).area <= 1e-4 * poly.area:
            layer_paths.append(prev_paths)
        else:
            paths_k = generate_hybrid_toolpaths(poly, r_b=r_b, quad_segs=quad_segs)
            layer_paths.append(paths_k)
            prev_poly = poly
            prev_paths = paths_k

    timelines = schedule_all_layers(layer_z_tcps, layer_paths, config)
    export_trajectory_csv(timelines, out_path)
    solve_time_s = time.perf_counter() - t0

    res = {"solve_time_s": solve_time_s, "output_csv": str(out_path), "layers": len(target_polys)}
    if validate:
        val_res = validate_waam_solution(timelines, target_polys, config, layer_indices=layer_indices)
        res.update(val_res)
    return res


def main():
    parser = argparse.ArgumentParser(description="Multi-Robot WAAM Heuristic Path Planner & Scheduler")
    parser.add_argument("--input-dir", type=str, default=None, help="Single job directory containing config.yaml and target.stl")
    parser.add_argument("--output-csv", type=str, default=None, help="Optional custom output path for trajectory.csv")
    parser.add_argument("--tests-root", type=str, default=None, help="Root tests directory containing 01..06 subfolders (default: ./tests)")
    parser.add_argument("--no-validate", action="store_true", help="Skip built-in self-validation after generating trajectory.csv")
    args = parser.parse_args()

    if args.input_dir is not None:
        res = plan_job_directory(args.input_dir, output_csv=args.output_csv, validate=not args.no_validate)
        print(
            f"[{args.input_dir}] -> {res['output_csv']} | Status: {res.get('status', 'DONE')} | "
            f"Makespan: {res.get('makespan_s', 0.0):.2f}s | IoU: {res.get('overall_iou', 0.0)*100:.2f}% | "
            f"Cov: {res.get('overall_coverage', 0.0)*100:.2f}% | Time: {res['solve_time_s']:.2f}s"
        )
        return

    candidates = []
    if args.tests_root:
        candidates.append(Path(args.tests_root))
    candidates.extend([Path.cwd() / "tests", Path(__file__).resolve().parent / "tests", Path.cwd()])

    tests_dir = None
    for cand in candidates:
        if cand.is_dir() and any((cand / sub / "target.stl").exists() for sub in ("01", "02", "03", "04", "05", "06")):
            tests_dir = cand
            break

    if tests_dir is None:
        print("Could not auto-detect 'tests/01..06' folder. Run inside WAAM_Validator root or pass --tests-root <path>.")
        sys.exit(1)

    print(f"Batch-generating trajectory.csv in {tests_dir.resolve()} ...")
    print("-" * 110)
    subfolders = sorted([d for d in tests_dir.iterdir() if d.is_dir() and (d / "target.stl").exists() and (d / "config.yaml").exists()])
    for sub in subfolders:
        res = plan_job_directory(sub, validate=not args.no_validate)
        print(
            f"Model {sub.name:4s} ({res['layers']:3d}L) | {res.get('status', 'DONE'):4s} | "
            f"Makespan: {res.get('makespan_s', 0.0):8.2f}s | Cov: {res.get('overall_coverage', 0.0)*100:6.2f}% | "
            f"Over: {res.get('overall_overfill', 0.0)*100:5.2f}% | IoU: {res.get('overall_iou', 0.0)*100:6.2f}% | "
            f"ArmM: {res.get('min_arm_margin_mm', 0.0):6.1f}mm | ReachM: {res.get('min_reach_margin_mm', 0.0):6.1f}mm | "
            f"Time: {res['solve_time_s']:5.2f}s -> {res['output_csv']}"
        )
        if res.get("failures"):
            print(f"  [!] Failures: {res['failures']}")
    print("-" * 110)


if __name__ == "__main__":
    main()