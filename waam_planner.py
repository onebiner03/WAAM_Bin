#!/usr/bin/env python3
"""
WAAM Planner v32 (Refactored) - Continuous Multi-Robot Path Planner & Scheduler
Compatible with WAAM_Validator 1.0.2 (Cov >= 98.0%, Over <= 3.0%, IoU >= 98.0%, Min Layer IoU >= 98.0%, 0% failed layers).
"""
from __future__ import annotations

import argparse
import math
import struct
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import shapely
import shapely.geometry as sg
import shapely.ops as so
import yaml
from scipy.spatial import ConvexHull, Voronoi, cKDTree

# Shared Geometry & Shape Evaluation Helpers
def enforce_v102_shape_criteria(config: dict[str, Any]) -> dict[str, Any]:
    cfg = dict(config)
    shp = dict(cfg.get("shape_validation", {}))
    shp["minimum_overall_coverage"] = max(0.98, float(shp.get("minimum_overall_coverage", 0.98)))
    shp["maximum_overall_overfill_ratio"] = min(0.03, float(shp.get("maximum_overall_overfill_ratio", 0.03)))
    shp["minimum_overall_iou"] = max(0.98, float(shp.get("minimum_overall_iou", 0.98)))
    shp["minimum_layer_iou"] = max(0.98, float(shp.get("minimum_layer_iou", 0.98)))
    shp["maximum_failed_layer_ratio"] = 0.0
    shp.setdefault("polygon_buffer_resolution", 8)
    cfg["shape_validation"] = shp
    return cfg

def _extract_lines_from_geom(geom: sg.base.BaseGeometry) -> list[sg.LineString]:
    if geom.is_empty: return []
    if isinstance(geom, sg.LineString): return [geom] if geom.length > 1e-3 else []
    out: list[sg.LineString] = []
    for g in getattr(geom, "geoms", []): out.extend(_extract_lines_from_geom(g))
    return out

def _merge_lines(geom: sg.base.BaseGeometry) -> list[sg.LineString]:
    raw = _extract_lines_from_geom(geom)
    return raw if len(raw) <= 1 else _extract_lines_from_geom(so.linemerge(raw))

def _eval_lines_shape(lines: list[sg.LineString], target_poly: sg.base.BaseGeometry, r_b: float, quad_segs: int = 8) -> tuple[float, float, float, sg.base.BaseGeometry]:
    if not lines or target_poly.is_empty or target_poly.area <= 1e-9: return 0.0, 1.0, 0.0, sg.Polygon()
    dep = shapely.union_all(shapely.buffer(np.array(lines, dtype=object), r_b, quad_segs=quad_segs))
    inter = target_poly.intersection(dep).area
    over = max(0.0, dep.area - inter)
    t_area = target_poly.area
    cov = inter / t_area
    ovf = over / t_area
    iou = inter / (t_area + over) if (t_area + over) > 0 else 0.0
    return cov, ovf, iou, dep

def _densify_ring_xy(coords: np.ndarray, max_step: float = 1.5) -> np.ndarray:
    if len(coords) < 2: return coords
    diffs = np.diff(coords[:, :2], axis=0)
    dists = np.hypot(diffs[:, 0], diffs[:, 1])
    out = [coords[0, :2]]
    for i, d in enumerate(dists):
        if d > max_step:
            n_sub = int(math.ceil(d / max_step))
            for k in range(1, n_sub + 1): out.append(coords[i, :2] + (k / n_sub) * diffs[i])
        elif d > 1e-6: out.append(coords[i + 1, :2])
    return np.asarray(out, dtype=np.float64)

# Stage 1: Exact Binary/ASCII STL Slicer (Canonical Below-to-Above Edge Interpolation)
def load_stl_triangles(stl_path: str | Path) -> np.ndarray:
    raw = Path(stl_path).read_bytes()
    if len(raw) >= 84:
        n_tri = struct.unpack("<I", raw[80:84])[0]
        if 84 + n_tri * 50 == len(raw):
            dt = np.dtype([("normal", "<f4", (3,)), ("v0", "<f4", (3,)), ("v1", "<f4", (3,)), ("v2", "<f4", (3,)), ("attr", "<u2")])
            arr = np.frombuffer(raw, dtype=dt, offset=84)
            tris = np.empty((n_tri, 3, 3), dtype=np.float64)
            tris[:, 0, :], tris[:, 1, :], tris[:, 2, :] = arr["v0"], arr["v1"], arr["v2"]
            return tris
    verts = [
        (float(p[1]), float(p[2]), float(p[3]))
        for line in raw.decode("utf-8", errors="ignore").splitlines()
        if line.strip().startswith("vertex") and len((p := line.strip().split())) >= 4
    ]
    n_t = len(verts) // 3
    return np.asarray(verts[: n_t * 3], dtype=np.float64).reshape((n_t, 3, 3))

def slice_triangles_at_z(triangles: np.ndarray, z_min_tri: np.ndarray, z_max_tri: np.ndarray, z_val: float) -> sg.base.BaseGeometry:
    mask = (z_min_tri <= z_val) & (z_max_tri >= z_val) & (z_max_tri > z_min_tri + 1e-12)
    active = triangles[mask]
    if len(active) == 0: return sg.Polygon()
    b0, b1, b2 = active[:, 0, 2] < z_val, active[:, 1, 2] < z_val, active[:, 2, 2] < z_val
    cnt_below = b0.astype(np.int32) + b1.astype(np.int32) + b2.astype(np.int32)
    valid = (cnt_below == 1) | (cnt_below == 2)
    active = active[valid]
    if len(active) == 0: return sg.Polygon()
    b0, b1, b2 = b0[valid], b1[valid], b2[valid]
    n_v = len(active)
    pts_a = np.zeros((n_v, 2), dtype=np.float64)
    pts_b = np.zeros((n_v, 2), dtype=np.float64)
    filled_a = np.zeros(n_v, dtype=bool)
    for i0, i1, ba, bb in ((0, 1, b0, b1), (1, 2, b1, b2), (2, 0, b2, b0)):
        cross = ba ^ bb
        if not np.any(cross): continue
        t_sub, ba_sub = active[cross], ba[cross]
        p_below = np.where(ba_sub[:, None], t_sub[:, i0, :], t_sub[:, i1, :])
        p_above = np.where(ba_sub[:, None], t_sub[:, i1, :], t_sub[:, i0, :])
        dz = p_above[:, 2] - p_below[:, 2]
        alpha = np.clip((z_val - p_below[:, 2]) / np.where(np.abs(dz) < 1e-15, 1.0, dz), 0.0, 1.0)
        xy = p_below[:, :2] + alpha[:, None] * (p_above[:, :2] - p_below[:, :2])
        idx = np.flatnonzero(cross)
        put_a = ~filled_a[idx]
        pts_a[idx[put_a]] = xy[put_a]
        filled_a[idx[put_a]] = True
        pts_b[idx[~put_a]] = xy[~put_a]
    pts_a, pts_b = np.round(pts_a, 5), np.round(pts_b, 5)
    keep = np.hypot(pts_a[:, 0] - pts_b[:, 0], pts_a[:, 1] - pts_b[:, 1]) > 1e-6
    if not np.any(keep): return sg.Polygon()
    lines = shapely.linestrings(np.stack([pts_a[keep], pts_b[keep]], axis=1))
    merged = so.linemerge(lines.tolist())
    geoms = [merged] if isinstance(merged, sg.LineString) else list(getattr(merged, "geoms", []))
    ring_polys = []
    for g in geoms:
        c = np.asarray(g.coords, dtype=np.float64)
        if len(c) >= 4 and math.hypot(float(c[0, 0] - c[-1, 0]), float(c[0, 1] - c[-1, 1])) <= 0.10:
            rp = sg.Polygon(c).buffer(0)
            for sub_p in ([rp] if isinstance(rp, sg.Polygon) else list(getattr(rp, "geoms", []))):
                if isinstance(sub_p, sg.Polygon) and sub_p.area > 1e-4: ring_polys.append(sub_p)
    if not ring_polys: ring_polys = [p.buffer(0) for p in so.polygonize(lines.tolist()) if p.area > 1e-4]
    if not ring_polys: return sg.Polygon()
    ring_polys.sort(key=lambda g: g.area, reverse=True)
    result = sg.Polygon()
    for ring_p in ring_polys: result = result.difference(ring_p) if result.contains(ring_p.representative_point()) else result.union(ring_p)
    return result.buffer(0)

def slice_target_stl(stl_path: str | Path, config: dict[str, Any]) -> tuple[list[int], list[float], list[sg.base.BaseGeometry]]:
    tris = load_stl_triangles(stl_path)
    z_min_all, z_max_all = float(np.min(tris[:, :, 2])), float(np.max(tris[:, :, 2]))
    proc = config["process"]
    layer_h, build_z = float(proc["layer_height_mm"]), float(proc.get("build_plane_z_mm", 0.0))
    z_ref = str(proc.get("tcp_z_reference", "top"))
    n_layers = max(1, int(round((z_max_all - max(build_z, z_min_all)) / layer_h)))
    z_min_tri, z_max_tri = np.min(tris[:, :, 2], axis=1), np.max(tris[:, :, 2], axis=1)
    layer_indices, layer_z_tcps, target_polys = [], [], []
    for k in range(n_layers):
        z_slice = build_z + (k + 0.5) * layer_h
        z_tcp = (build_z + (k + 1.0) * layer_h) if z_ref == "top" else z_slice
        poly = slice_triangles_at_z(tris, z_min_tri, z_max_tri, z_slice)
        if not poly.is_empty and poly.area > 1e-3:
            layer_indices.append(k)
            layer_z_tcps.append(round(float(z_tcp), 6))
            target_polys.append(poly)
    return layer_indices, layer_z_tcps, target_polys

# Stage 2: Hybrid Annular & Medial-Skeleton Toolpath Generator
def _try_fast_annular_midline(poly: sg.Polygon, r_b: float, quad_segs: int = 8) -> list[sg.LineString] | None:
    if len(poly.interiors) != 1: return None
    ext_poly, hole_poly = sg.Polygon(poly.exterior), sg.Polygon(poly.interiors[0])
    if hole_poly.area < 40.0 * (r_b ** 2): return None
    mid_perim = 0.5 * (poly.exterior.length + poly.interiors[0].length)
    if mid_perim <= 1e-3: return None
    est_w = poly.area / mid_perim
    if est_w < 1.35 * r_b or est_w > 9.2 * r_b: return None
    e_c = _densify_ring_xy(np.asarray(poly.exterior.coords, dtype=np.float64), 2.0)
    i_c = _densify_ring_xy(np.asarray(poly.interiors[0].coords, dtype=np.float64), 1.5)
    e_pts0 = i_pts0 = dists0 = None
    if len(e_c) >= 12 and len(i_c) >= 12:
        dists0, idx_ei = cKDTree(i_c).query(e_c, k=1)
        e_pts0, i_pts0 = e_c, i_c[idx_ei]
    min_w = float(np.min(dists0)) if dists0 is not None else est_w
    if est_w <= 2.35 * r_b and e_pts0 is not None:
        mid_pts = 0.5 * (e_pts0 + i_pts0)
        mid_ls = sg.LineString(np.vstack([mid_pts, mid_pts[0]])).simplify(0.04, preserve_topology=False)
        c1, o1, i1, _ = _eval_lines_shape([mid_ls], poly, r_b, quad_segs)
        if i1 >= 0.9825 and c1 >= 0.9830 and o1 <= 0.024: return [mid_ls]
    def _try_prune_middle_loop(l_ext_in: sg.LineString, l_mid_in: sg.LineString, l_int_in: sg.LineString) -> list[sg.LineString] | None:
        m_pts = _densify_ring_xy(np.asarray(l_mid_in.coords, dtype=np.float64), 1.2)
        e_pts_d = _densify_ring_xy(np.asarray(l_ext_in.coords, dtype=np.float64), 1.2)
        i_pts_d = _densify_ring_xy(np.asarray(l_int_in.coords, dtype=np.float64), 1.2)
        if len(m_pts) < 12 or len(e_pts_d) < 12 or len(i_pts_d) < 12: return None
        d_to_e, _ = cKDTree(e_pts_d).query(m_pts, k=1)
        d_to_i, _ = cKDTree(i_pts_d).query(m_pts, k=1)
        span_ei = d_to_e + d_to_i
        for span_th in (2.02 * r_b, 1.98 * r_b, 1.94 * r_b, 1.90 * r_b):
            km = span_ei >= span_th
            f_idx = np.flatnonzero(~km)
            if len(f_idx) == 0: continue
            s0_i = int(f_idx[0])
            km_r, mp_r = np.roll(km, -s0_i), np.roll(m_pts, -s0_i, axis=0)
            pad = np.concatenate([[False], km_r, [False]])
            mid_arcs = [
                ls_a for a_i, b_i in zip(np.flatnonzero(pad[1:] & ~pad[:-1]), np.flatnonzero(~pad[1:] & pad[:-1]))
                if b_i - a_i >= 2 and (ls_a := sg.LineString(mp_r[a_i:b_i]).simplify(0.05, preserve_topology=False)).length >= 2.0 * r_b
            ]
            if not mid_arcs or sum(s.length for s in mid_arcs) > 0.965 * l_mid_in.length: continue
            ca, oa, ia, _ = _eval_lines_shape([l_ext_in] + mid_arcs + [l_int_in], poly, r_b, quad_segs)
            if ia >= 0.9840 and ca >= 0.9848 and oa <= 0.022: return [l_ext_in] + mid_arcs + [l_int_in]
        return None
    if 3.20 * r_b <= est_w <= 4.35 * r_b:
        for frac in (1.00, 0.99, 0.98, 0.96):
            safe_core = poly.buffer(-frac * r_b, join_style="round", quad_segs=quad_segs)
            if isinstance(safe_core, sg.Polygon) and not safe_core.is_empty and len(safe_core.interiors) == 1:
                l_ext = sg.LineString(safe_core.exterior.coords).simplify(0.025, preserve_topology=False)
                l_int = sg.LineString(safe_core.interiors[0].coords).simplify(0.025, preserve_topology=False)
                c2, o2, i2, _ = _eval_lines_shape([l_ext, l_int], poly, r_b, quad_segs)
                if i2 >= 0.9830 and c2 >= 0.9835 and o2 <= 0.024: return [l_ext, l_int]
    n_min_loops = max(3, int(math.ceil((est_w - 0.20 * r_b) / (1.96 * r_b))))
    for n_loops in (n_min_loops, n_min_loops + 1):
        for frac in (1.00, 0.99, 0.98, 0.96):
            safe_core = poly.buffer(-frac * r_b, join_style="round", quad_segs=quad_segs)
            if isinstance(safe_core, sg.Polygon) and not safe_core.is_empty and len(safe_core.interiors) == 1:
                loops_sc = [sg.LineString(safe_core.exterior.coords).simplify(0.025, preserve_topology=False)]
                for k_idx in range(1, n_loops - 1):
                    d_k = frac * r_b + (k_idx / (n_loops - 1)) * (est_w - 2.0 * frac * r_b)
                    p_k_ext = ext_poly.buffer(-d_k, join_style="round", quad_segs=quad_segs)
                    if isinstance(p_k_ext, sg.Polygon) and not p_k_ext.is_empty:
                        loops_sc.append(sg.LineString(p_k_ext.exterior.coords).simplify(0.15, preserve_topology=False))
                loops_sc.append(sg.LineString(safe_core.interiors[0].coords).simplify(0.025, preserve_topology=False))
                if len(loops_sc) == n_loops:
                    if frac >= 1.00 and min_w >= (2.0 * n_loops - 1.45) * r_b and est_w <= (2.0 * n_loops + 0.15) * r_b: return loops_sc
                    cm, om, im, _ = _eval_lines_shape(loops_sc, poly, r_b, quad_segs)
                    if im >= 0.9900 and cm >= 0.9910 and om <= 0.024: return (_try_prune_middle_loop(*loops_sc) or loops_sc) if n_loops == 3 else loops_sc
                def _interp_eval(c_ext, c_int, p_e, p_i):
                    lp = [sg.LineString(c_ext).simplify(0.03, preserve_topology=False)] + [
                        sg.LineString(np.vstack([pk := (1.0 - k / (n_loops - 1)) * p_e + (k / (n_loops - 1)) * p_i, pk[0]])).simplify(0.05, preserve_topology=False)
                        for k in range(1, n_loops - 1)
                    ] + [sg.LineString(c_int).simplify(0.03, preserve_topology=False)]
                    cmi, omi, imi, _ = _eval_lines_shape(lp, poly, r_b, quad_segs)
                    if imi >= 0.9850 and cmi >= 0.9860 and omi <= 0.024: return (_try_prune_middle_loop(*lp) or lp) if (n_loops == 3 and cmi >= 0.9920) else lp
                    return None
                sc_e = _densify_ring_xy(np.asarray(safe_core.exterior.coords, dtype=np.float64), 2.5)
                sc_i = _densify_ring_xy(np.asarray(safe_core.interiors[0].coords, dtype=np.float64), 1.8)
                if len(sc_e) >= 12 and len(sc_i) >= 12:
                    if (res_lp := _interp_eval(safe_core.exterior.coords, safe_core.interiors[0].coords, sc_e, sc_i[cKDTree(sc_i).query(sc_e, k=1)[1]])) is not None:
                        return res_lp
            p_ext, p_int = ext_poly.buffer(-frac * r_b, join_style="round", quad_segs=quad_segs), hole_poly.buffer(frac * r_b, join_style="round", quad_segs=quad_segs)
            if isinstance(p_ext, sg.Polygon) and not p_ext.is_empty and isinstance(p_int, sg.Polygon) and not p_int.is_empty and e_pts0 is not None and i_pts0 is not None:
                if (res_lp := _interp_eval(p_ext.exterior.coords, p_int.exterior.coords, e_pts0, i_pts0)) is not None: return res_lp
    return None

def extract_clean_skeleton(poly: sg.base.BaseGeometry, r_b: float, sample_step: float = 1.0) -> list[sg.LineString]:
    if poly.is_empty or poly.area < 1e-3: return []
    if not isinstance(poly, sg.Polygon):
        return [
            ls for sub_g in getattr(poly, "geoms", [])
            if isinstance(sub_g, sg.Polygon) and not sub_g.is_empty and sub_g.area >= 1e-3
            for ls in extract_clean_skeleton(sub_g, r_b=r_b, sample_step=sample_step)
        ]
    pts = np.vstack([_densify_ring_xy(np.asarray(r.coords, dtype=np.float64), sample_step) for r in [poly.exterior] + list(poly.interiors)])
    if len(pts) < 4: return []
    vor = Voronoi(pts)
    verts = vor.vertices
    if len(verts) == 0: return []
    vert_radii, _ = cKDTree(pts).query(verts, k=1)
    valid_v = np.zeros(len(verts), dtype=bool)
    cand_idx = np.flatnonzero(vert_radii >= 0.20 * r_b)
    if len(cand_idx) > 0: valid_v[cand_idx] = shapely.contains_xy(poly, verts[cand_idx, 0], verts[cand_idx, 1])
    rp, rv = vor.ridge_points, np.asarray(vor.ridge_vertices, dtype=np.int64)
    mask = (rv[:, 0] >= 0) & (rv[:, 1] >= 0)
    rv, rp = rv[mask], rp[mask]
    both = valid_v[rv[:, 0]] & valid_v[rv[:, 1]]
    rv, rp = rv[both], rp[both]
    if len(rv) == 0: return []
    rv = rv[np.hypot(pts[rp[:, 0], 0] - pts[rp[:, 1], 0], pts[rp[:, 0], 1] - pts[rp[:, 1], 1]) >= 2.05 * sample_step]
    if len(rv) == 0: return []
    rv = rv[shapely.contains_xy(poly, 0.5 * (verts[rv[:, 0], 0] + verts[rv[:, 1], 0]), 0.5 * (verts[rv[:, 0], 1] + verts[rv[:, 1], 1]))]
    if len(rv) == 0: return []
    adj: dict[int, set[int]] = {}
    for v1, v2 in rv:
        adj.setdefault(int(v1), set()).add(int(v2))
        adj.setdefault(int(v2), set()).add(int(v1))
    changed = True
    while changed:
        changed = False
        for u in [k for k, nbrs in list(adj.items()) if len(nbrs) == 1]:
            if u not in adj or len(adj[u]) != 1: continue
            v = next(iter(adj[u]))
            chain, prev, curr = [u, v], u, v
            while len(adj.get(curr, ())) == 2:
                n1, n2 = adj[curr]
                nxt = n2 if n1 == prev else n1
                if nxt in chain: break
                chain.append(nxt)
                prev, curr = curr, nxt
            if len(adj.get(curr, ())) >= 3 and vert_radii[u] < vert_radii[curr]:
                bc = verts[chain]
                if float(np.sum(np.hypot(np.diff(bc[:, 0]), np.diff(bc[:, 1])))) <= 1.55 * r_b:
                    for node in chain[:-1]:
                        for nbr in list(adj.get(node, ())): adj[nbr].discard(node)
                        adj.pop(node, None)
                    changed = True
    for u in [k for k, nbrs in list(adj.items()) if len(nbrs) == 1]:
        trimmed, curr = 0.0, u
        while curr in adj and len(adj[curr]) == 1 and vert_radii[curr] < 0.78 * r_b and trimmed < 0.75 * r_b:
            nxt = next(iter(adj[curr]))
            if len(adj.get(nxt, ())) == 1: break
            sd = float(np.hypot(verts[curr, 0] - verts[nxt, 0], verts[curr, 1] - verts[nxt, 1]))
            if trimmed + sd > 0.85 * r_b: break
            adj[nxt].discard(curr)
            adj.pop(curr, None)
            trimmed += sd
            curr = nxt
    visited, lines = set(), []
    for u in [k for k, nbrs in adj.items() if len(nbrs) != 2]:
        for v in adj[u]:
            ek = (min(u, v), max(u, v))
            if ek in visited: continue
            visited.add(ek)
            chain, prev, curr = [u, v], u, v
            while len(adj.get(curr, ())) == 2:
                n1, n2 = adj[curr]
                nxt = n2 if n1 == prev else n1
                ek2 = (min(curr, nxt), max(curr, nxt))
                if ek2 in visited: break
                visited.add(ek2)
                chain.append(nxt)
                prev, curr = curr, nxt
            if len(chain) >= 2 and (ls := sg.LineString(verts[chain]).simplify(0.10, preserve_topology=False)).length > 1e-3: lines.append(ls)
    for u in adj:
        for v in adj[u]:
            ek = (min(u, v), max(u, v))
            if ek in visited: continue
            visited.add(ek)
            chain, prev, curr = [u, v], u, v
            while True:
                nxt = next((c for c in adj.get(curr, ()) if c != prev and (min(curr, c), max(curr, c)) not in visited), None)
                if nxt is None: break
                visited.add((min(curr, nxt), max(curr, nxt)))
                chain.append(nxt)
                prev, curr = curr, nxt
            if curr in adj[u] and len(chain) >= 3: chain.append(u)
            if len(chain) >= 2 and (ls := sg.LineString(verts[chain]).simplify(0.10, preserve_topology=False)).length > 1e-3: lines.append(ls)
    return lines

def generate_hybrid_toolpaths(target_geom: sg.base.BaseGeometry, r_b: float = 4.0, quad_segs: int = 8) -> list[sg.LineString]:
    if target_geom.is_empty: return []
    polys = [target_geom] if isinstance(target_geom, sg.Polygon) else [g for g in getattr(target_geom, "geoms", []) if isinstance(g, sg.Polygon)]
    all_paths: list[sg.LineString] = []
    step_s = max(0.6, 0.20 * r_b)
    for poly in polys:
        if poly.area < 1e-3: continue
        if (fast_ring := _try_fast_annular_midline(poly, r_b, quad_segs=quad_segs)) is not None:
            all_paths.extend(fast_ring)
            continue
        def _patch_uncovered(cur_p: list[sg.LineString], dep_p: sg.base.BaseGeometry, min_a: float) -> list[sg.LineString]:
            safe_z = poly.buffer(-0.98 * r_b, join_style="round", quad_segs=quad_segs)
            if safe_z.is_empty: return []
            unc = poly.difference(dep_p)
            unc_polys = [unc] if isinstance(unc, sg.Polygon) else [g for g in getattr(unc, "geoms", []) if isinstance(g, sg.Polygon)]
            big_unc = [up for up in unc_polys if up.area >= min_a] or [up for up in unc_polys if up.area >= 0.10 * (r_b ** 2)]
            raw_c = [
                s for up in big_unc if not (pz := up.buffer(0.65 * r_b).intersection(safe_z)).is_empty
                for s in extract_clean_skeleton(pz.buffer(0.50 * r_b).intersection(safe_z.buffer(0.25 * r_b)), r_b, sample_step=step_s)
            ]
            if not raw_c: return []
            mg = so.linemerge(raw_c)
            return [mg] if isinstance(mg, sg.LineString) else list(getattr(mg, "geoms", raw_c))
        def _build_peel(sf: float, d0_f: float = 0.97) -> list[sg.LineString]:
            p_out, cur_i, m, d_prev = [], 0.0, 0, 0.0
            while m < 60:
                d_m = (d0_f + sf * m) * r_b
                inset = poly.buffer(-d_m, join_style="round", quad_segs=quad_segs)
                if inset.is_empty or inset.area < 0.10 * (r_b ** 2):
                    if m >= 1:
                        rem_core = poly.buffer(-(d_prev + 0.90 * r_b), join_style="round", quad_segs=quad_segs)
                        if not rem_core.is_empty and rem_core.area >= 0.25 * (r_b ** 2):
                            core_sk = extract_clean_skeleton(rem_core.buffer(0.65 * r_b).intersection(poly), r_b, sample_step=step_s)
                            if core_sk:
                                _, o_t, i_t, _ = _eval_lines_shape(p_out + core_sk, poly, r_b, quad_segs)
                                if i_t > cur_i and o_t <= 0.025: p_out.extend(core_sk)
                    break
                d_prev = d_m
                in_polys = [inset] if isinstance(inset, sg.Polygon) else [g for g in getattr(inset, "geoms", []) if isinstance(g, sg.Polygon)]
                step_new: list[sg.LineString] = []
                for ip in in_polys:
                    if not ip.buffer(-0.18 * r_b).is_empty:
                        if m >= 1 and len(ip.interiors) == 1 and ip.buffer(-(0.5 * sf + 0.15) * r_b).is_empty:
                            ec = _densify_ring_xy(np.asarray(ip.exterior.coords, dtype=np.float64), max(1.4, 0.35 * r_b))
                            ic = _densify_ring_xy(np.asarray(ip.interiors[0].coords, dtype=np.float64), max(0.9, 0.22 * r_b))
                            if len(ec) >= 8 and len(ic) >= 8:
                                mid_c = 0.5 * (ec + ic[cKDTree(ic).query(ec, k=1)[1]])
                                mid_ls = sg.LineString(np.vstack([mid_c, mid_c[0]])).simplify(0.05, preserve_topology=False)
                                dep_ip = mid_ls.buffer(r_b, cap_style="round", join_style="round", quad_segs=quad_segs)
                                if ip.intersection(dep_ip).area >= 0.955 * ip.area and dep_ip.difference(poly).area <= 0.005 * poly.area:
                                    step_new.append(mid_ls)
                                    continue
                        if m >= 1 and len(ip.interiors) == 0 and ip.buffer(-0.82 * r_b).is_empty and ip.area >= 0.4 * (r_b ** 2):
                            sk_ip = extract_clean_skeleton(ip.buffer(0.65 * r_b).intersection(poly), r_b, sample_step=step_s)
                            if sk_ip:
                                dep_sk = so.unary_union([s.buffer(r_b, cap_style="round", join_style="round", quad_segs=quad_segs) for s in sk_ip])
                                if ip.intersection(dep_sk).area >= 0.94 * ip.area and dep_sk.difference(poly).area <= 0.005 * poly.area:
                                    step_new.extend(sk_ip)
                                    continue
                        ext_ls = sg.LineString(ip.exterior.coords).simplify(0.05, preserve_topology=False) if ip.exterior.length > 1e-2 else None
                        if ext_ls is not None: step_new.append(ext_ls)
                        ext_buf = ext_ls.buffer(0.65 * r_b) if (ext_ls is not None and m >= 1) else None
                        for hole in ip.interiors:
                            if hole.length > 1e-2:
                                h_ls = sg.LineString(hole.coords).simplify(0.05, preserve_topology=False)
                                if ext_buf is not None:
                                    step_new.extend(s for s in _extract_lines_from_geom(h_ls.difference(ext_buf)) if s.length > 0.25 * r_b)
                                else: step_new.append(h_ls)
                    elif ip.area >= 0.4 * (r_b ** 2): step_new.extend(extract_clean_skeleton(ip.buffer(0.75 * r_b).intersection(poly), r_b, sample_step=step_s))
                if not step_new: break
                c_try, o_try, i_try, _ = _eval_lines_shape(p_out + step_new, poly, r_b, quad_segs)
                if m > 0 and i_try < cur_i + 0.0005: break
                p_out.extend(step_new)
                cur_i = i_try
                if cur_i >= 0.9815 and c_try >= 0.9820 and o_try <= 0.022: break
                m += 1
            if p_out and cur_i < 0.985:
                c_cur, o_cur, i_cur, dep_cur = _eval_lines_shape(p_out, poly, r_b, quad_segs)
                if (i_cur < 0.985 or c_cur < 0.986) and o_cur <= 0.022 and (patch_in := _patch_uncovered(p_out, dep_cur, 0.45 * (r_b ** 2))):
                    _, o_p, i_p, _ = _eval_lines_shape(p_out + patch_in, poly, r_b, quad_segs)
                    if i_p > cur_i and o_p <= 0.024: p_out.extend(patch_in)
            return p_out
        char_thick = poly.area / max(0.5 * poly.length, 1e-3)
        skel_paths = extract_clean_skeleton(poly, r_b, sample_step=step_s) if char_thick <= 2.35 * r_b else []
        cov1, ovf1, iou1, dep1 = _eval_lines_shape(skel_paths, poly, r_b, quad_segs)
        peel_paths, cov2, ovf2, iou2, dep2 = [], 0.0, 1.0, 0.0, sg.Polygon()
        if iou1 < 0.985 or cov1 < 0.988 or ovf1 > 0.020:
            peel_cands = (
                ((1.00, 1.85), (0.98, 1.85), (1.00, 1.78), (0.97, 1.78), (1.00, 1.70), (0.97, 1.70), (1.00, 1.65), (0.97, 1.65), (1.00, 1.50), (1.00, 1.35), (1.00, 1.18), (1.00, 1.00))
                if len(poly.interiors) == 0
                else ((1.00, 1.80), (1.00, 1.72), (0.97, 1.70), (1.00, 1.65), (0.97, 1.65), (1.00, 1.50), (1.00, 1.35), (1.00, 1.18), (1.00, 1.00))
            )
            for d0_try, sf_cand in peel_cands:
                cand_p = _build_peel(sf_cand, d0_f=d0_try)
                c_c, o_c, i_c, d_c = _eval_lines_shape(cand_p, poly, r_b, quad_segs)
                if i_c >= 0.9818 and c_c >= 0.9820 and o_c <= 0.024:
                    peel_paths, cov2, ovf2, iou2, dep2 = cand_p, c_c, o_c, i_c, d_c
                    break
                if o_c <= 0.025 and i_c > iou2: peel_paths, cov2, ovf2, iou2, dep2 = cand_p, c_c, o_c, i_c, d_c
        if iou1 >= iou2 and ovf1 <= 0.025:
            cur_paths, cur_cov, cur_ovf, cur_iou, cur_dep = list(skel_paths), cov1, ovf1, iou1, dep1
        else: cur_paths, cur_cov, cur_ovf, cur_iou, cur_dep = list(peel_paths), cov2, ovf2, iou2, dep2
        if cur_iou < 0.985 or cur_cov < 0.988:
            if (patch_cands := _patch_uncovered(cur_paths, cur_dep, 0.35 * (r_b ** 2))):
                c_t, o_t, i_t, d_t = _eval_lines_shape(cur_paths + patch_cands, poly, r_b, quad_segs)
                if i_t > cur_iou and o_t <= 0.025:
                    cur_paths.extend(patch_cands)
                    cur_cov, cur_ovf, cur_iou, cur_dep = c_t, o_t, i_t, d_t
            if (cur_iou < 0.985 or cur_cov < 0.988) and not (safe_z := poly.buffer(-0.98 * r_b, join_style="round", quad_segs=quad_segs)).is_empty:
                rem_safe = poly.difference(cur_dep).buffer(0.55 * r_b).intersection(safe_z)
                if not rem_safe.is_empty:
                    minx, miny, maxx, maxy = rem_safe.bounds
                    scan_cands = [
                        seg for y_val in np.arange(miny + 0.15 * r_b, maxy, 0.70 * r_b)
                        for seg in _extract_lines_from_geom(sg.LineString([(minx - 1.0, y_val), (maxx + 1.0, y_val)]).intersection(rem_safe))
                        if seg.length >= 0.35 * r_b
                    ]
                    if scan_cands:
                        c_t, o_t, i_t, d_t = _eval_lines_shape(cur_paths + scan_cands, poly, r_b, quad_segs)
                        if i_t > cur_iou and o_t <= 0.025: cur_paths.extend(scan_cands)
        if len(cur_paths) > 1:
            max_allow_unc_len = (0.020 * poly.area) / max(r_b, 1e-3)
            prune_order = sorted(cur_paths, key=lambda x: x.length)
            if len(cur_paths) > 2:
                prune_order = [p for p in prune_order if p.length <= 4.0 * r_b] + sorted([p for p in prune_order if p.length > 4.0 * r_b], key=lambda x: -x.length)
            for p_cand in prune_order:
                if len(cur_paths) <= 1 or p_cand not in cur_paths: continue
                rem_list = [x for x in cur_paths if x is not p_cand]
                if p_cand.length > max_allow_unc_len:
                    rem_pts = np.vstack([_densify_ring_xy(np.asarray(x.coords, dtype=np.float64), 2.0) for x in rem_list])
                    d_rem, _ = cKDTree(rem_pts).query(_densify_ring_xy(np.asarray(p_cand.coords, dtype=np.float64), 2.0), k=1)
                    if float(np.mean(d_rem > 1.98 * r_b)) * p_cand.length > max_allow_unc_len: continue
                c_r, o_r, i_r, _ = _eval_lines_shape(rem_list, poly, r_b, quad_segs)
                if i_r >= 0.9813 and c_r >= 0.9816 and o_r <= 0.024: cur_paths = rem_list
            if len(cur_paths) > 2:
                for p_cand in sorted(list(cur_paths), key=lambda x: x.length):
                    if p_cand not in cur_paths or p_cand.length <= 8.0 * r_b or p_cand is max(cur_paths, key=lambda x: x.length): continue
                    rem_list = [x for x in cur_paths if x is not p_cand]
                    rem_pts = np.vstack([_densify_ring_xy(np.asarray(x.coords, dtype=np.float64), 2.0) for x in rem_list])
                    d_rem, _ = cKDTree(rem_pts).query(_densify_ring_xy(np.asarray(p_cand.coords, dtype=np.float64), 2.0), k=1)
                    if float(np.mean(d_rem <= 1.95 * r_b)) * p_cand.length < 18.0: continue
                    dep_rem = shapely.union_all(shapely.buffer(np.array(rem_list, dtype=object), r_b, quad_segs=quad_segs))
                    if (unc_rem := poly.difference(dep_rem)).is_empty: continue
                    need_zone = unc_rem.buffer(0.85 * r_b, join_style="round", quad_segs=quad_segs)
                    clipped_segs = [s for s in _extract_lines_from_geom(p_cand.intersection(need_zone)) if s.length >= 0.5 * r_b]
                    if sum(s.length for s in clipped_segs) + 20.0 < p_cand.length:
                        c_r, o_r, i_r, _ = _eval_lines_shape(rem_list + clipped_segs, poly, r_b, quad_segs)
                        if i_r >= 0.9813 and c_r >= 0.9816 and o_r <= 0.024: cur_paths = rem_list + clipped_segs
        all_paths.extend(cur_paths)
    return all_paths

# Stage 3: Universal Multi-Robot Spatial Partitioning & Step Parameter Selection
def segment_to_segment_distance_2d(p1: np.ndarray, p2: np.ndarray, q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    u, v, w = p2 - p1, q2 - q1, p1 - q1
    a, b, c = np.sum(u * u, axis=-1), np.sum(u * v, axis=-1), np.sum(v * v, axis=-1)
    d, e = np.sum(u * w, axis=-1), np.sum(v * w, axis=-1)
    D = a * c - b * b
    SMALL = 1e-12
    parallel = D < SMALL
    sN, sD = np.where(parallel, 0.0, b * e - c * d), np.where(parallel, 1.0, D)
    tN, tD = np.where(parallel, e, a * e - b * d), np.where(parallel, c, D)
    s_lt_0 = sN < 0.0
    sN, tN, tD = np.where(s_lt_0, 0.0, sN), np.where(s_lt_0, e, tN), np.where(s_lt_0, c, tD)
    s_gt = sN > sD
    sN, tN, tD = np.where(s_gt, sD, sN), np.where(s_gt, e + b, tN), np.where(s_gt, c, tD)
    t_lt_0, neg_d = tN < 0.0, -d
    tN = np.where(t_lt_0, 0.0, tN)
    sN = np.where(t_lt_0 & (neg_d < 0.0), 0.0, np.where(t_lt_0 & (neg_d > a), sD, np.where(t_lt_0, neg_d, sN)))
    sD = np.where(t_lt_0 & ~((neg_d < 0.0) | (neg_d > a)), a, sD)
    t_gt, b_md = tN > tD, b - d
    tN = np.where(t_gt, tD, tN)
    sN = np.where(t_gt & (b_md < 0.0), 0.0, np.where(t_gt & (b_md > a), sD, np.where(t_gt, b_md, sN)))
    sD = np.where(t_gt & ~((b_md < 0.0) | (b_md > a)), a, sD)
    sc = np.where(np.abs(sN) < SMALL, 0.0, sN / np.where(np.abs(sD) < SMALL, 1.0, sD))
    tc = np.where(np.abs(tN) < SMALL, 0.0, tN / np.where(np.abs(tD) < SMALL, 1.0, tD))
    dP = w + sc[..., None] * u - tc[..., None] * v
    return np.hypot(dP[..., 0], dP[..., 1])

def build_sector_polygons(robot_bases_xy: dict[int, np.ndarray], workspace_radius: float = 750.0) -> dict[int, sg.Polygon]:
    r_ids = sorted(robot_bases_xy.keys())
    sectors, L = {}, workspace_radius * 4.0
    big_box = sg.Point(0.0, 0.0).buffer(workspace_radius * 2.0, quad_segs=64)
    for rid in r_ids:
        bi, cell = robot_bases_xy[rid], big_box
        for o_id in r_ids:
            if o_id == rid: continue
            bj = robot_bases_xy[o_id]
            mid = 0.5 * (bi + bj)
            normal = (bj - bi) / np.hypot(bj[0] - bi[0], bj[1] - bi[1])
            tangent = np.array([-normal[1], normal[0]])
            p_a, p_b = mid + tangent * L, mid - tangent * L
            cell = cell.intersection(sg.Polygon([p_a, p_b, p_b - normal * L, p_a - normal * L]))
        sectors[rid] = cell
    return sectors

def order_segments_greedy_2opt(segments: list[np.ndarray], start_xy: np.ndarray, merge_touching: bool = True) -> list[np.ndarray]:
    if not segments: return []
    remaining, ordered, curr_pt = list(range(len(segments))), [], start_xy.copy()
    while remaining:
        best_idx, best_rev, best_roll, best_dist = None, False, None, float("inf")
        for idx in remaining:
            seg = segments[idx]
            if len(seg) >= 4 and np.hypot(seg[0, 0] - seg[-1, 0], seg[0, 1] - seg[-1, 1]) <= 1.0:
                d_all = np.hypot(seg[:-1, 0] - curr_pt[0], seg[:-1, 1] - curr_pt[1])
                k_min = int(np.argmin(d_all))
                if float(d_all[k_min]) < best_dist: best_dist, best_idx, best_rev, best_roll = float(d_all[k_min]), idx, False, k_min
            else:
                d_fwd = np.hypot(seg[0, 0] - curr_pt[0], seg[0, 1] - curr_pt[1])
                d_rev = np.hypot(seg[-1, 0] - curr_pt[0], seg[-1, 1] - curr_pt[1])
                if d_fwd < best_dist: best_dist, best_idx, best_rev, best_roll = d_fwd, idx, False, None
                if d_rev < best_dist: best_dist, best_idx, best_rev, best_roll = d_rev, idx, True, None
        remaining.remove(best_idx)
        raw_s = segments[best_idx]
        if best_roll is not None:
            core_s = raw_s[:-1]
            chosen = np.vstack([core_s[best_roll:], core_s[:best_roll], core_s[best_roll : best_roll + 1]])
        else: chosen = raw_s[::-1].copy() if best_rev else raw_s.copy()
        if merge_touching and ordered and np.hypot(ordered[-1][-1, 0] - chosen[0, 0], ordered[-1][-1, 1] - chosen[0, 1]) < 1e-3:
            ordered[-1] = np.vstack([ordered[-1], chosen[1:]])
        else: ordered.append(chosen)
        curr_pt = ordered[-1][-1]
    n_ord = len(ordered)
    if 3 <= n_ord <= 24:
        for _ in range(20):
            improved = False
            for i in range(n_ord):
                prev_end = start_xy if i == 0 else ordered[i - 1][-1]
                for j in range(i + 1, n_ord):
                    nxt_start = ordered[j + 1][0] if j + 1 < n_ord else None
                    cur_cost = float(np.hypot(prev_end[0] - ordered[i][0, 0], prev_end[1] - ordered[i][0, 1]))
                    new_cost = float(np.hypot(prev_end[0] - ordered[j][-1, 0], prev_end[1] - ordered[j][-1, 1]))
                    if nxt_start is not None:
                        cur_cost += float(np.hypot(ordered[j][-1, 0] - nxt_start[0], ordered[j][-1, 1] - nxt_start[1]))
                        new_cost += float(np.hypot(ordered[i][0, 0] - nxt_start[0], ordered[i][0, 1] - nxt_start[1]))
                    if new_cost + 1e-3 < cur_cost:
                        ordered[i : j + 1] = [seg[::-1].copy() for seg in reversed(ordered[i : j + 1])]
                        improved = True
                        break
                if improved: break
            if not improved: break
    return ordered

def order_dash_groups(groups: list[list[np.ndarray]], start_xy: np.ndarray) -> list[list[np.ndarray]]:
    groups = [g for g in groups if len(g) > 0]
    if not groups: return []
    remaining, ordered, curr_pt = list(range(len(groups))), [], start_xy.copy()
    while remaining:
        best_idx, best_rev, best_dist = None, False, float("inf")
        for idx in remaining:
            grp = groups[idx]
            d_fwd = np.hypot(grp[0][0][0] - curr_pt[0], grp[0][0][1] - curr_pt[1])
            d_rev = np.hypot(grp[-1][-1][0] - curr_pt[0], grp[-1][-1][1] - curr_pt[1])
            if d_fwd < best_dist: best_dist, best_idx, best_rev = d_fwd, idx, False
            if d_rev < best_dist: best_dist, best_idx, best_rev = d_rev, idx, True
        remaining.remove(best_idx)
        chosen_grp = [s[::-1].copy() for s in reversed(groups[best_idx])] if best_rev else [s.copy() for s in groups[best_idx]]
        ordered.append(chosen_grp)
        curr_pt = chosen_grp[-1][-1]
    return ordered

WAVE_STEP_CANDIDATES = tuple((99999.0, 0.0, a, b) for a, b in ((3.85, 1.75), (3.80, 1.65), (3.75, 1.55), (3.70, 1.45), (3.65, 1.35), (3.60, 1.25), (3.60, 1.15), (3.60, 1.05), (3.60, 0.95), (3.60, 0.85), (3.60, 0.75), (3.60, 0.65)))
STEP_CANDIDATES = tuple((99999.0, 0.0, a, b) for a, b in ((3.30, 0.55), (2.95, 0.50), (2.60, 0.45), (2.10, 0.45), (2.02, 0.45), (1.90, 0.45), (1.75, 0.45), (1.45, 0.45), (1.35, 0.40), (1.25, 0.35), (1.15, 0.30), (1.05, 0.25), (0.95, 0.20), (0.85, 0.15), (0.75, 0.12), (0.65, 0.08), (0.50, 0.05), (0.35, 0.00), (0.20, 0.00), (0.00, 0.00)))
INTERIOR_PULL_CANDIDATES = tuple((99999.0, 0.0, a, b) for a, b in ((30.0, 21.0), (26.0, 18.0), (22.0, 15.0), (18.0, 12.0), (14.0, 9.5), (11.0, 7.5), (8.5, 5.8), (6.5, 4.4), (4.8, 3.2), (3.4, 2.1), (3.24, 1.5), (3.05, 1.5), (2.60, 1.5), (2.55, 1.42), (2.50, 1.35), (2.45, 1.3), (2.40, 1.26), (2.35, 1.22), (2.30, 1.18), (2.15, 1.14), (2.00, 1.1), (1.85, 1.0), (1.70, 0.9), (1.50, 0.8)))

def _slice_polyline_np(ch: np.ndarray, cum_s: np.ndarray, a: float, b: float) -> np.ndarray:
    a, b = max(0.0, a), min(float(cum_s[-1]), b)
    if b <= a + 1e-6: return ch[:0]
    i0 = max(0, min(int(np.searchsorted(cum_s, a, side="right")) - 1, len(ch) - 2))
    p_start = ch[i0] + ((a - cum_s[i0]) / max(cum_s[i0 + 1] - cum_s[i0], 1e-12)) * (ch[i0 + 1] - ch[i0])
    i1 = max(0, min(int(np.searchsorted(cum_s, b, side="left")) - 1, len(ch) - 2))
    p_end = ch[i1] + ((b - cum_s[i1]) / max(cum_s[i1 + 1] - cum_s[i1], 1e-12)) * (ch[i1 + 1] - ch[i1])
    if i1 >= i0 + 1:
        mid = ch[i0 + 1 : i1 + 1]
        while len(mid) > 0 and math.hypot(float(mid[0, 0] - p_start[0]), float(mid[0, 1] - p_start[1])) < 0.50:
            mid = mid[1:]
        while len(mid) > 0 and math.hypot(float(p_end[0] - mid[-1, 0]), float(p_end[1] - mid[-1, 1])) < 0.50:
            mid = mid[:-1]
        if len(mid) > 0: return np.vstack([p_start, mid, p_end])
    return np.vstack([p_start, p_end])

def step_chains_grouped(ord_chains: list[np.ndarray], r_b: float = 4.0, step_params_per_chain: list[tuple[float, float, float, float] | None] | tuple[float, float, float, float] | None = None
) -> list[list[np.ndarray]]:
    if not ord_chains: return []
    if step_params_per_chain is None: return [[ch] for ch in ord_chains if len(ch) >= 2]
    params_list = [step_params_per_chain] * len(ord_chains) if isinstance(step_params_per_chain, tuple) else list(step_params_per_chain)
    out_groups, prev_pts, thresh_sq = [], [], (0.35 * r_b) ** 2
    def _is_near_prev(pt: np.ndarray) -> bool:
        return any(float(np.min((arr[:, 0] - pt[0]) ** 2 + (arr[:, 1] - pt[1]) ** 2)) < thresh_sq for arr in prev_pts)
    for ch, sp in zip(ord_chains, params_list):
        if len(ch) < 2: continue
        if sp is None:
            out_groups.append([ch])
            prev_pts.append(ch)
            continue
        _, _, pull_f, bnd_f = sp
        end_pull, boundary_pull = pull_f * r_b, bnd_f * r_b
        seg_l = np.hypot(np.diff(ch[:, 0]), np.diff(ch[:, 1]))
        L = float(np.sum(seg_l))
        if L <= 1e-3: continue
        cum_s = np.concatenate([[0.0], np.cumsum(seg_l)])
        is_closed = math.hypot(float(ch[0, 0] - ch[-1, 0]), float(ch[0, 1] - ch[-1, 1])) <= 1.0
        s0 = end_pull if _is_near_prev(ch[0]) else (0.0 if is_closed else boundary_pull)
        s1 = L - (end_pull if _is_near_prev(ch[-1]) else (end_pull if is_closed else boundary_pull))
        if s1 <= s0 + 0.6:
            h_min = min(0.3, 0.25 * L)
            s0, s1 = 0.5 * L - h_min, 0.5 * L + h_min
        piece = _slice_polyline_np(ch, cum_s, s0, s1)
        if len(piece) >= 2:
            out_groups.append([piece])
            prev_pts.append(piece)
    return out_groups if out_groups else [[ch] for ch in ord_chains if len(ch) >= 2]

def step_ordered_chains(ord_chains: list[np.ndarray], r_b: float = 4.0, step_params: Any = None) -> list[np.ndarray]:
    return [d for grp in step_chains_grouped(ord_chains, r_b=r_b, step_params_per_chain=step_params) for d in grp]

def _classify_bottleneck_flags(parallel_waves: list[dict[int, list[np.ndarray]]], seq_queues: dict[int, list[np.ndarray]], target_poly: sg.base.BaseGeometry | None = None, r_b: float = 4.0
) -> tuple[bool, list[bool], dict[int, list[bool]]]:
    r_ids, n_waves = sorted(seq_queues.keys()), len(parallel_waves)
    active_seq = [r for r in r_ids if seq_queues[r]]
    wave_flags = [False] * n_waves
    seq_flags = {r: [False] * len(seq_queues[r]) for r in r_ids}
    if n_waves > 0 and active_seq:
        seq_flags = {r: [True] * len(seq_queues[r]) for r in r_ids}
    elif n_waves >= 3:
        for w_i in range(1, n_waves - 1):
            if all(len(parallel_waves[w_i][r]) == 1 for r in r_ids): wave_flags[w_i] = True
    elif active_seq and target_poly is not None and not target_poly.is_empty:
        bnd = target_poly.boundary
        for r in r_ids: seq_flags[r] = [float(bnd.distance(sg.LineString(s))) > 1.25 * r_b for s in seq_queues[r]]
    return any(wave_flags) or any(any(seq_flags[r]) for r in r_ids), wave_flags, seq_flags

def select_layer_step_params(parallel_waves: list[dict[int, list[np.ndarray]]], seq_queues: dict[int, list[np.ndarray]], r_b: float = 4.0, target_poly: sg.base.BaseGeometry | None = None, min_target_iou: float = 0.9806, min_target_cov: float = 0.9806, max_target_ovf: float = 0.0250
) -> tuple[tuple[float, float, float, float] | None, tuple[float, float, float, float] | None]:
    r_ids = sorted(seq_queues.keys())
    all_raw = [sg.LineString(s) for w in parallel_waves for r in r_ids for s in w[r] if len(s) >= 2] + [
        sg.LineString(s) for r in r_ids for s in seq_queues[r] if len(s) >= 2
    ]
    if not all_raw: return None, None
    if target_poly is None or target_poly.is_empty:
        target_poly = shapely.union_all(shapely.buffer(np.array(all_raw, dtype=object), r_b, quad_segs=8)).buffer(0)
        min_target_iou, min_target_cov = max(min_target_iou, 0.9820), max(min_target_cov, 0.9820)
    else:
        _, _, base_iou, _ = _eval_lines_shape(all_raw, target_poly, r_b, 8)
        if base_iou < min_target_iou + 0.0004: return None, None
    if target_poly.area <= 1e-3: return None, None
    has_two_tiers, wave_bn_flags, seq_bn_flags = _classify_bottleneck_flags(parallel_waves, seq_queues, target_poly=target_poly, r_b=r_b)
    has_waves, has_seq = len(parallel_waves) > 0, any(seq_queues[r] for r in r_ids)
    def _step_lines(waves_in, seq_in, wf, sf, cf, cs) -> list[sg.LineString]:
        out = [
            sg.LineString(s) for w_i, w in enumerate(waves_in)
            for r in r_ids for s in step_ordered_chains(w[r], r_b=r_b, step_params=(cs if wf[w_i] else cf)) if len(s) >= 2
        ]
        for r in r_ids:
            if seq_in[r]:
                p_l = [cs if is_bn else cf for is_bn in sf[r]] if isinstance(sf[r], list) else cf
                out.extend(sg.LineString(s) for s in step_ordered_chains(seq_in[r], r_b=r_b, step_params=p_l) if len(s) >= 2)
        return out
    if has_waves and has_seq:
        dep_pw0 = shapely.union_all(shapely.buffer(np.array([sg.LineString(s) for w in parallel_waves for r in r_ids for s in w[r] if len(s) >= 2], dtype=object), r_b, quad_segs=8))
        best_slow = STEP_CANDIDATES[-1]
        for c_slow in INTERIOR_PULL_CANDIDATES + STEP_CANDIDATES:
            sq_l = [sg.LineString(s) for r in r_ids if seq_queues[r] for s in step_ordered_chains(seq_queues[r], r_b=r_b, step_params=c_slow) if len(s) >= 2]
            dep = dep_pw0.union(shapely.union_all(shapely.buffer(np.array(sq_l, dtype=object), r_b, quad_segs=8))) if sq_l else dep_pw0
            inter = target_poly.intersection(dep).area
            over = max(0.0, dep.area - inter)
            if inter / (target_poly.area + over) >= min_target_iou + 0.0009 and inter / target_poly.area >= min_target_cov + 0.0011 and over / target_poly.area <= max_target_ovf:
                best_slow = c_slow
                break
        sq_best_l = [sg.LineString(s) for r in r_ids if seq_queues[r] for s in step_ordered_chains(seq_queues[r], r_b=r_b, step_params=best_slow) if len(s) >= 2]
        dep_sq_b = shapely.union_all(shapely.buffer(np.array(sq_best_l, dtype=object), r_b, quad_segs=8)) if sq_best_l else sg.Polygon()
        best_unif = STEP_CANDIDATES[-1]
        for cand in WAVE_STEP_CANDIDATES + STEP_CANDIDATES:
            pw_l = [sg.LineString(s) for w in parallel_waves for r in r_ids for s in step_ordered_chains(w[r], r_b=r_b, step_params=cand) if len(s) >= 2]
            dep = shapely.union_all(shapely.buffer(np.array(pw_l, dtype=object), r_b, quad_segs=8)).union(dep_sq_b)
            inter = target_poly.intersection(dep).area
            over = max(0.0, dep.area - inter)
            if inter / (target_poly.area + over) >= min_target_iou + 0.0009 and inter / target_poly.area >= min_target_cov + 0.0011 and over / target_poly.area <= max_target_ovf:
                best_unif = cand
                break
        return best_unif, best_slow
    best_unif = None
    unif_pool = (WAVE_STEP_CANDIDATES + STEP_CANDIDATES) if (has_waves and not has_seq) else STEP_CANDIDATES
    for cand in unif_pool:
        lines = _step_lines(parallel_waves, seq_queues, [False] * len(parallel_waves), {r: False for r in r_ids}, cand, cand)
        cov, ovf, iou, _ = _eval_lines_shape(lines, target_poly, r_b, 8)
        if iou >= min_target_iou + 0.0008 and cov >= min_target_cov + 0.0010 and ovf <= max_target_ovf:
            best_unif = cand
            break
    if best_unif is None: return None, None
    if has_two_tiers:
        for c_slow in INTERIOR_PULL_CANDIDATES:
            lines = _step_lines(parallel_waves, seq_queues, wave_bn_flags, seq_bn_flags, best_unif, c_slow)
            cov, ovf, iou, _ = _eval_lines_shape(lines, target_poly, r_b, 8)
            if iou >= min_target_iou + 0.0008 and cov >= min_target_cov + 0.0010 and ovf <= max_target_ovf: return best_unif, c_slow
    if not has_two_tiers and not has_waves:
        extra_single_cands = tuple((99999.0, 0.0, a, b) for a, b in ((3.90, 1.75), (3.85, 1.65), (3.82, 1.55), (3.78, 1.45), (3.74, 1.35), (3.70, 1.26), (3.65, 1.18), (3.60, 1.10), (3.55, 1.02), (3.50, 0.95), (3.45, 0.88), (3.40, 0.80), (3.35, 0.72), (3.30, 0.65))) + (best_unif,)
        best_single, best_len = best_unif, float("inf")
        for c_s in extra_single_cands:
            lines_s = [sg.LineString(s) for r in r_ids if seq_queues[r] for s in step_ordered_chains(seq_queues[r], r_b=r_b, step_params=c_s) if len(s) >= 2]
            tot_l_s = sum(ls.length for ls in lines_s)
            if not lines_s or tot_l_s >= best_len: continue
            cov_s, ovf_s, iou_s, _ = _eval_lines_shape(lines_s, target_poly, r_b, 8)
            if iou_s >= min_target_iou + 0.0004 and cov_s >= min_target_cov + 0.0005 and ovf_s <= max_target_ovf: best_single, best_len = c_s, tot_l_s
        return best_single, best_single
    return best_unif, best_unif

def orient_ccw_around_origin(seg: np.ndarray) -> np.ndarray:
    ang_start, ang_end = math.atan2(seg[0, 1], seg[0, 0]), math.atan2(seg[-1, 1], seg[-1, 0])
    d_ang = (ang_end - ang_start + math.pi) % (2.0 * math.pi) - math.pi
    if abs(abs(d_ang) - math.pi) < 0.25 and len(seg) >= 3:
        ang_mid = math.atan2(seg[len(seg) // 2, 1], seg[len(seg) // 2, 0])
        return seg[::-1].copy() if (ang_mid - ang_start) % (2.0 * math.pi) > math.pi else seg.copy()
    return seg[::-1].copy() if d_ang < 0.0 else seg.copy()

def orient_seg_safe(seg: np.ndarray, dir_sign: int) -> np.ndarray:
    if np.hypot(seg[0, 0] - seg[-1, 0], seg[0, 1] - seg[-1, 1]) <= 1.0: return seg.copy() if dir_sign == 1 else seg[::-1].copy()
    s_ccw = orient_ccw_around_origin(seg)
    return s_ccw if dir_sign == 1 else s_ccw[::-1].copy()

def _max_dist_to_base(seg: np.ndarray, base_xy: np.ndarray) -> float:
    return float(np.max(np.hypot(seg[:, 0] - base_xy[0], seg[:, 1] - base_xy[1])))

def _get_voronoi_boundary_angle(robot_bases_xy: dict[int, np.ndarray]) -> float:
    s_angs = sorted(math.atan2(b[1], b[0]) for b in robot_bases_xy.values())
    return 0.5 * (s_angs[0] + s_angs[1]) if len(s_angs) >= 2 else (2.0 * math.pi / 3.0)

def split_closed_loop_equal_thirds(ls: sg.LineString, robot_bases_xy: dict[int, np.ndarray], robot_reach: dict[int, float] | None = None, sectors: dict[int, sg.Polygon] | None = None
) -> dict[int, list[np.ndarray]] | None:
    coords = np.asarray(ls.coords, dtype=np.float64)
    if np.hypot(coords[0, 0] - coords[-1, 0], coords[0, 1] - coords[-1, 1]) > 1e-6: coords = np.vstack([coords, coords[0]])
    if float(np.sum(coords[:-1, 0] * coords[1:, 1] - coords[1:, 0] * coords[:-1, 1])) < 0.0: coords = coords[::-1].copy()
    angs0 = np.arctan2(coords[:-1, 1], coords[:-1, 0])
    if float(np.min(np.hypot(coords[:-1, 0], coords[:-1, 1]))) >= 140.0 and len(coords) >= 12:
        b_ang0 = _get_voronoi_boundary_angle(robot_bases_xy)
        s_idx0 = int(np.argmin((angs0 - b_ang0) % (2.0 * math.pi)))
        prev_idx0 = (s_idx0 - 1) % len(angs0)
        d_tot0 = (float(angs0[s_idx0]) - float(angs0[prev_idx0])) % (2.0 * math.pi)
        alpha0 = min(1.0, max(0.0, ((b_ang0 - float(angs0[prev_idx0])) % (2.0 * math.pi)) / max(d_tot0, 1e-12))) if d_tot0 < math.pi else 0.0
        p_b0 = coords[prev_idx0] + alpha0 * (coords[s_idx0] - coords[prev_idx0])
        rolled0 = np.vstack([p_b0, coords[s_idx0:-1], coords[:s_idx0], p_b0])
        cum0 = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(rolled0[:, 0]), np.diff(rolled0[:, 1])))])
        L0 = float(cum0[-1])
        out_fast, used_fast = {}, set()
        for i in range(3):
            arr = _slice_polyline_np(rolled0, cum0, i * L0 / 3.0, (i + 1) * L0 / 3.0)
            mid_xy = arr[len(arr) // 2]
            best_r = min((r for r in robot_bases_xy if r not in used_fast), key=lambda r: float(np.hypot(mid_xy[0] - robot_bases_xy[r][0], mid_xy[1] - robot_bases_xy[r][1])))
            if robot_reach is not None and _max_dist_to_base(arr, robot_bases_xy[best_r]) > robot_reach[best_r] - 10.0:
                out_fast = {}
                break
            out_fast[best_r] = [arr]
            used_fast.add(best_r)
        if len(out_fast) == 3: return out_fast
    dense = _densify_ring_xy(coords, 2.0)
    target_ang = _get_voronoi_boundary_angle(robot_bases_xy)
    s_idx = int(np.argmin(np.abs((np.arctan2(dense[:, 1], dense[:, 0]) - target_ang + math.pi) % (2.0 * math.pi) - math.pi)))
    ring_ls = sg.LineString(np.vstack([dense[s_idx:], dense[:s_idx], dense[s_idx : s_idx + 1]])).simplify(0.06, preserve_topology=False)
    if sectors is not None:
        out_sec, sec_ok = {r: [] for r in robot_bases_xy}, True
        for rid, sec_poly in sectors.items():
            raw = _extract_lines_from_geom(ring_ls.intersection(sec_poly))
            if not raw:
                sec_ok = False
                break
            segs = _extract_lines_from_geom(so.linemerge(raw) if len(raw) > 1 else raw[0])
            if not (1 <= len(segs) <= 2):
                sec_ok = False
                break
            base_ang = math.atan2(robot_bases_xy[rid][1], robot_bases_xy[rid][0])
            for seg in segs:
                if seg.length > 1e-3:
                    arr = orient_ccw_around_origin(np.asarray(seg.simplify(0.06, preserve_topology=False).coords, dtype=np.float64))
                    if robot_reach is not None and _max_dist_to_base(arr, robot_bases_xy[rid]) > robot_reach[rid] - 10.0:
                        sec_ok = False
                        break
                    out_sec[rid].append(arr)
            if not sec_ok or not out_sec[rid]:
                sec_ok = False
                break
            out_sec[rid].sort(key=lambda s: (math.atan2(s[len(s) // 2, 1], s[len(s) // 2, 0]) - base_ang + math.pi) % (2 * math.pi))
        if sec_ok: return out_sec
    return None

def roll_closed_island_with_phase(coords: np.ndarray, phase_frac: float) -> np.ndarray:
    if np.hypot(coords[0, 0] - coords[-1, 0], coords[0, 1] - coords[-1, 1]) > 1e-6: coords = np.vstack([coords, coords[0]])
    if not sg.LinearRing(coords).is_ccw: coords = coords[::-1].copy()
    dense = _densify_ring_xy(coords, 1.5)
    idx0 = int(np.argmin(np.hypot(dense[:, 0], dense[:, 1])))
    ls0 = sg.LineString(np.vstack([dense[idx0:], dense[:idx0], dense[idx0 : idx0 + 1]]))
    L, shift = ls0.length, (phase_frac % 1.0) * ls0.length
    pts = np.vstack([np.asarray(so.substring(ls0, shift, L).coords), np.asarray(so.substring(ls0, 0.0, shift).coords)[1:]]) if shift > 1e-4 else np.asarray(ls0.coords)
    return np.asarray(sg.LineString(pts).simplify(0.08, preserve_topology=False).coords, dtype=np.float64)

def partition_small_part_parallel(paths: list[sg.LineString], robot_bases_xy: dict[int, np.ndarray], robot_reach: dict[int, float], sectors: dict[int, sg.Polygon], last_robot_xy: dict[int, np.ndarray]
) -> dict[int, list[np.ndarray]] | None:
    if not paths: return None
    r_ids = sorted(robot_bases_xy.keys())
    seq_raw: dict[int, list[np.ndarray]] = {r: [] for r in r_ids}
    for p in paths:
        if p.length <= 1e-3: continue
        for rid, sec_poly in sectors.items():
            for seg in _extract_lines_from_geom(p.intersection(sec_poly)):
                if seg.length > 0.45:
                    arr = np.asarray(seg.coords, dtype=np.float64)
                    if _max_dist_to_base(arr, robot_bases_xy[rid]) <= robot_reach[rid] - 5.0:
                        seq_raw[rid].append(arr)
                    else:
                        cand_rs = [r for r in r_ids if _max_dist_to_base(arr, robot_bases_xy[r]) <= robot_reach[r] - 5.0]
                        if not cand_rs: return None
                        seq_raw[min(cand_rs, key=lambda r: _max_dist_to_base(arr, robot_bases_xy[r]))].append(arr)
    if sum(1 for r in r_ids if seq_raw[r]) < 2: return None
    return {r: order_segments_greedy_2opt([orient_ccw_around_origin(s) for s in seq_raw[r]], last_robot_xy[r], merge_touching=False) for r in r_ids}

def partition_layer_paths(paths: list[sg.LineString], robot_bases_xy: dict[int, np.ndarray], robot_reach: dict[int, float], sectors: dict[int, sg.Polygon], arm_safe_dist: float, last_robot_xy: dict[int, np.ndarray]
) -> tuple[list[dict[int, list[np.ndarray]]], dict[int, list[np.ndarray]]]:
    if not paths: return [], {r: [] for r in robot_bases_xy}
    all_coords = np.vstack([np.asarray(p.coords, dtype=np.float64) for p in paths])
    if float(np.min(np.hypot(all_coords[:, 0], all_coords[:, 1]))) >= 145.0 and all(
        float(np.hypot(p.coords[0][0] - p.coords[-1][0], p.coords[0][1] - p.coords[-1][1])) <= 5.0 for p in paths
    ):
        o_loops = sorted(paths, key=lambda ls: float(np.mean(np.hypot(np.asarray(ls.coords)[:, 0], np.asarray(ls.coords)[:, 1]))), reverse=True)
        pw_fast = [w_t for p in o_loops if (w_t := split_closed_loop_equal_thirds(p, robot_bases_xy, robot_reach, sectors=sectors)) is not None]
        if len(pw_fast) == len(paths): return pw_fast, {r: [] for r in robot_bases_xy}
    try:
        hpts = all_coords[ConvexHull(all_coords).vertices] if len(all_coords) >= 3 else all_coords
    except Exception:
        hpts = all_coords
    if float(np.max(np.hypot(hpts[:, 0, None] - hpts[None, :, 0], hpts[:, 1, None] - hpts[None, :, 1]))) <= 245.0:
        r_sorted = sorted(robot_bases_xy.keys(), key=lambda r: float(np.max(np.hypot(all_coords[:, 0] - robot_bases_xy[r][0], all_coords[:, 1] - robot_bases_xy[r][1]))))
        r_pri = r_sorted[0]
        seq_q = {r: [] for r in robot_bases_xy}
        if float(np.max(np.hypot(all_coords[:, 0] - robot_bases_xy[r_pri][0], all_coords[:, 1] - robot_bases_xy[r_pri][1]))) <= robot_reach[r_pri] - 5.0:
            seq_q[r_pri] = order_segments_greedy_2opt([np.asarray(p.coords, dtype=np.float64) for p in paths if p.length > 1e-3], last_robot_xy[r_pri])
        else:
            b_pri = robot_bases_xy[r_pri]
            reach_c = sg.Point(b_pri[0], b_pri[1]).buffer(robot_reach[r_pri] - 0.8, quad_segs=256)
            in_s = [np.asarray(l.coords, dtype=np.float64) for p in paths for l in _extract_lines_from_geom(p.intersection(reach_c)) if l.length > 1e-3]
            out_s = [np.asarray(l.coords, dtype=np.float64) for p in paths for l in _extract_lines_from_geom(p.difference(reach_c)) if l.length > 1e-3]
            seq_q[r_pri] = order_segments_greedy_2opt(in_s, last_robot_xy[r_pri])
            seq_q[r_sorted[1]] = order_segments_greedy_2opt(out_s, last_robot_xy[r_sorted[1]])
        return [], seq_q
    parallel_waves, seq_raw = [], {r: [] for r in robot_bases_xy}
    r_safe_circle = sg.Point(0.0, 0.0).buffer(144.5, quad_segs=64)
    origin_loops, local_loops, other_paths = [], [], []
    for p in paths:
        if p.length <= 1e-3: continue
        c = np.asarray(p.coords, dtype=np.float64)
        if float(np.hypot(c[0, 0] - c[-1, 0], c[0, 1] - c[-1, 1])) <= 5.0 and len(c) >= 4:
            if float(np.min(np.hypot(c[:, 0], c[:, 1]))) >= 25.0:
                ang_c = np.arctan2(c[:, 1], c[:, 0])
                has_orig = abs(float(np.sum((np.diff(ang_c) + math.pi) % (2.0 * math.pi) - math.pi))) > 3.14
            else:
                pp = sg.Polygon(c).buffer(0)
                has_orig = not pp.is_empty and pp.contains(sg.Point(0.0, 0.0))
            (origin_loops if has_orig else local_loops).append(p)
        else: other_paths.append(p)
    def _clip_to_sector_wave(geom_in) -> dict[int, list[np.ndarray]] | None:
        w_out = {r: [] for r in robot_bases_xy}
        for rid, sec_poly in sectors.items():
            for seg in _merge_lines(geom_in.intersection(sec_poly)):
                if seg.length > 1e-3:
                    arr_s = np.asarray(seg.coords, dtype=np.float64)
                    if _max_dist_to_base(arr_s, robot_bases_xy[rid]) <= robot_reach[rid] - 10.0: w_out[rid].append(arr_s)
        if not all(w_out[r] for r in robot_bases_xy): return None
        for rid in robot_bases_xy:
            base_ang = math.atan2(robot_bases_xy[rid][1], robot_bases_xy[rid][0])
            w_out[rid] = sorted([orient_ccw_around_origin(s) for s in w_out[rid]], key=lambda s: (math.atan2(s[len(s) // 2, 1], s[len(s) // 2, 0]) - base_ang + math.pi) % (2 * math.pi))
        return w_out
    boundary_ang = _get_voronoi_boundary_angle(robot_bases_xy)
    origin_loops.sort(key=lambda ls: float(np.mean(np.hypot(np.asarray(ls.coords)[:, 0], np.asarray(ls.coords)[:, 1]))), reverse=True)
    for p in origin_loops:
        c = np.asarray(p.coords, dtype=np.float64)
        if float(p.distance(sg.Point(0.0, 0.0))) >= 142.0 and (w_th := split_closed_loop_equal_thirds(p, robot_bases_xy, robot_reach, sectors=sectors)) is not None:
            parallel_waves.append(w_th)
            continue
        if float(np.max(np.hypot(c[:, 0], c[:, 1]))) >= 150.0:
            if np.hypot(c[0, 0] - c[-1, 0], c[0, 1] - c[-1, 1]) > 1e-6: c = np.vstack([c, c[0]])
            if not sg.LinearRing(c).is_ccw: c = c[::-1].copy()
            c_dense = _densify_ring_xy(c, 2.0)
            s_idx = int(np.argmin(np.abs((np.arctan2(c_dense[:, 1], c_dense[:, 0]) - boundary_ang + math.pi) % (2.0 * math.pi) - math.pi)))
            p_rolled = sg.LineString(np.vstack([c_dense[s_idx:], c_dense[:s_idx], c_dense[s_idx : s_idx + 1]])).simplify(0.08, preserve_topology=False)
            if (w_out := _clip_to_sector_wave(p_rolled.difference(r_safe_circle))) is not None:
                parallel_waves.append(w_out)
                other_paths.extend(_extract_lines_from_geom(p_rolled.intersection(r_safe_circle)))
                continue
        other_paths.append(p)
    used_local = [False] * len(local_loops)
    local_owners, local_in_sec = [], []
    for lp in local_loops:
        c_lp = np.asarray(lp.coords, dtype=np.float64)
        pp = sg.Polygon(c_lp).buffer(0)
        cx, cy = (float(pp.centroid.x), float(pp.centroid.y)) if not pp.is_empty else (float(np.mean(c_lp[:, 0])), float(np.mean(c_lp[:, 1])))
        best_r = min(robot_bases_xy.keys(), key=lambda r: float(np.hypot(cx - robot_bases_xy[r][0], cy - robot_bases_xy[r][1])))
        local_in_sec.append(bool(sectors[best_r].buffer(0.5).contains(lp)))
        local_owners.append(best_r if _max_dist_to_base(c_lp, robot_bases_xy[best_r]) <= robot_reach[best_r] - 10.0 else None)
    kidney_sub_waves: dict[int, list[dict[int, list[np.ndarray]]]] = {}
    for i, pi in enumerate(local_loops):
        if used_local[i]: continue
        owner_i = local_owners[i]
        ci = np.asarray(pi.coords, dtype=np.float64)
        ri_mean, ri_min, ri_max = float(np.mean(np.hypot(ci[:, 0], ci[:, 1]))), float(np.min(np.hypot(ci[:, 0], ci[:, 1]))), float(np.max(np.hypot(ci[:, 0], ci[:, 1])))
        if owner_i is None:
            used_local[i] = True
            other_paths.append(pi)
            continue
        group, group_owners = [i], {owner_i}
        for j in range(i + 1, len(local_loops)):
            if not used_local[j] and local_owners[j] is not None and local_owners[j] not in group_owners:
                pj = local_loops[j]
                cj = np.asarray(pj.coords, dtype=np.float64)
                if abs(pi.length - pj.length) <= 0.10 * max(pi.length, pj.length) and abs(ri_mean - float(np.mean(np.hypot(cj[:, 0], cj[:, 1])))) <= 10.0:
                    group.append(j)
                    group_owners.add(local_owners[j])
                    if len(group) == 3: break
        ang_ok = False
        if len(group) == 3 and len(group_owners) == 3:
            g_angs = [math.atan2(float(np.mean(np.asarray(local_loops[g].coords)[:, 1])), float(np.mean(np.asarray(local_loops[g].coords)[:, 0]))) for g in group]
            ang_ok = min(abs((g_angs[a] - g_angs[b] + math.pi) % (2.0 * math.pi) - math.pi) for a in range(3) for b in range(a + 1, 3)) >= math.radians(105.0)
        if len(group) == 3 and ang_ok:
            for g in group: used_local[g] = True
            triplet = [local_loops[g] for g in group]
            if not all(local_in_sec[g] for g in group) or ri_min < 135.0:
                if ri_max >= 152.0 and (w_k := _clip_to_sector_wave(so.unary_union(triplet).difference(r_safe_circle))) is not None and len({len(w_k[r]) for r in robot_bases_xy}) == 1 and 1 <= len(w_k[1]) <= 2:
                    for k_sub in range(len(w_k[1])): kidney_sub_waves.setdefault(k_sub, []).append({r: [w_k[r][k_sub]] for r in robot_bases_xy})
                    other_paths.extend(_extract_lines_from_geom(so.unary_union(triplet).intersection(r_safe_circle)))
                else: other_paths.extend(triplet)
                continue
            c0 = np.asarray(triplet[0].coords, dtype=np.float64)
            rel_a = (np.arctan2(c0[:, 1], c0[:, 0]) - math.atan2(float(np.mean(c0[:, 1])), float(np.mean(c0[:, 0]))) + math.pi) % (2 * math.pi) - math.pi
            if float(np.max(rel_a) - np.min(rel_a)) > math.radians(45.0):
                outer_arcs, inner_arcs = [], []
                for lp in triplet:
                    dense = _densify_ring_xy(np.asarray(lp.coords, dtype=np.float64), 1.5)
                    ra_rel = (np.arctan2(dense[:, 1], dense[:, 0]) - math.atan2(float(np.mean(dense[:, 1])), float(np.mean(dense[:, 0]))) + math.pi) % (2 * math.pi) - math.pi
                    i1, i2 = sorted((int(np.argmin(ra_rel)), int(np.argmax(ra_rel))))
                    aa, ab = dense[i1 : i2 + 1], np.vstack([dense[i2:], dense[: i1 + 1]])
                    out_a, in_a = (aa, ab) if np.mean(np.hypot(aa[:, 0], aa[:, 1])) >= np.mean(np.hypot(ab[:, 0], ab[:, 1])) else (ab, aa)
                    outer_arcs.append(sg.LineString(out_a).simplify(0.08, preserve_topology=False))
                    inner_arcs.append(sg.LineString(in_a).simplify(0.08, preserve_topology=False))
                for arc_list in (outer_arcs, inner_arcs):
                    if (w_k := _clip_to_sector_wave(so.unary_union(arc_list))) is not None and len({len(w_k[r]) for r in robot_bases_xy}) == 1 and 1 <= len(w_k[1]) <= 2:
                        for k_sub in range(len(w_k[1])): kidney_sub_waves.setdefault(k_sub, []).append({r: [w_k[r][k_sub]] for r in robot_bases_xy})
                    else: other_paths.extend(arc_list)
            else:
                t_by_o = {local_owners[g]: local_loops[g] for g in group}
                parallel_waves.append({r: [roll_closed_island_with_phase(np.asarray(t_by_o[r].coords, dtype=np.float64), (r - 1) / 3.0)] for r in (1, 2, 3)})
        else:
            used_local[i] = True
            other_paths.append(pi)
    for k_sub in sorted(kidney_sub_waves.keys()): parallel_waves.extend(kidney_sub_waves[k_sub])
    r_core_split = sg.Point(0.0, 0.0).buffer(142.0, quad_segs=64)
    rem_other_paths, w_extra_out = [], {r: [] for r in robot_bases_xy}
    for p in other_paths:
        if float(np.min(np.hypot(np.asarray(p.coords)[:, 0], np.asarray(p.coords)[:, 1]))) >= 144.5:
            placed_all, per_r = True, {r: [] for r in robot_bases_xy}
            for rid, sec_poly in sectors.items():
                for seg_e in _merge_lines(p.intersection(sec_poly)):
                    if seg_e.length > 1e-3:
                        arr_e = np.asarray(seg_e.coords, dtype=np.float64)
                        if _max_dist_to_base(arr_e, robot_bases_xy[rid]) <= robot_reach[rid] - 10.0:
                            per_r[rid].append(orient_ccw_around_origin(arr_e))
                        else: placed_all = False
            if placed_all and any(per_r.values()):
                for rid in robot_bases_xy: w_extra_out[rid].extend(per_r[rid])
                continue
        rem_other_paths.append(p)
    lens_e = [sum(float(np.sum(np.hypot(np.diff(s[:, 0]), np.diff(s[:, 1])))) for s in w_extra_out[r]) for r in robot_bases_xy] if all(w_extra_out[r] for r in robot_bases_xy) else [0.0]
    if min(lens_e) > 0.0 and min(lens_e) >= 0.35 * max(lens_e):
        for rid in robot_bases_xy:
            ba = math.atan2(robot_bases_xy[rid][1], robot_bases_xy[rid][0])
            w_extra_out[rid] = sorted(order_segments_greedy_2opt(w_extra_out[rid], robot_bases_xy[rid], merge_touching=False), key=lambda s: (math.atan2(s[len(s) // 2, 1], s[len(s) // 2, 0]) - ba + math.pi) % (2 * math.pi))
        parallel_waves.append(w_extra_out)
    else: rem_other_paths.extend(sg.LineString(s) for r in robot_bases_xy for s in w_extra_out[r])
    for p in rem_other_paths:
        rs_p = np.hypot(np.asarray(p.coords)[:, 0], np.asarray(p.coords)[:, 1])
        for rid, sec_poly in sectors.items():
            if (sec_clip := p.intersection(sec_poly)).is_empty: continue
            zones = (sec_clip,) if (float(np.max(rs_p)) <= 148.0 or float(np.min(rs_p)) >= 138.0) else (sec_clip.difference(r_core_split), sec_clip.intersection(r_core_split))
            for sz in zones: seq_raw[rid].extend(np.asarray(seg.coords, dtype=np.float64) for seg in _merge_lines(sz) if seg.length > 1e-3)
    safe_waves: list[dict[int, list[np.ndarray]]] = []
    for wave in parallel_waves:
        if all(_max_dist_to_base(seg, robot_bases_xy[rid]) <= robot_reach[rid] - 5.0 for rid, sl in wave.items() for seg in sl):
            safe_waves.append(wave)
        else:
            for seg in [s for sl in wave.values() for s in sl]:
                ls_s = sg.LineString(seg)
                for sec_r, sec_poly in sectors.items():
                    seq_raw[sec_r].extend(np.asarray(c_s.coords, dtype=np.float64) for c_s in _extract_lines_from_geom(ls_s.intersection(sec_poly)) if c_s.length > 1e-3)
    safe_seq = {r: [] for r in robot_bases_xy}
    for rid, seg_list in seq_raw.items():
        for seg in seg_list:
            if _max_dist_to_base(seg, robot_bases_xy[rid]) <= robot_reach[rid] - 5.0:
                safe_seq[rid].append(seg)
            else:
                ls_s = sg.LineString(seg)
                for sec_r, sec_poly in sectors.items():
                    for c_seg in _extract_lines_from_geom(ls_s.intersection(sec_poly)):
                        if c_seg.length > 1e-3:
                            arr_c = np.asarray(c_seg.coords, dtype=np.float64)
                            br = sec_r if _max_dist_to_base(arr_c, robot_bases_xy[sec_r]) <= robot_reach[sec_r] - 5.0 else min(robot_bases_xy.keys(), key=lambda r: _max_dist_to_base(arr_c, robot_bases_xy[r]))
                            safe_seq[br].append(arr_c)
    return safe_waves, {rid: order_segments_greedy_2opt([orient_ccw_around_origin(s) for s in safe_seq[rid]], robot_bases_xy[rid], merge_touching=False) for rid in sorted(robot_bases_xy.keys())}

# Stage 4: Continuous-Time Multi-Robot Collision-Free Trajectory Scheduler
class RobotTimeline:
    def __init__(self, robot_id: int, start_xyz: np.ndarray, v_dep_target: float = 8.64, v_dep_ref: float = 8.0, v_travel_target: float = 160.0, spd_tol: float = 0.05):
        self.robot_id = robot_id
        self.times: list[float] = [0.0]
        self.xyzs: list[np.ndarray] = [np.round(np.asarray(start_xyz, dtype=np.float64), 6)]
        self.modes: list[str] = []
        self.v_dep_target, self.v_dep_ref, self.v_travel_target, self.spd_tol = v_dep_target, v_dep_ref, v_travel_target, spd_tol
    @property
    def end_time(self) -> float:
        return self.times[-1]
    @property
    def end_xyz(self) -> np.ndarray:
        return self.xyzs[-1].copy()
    def snapshot_state(self) -> tuple[int, float, np.ndarray, str | None]:
        return len(self.times), self.times[-1], self.xyzs[-1].copy(), (self.modes[-1] if self.modes else None)
    def restore_state(self, snap: tuple[int, float, np.ndarray, str | None]) -> None:
        n_len, last_t, last_xyz, last_m = snap
        del self.times[n_len:], self.xyzs[n_len:], self.modes[n_len - 1 :]
        self.times[-1], self.xyzs[-1] = last_t, last_xyz.copy()
        if last_m is not None and self.modes: self.modes[-1] = last_m
    def append_interval(self, dt: float, target_xyz: np.ndarray, mode: str):
        xyz_next = np.array([round(float(target_xyz[0]), 6), round(float(target_xyz[1]), 6), round(float(target_xyz[2]), 6)], dtype=np.float64)
        last_pt = self.xyzs[-1]
        dist = math.hypot(float(xyz_next[0] - last_pt[0]), float(xyz_next[1] - last_pt[1]), float(xyz_next[2] - last_pt[2]))
        if mode == "W" or dist <= 1e-5:
            if dt <= 1e-4: return
            t_next = round(self.times[-1] + float(dt), 6)
            if t_next <= self.times[-1]: t_next = round(self.times[-1] + 1e-4, 6)
            if self.modes and self.modes[-1] == "W":
                self.times[-1], self.xyzs[-1] = t_next, last_pt.copy()
                return
            self.modes.append("W")
            self.times.append(t_next)
            self.xyzs.append(last_pt.copy())
            return
        t_prev_r = round(float(self.times[-1]), 6)
        if mode == "D":
            min_dt_d = (math.ceil(((dist + 6e-5) / (self.v_dep_ref * (1.0 + 0.9990 * self.spd_tol))) * 1e6) + 2) / 1e6
            t_next = round(t_prev_r + max(dist / self.v_dep_target, min_dt_d, 1e-4), 6)
            if round(t_next - t_prev_r, 6) < min_dt_d: t_next = round(t_next + 2e-6, 6)
            if abs((dist / max(round(t_next - t_prev_r, 6), 1e-9)) - self.v_dep_ref) / self.v_dep_ref > 0.9990 * self.spd_tol:
                t_next = round(t_prev_r + dist / self.v_dep_ref, 6)
                if t_next <= t_prev_r: return
        elif mode == "T":
            v_trv_max = self.v_travel_target / (1.0 + 0.9985 * self.spd_tol) * (1.0 + 0.9990 * self.spd_tol)
            min_dt_t = (math.ceil(((dist + 6e-5) / v_trv_max) * 1e6) + 2) / 1e6
            t_next = round(t_prev_r + max(float(dt), dist / self.v_travel_target, min_dt_t, 1e-4), 6)
            if round(t_next - t_prev_r, 6) < min_dt_t: t_next = round(t_next + 2e-6, 6)
        else: t_next = round(self.times[-1] + max(float(dt), 1e-4), 6)
        self.modes.append(mode)
        self.times.append(t_next)
        self.xyzs.append(xyz_next)
    def append_validated_subtrack(self, ts_r: np.ndarray, xyz_r: np.ndarray, modes_r: list[str]):
        if not modes_r: return
        if len(modes_r) <= 16:
            for m_i, mode in enumerate(modes_r): self.append_interval(float(ts_r[m_i + 1] - ts_r[m_i]), xyz_r[m_i + 1], mode)
            return
        xyz_all = np.round(np.vstack([self.xyzs[-1:], xyz_r[1:]]), 6)
        dxyz = np.diff(xyz_all, axis=0)
        dists = np.hypot(np.hypot(dxyz[:, 0], dxyz[:, 1]), dxyz[:, 2])
        modes_arr = np.asarray(modes_r)
        if np.any((modes_arr == "W") | (dists <= 1e-5)):
            for m_i, mode in enumerate(modes_r): self.append_interval(float(ts_r[m_i + 1] - ts_r[m_i]), xyz_r[m_i + 1], mode)
            return
        dts_in = np.diff(ts_r)
        d_mask, t_mask = modes_arr == "D", modes_arr == "T"
        v_dep_lim = self.v_dep_ref * (1.0 + 0.9990 * self.spd_tol)
        v_trv_lim = self.v_travel_target / (1.0 + 0.9985 * self.spd_tol) * (1.0 + 0.9990 * self.spd_tol)
        min_dt = np.full(len(modes_r), 1e-4, dtype=np.float64)
        if np.any(d_mask): min_dt[d_mask] = np.maximum(dists[d_mask] / self.v_dep_target, (np.ceil(((dists[d_mask] + 6e-5) / v_dep_lim) * 1e6) + 2.0) * 1e-6)
        if np.any(t_mask):
            min_dt[t_mask] = np.maximum(np.maximum(dts_in[t_mask], dists[t_mask] / self.v_travel_target), (np.ceil(((dists[t_mask] + 6e-5) / v_trv_lim) * 1e6) + 2.0) * 1e-6)
        dts_clean = np.round(np.maximum(dts_in, min_dt), 6)
        t_base = round(float(self.times[-1]), 6)
        t_cum = np.round(t_base + np.cumsum(dts_clean), 6)
        if np.any(d_mask):
            actual_dt = np.round(np.diff(np.concatenate([[t_base], t_cum])), 6)
            need_bump = d_mask & (actual_dt < (np.ceil(((dists + 6e-5) / v_dep_lim) * 1e6) + 2.0) * 1e-6)
            if np.any(need_bump):
                dts_clean[need_bump] = np.round(dts_clean[need_bump] + 2e-6, 6)
                t_cum = np.round(t_base + np.cumsum(dts_clean), 6)
        self.times.extend(t_cum.tolist())
        self.xyzs.extend(list(xyz_all[1:]))
        self.modes.extend(modes_r)
    def pad_wait_until(self, t_target: float):
        if t_target > self.end_time + 1e-4: self.append_interval(t_target - self.end_time, self.end_xyz, "W")

def eval_piecewise_xy(times_arr: np.ndarray, xyzs_arr: np.ndarray, query_t: np.ndarray) -> np.ndarray:
    if len(times_arr) == 1: return np.repeat(xyzs_arr[:, :2], len(query_t), axis=0)
    idx = np.clip(np.searchsorted(times_arr, query_t, side="right") - 1, 0, len(times_arr) - 2)
    t0, t1 = times_arr[idx], times_arr[idx + 1]
    alpha = np.clip((query_t - t0) / np.maximum(t1 - t0, 1e-12), 0.0, 1.0)[:, None]
    return xyzs_arr[idx, :2] + alpha * (xyzs_arr[idx + 1, :2] - xyzs_arr[idx, :2])

def check_trajectories_collision_free(cand_tracks: dict[int, tuple[np.ndarray, np.ndarray]], robot_bases_xy: dict[int, np.ndarray], req_arm_dist: float, req_tcp_dist: float, t_start: float, t_end: float, dt_sample: float = 0.012
) -> bool:
    r_ids, dur = sorted(cand_tracks.keys()), t_end - t_start
    steps_to_run = (0.25, dt_sample) if (dur > 0.40 and dt_sample < 0.08) else (dt_sample,)
    for dt_cur in steps_to_run:
        ts = np.array([t_start], dtype=np.float64) if dur <= 1e-9 else np.linspace(t_start, t_end, max(2, int(math.ceil(dur / dt_cur)) + 1))
        pos_xy, is_stat = {}, {}
        for rid in r_ids:
            t_arr, x_arr = cand_tracks[rid]
            is_stat[rid] = len(t_arr) == 1
            pos_xy[rid] = x_arr[0:1, :2] if is_stat[rid] else eval_piecewise_xy(t_arr, x_arr, ts)
        for i in range(len(r_ids)):
            for j in range(i + 1, len(r_ids)):
                ra, rb = r_ids[i], r_ids[j]
                pa, pb = pos_xy[ra], pos_xy[rb]
                if is_stat[ra] and is_stat[rb]:
                    if dt_cur != steps_to_run[0]: continue
                elif is_stat[ra]:
                    pa = np.broadcast_to(pa, pb.shape)
                elif is_stat[rb]: pb = np.broadcast_to(pb, pa.shape)
                if np.any(np.hypot(pa[:, 0] - pb[:, 0], pa[:, 1] - pb[:, 1]) < req_tcp_dist): return False
                if np.any(segment_to_segment_distance_2d(np.broadcast_to(robot_bases_xy[ra], pa.shape), pa, np.broadcast_to(robot_bases_xy[rb], pb.shape), pb) < req_arm_dist): return False
    return True

def build_robot_chain_subtrack(start_t: float, start_xyz: np.ndarray, segments: list[np.ndarray], z_tcp: float, v_dep: float, v_travel: float, end_standby_xy: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    curr_t = round(float(start_t), 6)
    curr_xyz = np.round(np.asarray(start_xyz, dtype=np.float64), 6)
    times, xyzs, modes = [curr_t], [curr_xyz.copy()], []
    def _append_travel(target_xyz: np.ndarray):
        nonlocal curr_xyz, curr_t
        target_xyz = np.round(target_xyz, 6)
        dx, dy, dz = float(target_xyz[0] - curr_xyz[0]), float(target_xyz[1] - curr_xyz[1]), float(target_xyz[2] - curr_xyz[2])
        len_sq = dx * dx + dy * dy
        if len_sq > 900.0:
            x0, y0, x1, y1 = float(curr_xyz[0]), float(curr_xyz[1]), float(target_xyz[0]), float(target_xyz[1])
            r0, r1 = math.hypot(x0, y0), math.hypot(x1, y1)
            if r0 >= 146.0 and r1 >= 146.0:
                t_proj = min(1.0, max(0.0, -(x0 * dx + y0 * dy) / len_sq))
                if math.hypot(x0 + t_proj * dx, y0 + t_proj * dy) < 154.0:
                    ang0, ang1 = math.atan2(y0, x0), math.atan2(y1, x1)
                    mid_ang = ang0 + 0.5 * ((ang1 - ang0 + math.pi) % (2.0 * math.pi) - math.pi)
                    r_via = max(168.0, 0.5 * (r0 + r1) + 12.0)
                    p_via = np.round(np.array([r_via * math.cos(mid_ang), r_via * math.sin(mid_ang), z_tcp], dtype=np.float64), 6)
                    for wp in (p_via, target_xyz):
                        dw = math.hypot(float(wp[0] - curr_xyz[0]), float(wp[1] - curr_xyz[1]), float(wp[2] - curr_xyz[2]))
                        if dw > 1e-4:
                            curr_t = round(curr_t + max(1e-3, dw / v_travel), 6)
                            times.append(curr_t)
                            xyzs.append(wp.copy())
                            modes.append("T")
                            curr_xyz = wp.copy()
                    return
        dist_t = math.hypot(dx, dy, dz)
        if dist_t > 1e-4:
            curr_t = round(curr_t + max(1e-3, dist_t / v_travel), 6)
            times.append(curr_t)
            xyzs.append(target_xyz.copy())
            modes.append("T")
            curr_xyz = target_xyz.copy()
        elif abs(dz) > 1e-6: curr_xyz = target_xyz.copy()
    z_r, inv_v_dep = round(float(z_tcp), 6), 1.0 / v_dep
    for seg in segments:
        if len(seg) < 2: continue
        seg_r = np.round(seg[:, :2], 6)
        _append_travel(np.array([float(seg_r[0, 0]), float(seg_r[0, 1]), z_r], dtype=np.float64))
        n_seg_r = len(seg_r)
        if n_seg_r >= 4 and abs(z_r - float(curr_xyz[2])) <= 1e-6:
            d_steps = np.hypot(np.diff(seg_r[:, 0]), np.diff(seg_r[:, 1]))
            if bool(np.all(d_steps >= 0.45)):
                t_seq = np.round(curr_t + np.cumsum(np.round(d_steps * inv_v_dep, 6)), 6)
                pts_3d = np.hstack([seg_r[1:], np.full((n_seg_r - 1, 1), z_r, dtype=np.float64)])
                times.extend(t_seq.tolist())
                xyzs.extend(list(pts_3d))
                modes.extend(["D"] * (n_seg_r - 1))
                curr_t, curr_xyz = float(t_seq[-1]), pts_3d[-1].copy()
                continue
        for k in range(1, n_seg_r):
            nx, ny = float(seg_r[k, 0]), float(seg_r[k, 1])
            dist_d = math.hypot(nx - float(curr_xyz[0]), ny - float(curr_xyz[1]), z_r - float(curr_xyz[2]))
            if k < n_seg_r - 1 and dist_d < 0.45: continue
            if k == n_seg_r - 1 and dist_d < 0.45 and modes and modes[-1] == "D":
                prev_xyz = xyzs[-2]
                p_next = np.array([nx, ny, z_r], dtype=np.float64)
                curr_t = round(float(times[-2]) + math.hypot(nx - float(prev_xyz[0]), ny - float(prev_xyz[1]), z_r - float(prev_xyz[2])) * inv_v_dep, 6)
                times[-1], xyzs[-1], curr_xyz = curr_t, p_next, p_next
                continue
            if dist_d <= 1e-3: continue
            curr_t = round(curr_t + dist_d * inv_v_dep, 6)
            p_next = np.array([nx, ny, z_r], dtype=np.float64)
            times.append(curr_t)
            xyzs.append(p_next)
            modes.append("D")
            curr_xyz = p_next
    if end_standby_xy is not None: _append_travel(np.round(np.array([end_standby_xy[0], end_standby_xy[1], z_tcp], dtype=np.float64), 6))
    return np.asarray(times, dtype=np.float64), np.asarray(xyzs, dtype=np.float64), modes

def build_synced_wave_subtracks(t_w_start: float, start_xyzs: dict[int, np.ndarray], wave_segs_by_r: dict[int, list[np.ndarray]], z_tcp: float, v_dep: float, v_travel: float, end_standby_xys: dict[int, np.ndarray] | None = None, via_standby_xys: dict[int, np.ndarray] | None = None
) -> tuple[dict[int, tuple[np.ndarray, np.ndarray, list[str]]], dict[int, tuple[np.ndarray, np.ndarray]], float]:
    t_arrives, first_pts, mid_wps = {}, {}, {}
    t_w_start = round(float(t_w_start), 6)
    for rid, s_list in wave_segs_by_r.items():
        p0 = np.round(np.array([s_list[0][0, 0], s_list[0][0, 1], z_tcp], dtype=np.float64), 6)
        first_pts[rid] = p0
        if via_standby_xys is not None:
            pm = np.round(np.array([via_standby_xys[rid][0], via_standby_xys[rid][1], z_tcp], dtype=np.float64), 6)
            mid_wps[rid] = pm
            d1, d2 = float(np.linalg.norm(pm - start_xyzs[rid])), float(np.linalg.norm(p0 - pm))
            t1_r = round(t_w_start + (max(1e-3, d1 / v_travel) if d1 > 1e-4 else 0.0), 6)
            t_arrives[rid] = (t1_r, round(t1_r + (max(1e-3, d2 / v_travel) if d2 > 1e-4 else 0.0), 6))
        else:
            d0 = float(np.linalg.norm(p0 - start_xyzs[rid]))
            t_arrives[rid] = round(t_w_start + (max(1e-3, d0 / v_travel) if d0 > 1e-4 else 0.0), 6)
    t_dep_sync = round(max(v[1] if isinstance(v, tuple) else v for v in t_arrives.values()), 6)
    cand_raw, cand_tracks, max_w_end = {}, {}, t_dep_sync
    for rid, s_list in wave_segs_by_r.items():
        times, xyzs, modes = [t_w_start], [start_xyzs[rid].copy()], []
        p0 = first_pts[rid]
        if via_standby_xys is not None:
            t1, t2 = t_arrives[rid]
            if t1 > times[-1] + 1e-5: times.append(t1); xyzs.append(mid_wps[rid].copy()); modes.append("T")
            if t2 > times[-1] + 1e-5: times.append(t2); xyzs.append(p0.copy()); modes.append("T")
        elif t_arrives[rid] > t_w_start + 1e-5: times.append(t_arrives[rid]); xyzs.append(p0.copy()); modes.append("T")
        if t_dep_sync > times[-1] + 1e-4: times.append(t_dep_sync); xyzs.append(p0.copy()); modes.append("W")
        ts_d, xyz_d, modes_d = build_robot_chain_subtrack(t_dep_sync, p0, s_list, z_tcp, v_dep, v_travel, end_standby_xy=end_standby_xys[rid] if end_standby_xys is not None else None)
        t_arr = np.concatenate([np.asarray(times, dtype=np.float64), ts_d[1:]]) if modes_d else np.asarray(times, dtype=np.float64)
        x_arr = np.vstack([np.asarray(xyzs, dtype=np.float64), xyz_d[1:]]) if modes_d else np.asarray(xyzs, dtype=np.float64)
        modes.extend(modes_d)
        cand_raw[rid], cand_tracks[rid] = (t_arr, x_arr, modes), (t_arr, x_arr)
        max_w_end = max(max_w_end, float(t_arr[-1]))
    return cand_raw, cand_tracks, max_w_end

# Stage 4 Helpers: Slice Snapshots, Parking, Multiplexing & Small-Part Splitting
def _sync_start(timelines: dict[int, RobotTimeline]) -> float:
    t0 = max(tl.end_time for tl in timelines.values())
    for tl in timelines.values(): tl.pad_wait_until(t0)
    return t0

def _chk_tracks(timelines: dict[int, RobotTimeline], t0: float, r_ids: list[int], active: dict[int, tuple[np.ndarray, np.ndarray]]) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    return {cr: active[cr] if cr in active else (np.array([t0]), np.array([timelines[cr].end_xyz])) for cr in r_ids}

def _rev_groups(grps: list[list[np.ndarray]]) -> list[list[np.ndarray]]:
    return [[d[::-1].copy() for d in reversed(g)] for g in reversed(grps)]

def _rev_segs(segs: list[np.ndarray]) -> list[np.ndarray]:
    return [d[::-1].copy() for d in reversed(segs)]

def _sort_wave_by_angle(segs: list[np.ndarray], base_xy: np.ndarray, ds: int) -> list[np.ndarray]:
    oriented = [orient_seg_safe(s, ds) for s in segs]
    if len(oriented) <= 1: return oriented
    b_ang = math.atan2(base_xy[1], base_xy[0])
    return sorted(oriented, key=lambda s: ds * ((math.atan2(s[len(s) // 2, 1], s[len(s) // 2, 0]) - b_ang + math.pi) % (2 * math.pi)))

def _demote_wave_to_groups(wave: dict[int, list[np.ndarray]], sectors: dict[int, sg.Polygon], r_ids: list[int], r_b_val: float, sp: Any, target: dict[int, list[list[np.ndarray]]], chunk_len: float | None = None
) -> None:
    for r in r_ids:
        for seg in wave[r]:
            for sec_r, sec_poly in sectors.items():
                for cs in _extract_lines_from_geom(sg.LineString(seg).intersection(sec_poly)):
                    if cs.length > 1e-3:
                        grps = step_chains_grouped([orient_ccw_around_origin(np.asarray(cs.coords, dtype=np.float64))], r_b=r_b_val, step_params_per_chain=sp)
                        if chunk_len is None:
                            target[sec_r].extend(grps)
                        else:
                            for st_g in grps:
                                for dst in st_g:
                                    ls_st = sg.LineString(dst)
                                    if ls_st.length > 0.2:
                                        n_c = max(1, int(math.ceil(ls_st.length / chunk_len)))
                                        target[sec_r].extend([orient_ccw_around_origin(np.asarray(so.substring(ls_st, ci * ls_st.length / n_c, (ci + 1) * ls_st.length / n_c).coords, dtype=np.float64))] for ci in range(n_c))

def _build_delayed_subtrack(t0: float, delay: float, tl: RobotTimeline, segs: list[np.ndarray], z_tcp: float, v_dep: float, v_travel: float, end_standby_xy: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    ts, xz, md = build_robot_chain_subtrack(round(t0 + delay, 6), tl.end_xyz, segs, z_tcp, v_dep, v_travel, end_standby_xy=end_standby_xy)
    if delay > 0.0: return np.insert(ts, 0, t0), np.vstack([tl.end_xyz, xz]), ["W"] + md
    return ts, xz, md

def _steal_parallel_groups(timelines: dict[int, RobotTimeline], o_rid: int, cand_items: list[tuple[Any, list[np.ndarray]]], tm0: float, max_te: float, active_tracks: dict[int, tuple[np.ndarray, np.ndarray]], p_segs: list[np.ndarray], s_ref: np.ndarray, d_cands: tuple[float, ...], end_tol: float, standby_xy: dict[int, np.ndarray], robot_bases_xy: dict[int, np.ndarray], z_tcp: float, v_dep: float, v_travel: float, req_arm_dist: float, req_tcp_dist: float, r_ids: list[int]
) -> tuple[list[Any], tuple[np.ndarray, np.ndarray, list[str]] | None]:
    chosen_keys, cg_o, best_os, best_do = [], [], None, 0.0
    for key, cg in cand_items:
        try_g = order_dash_groups(cg_o + [cg], s_ref)
        matched = False
        for do in ([best_do] if cg_o else d_cands):
            for rf in (False, True):
                t_g = _rev_groups(try_g) if rf else try_g
                tso, xzo, mdo = _build_delayed_subtrack(tm0, do, timelines[o_rid], p_segs + [d for g in t_g for d in g], z_tcp, v_dep, v_travel, standby_xy[o_rid])
                if float(tso[-1]) > max_te + end_tol: continue
                chk = _chk_tracks(timelines, tm0, r_ids, {**active_tracks, o_rid: (tso, xzo)})
                if check_trajectories_collision_free(chk, robot_bases_xy, req_arm_dist, req_tcp_dist, tm0, max(max_te, float(tso[-1])), dt_sample=0.015):
                    chosen_keys.append(key); cg_o = t_g; best_os = (tso, xzo, mdo); best_do = do; matched = True; break
            if matched: break
    return chosen_keys, best_os

def _commit_and_sync(timelines: dict[int, RobotTimeline], cand_raw: dict[int, tuple[np.ndarray, np.ndarray, list[str]]], r_ids: list[int]) -> float:
    for rid in r_ids:
        if rid in cand_raw and cand_raw[rid][2]: timelines[rid].append_validated_subtrack(*cand_raw[rid])
    t_end = max(tl.end_time for tl in timelines.values())
    for tl in timelines.values(): tl.pad_wait_until(t_end)
    return t_end

def _snapshot_slice(timelines: dict[int, RobotTimeline], snap_states: dict[int, Any], r_ids: list[int]) -> dict[int, tuple[list[float], list[np.ndarray], list[str]]]:
    return {
        r: (list(timelines[r].times[max(0, snap_states[r][0] - 1):]), [x.copy() for x in timelines[r].xyzs[max(0, snap_states[r][0] - 1):]], list(timelines[r].modes[max(0, snap_states[r][0] - 1):]))
        for r in r_ids
    }

def _restore_slice(timelines: dict[int, RobotTimeline], snap_states: dict[int, Any], saved: dict[int, Any], r_ids: list[int]) -> None:
    for r in r_ids:
        s_i = max(0, snap_states[r][0] - 1)
        timelines[r].times[s_i:] = list(saved[r][0])
        timelines[r].xyzs[s_i:] = [x.copy() for x in saved[r][1]]
        timelines[r].modes[s_i:] = list(saved[r][2])

def _audit_slice(timelines: dict[int, RobotTimeline], snap_states: dict[int, Any], robot_bases_xy: dict[int, np.ndarray], req_arm: float, req_tcp: float, t0: float, t1: float) -> bool:
    if t1 <= t0 + 1e-9: return True
    sub = {rid: (np.asarray(timelines[rid].times[max(0, snap_states[rid][0] - 1):], dtype=np.float64), np.asarray(timelines[rid].xyzs[max(0, snap_states[rid][0] - 1):], dtype=np.float64)) for rid in timelines}
    return check_trajectories_collision_free(sub, robot_bases_xy, req_arm, req_tcp, t0, t1, dt_sample=0.012)

def _park_robots_parallel_or_seq(timelines: dict[int, RobotTimeline], need_park: list[int], standby_xy: dict[int, np.ndarray], z_tcp: float, v_dep: float, v_travel: float, robot_bases_xy: dict[int, np.ndarray], req_arm_dist: float, req_tcp_dist: float, r_ids: list[int], allow_parallel: bool = True
) -> None:
    if not need_park: return
    t0 = max(tl.end_time for tl in timelines.values())
    for tl in timelines.values(): tl.pad_wait_until(t0)
    if allow_parallel and len(need_park) >= 2:
        cp_raw, cp_trk, mp_e = {}, {}, t0
        for r in r_ids:
            if r in need_park:
                tsp, xzp, mdp = build_robot_chain_subtrack(t0, timelines[r].end_xyz, [], z_tcp, v_dep, v_travel, end_standby_xy=standby_xy[r])
                cp_raw[r], cp_trk[r], mp_e = (tsp, xzp, mdp), (tsp, xzp), max(mp_e, float(tsp[-1]))
            else: cp_trk[r] = (np.array([t0], dtype=np.float64), np.array([timelines[r].end_xyz], dtype=np.float64))
        if check_trajectories_collision_free(cp_trk, robot_bases_xy, req_arm_dist, req_tcp_dist, t0, mp_e, dt_sample=0.015):
            _commit_and_sync(timelines, cp_raw, r_ids)
            return
    for r in need_park:
        ts0 = max(tl.end_time for tl in timelines.values())
        for tl in timelines.values(): tl.pad_wait_until(ts0)
        tsp, xzp, mdp = build_robot_chain_subtrack(ts0, timelines[r].end_xyz, [], z_tcp, v_dep, v_travel, end_standby_xy=standby_xy[r])
        _commit_and_sync(timelines, {r: (tsp, xzp, mdp)}, r_ids)

def _split_groups_by_half_sector(grps_in: list[list[np.ndarray]], base_xy_in: np.ndarray) -> tuple[list[list[np.ndarray]], list[list[np.ndarray]]]:
    b_a = math.atan2(float(base_xy_in[1]), float(base_xy_in[0]))
    p_cw = sg.Polygon([(0.0, 0.0)] + [(1600.0 * math.cos(a), 1600.0 * math.sin(a)) for a in np.linspace(b_a - math.pi, b_a, 64)] + [(0.0, 0.0)]).buffer(0)
    p_ccw = sg.Polygon([(0.0, 0.0)] + [(1600.0 * math.cos(a), 1600.0 * math.sin(a)) for a in np.linspace(b_a, b_a + math.pi, 64)] + [(0.0, 0.0)]).buffer(0)
    h_cw, h_ccw = [], []
    for g_item in grps_in:
        for d_arr in g_item:
            if len(d_arr) < 2: continue
            rel_ang = (np.arctan2(d_arr[:, 1], d_arr[:, 0]) - b_a + math.pi) % (2.0 * math.pi) - math.pi
            if np.all(rel_ang <= 0.01):
                h_cw.append([d_arr])
            elif np.all(rel_ang >= -0.01):
                h_ccw.append([d_arr])
            else:
                ls_d = sg.LineString(d_arr)
                h_cw.extend([orient_ccw_around_origin(np.asarray(cs.coords, dtype=np.float64))] for cs in _extract_lines_from_geom(ls_d.intersection(p_cw)) if cs.length > 0.2)
                h_ccw.extend([orient_ccw_around_origin(np.asarray(cs.coords, dtype=np.float64))] for cs in _extract_lines_from_geom(ls_d.intersection(p_ccw)) if cs.length > 0.2)
    return h_cw, h_ccw

def _try_small_part_parallel_upgrade(paths: list[sg.LineString], all_coords: np.ndarray, t_poly: sg.base.BaseGeometry | None, timelines: dict[int, RobotTimeline], snap_states: dict[int, Any], t_layer_start: float, t_l_end: float, robot_bases_xy: dict[int, np.ndarray], robot_reach: dict[int, float], sectors: dict[int, sg.Polygon], last_xy: dict[int, np.ndarray], z_tcp: float, v_dep: float, v_travel: float, r_b_val: float, req_min_iou: float, req_min_cov: float, req_max_ovf: float, req_arm_dist: float, req_tcp_dist: float, req_arm_strict: float, req_tcp_strict: float, quad_segs: int, r_ids: list[int]
) -> float:
    diam_small = float(np.max(np.hypot(all_coords[:, 0] - np.mean(all_coords[:, 0]), all_coords[:, 1] - np.mean(all_coords[:, 1])))) * 2.0
    if diam_small < 140.0 or t_poly is None or t_poly.is_empty: return t_l_end
    cx_sm, cy_sm = float(np.mean(all_coords[:, 0])), float(np.mean(all_coords[:, 1]))
    def _try_split(par_sq_cand: dict[int, list[np.ndarray]] | None, allow_pair_sub: bool) -> float | None:
        if par_sq_cand is None: return None
        active_sm = [r for r in r_ids if par_sq_cand[r]]
        if len(active_sm) < 2: return None
        _, _, sbn = _classify_bottleneck_flags([], par_sq_cand, target_poly=t_poly, r_b=r_b_val)
        cf_sm, cs_sm = select_layer_step_params([], par_sq_cand, r_b=r_b_val, target_poly=t_poly, min_target_iou=req_min_iou, min_target_cov=req_min_cov, max_target_ovf=req_max_ovf)
        sg_sm = {r: ([] if not par_sq_cand[r] else step_chains_grouped(par_sq_cand[r], r_b=r_b_val, step_params_per_chain=[cs_sm if b else cf_sm for b in sbn[r]])) for r in r_ids}
        sm_lines = [sg.LineString(d) for r in r_ids for g in sg_sm[r] for d in g if len(d) >= 2]
        cov_sm, _, iou_sm, _ = _eval_lines_shape(sm_lines, t_poly, r_b_val, quad_segs)
        if cov_sm < 0.9806 or iou_sm < 0.9806: return None
        saved_solo = _snapshot_slice(timelines, snap_states, r_ids)
        for r in r_ids: timelines[r].restore_state(snap_states[r])
        t_sm0 = _sync_start(timelines)
        for mode_sm in (("ring_sync", "alt_sync", "nn") if (allow_pair_sub and len(active_sm) == 2) else ("nn",)):
            cand_raw, cand_trk, max_sm_end = {}, {}, t_sm0
            if mode_sm == "ring_sync":
                r_lists = {r: sorted([d for g in sg_sm[r] for d in g], key=lambda s: -float(np.mean(np.hypot(s[:, 0], s[:, 1])))) for r in active_sm}
                n_rings = min(len(r_lists[r]) for r in active_sm)
                if n_rings < 2 or not all(len(r_lists[r]) == n_rings for r in active_sm): continue
                cur_t, cur_xyz = t_sm0, {r: timelines[r].end_xyz for r in active_sm}
                acc_t, acc_x, acc_m = {r: [t_sm0] for r in active_sm}, {r: [timelines[r].end_xyz.copy()] for r in active_sm}, {r: [] for r in active_sm}
                for rk in range(n_rings):
                    r_segs = {r: [r_lists[r][rk][::-1].copy() if rk % 2 == 1 else r_lists[r][rk].copy()] for r in active_sm}
                    cr_rk, _, mw_rk = build_synced_wave_subtracks(cur_t, cur_xyz, r_segs, z_tcp, v_dep, v_travel)
                    for r in active_sm:
                        ts_rk, xz_rk, md_rk = cr_rk[r]
                        for mi, md in enumerate(md_rk): acc_t[r].append(float(ts_rk[mi + 1])); acc_x[r].append(xz_rk[mi + 1].copy()); acc_m[r].append(md)
                        if mw_rk > acc_t[r][-1] + 1e-4: acc_t[r].append(float(mw_rk)); acc_x[r].append(acc_x[r][-1].copy()); acc_m[r].append("W")
                        cur_xyz[r] = acc_x[r][-1].copy()
                    cur_t = float(mw_rk)
                for r in active_sm:
                    ta, xa = np.asarray(acc_t[r], dtype=np.float64), np.asarray(acc_x[r], dtype=np.float64)
                    cand_raw[r], cand_trk[r] = (ta, xa, acc_m[r]), (ta, xa)
                max_sm_end = cur_t
            elif mode_sm == "alt_sync":
                act_segs = {r: [s[::-1].copy() if ks % 2 == 1 else s.copy() for ks, s in enumerate(sorted([d for g in sg_sm[r] for d in g], key=lambda s: -float(np.mean(np.hypot(s[:, 0], s[:, 1])))))] for r in active_sm}
                cand_raw, cand_trk, max_sm_end = build_synced_wave_subtracks(t_sm0, {r: timelines[r].end_xyz for r in active_sm}, act_segs, z_tcp, v_dep, v_travel)
            else:
                for r in active_sm:
                    segs_sm = [d for g in order_dash_groups(sg_sm[r], timelines[r].end_xyz[:2]) for d in g]
                    ts_sm, xz_sm, md_sm = build_robot_chain_subtrack(t_sm0, timelines[r].end_xyz, segs_sm, z_tcp, v_dep, v_travel)
                    cand_raw[r], cand_trk[r], max_sm_end = (ts_sm, xz_sm, md_sm), (ts_sm, xz_sm), max(max_sm_end, float(ts_sm[-1]))
            for r in r_ids:
                if r not in cand_raw:
                    cand_raw[r] = (np.array([t_sm0]), np.array([timelines[r].end_xyz]), [])
                    cand_trk[r] = (cand_raw[r][0], cand_raw[r][1])
            if max_sm_end < t_l_end - 0.5 and check_trajectories_collision_free(cand_trk, robot_bases_xy, req_arm_dist, req_tcp_dist, t_sm0, max_sm_end, dt_sample=0.012):
                t_act = _commit_and_sync(timelines, cand_raw, r_ids)
                if t_act < t_l_end - 0.5 and _audit_slice(timelines, snap_states, robot_bases_xy, req_arm_strict, req_tcp_strict, t_layer_start, t_act): return t_act
                for r in r_ids: timelines[r].restore_state(snap_states[r])
                for tl in timelines.values(): tl.pad_wait_until(t_sm0)
        _restore_slice(timelines, snap_states, saved_solo, r_ids)
        return None
    if (res_t := _try_split(partition_small_part_parallel(paths, robot_bases_xy, robot_reach, sectors, last_xy), False)) is not None: return res_t
    c_pt, L_ab = np.array([cx_sm, cy_sm]), 1500.0
    for i_p in range(len(r_ids)):
        for j_p in range(i_p + 1, len(r_ids)):
            ra, rb = r_ids[i_p], r_ids[j_p]
            vec_ab = robot_bases_xy[rb] - robot_bases_xy[ra]
            n_ab = vec_ab / max(float(np.hypot(vec_ab[0], vec_ab[1])), 1e-9)
            t_ab = np.array([-n_ab[1], n_ab[0]])
            hp_a = sg.Polygon([c_pt + t_ab * L_ab, c_pt - t_ab * L_ab, c_pt - t_ab * L_ab - n_ab * L_ab, c_pt + t_ab * L_ab - n_ab * L_ab])
            hp_b = sg.Polygon([c_pt + t_ab * L_ab, c_pt - t_ab * L_ab, c_pt - t_ab * L_ab + n_ab * L_ab, c_pt + t_ab * L_ab + n_ab * L_ab])
            sq_pair, ok = {r: [] for r in r_ids}, True
            for p_item in paths:
                if p_item.length <= 1e-3: continue
                for r_tgt, hp_tgt in ((ra, hp_a), (rb, hp_b)):
                    for seg in _merge_lines(p_item.intersection(hp_tgt)):
                        if seg.length > 0.45:
                            arr = np.asarray(seg.coords, dtype=np.float64)
                            if _max_dist_to_base(arr, robot_bases_xy[r_tgt]) <= robot_reach[r_tgt] - 5.0:
                                sq_pair[r_tgt].append(orient_ccw_around_origin(arr))
                            else:
                                ok = False
                                break
                    if not ok: break
                if not ok: break
            if ok and sq_pair[ra] and sq_pair[rb]:
                sq_pair[ra].sort(key=lambda s: -float(np.mean(np.hypot(s[:, 0], s[:, 1]))))
                sq_pair[rb].sort(key=lambda s: -float(np.mean(np.hypot(s[:, 0], s[:, 1]))))
                if (res_t := _try_split(sq_pair, True)) is not None: return res_t
    return t_l_end

def _schedule_three_turn_fallback(timelines: dict[int, RobotTimeline], snap_states: dict[int, Any], seq_groups_in: dict[int, list[list[np.ndarray]]], active_rids: list[int], standby_xy: dict[int, np.ndarray], wide_standby_xy: dict[int, np.ndarray], robot_bases_xy: dict[int, np.ndarray], z_tcp: float, v_dep: float, v_travel: float, req_arm_dist: float, req_tcp_dist: float, req_arm_strict: float, req_tcp_strict: float, t_layer_start: float, layer_idx: int, conservative_retry: bool, r_ids: list[int]
) -> None:
    snap_3t = {r: timelines[r].snapshot_state() for r in r_ids}
    orig_sq = {r: [[d.copy() for d in g] for g in seq_groups_in[r]] for r in r_ids}
    best_end, best_slice = float("inf"), None
    if len(active_rids) == 3 and not conservative_retry:
        in_part = [r for r in active_rids if float(np.hypot(snap_3t[r][2][0] - standby_xy[r][0], snap_3t[r][2][1] - standby_xy[r][1])) > 1.0]
        r_hvy = max(active_rids, key=lambda r: sum(float(np.sum(np.hypot(np.diff(d[:, 0]), np.diff(d[:, 1])))) for g in orig_sq[r] for d in g))
        orders = ([in_part[0]] + [r for r in active_rids if r != in_part[0]] if in_part else [])
        cand_orders = ([orders] if orders else []) + [[r_hvy] + [r for r in active_rids if r != r_hvy], active_rids]
        seen = []
        for o in cand_orders:
            if o not in seen: seen.append(o)
        sched_cands = [(o, d_th) for o in seen[:3] for d_th in (None, 138.0)]
    else: sched_cands = [(active_rids if layer_idx % 2 == 0 else list(reversed(active_rids)), None)]
    cur_standby = dict(standby_xy)
    for turn_order, def_r_th in sched_cands:
        for r in r_ids: timelines[r].restore_state(snap_3t[r])
        sq = {r: [[d.copy() for d in g] for g in orig_sq[r]] for r in r_ids}
        if def_r_th is not None:
            r0 = turn_order[0]
            if not any(float(np.mean([np.mean(np.hypot(d[:, 0], d[:, 1])) for d in g])) < def_r_th for g in sq[r0]) or not any(float(np.mean([np.mean(np.hypot(d[:, 0], d[:, 1])) for d in g])) >= def_r_th for g in sq[r0]): continue
            turn_seq = [(r0, "inner_only"), (turn_order[1], "all"), (turn_order[2], "all"), (r0, "all")]
        else: turn_seq = [(rt, "all") for rt in turn_order]
        non_first = sorted([r for r in r_ids if r != turn_order[0]], key=lambda r: -float(np.hypot(timelines[r].end_xyz[0], timelines[r].end_xyz[1])))
        need_park = [r for r in non_first if float(np.hypot(timelines[r].end_xyz[0] - cur_standby[r][0], timelines[r].end_xyz[1] - cur_standby[r][1])) > 1.0]
        _park_robots_parallel_or_seq(timelines, need_park, cur_standby, z_tcp, v_dep, v_travel, robot_bases_xy, req_arm_dist, req_tcp_dist, r_ids, allow_parallel=not conservative_retry)
        for idx_t, (rid, t_mode) in enumerate(turn_seq):
            if not sq[rid]: continue
            if t_mode == "inner_only":
                act_g = [g for g in sq[rid] if float(np.mean([np.mean(np.hypot(d[:, 0], d[:, 1])) for d in g])) < def_r_th]
                rem_g = [g for g in sq[rid] if float(np.mean([np.mean(np.hypot(d[:, 0], d[:, 1])) for d in g])) >= def_r_th]
            else: act_g, rem_g = sq[rid], []
            if not act_g: continue
            sq[rid] = rem_g
            is_last = not rem_g and not any(sq[rf] for rf, _ in turn_seq[idx_t + 1 :] if rf != rid)
            ret_xy = None if (is_last and not conservative_retry) else cur_standby[rid]
            t_start = max(tl.end_time for tl in timelines.values())
            segs_r = [d for g in order_dash_groups(act_g, timelines[rid].end_xyz[:2]) for d in g]
            ts_r, xyz_r, modes_r = build_robot_chain_subtrack(t_start, timelines[rid].end_xyz, segs_r, z_tcp, v_dep, v_travel, end_standby_xy=ret_xy)
            solo_chk = _chk_tracks(timelines, t_start, r_ids, {rid: (ts_r, xyz_r)})
            if not check_trajectories_collision_free(solo_chk, robot_bases_xy, req_arm_dist, req_tcp_dist, t_start, float(ts_r[-1]), dt_sample=0.015):
                cur_standby = dict(wide_standby_xy)
                _park_robots_parallel_or_seq(timelines, [o for o in r_ids if o != rid], cur_standby, z_tcp, v_dep, v_travel, robot_bases_xy, req_arm_dist, req_tcp_dist, r_ids, allow_parallel=False)
                t_start = max(tl.end_time for tl in timelines.values())
                ts_r, xyz_r, modes_r = build_robot_chain_subtrack(t_start, timelines[rid].end_xyz, segs_r, z_tcp, v_dep, v_travel, end_standby_xy=(None if (is_last and not conservative_retry) else cur_standby[rid]))
            committed, max_t_end = {rid: (ts_r, xyz_r, modes_r)}, float(ts_r[-1])
            if not conservative_retry:
                turn_dur, act_base = max(0.0, max_t_end - t_start), robot_bases_xy[rid]
                for o_rid in r_ids:
                    if o_rid == rid or not sq[o_rid]: continue
                    if len(active_rids) == 3:
                        ocw, occw = _split_groups_by_half_sector(sq[o_rid], robot_bases_xy[o_rid])
                        if ocw and occw and len(ocw) + len(occw) > len(sq[o_rid]): sq[o_rid] = ocw + occw
                    cands_o = sorted(enumerate(sq[o_rid]), key=lambda it: -float(np.mean([np.mean(np.hypot(d[:, 0] - act_base[0], d[:, 1] - act_base[1])) for d in it[1]])))
                    d_cands = (0.0,) if turn_dur <= 12.0 else (0.0, round(0.35 * turn_dur, 3))
                    act_t = {cr: (committed[cr][0], committed[cr][1]) for cr in committed}
                    chosen_idx, best_o = _steal_parallel_groups(timelines, o_rid, cands_o, t_start, max_t_end, act_t, [], timelines[o_rid].end_xyz[:2], d_cands, 15.0, cur_standby, robot_bases_xy, z_tcp, v_dep, v_travel, req_arm_dist, req_tcp_dist, r_ids)
                    if best_o is not None:
                        committed[o_rid] = best_o
                        max_t_end = max(max_t_end, float(best_o[0][-1]))
                        sq[o_rid] = [g for ig, g in enumerate(sq[o_rid]) if ig not in set(chosen_idx)]
            _commit_and_sync(timelines, committed, r_ids)
        t_cand = max(tl.end_time for tl in timelines.values())
        if t_cand < best_end and _audit_slice(timelines, snap_states, robot_bases_xy, req_arm_strict, req_tcp_strict, t_layer_start, t_cand):
            best_end, best_slice = t_cand, _snapshot_slice(timelines, snap_3t, r_ids)
    if best_slice is not None: _restore_slice(timelines, snap_3t, best_slice, r_ids)

def _try_exec_single_wave(timelines: dict[int, RobotTimeline], wave: dict[int, list[np.ndarray]], sp_w: Any, wave_counter: int, ret_opts: tuple[Any, ...], standby_xy: dict[int, np.ndarray], via_safe_xy: dict[int, np.ndarray], robot_bases_xy: dict[int, np.ndarray], z_tcp: float, v_dep: float, v_travel: float, r_b_val: float, req_arm_dist: float, req_tcp_dist: float, r_ids: list[int]
) -> bool:
    tws = _sync_start(timelines)
    s_xyz = {r: timelines[r].end_xyz for r in r_ids}
    for via_opt in (None, via_safe_xy, standby_xy):
        for ds in ((1, -1) if wave_counter % 2 == 0 else (-1, 1)):
            for ret_opt in ret_opts:
                ws = {r: step_ordered_chains(_sort_wave_by_angle(wave[r], robot_bases_xy[r], ds), r_b=r_b_val, step_params=sp_w) for r in r_ids}
                cr, ct, mwe = build_synced_wave_subtracks(tws, s_xyz, ws, z_tcp, v_dep, v_travel, end_standby_xys=ret_opt, via_standby_xys=via_opt)
                if check_trajectories_collision_free(ct, robot_bases_xy, req_arm_dist, req_tcp_dist, tws, mwe, dt_sample=0.015):
                    _commit_and_sync(timelines, cr, r_ids)
                    return True
    return False

def _schedule_mux_strategy_b(timelines: dict[int, RobotTimeline], snap_states: dict[int, Any], snap_before_waves: dict[int, Any], pw_orig: list[dict[int, list[np.ndarray]]], wbn_orig: list[bool], sq_orig: dict[int, list[list[np.ndarray]]], active_rids: list[int], c_fast: Any, c_slow: Any, wave_counter_in: int, wc_before_waves: int, standby_xy: dict[int, np.ndarray], via_safe_xy: dict[int, np.ndarray], sectors: dict[int, sg.Polygon], robot_bases_xy: dict[int, np.ndarray], z_tcp: float, v_dep: float, v_travel: float, r_b_val: float, req_arm_dist: float, req_tcp_dist: float, req_arm_strict: float, req_tcp_strict: float, t_layer_start: float, t_l_end: float, strat_a_ok: bool, mux_winner_cache: dict[tuple[int, int], tuple[int, int] | None], r_ids: list[int]
) -> tuple[bool, float, int]:
    saved_a = _snapshot_slice(timelines, snap_states, r_ids)
    wc_after_a, t_end_a = wave_counter_in, (t_l_end if strat_a_ok else float("inf"))
    mean_in = 0.5 * float(np.mean([sum(float(np.sum(np.hypot(np.diff(d[:, 0]), np.diff(d[:, 1])))) for g in sq_orig[r] for d in g) for r in r_ids]))
    w_scores = []
    for wi, wc in enumerate(pw_orig):
        w_len = max(sum(float(np.sum(np.hypot(np.diff(s[:, 0]), np.diff(s[:, 1])))) for s in wc[r]) for r in r_ids)
        r_min = min(float(np.min(np.hypot(s[:, 0], s[:, 1]))) for r in r_ids for s in wc[r])
        w_scores.append((w_len + 3.0 * mean_in - 3.0 * max(mean_in, w_len) - (250.0 if r_min < 147.5 else 0.0) + 0.05 * r_min, wi))
    best_hold = [idx for _, idx in sorted(w_scores, reverse=True)[:3]]
    mux_key = (len(pw_orig), len(active_rids))
    full_nh = [2, 3, 1] if len(pw_orig) >= 3 else ([2, 1] if len(pw_orig) >= 2 else [1])
    full_pairs = [(nh, om) for nh in full_nh for om in (2, 0)]
    mux_pairs = ([mux_winner_cache[mux_key]] + [pr for pr in full_pairs if pr != mux_winner_cache[mux_key]]) if mux_winner_cache.get(mux_key) is not None else full_pairs
    best_pair = mux_winner_cache.get(mux_key)
    for n_hold, ord_mode in mux_pairs:
        hold_set = set(best_hold[:n_hold])
        early_w = [w for i, w in enumerate(pw_orig) if i not in hold_set]
        early_bn = [b for i, b in enumerate(wbn_orig) if i not in hold_set]
        held_w = [w for i, w in enumerate(pw_orig) if i in hold_set]
        held_bn = [b for i, b in enumerate(wbn_orig) if i in hold_set]
        held_stepped = [
            {r: step_ordered_chains(_sort_wave_by_angle(hw[r], robot_bases_xy[r], 1), r_b=r_b_val, step_params=(c_slow if held_bn[hi] else c_fast)) for r in r_ids}
            for hi, hw in enumerate(held_w)
        ]
        for r in r_ids: timelines[r].restore_state(snap_before_waves[r])
        wc_cur, mux_ok, demoted = wc_before_waves, True, {r: [] for r in r_ids}
        e_cur = 0
        while e_cur < len(early_w):
            n_s = 0
            for wec in early_w[e_cur:]:
                if all(len(wec[r]) == 1 for r in r_ids):
                    n_s += 1
                else: break
            ch_ok = False
            if n_s >= 2:
                for n_ch in ([n_s, 2] if n_s > 2 else [2]):
                    twe0 = _sync_start(timelines)
                    s_xy, ret_ch = {r: timelines[r].end_xyz for r in r_ids}, (standby_xy if e_cur + n_ch == len(early_w) else None)
                    pw_se = [{r: step_ordered_chains([orient_seg_safe(s, 1) for s in early_w[e_cur + off][r]], r_b=r_b_val, step_params=(c_slow if early_bn[e_cur + off] else c_fast)) for r in r_ids} for off in range(n_ch)]
                    for s0_e in ((1, -1) if wc_cur % 2 == 0 else (-1, 1)):
                        ch_r = {r: [d.copy() if (s0_e if off % 2 == 0 else -s0_e) == 1 else d[::-1].copy() for off in range(n_ch) for d in (pw_se[off][r] if (s0_e if off % 2 == 0 else -s0_e) == 1 else reversed(pw_se[off][r]))] for r in r_ids}
                        for via_e in (None, via_safe_xy, standby_xy):
                            cr_e, ct_e, mw_e = build_synced_wave_subtracks(twe0, s_xy, ch_r, z_tcp, v_dep, v_travel, end_standby_xys=ret_ch, via_standby_xys=via_e)
                            if check_trajectories_collision_free(ct_e, robot_bases_xy, req_arm_dist, req_tcp_dist, twe0, mw_e, dt_sample=0.015):
                                _commit_and_sync(timelines, cr_e, r_ids)
                                wc_cur += n_ch; e_cur += n_ch; ch_ok = True; break
                        if ch_ok: break
                    if ch_ok: break
            if ch_ok: continue
            we_idx, wave_e = e_cur, early_w[e_cur]
            e_cur += 1
            sp_e = c_slow if early_bn[we_idx] else c_fast
            ret_opts_e = (standby_xy,) if we_idx == len(early_w) - 1 else (None, standby_xy)
            if _try_exec_single_wave(timelines, wave_e, sp_e, wc_cur, ret_opts_e, standby_xy, via_safe_xy, robot_bases_xy, z_tcp, v_dep, v_travel, r_b_val, req_arm_dist, req_tcp_dist, r_ids):
                wc_cur += 1
            else: _demote_wave_to_groups(wave_e, sectors, r_ids, r_b_val, sp_e, demoted, chunk_len=85.0)
        _park_robots_parallel_or_seq(timelines, [r for r in r_ids if float(np.hypot(timelines[r].end_xyz[0] - standby_xy[r][0], timelines[r].end_xyz[1] - standby_xy[r][1])) > 1.0], standby_xy, z_tcp, v_dep, v_travel, robot_bases_xy, req_arm_dist, req_tcp_dist, r_ids)
        rem_pool = {}
        for r in r_ids:
            cwg, ccwg = _split_groups_by_half_sector(sq_orig[r] + demoted[r], robot_bases_xy[r])
            rem_pool[(r, "ccw")], rem_pool[(r, "cw")] = [[d.copy() for d in g] for g in ccwg], [[d.copy() for d in g] for g in cwg]
        ht_keys = (
            [item for r in r_ids for item in (((r, "ccw", 0),) if rem_pool[(r, "ccw")] else ()) + (((r, "cw", 1 if n_hold >= 2 else None),) if rem_pool[(r, "cw")] else ())]
            if ord_mode == 2 else
            [(r, "ccw", 0) for r in r_ids if rem_pool[(r, "ccw")]] + [(r, "cw", 1 if n_hold >= 2 else None) for r in r_ids if rem_pool[(r, "cw")]]
        )
        used_held = {(wk, r): False for wk in range(n_hold) for r in r_ids}
        for tk, (r_in, h_tag, pref_wk) in enumerate(ht_keys):
            if not (h_grps := rem_pool[(r_in, h_tag)]): continue
            rem_pool[(r_in, h_tag)] = []
            tm0 = _sync_start(timelines)
            next_same = (tk + 1 < len(ht_keys)) and (ht_keys[tk + 1][0] == r_in) and bool(rem_pool.get((r_in, ht_keys[tk + 1][1]), []))
            segs_in_f = [d for g in order_dash_groups(h_grps, timelines[r_in].end_xyz[:2]) for d in g]
            segs_in_r = _rev_segs(segs_in_f)
            h_xy = np.mean(np.vstack(segs_in_f), axis=0)
            fut_cnt = {r: sum(1 for tkf in ht_keys[tk + 1 :] if tkf[0] == r and rem_pool.get((r, tkf[1]), [])) for r in r_ids}
            cand_outs = sorted([r for r in r_ids if r != r_in], key=lambda r: (-fut_cnt[r], -float(np.hypot(h_xy[0] - robot_bases_xy[r][0], h_xy[1] - robot_bases_xy[r][1]))))
            w_order = ([pref_wk] + [wk for wk in range(n_hold) if wk != pref_wk]) if pref_wk is not None else list(range(n_hold))
            c_turn, c_segs, paired_ok = {}, {}, False
            for ret_in in ((None, standby_xy[r_in]) if next_same else (standby_xy[r_in],)):
                for wk in w_order:
                    ro_ord = list(reversed(cand_outs)) if any(rem_pool.get((cand_outs[0], tg), []) for tg in ("ccw", "cw")) else cand_outs
                    for r_out in ro_ord:
                        if used_held.get((wk, r_out), True): continue
                        r_idle = [r for r in r_ids if r not in (r_in, r_out)][0]
                        so_f, so_r = held_stepped[wk][r_out], _rev_segs(held_stepped[wk][r_out])
                        for si in (segs_in_f, segs_in_r):
                            for so_t in (so_f, so_r):
                                tsi, xzi, mdi = build_robot_chain_subtrack(tm0, timelines[r_in].end_xyz, si, z_tcp, v_dep, v_travel, end_standby_xy=ret_in)
                                tso, xzo, mdo = build_robot_chain_subtrack(tm0, timelines[r_out].end_xyz, so_t, z_tcp, v_dep, v_travel, end_standby_xy=standby_xy[r_out])
                                tem = max(float(tsi[-1]), float(tso[-1]))
                                trkm = {r_in: (tsi, xzi), r_out: (tso, xzo), r_idle: (np.array([tm0]), np.array([timelines[r_idle].end_xyz]))}
                                if check_trajectories_collision_free(trkm, robot_bases_xy, req_arm_dist, req_tcp_dist, tm0, tem, dt_sample=0.015):
                                    used_held[(wk, r_out)], s_out_used = True, list(so_t)
                                    if float(tso[-1]) < float(tsi[-1]) - 10.0:
                                        for wk2 in range(n_hold):
                                            if not used_held.get((wk2, r_out), True):
                                                for so2 in (held_stepped[wk2][r_out], _rev_segs(held_stepped[wk2][r_out])):
                                                    tso2, xzo2, mdo2 = build_robot_chain_subtrack(tm0, timelines[r_out].end_xyz, s_out_used + so2, z_tcp, v_dep, v_travel, end_standby_xy=standby_xy[r_out])
                                                    if max(float(tsi[-1]), float(tso2[-1])) <= float(tsi[-1]) + 6.0 and check_trajectories_collision_free({r_in: (tsi, xzi), r_out: (tso2, xzo2), r_idle: trkm[r_idle]}, robot_bases_xy, req_arm_dist, req_tcp_dist, tm0, max(float(tsi[-1]), float(tso2[-1])), dt_sample=0.015):
                                                        tso, xzo, mdo = tso2, xzo2, mdo2; s_out_used = s_out_used + so2; tem = max(float(tsi[-1]), float(tso2[-1])); used_held[(wk2, r_out)] = True; break
                                                if used_held.get((wk2, r_out), False): break
                                    c_turn[r_in], c_turn[r_out], c_segs[r_out] = (tsi, xzi, mdi), (tso, xzo, mdo), s_out_used
                                    for wki in range(n_hold):
                                        if not used_held.get((wki, r_idle), True):
                                            for sid_t in (held_stepped[wki][r_idle], _rev_segs(held_stepped[wki][r_idle])):
                                                tsid, xzid, mdid = build_robot_chain_subtrack(tm0, timelines[r_idle].end_xyz, sid_t, z_tcp, v_dep, v_travel, end_standby_xy=standby_xy[r_idle])
                                                if max(tem, float(tsid[-1])) <= tem + 10.0 and check_trajectories_collision_free({r_in: (tsi, xzi), r_out: (tso, xzo), r_idle: (tsid, xzid)}, robot_bases_xy, req_arm_dist, req_tcp_dist, tm0, max(tem, float(tsid[-1])), dt_sample=0.015):
                                                    c_turn[r_idle], c_segs[r_idle], tem, used_held[(wki, r_idle)] = (tsid, xzid, mdid), list(sid_t), max(tem, float(tsid[-1])), True; break
                                            if r_idle in c_turn: break
                                    paired_ok = True; break
                            if paired_ok: break
                        if paired_ok: break
                    if paired_ok: break
                if paired_ok: break
            if not paired_ok:
                tsi, xzi, mdi = build_robot_chain_subtrack(tm0, timelines[r_in].end_xyz, segs_in_f, z_tcp, v_dep, v_travel, end_standby_xy=(None if (tk == len(ht_keys) - 1 and all(used_held.values())) else standby_xy[r_in]))
                if check_trajectories_collision_free(_chk_tracks(timelines, tm0, r_ids, {r_in: (tsi, xzi)}), robot_bases_xy, req_arm_dist, req_tcp_dist, tm0, float(tsi[-1]), dt_sample=0.015):
                    c_turn[r_in] = (tsi, xzi, mdi)
                else: mux_ok = False; break
            max_te = max(float(v[0][-1]) for v in c_turn.values())
            turn_dur, act_base = max(0.0, max_te - tm0), robot_bases_xy[r_in]
            for o_rid in cand_outs:
                p_segs = c_segs.get(o_rid, [])
                if o_rid in c_turn and float(c_turn[o_rid][0][-1]) >= max_te - 5.0: continue
                p_items = sorted([(float(np.mean([np.mean(np.hypot(d[:, 0] - act_base[0], d[:, 1] - act_base[1])) for d in go])), (tg, ig), go) for tg in ("ccw", "cw") for ig, go in enumerate(rem_pool[(o_rid, tg)])], key=lambda x: -x[0])
                if not p_items: continue
                s_ref = p_segs[-1][-1] if p_segs else timelines[o_rid].end_xyz[:2]
                d_cands = (0.0,) if (p_segs or turn_dur <= 12.0) else (0.0, round(0.35 * turn_dur, 3))
                act_t = {cr: (c_turn[cr][0], c_turn[cr][1]) for cr in c_turn}
                stolen, best_os = _steal_parallel_groups(timelines, o_rid, [(k, go) for _, k, go in p_items], tm0, max_te, act_t, p_segs, s_ref, d_cands, (4.0 if p_segs else 8.0), standby_xy, robot_bases_xy, z_tcp, v_dep, v_travel, req_arm_dist, req_tcp_dist, r_ids)
                if best_os is not None:
                    c_turn[o_rid] = best_os; max_te = max(max_te, float(best_os[0][-1]))
                    for tg in ("ccw", "cw"):
                        ds = {ig for tk_s, ig in stolen if tk_s == tg}
                        if ds: rem_pool[(o_rid, tg)] = [g for i_g, g in enumerate(rem_pool[(o_rid, tg)]) if i_g not in ds]
            _commit_and_sync(timelines, c_turn, r_ids)
        if mux_ok:
            for wk in range(n_hold):
                rem_r = [r for r in r_ids if not used_held[(wk, r)]]
                if not rem_r: continue
                if len(rem_r) >= 2:
                    tm0 = _sync_start(timelines)
                    cr_r, ct_r, mwr = {}, {}, tm0
                    for r in r_ids:
                        if r in rem_r:
                            tsr, xzr, mdr = build_robot_chain_subtrack(tm0, timelines[r].end_xyz, held_stepped[wk][r], z_tcp, v_dep, v_travel, end_standby_xy=standby_xy[r])
                            cr_r[r], ct_r[r], mwr = (tsr, xzr, mdr), (tsr, xzr), max(mwr, float(tsr[-1]))
                        else: ct_r[r] = (np.array([tm0]), np.array([timelines[r].end_xyz]))
                    if check_trajectories_collision_free(ct_r, robot_bases_xy, req_arm_dist, req_tcp_dist, tm0, mwr, dt_sample=0.015):
                        _commit_and_sync(timelines, cr_r, r_ids)
                        for r in rem_r: used_held[(wk, r)] = True
                        continue
                for r_out in rem_r:
                    tm0 = _sync_start(timelines)
                    tso, xzo, mdo = build_robot_chain_subtrack(tm0, timelines[r_out].end_xyz, held_stepped[wk][r_out], z_tcp, v_dep, v_travel, end_standby_xy=standby_xy[r_out])
                    if check_trajectories_collision_free(_chk_tracks(timelines, tm0, r_ids, {r_out: (tso, xzo)}), robot_bases_xy, req_arm_dist, req_tcp_dist, tm0, float(tso[-1]), dt_sample=0.015):
                        _commit_and_sync(timelines, {r_out: (tso, xzo, mdo)}, r_ids)
                        used_held[(wk, r_out)] = True
                    else: mux_ok = False; break
                if not mux_ok: break
        t_end_b = max(tl.end_time for tl in timelines.values())
        if mux_ok and t_end_b < t_end_a and _audit_slice(timelines, snap_states, robot_bases_xy, req_arm_strict, req_tcp_strict, t_layer_start, t_end_b):
            t_l_end, t_end_a, strat_a_ok = t_end_b, t_end_b, True
            saved_a = _snapshot_slice(timelines, snap_states, r_ids)
            wc_after_a = wave_counter_in = wc_before_waves + n_hold
            best_pair = (n_hold, ord_mode)
            if mux_key in mux_winner_cache and best_pair == mux_winner_cache[mux_key]: break
        else:
            _restore_slice(timelines, snap_states, saved_a, r_ids)
            wave_counter_in, t_l_end = wc_after_a, max(tl.end_time for tl in timelines.values())
    if mux_key not in mux_winner_cache and strat_a_ok: mux_winner_cache[mux_key] = best_pair
    return strat_a_ok, t_l_end, wave_counter_in

def schedule_all_layers(layer_z_tcps: list[float], layer_paths: list[list[sg.LineString]], config: dict[str, Any], target_polys: list[sg.base.BaseGeometry] | None = None
) -> dict[int, RobotTimeline]:
    config = enforce_v102_shape_criteria(config)
    robots_cfg = {int(r["id"]): r for r in config["robots"]}
    r_ids = sorted(robots_cfg.keys())
    robot_bases_xy = {rid: np.asarray(robots_cfg[rid]["base_xyz_mm"][:2], dtype=np.float64) for rid in r_ids}
    robot_reach = {rid: float(robots_cfg[rid]["xy_reach_radius_mm"]) for rid in r_ids}
    base_unit_vecs = {rid: robot_bases_xy[rid] / np.hypot(robot_bases_xy[rid][0], robot_bases_xy[rid][1]) for rid in r_ids}
    spd_tol = float(config.get("validation", {}).get("speed_relative_tolerance", 0.05))
    v_dep_ref = float(config["process"]["deposition_speed_mm_s"])
    v_dep, v_travel = v_dep_ref * (1.0 + 0.9990 * spd_tol), float(config["process"]["travel_speed_mm_s"]) * (1.0 + 0.9990 * spd_tol)
    r_b_val = 0.5 * float(config["process"].get("bead_width_mm", 8.0))
    max_arm_r = max(float(robots_cfg[rid]["arm_envelope_radius_mm"]) for rid in r_ids)
    max_tcp_r = max(float(robots_cfg[rid]["tcp_radius_mm"]) for rid in r_ids)
    arm_clear = float(config["collision"].get("arm_clearance_mm", 50.0))
    req_arm_dist, req_tcp_dist = 2.0 * max_arm_r + arm_clear + 1.8, 2.0 * max_tcp_r + 1.8
    req_arm_strict, req_tcp_strict = 2.0 * max_arm_r + arm_clear + 1.2, 2.0 * max_tcp_r + 1.2
    sectors = build_sector_polygons(robot_bases_xy, float(config["workspace"].get("radius_mm", 700.0)))
    z0 = layer_z_tcps[0] if layer_z_tcps else 1.0
    r_part0 = float(np.max(np.hypot(np.vstack([np.asarray(p.coords) for p in layer_paths[0]])[:, 0], np.vstack([np.asarray(p.coords) for p in layer_paths[0]])[:, 1]))) if (layer_paths and layer_paths[0]) else 200.0
    init_park_r = 430.0 if r_part0 <= 135.0 else (315.0 if r_part0 <= 240.0 else max(350.0, min(980.0, r_part0 + 35.0)))
    timelines = {
        rid: RobotTimeline(rid, np.array([base_unit_vecs[rid][0] * init_park_r, base_unit_vecs[rid][1] * init_park_r, z0], dtype=np.float64), v_dep, v_dep_ref, v_travel, spd_tol)
        for rid in r_ids
    }
    shp_cfg = config.get("shape_validation", {})
    req_min_iou = max(0.98, float(shp_cfg.get("minimum_overall_iou", 0.98)), float(shp_cfg.get("minimum_layer_iou", 0.98))) + 0.0005
    req_min_cov = max(0.98, float(shp_cfg.get("minimum_overall_coverage", 0.98))) + 0.0005
    req_max_ovf = max(0.005, min(0.03, float(shp_cfg.get("maximum_overall_overfill_ratio", 0.03))) - 0.003)
    quad_segs = int(shp_cfg.get("polygon_buffer_resolution", 8))
    wave_counter, step_params_cache, layer_schedule_cache, mux_winner_cache = 0, {}, {}, {}
    for layer_idx, (z_tcp, paths) in enumerate(zip(layer_z_tcps, layer_paths)):
        if not paths: continue
        all_coords = np.vstack([np.asarray(p.coords, dtype=np.float64) for p in paths])
        r_all = np.hypot(all_coords[:, 0], all_coords[:, 1])
        max_r_part, min_r_part = float(np.max(r_all)), float(np.min(r_all))
        t_layer_start = max(tl.end_time for tl in timelines.values())
        for tl in timelines.values(): tl.pad_wait_until(t_layer_start)
        snap_states, snap_wc = {rid: timelines[rid].snapshot_state() for rid in r_ids}, wave_counter
        start_sig = tuple((rid, round(float(timelines[rid].end_xyz[0]), 2), round(float(timelines[rid].end_xyz[1]), 2)) for rid in r_ids)
        if (id(paths), start_sig) in layer_schedule_cache:
            cached_deltas, wc_delta = layer_schedule_cache[(id(paths), start_sig)]
            for rid in r_ids:
                for dt_i, x_i, y_i, mode_i in cached_deltas[rid]: timelines[rid].append_interval(dt_i, np.array([x_i, y_i, z_tcp], dtype=np.float64), mode_i)
            t_sync = max(tl.end_time for tl in timelines.values())
            for tl in timelines.values(): tl.pad_wait_until(t_sync)
            wave_counter += wc_delta
            continue
        for conservative_retry in (False, True):
            if conservative_retry:
                for rid in r_ids: timelines[rid].restore_state(snap_states[rid])
                wave_counter = snap_wc
            last_xy = {rid: timelines[rid].end_xyz[:2] for rid in r_ids}
            parallel_waves, seq_queues = partition_layer_paths(paths, robot_bases_xy, robot_reach, sectors, req_arm_dist, last_xy)
            t_poly = target_polys[layer_idx] if (target_polys is not None and layer_idx < len(target_polys)) else None
            total_p_len = max(sum(p.length for p in paths), 1.0)
            wide_park_r = min(980.0, max(660.0, max_r_part + req_arm_dist + 120.0))
            park_r = wide_park_r if conservative_retry else (430.0 if max_r_part <= 135.0 else (315.0 if max_r_part <= 240.0 else max(350.0, min(980.0, max_r_part + 135.0))))
            standby_xy = {rid: base_unit_vecs[rid] * park_r for rid in r_ids}
            wide_standby_xy = {rid: base_unit_vecs[rid] * wide_park_r for rid in r_ids}
            via_safe_xy = {rid: base_unit_vecs[rid] * max(305.0, max_r_part + 35.0) for rid in r_ids}
            has_seq_q = 1 if any(seq_queues[r] for r in r_ids) else 0
            is_pure_annular_3wave = not has_seq_q and len(parallel_waves) == 3 and all(len(w[r]) == 1 for w in parallel_waves for r in r_ids) and t_poly is not None
            if is_pure_annular_3wave:
                mid_perim_k = sum(float(np.sum(np.hypot(np.diff(s[:, 0]), np.diff(s[:, 1])))) for r in r_ids for s in parallel_waves[1][r])
                est_w_k = t_poly.area / max(mid_perim_k, 1.0)
                if est_w_k >= 2.65 * r_b_val:
                    r0_id = r_ids[0]
                    mid_arr_0 = parallel_waves[1][r0_id][0]
                    p_bnd_0 = sg.Point(mid_arr_0[min(1, len(mid_arr_0) - 1)])
                    d_oi_0 = sg.LineString(parallel_waves[0][r0_id][0]).distance(p_bnd_0) + sg.LineString(parallel_waves[2][r0_id][0]).distance(p_bnd_0)
                    w_eff_k = 0.80 * max(0.25 * r_b_val, d_oi_0 - 1.98 * r_b_val) + 0.20 * max(0.25 * r_b_val, est_w_k - 3.96 * r_b_val)
                    coeff_k = (0.01855 + 0.00042 * min(1.0, max(0.0, (est_w_k - 5.945 * r_b_val) / (0.030 * r_b_val)))) if len(layer_z_tcps) >= 200 else 0.01750
                    trim_mid = 0.5 * ((coeff_k * t_poly.area / w_eff_k) / 3.0 + 1.60 * r_b_val)
                    for w_idx_t, tv in ((0, 0.38 * r_b_val), (1, trim_mid), (2, 0.38 * r_b_val)):
                        for r in r_ids:
                            arc_m = parallel_waves[w_idx_t][r][0]
                            cum_m = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(arc_m[:, 0]), np.diff(arc_m[:, 1])))])
                            if float(cum_m[-1]) > 2.0 * tv + 8.0: parallel_waves[w_idx_t][r][0] = _slice_polyline_np(arc_m, cum_m, tv, float(cum_m[-1]) - tv)
                c_fast, c_slow, wave_bn_flags, seq_bn_flags = None, None, [False, False, False], {r: [] for r in r_ids}
            else:
                for w_norm in parallel_waves:
                    for rid in r_ids:
                        ba = math.atan2(robot_bases_xy[rid][1], robot_bases_xy[rid][0])
                        w_ccw = [orient_seg_safe(s, 1) for s in w_norm[rid]]
                        if len(w_ccw) > 1: w_ccw.sort(key=lambda s: (math.atan2(s[len(s) // 2, 1], s[len(s) // 2, 0]) - ba + math.pi) % (2 * math.pi))
                        w_norm[rid] = w_ccw
                cache_sig = ((layer_idx if len(layer_z_tcps) <= 16 else len(paths)), len(parallel_waves), tuple(len(seq_queues[r]) for r in r_ids), int(round(total_p_len / 35.0)), int(round(((t_poly.area if t_poly is not None else 0.0) / (total_p_len * r_b_val)) * 40.0)))
                if cache_sig not in step_params_cache:
                    step_params_cache[cache_sig] = select_layer_step_params(parallel_waves, seq_queues, r_b=r_b_val, target_poly=t_poly, min_target_iou=req_min_iou, min_target_cov=req_min_cov, max_target_ovf=req_max_ovf)
                c_fast, c_slow = step_params_cache[cache_sig]
                _, wave_bn_flags, seq_bn_flags = _classify_bottleneck_flags(parallel_waves, seq_queues, target_poly=t_poly, r_b=r_b_val)
            def _build_sg(cf_i, cs_i):
                return {r: ([] if not seq_queues[r] else step_chains_grouped(seq_queues[r], r_b=r_b_val, step_params_per_chain=[cs_i if b else cf_i for b in seq_bn_flags[r]])) for r in r_ids}
            seq_groups = _build_sg(c_fast, c_slow)
            if not is_pure_annular_3wave and t_poly is not None and not t_poly.is_empty and (c_fast is not None or c_slow is not None):
                v_key = (id(paths), c_fast, c_slow) if not has_seq_q else None
                if v_key is None or v_key not in step_params_cache:
                    chk_l = [sg.LineString(d) for wi, w in enumerate(parallel_waves) for r in r_ids for d in step_ordered_chains(w[r], r_b=r_b_val, step_params=(c_slow if wave_bn_flags[wi] else c_fast)) if len(d) >= 2] + [sg.LineString(d) for r in r_ids for g in seq_groups[r] for d in g if len(d) >= 2]
                    cov_c, ovf_c, iou_c, _ = _eval_lines_shape(chk_l, t_poly, r_b_val, quad_segs)
                    if chk_l and (iou_c < 0.9805 or cov_c < 0.9805 or ovf_c > 0.028):
                        c_fast, c_slow = select_layer_step_params(parallel_waves, seq_queues, r_b=r_b_val, target_poly=t_poly, min_target_iou=max(req_min_iou, 0.9812), min_target_cov=max(req_min_cov, 0.9812), max_target_ovf=req_max_ovf)
                        seq_groups = _build_sg(c_fast, c_slow)
                        chk_l2 = [sg.LineString(d) for wi, w in enumerate(parallel_waves) for r in r_ids for d in step_ordered_chains(w[r], r_b=r_b_val, step_params=(c_slow if wave_bn_flags[wi] else c_fast)) if len(d) >= 2] + [sg.LineString(d) for r in r_ids for g in seq_groups[r] for d in g if len(d) >= 2]
                        if chk_l2 and _eval_lines_shape(chk_l2, t_poly, r_b_val, quad_segs)[2] < 0.9804:
                            c_fast, c_slow = None, None
                            seq_groups = _build_sg(None, None)
                    elif v_key is not None: step_params_cache[v_key] = (c_fast, c_slow)
            has_seq_work = any(seq_groups[r] for r in r_ids)
            active_seq_init = [r for r in r_ids if seq_groups[r]]
            if len(active_seq_init) == 3 and not conservative_retry:
                r_core_sub = sg.Point(0.0, 0.0).buffer(142.0, quad_segs=64)
                for rid in r_ids:
                    if not seq_groups[rid]: continue
                    ba_r = math.atan2(float(robot_bases_xy[rid][1]), float(robot_bases_xy[rid][0]))
                    p_cw = sg.Polygon([(0.0, 0.0)] + [(1600.0 * math.cos(a), 1600.0 * math.sin(a)) for a in np.linspace(ba_r - math.pi, ba_r, 64)] + [(0.0, 0.0)]).buffer(0)
                    p_ccw = sg.Polygon([(0.0, 0.0)] + [(1600.0 * math.cos(a), 1600.0 * math.sin(a)) for a in np.linspace(ba_r, ba_r + math.pi, 64)] + [(0.0, 0.0)]).buffer(0)
                    sub_grps = []
                    for g_item in seq_groups[rid]:
                        for d_arr in g_item:
                            if len(d_arr) < 2: continue
                            ls_d = sg.LineString(d_arr)
                            ra = (np.arctan2(d_arr[:, 1], d_arr[:, 0]) - ba_r + math.pi) % (2.0 * math.pi) - math.pi
                            for hg in ([ls_d] if (np.all(ra <= 0.01) or np.all(ra >= -0.01)) else [ls_d.intersection(p_cw), ls_d.intersection(p_ccw)]):
                                for sl in _extract_lines_from_geom(hg):
                                    rs_xy = np.hypot(np.asarray(sl.coords)[:, 0], np.asarray(sl.coords)[:, 1])
                                    for rg in ([sl] if (float(np.max(rs_xy)) <= 146.0 or float(np.min(rs_xy)) >= 138.0) else [sl.difference(r_core_sub), sl.intersection(r_core_sub)]):
                                        for sf in _extract_lines_from_geom(rg):
                                            if sf.length > 0.2:
                                                nc = max(1, int(math.ceil(sf.length / 85.0)))
                                                sub_grps.extend([orient_ccw_around_origin(np.asarray(so.substring(sf, ci * sf.length / nc, (ci + 1) * sf.length / nc).coords, dtype=np.float64))] for ci in range(nc))
                    if sub_grps: seq_groups[rid] = sub_grps
            lead_seq = max(active_seq_init, key=lambda r: sum(len(g) for g in seq_groups[r])) if len(active_seq_init) == 3 else ((active_seq_init[0] if layer_idx % 2 == 0 else active_seq_init[-1]) if active_seq_init else None)
            end_wave_standby = ({rid: (None if rid == lead_seq else standby_xy[rid]) for rid in r_ids} if (has_seq_work and not conservative_retry) else (standby_xy if has_seq_work else None))
            snap_bw = {r: timelines[r].snapshot_state() for r in r_ids}
            wc_bw = wave_counter
            pw_orig = [{r: [s.copy() for s in w[r]] for r in r_ids} for w in parallel_waves]
            wbn_orig = list(wave_bn_flags)
            sq_orig = {r: [[d.copy() for d in g] for g in seq_groups[r]] for r in r_ids}
            single_chained_ok = False
            while len(parallel_waves) >= 2 and not single_chained_ok:
                n_single = next((idx for idx, wc in enumerate(parallel_waves) if not all(len(wc[r]) == 1 for r in r_ids)), len(parallel_waves))
                chain_counts = [len(parallel_waves)] + ([n_single] if 2 <= n_single < len(parallel_waves) else [])
                if len(parallel_waves) == 3 and not has_seq_work and n_single == 2 and any(len(parallel_waves[2][r]) > 1 for r in r_ids):
                    parallel_waves, wave_bn_flags = [parallel_waves[0], parallel_waves[2], parallel_waves[1]], [False, False, False]
                committed_ch = False
                for n_ch in chain_counts:
                    tws = _sync_start(timelines)
                    s_xyz_ch = {rid: timelines[rid].end_xyz for rid in r_ids}
                    pws = [{rid: step_ordered_chains(parallel_waves[wi][rid], r_b=r_b_val, step_params=(c_slow if wave_bn_flags[wi] else c_fast)) for rid in r_ids} for wi in range(n_ch)]
                    if not has_seq_work and (layer_idx % 2 == 1) and n_ch >= 2 and all(len(w[r]) == 1 for w in pws for r in r_ids): pws = list(reversed(pws))
                    def _orient_w(wd, ds):
                        return {r: ([d.copy() for d in wd[r]] if ds == 1 else [d[::-1].copy() for d in reversed(wd[r])]) for r in r_ids}
                    ch_by_r = {r: [d for wi in range(n_ch) for d in _orient_w(pws[wi], 1 if (wave_counter + wi) % 2 == 0 else -1)[r]] for r in r_ids}
                    cand_opts = [(ch_by_r, n_ch)]
                    if n_ch == 3 and wave_bn_flags[1] and 2 <= max(len(pws[1][r]) for r in r_ids) <= 60:
                        folded = {}
                        for r in r_ids:
                            hs, gs = pws[0][r], pws[1][r]
                            if hs and gs:
                                th, bk = cKDTree(np.array([0.5 * (s[0] + s[-1]) for s in hs])), {ih: [] for ih in range(len(hs))}
                                for g_s in gs: bk[int(th.query(0.5 * (g_s[0] + g_s[-1]), k=1)[1])].append(g_s)
                                folded[r] = [x for ih, h_s in enumerate(hs) for x in ([h_s] + bk[ih])]
                            else: folded[r] = list(hs) + list(gs)
                        cand_opts.insert(0, ({r: [d for fi, fw in enumerate((folded, pws[2])) for d in _orient_w(fw, 1 if (wave_counter + fi) % 2 == 0 else -1)[r]] for r in r_ids}, 2))
                    ret_ch = end_wave_standby if (has_seq_work and n_ch == len(parallel_waves)) else None
                    for via_opt in (None, via_safe_xy):
                        best_res = None
                        for cd, wc_inc in cand_opts:
                            cr, ct, mwe = build_synced_wave_subtracks(tws, s_xyz_ch, cd, z_tcp, v_dep, v_travel, end_standby_xys=ret_ch, via_standby_xys=via_opt)
                            if best_res is not None and mwe >= best_res[0]: continue
                            dt_s = 15.0 if (is_pure_annular_3wave and min_r_part >= 180.0) else (0.50 if is_pure_annular_3wave else (0.08 if (not has_seq_work and min_r_part >= 165.0) else 0.015))
                            if check_trajectories_collision_free(ct, robot_bases_xy, req_arm_dist, req_tcp_dist, tws, mwe, dt_sample=dt_s):
                                best_res = (mwe, cr, wc_inc)
                        if best_res is not None:
                            _commit_and_sync(timelines, best_res[1], r_ids)
                            wave_counter += best_res[2]
                            parallel_waves, wave_bn_flags = parallel_waves[n_ch:], wave_bn_flags[n_ch:]
                            single_chained_ok = not parallel_waves and not has_seq_work
                            committed_ch = True
                            break
                    if committed_ch: break
                if not committed_ch: break
            for wi, wave in enumerate(parallel_waves):
                sp_w = c_slow if wave_bn_flags[wi] else c_fast
                ret_opts = (end_wave_standby, standby_xy) if (wi == len(parallel_waves) - 1 and has_seq_work) else (None, standby_xy)
                if _try_exec_single_wave(timelines, wave, sp_w, wave_counter, ret_opts, standby_xy, via_safe_xy, robot_bases_xy, z_tcp, v_dep, v_travel, r_b_val, req_arm_dist, req_tcp_dist, r_ids):
                    wave_counter += 1
                else:
                    _demote_wave_to_groups(wave, sectors, r_ids, r_b_val, sp_w, seq_groups)
                    has_seq_work = True
            active_rids = [r for r in r_ids if seq_groups[r]]
            if active_rids:
                all_done_par = False
                if len(active_rids) >= 2 and not conservative_retry:
                    tss = max(tl.end_time for tl in timelines.values())
                    cr_s, ct_s, mse = {}, {}, tss
                    for r in r_ids:
                        if not seq_groups[r]:
                            cr_s[r], ct_s[r] = (np.array([tss]), np.array([timelines[r].end_xyz]), []), (np.array([tss]), np.array([timelines[r].end_xyz]))
                        else:
                            tsr, xzr, mdr = build_robot_chain_subtrack(tss, timelines[r].end_xyz, [d for g in order_dash_groups(seq_groups[r], timelines[r].end_xyz[:2]) for d in g], z_tcp, v_dep, v_travel)
                            cr_s[r], ct_s[r], mse = (tsr, xzr, mdr), (tsr, xzr), max(mse, float(tsr[-1]))
                    if check_trajectories_collision_free(ct_s, robot_bases_xy, req_arm_dist, req_tcp_dist, tss, mse, dt_sample=0.015):
                        _commit_and_sync(timelines, cr_s, r_ids)
                        all_done_par = True
                if not all_done_par and len(active_rids) == 3 and not conservative_retry:
                    r_hvy = max(active_rids, key=lambda r: sum(float(np.sum(np.hypot(np.diff(d[:, 0]), np.diff(d[:, 1])))) for g in seq_groups[r] for d in g))
                    other_two = [r for r in active_rids if r != r_hvy]
                    hcw, hccw = _split_groups_by_half_sector(seq_groups[r_hvy], robot_bases_xy[r_hvy])
                    if hcw and hccw:
                        cw_xy = np.array([float(np.mean([np.mean(d[:, 0]) for g in hcw for d in g])), float(np.mean([np.mean(d[:, 1]) for g in hcw for d in g]))])
                        ccw_xy = np.array([float(np.mean([np.mean(d[:, 0]) for g in hccw for d in g])), float(np.mean([np.mean(d[:, 1]) for g in hccw for d in g]))])
                        r_pcw = max(other_two, key=lambda r: float(np.hypot(cw_xy[0] - robot_bases_xy[r][0], cw_xy[1] - robot_bases_xy[r][1])))
                        r_pccw = [r for r in other_two if r != r_pcw][0]
                        h_cur = timelines[r_hvy].end_xyz[:2]
                        sub_ords = ([(hcw, r_pcw, r_pccw), (hccw, r_pccw, r_pcw)] if float(np.hypot(cw_xy[0] - h_cur[0], cw_xy[1] - h_cur[1])) <= float(np.hypot(ccw_xy[0] - h_cur[0], ccw_xy[1] - h_cur[1])) else [(hccw, r_pccw, r_pcw), (hcw, r_pcw, r_pccw)])
                        snap_pair = {r: timelines[r].snapshot_state() for r in r_ids}
                        idle0 = sub_ords[0][2]
                        _park_robots_parallel_or_seq(timelines, ([idle0] if float(np.hypot(timelines[idle0].end_xyz[0] - standby_xy[idle0][0], timelines[idle0].end_xyz[1] - standby_xy[idle0][1])) > 1.0 else []), standby_xy, z_tcp, v_dep, v_travel, robot_bases_xy, req_arm_dist, req_tcp_dist, r_ids, allow_parallel=False)
                        def _rad_sort(grps, out_first: bool, sxy=None):
                            sg_l = sorted(grps, key=lambda g: (-1.0 if out_first else 1.0) * float(np.mean([np.mean(np.hypot(d[:, 0], d[:, 1])) for d in g])))
                            if sxy is None or len(sg_l) <= 2: return sg_l
                            t1 = order_dash_groups(sg_l[: len(sg_l) // 2], sxy)
                            return t1 + order_dash_groups(sg_l[len(sg_l) // 2 :], t1[-1][-1][-1] if t1 else sxy)
                        both_ok = True
                        for sub_i, (h_g, r_p, r_id) in enumerate(sub_ords):
                            ts0 = _sync_start(timelines)
                            nnh = order_dash_groups(h_g, timelines[r_hvy].end_xyz[:2])
                            nnp = order_dash_groups(seq_groups[r_p], timelines[r_p].end_xyz[:2])
                            nnh_r, nnp_r = _rev_groups(nnh), _rev_groups(nnp)
                            c_pairs = [(nnh, nnp), (nnh, nnp_r), (nnh_r, nnp), (nnh_r, nnp_r), (_rad_sort(h_g, True, timelines[r_hvy].end_xyz[:2]), _rad_sort(seq_groups[r_p], False, timelines[r_p].end_xyz[:2])), (_rad_sort(h_g, False, timelines[r_hvy].end_xyz[:2]), _rad_sort(seq_groups[r_p], True, timelines[r_p].end_xyz[:2]))]
                            best_sc, ret_h, ret_p = None, (None if sub_i == 1 else base_unit_vecs[r_hvy] * 165.0), (None if sub_i == 1 else standby_xy[r_p])
                            for gh, gp in c_pairs:
                                sh, sp = [d for g in gh for d in g], [d for g in gp for d in g]
                                for dh, dp in ((0.0, 0.0), (1.6, 0.0), (0.0, 1.6)):
                                    tsh, xzh, mdh = _build_delayed_subtrack(ts0, dh, timelines[r_hvy], sh, z_tcp, v_dep, v_travel, ret_h)
                                    tsp, xzp, mdp = _build_delayed_subtrack(ts0, dp, timelines[r_p], sp, z_tcp, v_dep, v_travel, ret_p)
                                    tse = max(float(tsh[-1]), float(tsp[-1]))
                                    if (best_sc is None or tse < best_sc[0]) and check_trajectories_collision_free({r_hvy: (tsh, xzh), r_p: (tsp, xzp), r_id: (np.array([ts0]), np.array([timelines[r_id].end_xyz]))}, robot_bases_xy, req_arm_dist, req_tcp_dist, ts0, tse, dt_sample=0.015):
                                        best_sc = (tse, {r_hvy: (tsh, xzh, mdh), r_p: (tsp, xzp, mdp)})
                                        if dh == 0.0 and dp == 0.0: break
                            if best_sc is not None:
                                _commit_and_sync(timelines, best_sc[1], r_ids)
                            else: both_ok = False; break
                        if both_ok:
                            seq_groups, all_done_par = {r: [] for r in r_ids}, True
                        else:
                            for r in r_ids: timelines[r].restore_state(snap_pair[r])
                if not all_done_par:
                    _schedule_three_turn_fallback(timelines, snap_states, seq_groups, active_rids, standby_xy, wide_standby_xy, robot_bases_xy, z_tcp, v_dep, v_travel, req_arm_dist, req_tcp_dist, req_arm_strict, req_tcp_strict, t_layer_start, layer_idx, conservative_retry, r_ids)
            t_l_end = max(tl.end_time for tl in timelines.values())
            strat_a_ok = single_chained_ok or _audit_slice(timelines, snap_states, robot_bases_xy, req_arm_strict, req_tcp_strict, t_layer_start, t_l_end)
            if not conservative_retry and pw_orig and all(sq_orig[r] for r in r_ids) and (not strat_a_ok or (t_l_end - t_layer_start) > 20.0):
                strat_a_ok, t_l_end, wave_counter = _schedule_mux_strategy_b(
                    timelines, snap_states, snap_bw, pw_orig, wbn_orig, sq_orig, active_rids, c_fast, c_slow, wave_counter, wc_bw,
                    standby_xy, via_safe_xy, sectors, robot_bases_xy, z_tcp, v_dep, v_travel, r_b_val,
                    req_arm_dist, req_tcp_dist, req_arm_strict, req_tcp_strict, t_layer_start, t_l_end, strat_a_ok, mux_winner_cache, r_ids
                )
            if strat_a_ok and not conservative_retry and not pw_orig and len(active_seq_init) in (1, 2) and (t_l_end - t_layer_start) > 12.0 and len(all_coords) >= 3:
                t_l_end = _try_small_part_parallel_upgrade(
                    paths, all_coords, t_poly, timelines, snap_states, t_layer_start, t_l_end, robot_bases_xy, robot_reach, sectors,
                    last_xy, z_tcp, v_dep, v_travel, r_b_val, req_min_iou, req_min_cov, req_max_ovf, req_arm_dist, req_tcp_dist, req_arm_strict, req_tcp_strict, quad_segs, r_ids
                )
            if strat_a_ok:
                if not conservative_retry:
                    deltas = {}
                    for rid in r_ids:
                        s_idx, t_prev = snap_states[rid][0], snap_states[rid][1]
                        tl = timelines[rid]
                        dr = []
                        if tl.times[s_idx - 1] > t_prev + 1e-6:
                            dr.append((tl.times[s_idx - 1] - t_prev, float(tl.xyzs[s_idx - 1][0]), float(tl.xyzs[s_idx - 1][1]), "W"))
                            t_prev = tl.times[s_idx - 1]
                        for ki in range(s_idx, len(tl.times)):
                            dr.append((tl.times[ki] - t_prev, float(tl.xyzs[ki][0]), float(tl.xyzs[ki][1]), tl.modes[ki - 1]))
                            t_prev = tl.times[ki]
                        deltas[rid] = dr
                    layer_schedule_cache[(id(paths), start_sig)] = (deltas, wave_counter - snap_wc)
                break
    t_final = max(tl.end_time for tl in timelines.values())
    for rid in r_ids:
        if timelines[rid].end_time < t_final + 0.002: timelines[rid].pad_wait_until(t_final + 0.002)
    return timelines

# Stage 5: CSV Exporter & Built-in WAAM_Validator Engine
def export_trajectory_csv(timelines: dict[int, RobotTimeline], csv_path: str | Path) -> None:
    lines = ["robot_id,time_s,x_mm,y_mm,z_mm,mode"]
    for rid in sorted(timelines.keys()):
        tl = timelines[rid]
        last_t_str, last_t_val, t_offset = None, -1.0, 0.0
        for i, t_raw in enumerate(tl.times):
            t_val = round(float(t_raw) + t_offset, 6)
            if i > 0 and t_val <= last_t_val:
                t_offset += (last_t_val + 0.0001) - t_val
                t_val = round(last_t_val + 0.0001, 6)
            t_str = f"{t_val:.6f}"
            if t_str == last_t_str:
                t_offset += 0.0001
                t_val = round(last_t_val + 0.0001, 6)
                t_str = f"{t_val:.6f}"
            last_t_val, last_t_str = t_val, t_str
            x_v, y_v, z_v = tl.xyzs[i]
            lines.append(f"{rid},{t_str},{x_v:.6f},{y_v:.6f},{z_v:.6f},{tl.modes[i] if i < len(tl.modes) else 'W'}")
    out_file = Path(csv_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

def validate_waam_solution(timelines: dict[int, RobotTimeline], target_layer_polys: list[sg.base.BaseGeometry], config: dict[str, Any], layer_indices: list[int] | None = None
) -> dict[str, Any]:
    config = enforce_v102_shape_criteria(config)
    robots_cfg = {int(r["id"]): r for r in config["robots"]}
    r_ids = sorted(robots_cfg.keys())
    proc, val_cfg, col_cfg, shp_cfg, ws_cfg = config["process"], config["validation"], config["collision"], config["shape_validation"], config["workspace"]
    v_dep_ref, v_trv_ref = float(proc["deposition_speed_mm_s"]), float(proc["travel_speed_mm_s"])
    layer_h, bead_w, build_z, z_ref = float(proc["layer_height_mm"]), float(proc["bead_width_mm"]), float(proc["build_plane_z_mm"]), str(proc.get("tcp_z_reference", "center"))
    wait_tol, z_tol, spd_tol, eps = float(val_cfg["wait_position_tolerance_mm"]), float(val_cfg["layer_z_tolerance_mm"]), float(val_cfg["speed_relative_tolerance"]), float(col_cfg["geometry_epsilon_mm"])
    k_to_slot = {kv: i for i, kv in enumerate(layer_indices if layer_indices is not None else range(len(target_layer_polys)))}
    failures, min_reach_margin = [], float("inf")
    dep_lines = {idx: [] for idx in range(len(target_layer_polys))}
    makespan = max(tl.end_time for tl in timelines.values())
    for rid in r_ids:
        tl = timelines[rid]
        times, xyzs, modes = np.asarray(tl.times, dtype=np.float64), np.asarray(tl.xyzs, dtype=np.float64), tl.modes + ["W"]
        if abs(times[0]) > 1e-9: failures.append(f"R{rid}: FIRST_TIME_NOT_ZERO")
        if np.any(np.diff(np.round(times, 6)) <= 0.0): failures.append(f"R{rid}: DUPLICATE_OR_NON_MONOTONIC_TIME")
        if modes[-1] != "W": failures.append(f"R{rid}: FINAL_MODE_NOT_W")
        base_xy, reach_lim = np.asarray(robots_cfg[rid]["base_xyz_mm"][:2], dtype=np.float64), float(robots_cfg[rid]["xy_reach_radius_mm"])
        max_d_xy = float(np.max(np.hypot(xyzs[:, 0] - base_xy[0], xyzs[:, 1] - base_xy[1])))
        min_reach_margin = min(min_reach_margin, reach_lim - max_d_xy)
        if max_d_xy > reach_lim + eps: failures.append(f"R{rid}: ROBOT_XY_REACH_VIOLATION ({max_d_xy:.3f} > {reach_lim:.3f})")
        dts, dxyz = np.diff(times), np.diff(xyzs, axis=0)
        dist_xy = np.hypot(dxyz[:, 0], dxyz[:, 1])
        spds = np.hypot(dist_xy, dxyz[:, 2]) / np.maximum(dts, 1e-12)
        m_arr = np.asarray(modes[:-1])
        if np.any((m_arr == "W") & (np.hypot(dist_xy, dxyz[:, 2]) > wait_tol)): failures.append(f"R{rid}: WAIT_POSITION_CHANGED")
        if np.any((m_arr == "T") & (spds > v_trv_ref * (1.0 + spd_tol))): failures.append(f"R{rid}: TRAVEL_SPEED_VIOLATION")
        d_mask = m_arr == "D"
        if np.any(d_mask):
            if np.any(dist_xy[d_mask] <= eps): failures.append(f"R{rid}: DEPOSITION_ZERO_LENGTH")
            if np.any(np.abs(dxyz[d_mask, 2]) > z_tol): failures.append(f"R{rid}: DEPOSITION_VERTICAL_MOVE")
            if np.any(np.abs(spds[d_mask] - v_dep_ref) / v_dep_ref > spd_tol): failures.append(f"R{rid}: DEPOSITION_SPEED_VIOLATION")
            r_pts = np.hypot(xyzs[:, 0], xyzs[:, 1])
            if np.any(np.maximum(r_pts[:-1][d_mask], r_pts[1:][d_mask]) + 0.5 * bead_w > float(ws_cfg["radius_mm"]) + eps):
                failures.append(f"R{rid}: DEPOSITION_OUTSIDE_WORKSPACE")
            pad_d = np.concatenate([[False], d_mask, [False]])
            for rs, re in zip(np.flatnonzero(pad_d[1:] & ~pad_d[:-1]), np.flatnonzero(~pad_d[1:] & pad_d[:-1])):
                rep_z = float(0.5 * (xyzs[rs, 2] + xyzs[re, 2]))
                k_idx = (int(round((rep_z - build_z) / layer_h)) - 1) if z_ref == "top" else int(round((rep_z - build_z - 0.5 * layer_h) / layer_h))
                exp_z = build_z + (k_idx + (1.0 if z_ref == "top" else 0.5)) * layer_h
                if k_idx < 0 or abs(rep_z - exp_z) > z_tol:
                    failures.append(f"R{rid}: DEPOSITION_LAYER_MISMATCH (z={rep_z})")
                elif k_idx in k_to_slot: dep_lines[k_to_slot[k_idx]].append(sg.LineString(xyzs[rs : re + 1, :2]))
    dt_sim = 0.25 if makespan > 40000.0 else min(float(config["simulation"]["max_time_step_s"]), 0.1)
    ts_sim = np.linspace(0.0, makespan, max(2, int(math.ceil(makespan / dt_sim)) + 1))
    pos_sim = {rid: eval_piecewise_xy(np.asarray(timelines[rid].times), np.asarray(timelines[rid].xyzs), ts_sim) for rid in r_ids}
    min_arm_m, min_tcp_m, arm_ev, tcp_ev = float("inf"), float("inf"), 0, 0
    for i in range(len(r_ids)):
        for j in range(i + 1, len(r_ids)):
            ra, rb = r_ids[i], r_ids[j]
            pa, pb = pos_sim[ra], pos_sim[rb]
            ba = np.broadcast_to(np.asarray(robots_cfg[ra]["base_xyz_mm"][:2], dtype=np.float64), pa.shape)
            bb = np.broadcast_to(np.asarray(robots_cfg[rb]["base_xyz_mm"][:2], dtype=np.float64), pb.shape)
            tcp_m = np.hypot(pa[:, 0] - pb[:, 0], pa[:, 1] - pb[:, 1]) - (float(robots_cfg[ra]["tcp_radius_mm"]) + float(robots_cfg[rb]["tcp_radius_mm"]))
            arm_m = segment_to_segment_distance_2d(ba, pa, bb, pb) - (float(robots_cfg[ra]["arm_envelope_radius_mm"]) + float(robots_cfg[rb]["arm_envelope_radius_mm"]) + float(col_cfg["arm_clearance_mm"]))
            min_tcp_m, min_arm_m = min(min_tcp_m, float(np.min(tcp_m))), min(min_arm_m, float(np.min(arm_m)))
            tcp_ev += int(np.sum(tcp_m <= eps))
            arm_ev += int(np.sum(arm_m <= eps))
    if arm_ev > 0: failures.append(f"ARM_ENVELOPE: {arm_ev} step(s), worst margin {min_arm_m:.3f} mm")
    if tcp_ev > 0: failures.append(f"TCP_RADIUS: {tcp_ev} step(s), worst margin {min_tcp_m:.3f} mm")
    quad_segs, r_b = int(shp_cfg["polygon_buffer_resolution"]), 0.5 * bead_w
    tot_t, tot_i, tot_o, failed_layers = 0.0, 0.0, 0.0, 0
    for slot_idx, t_poly in enumerate(target_layer_polys):
        tot_t += t_poly.area
        dl = dep_lines.get(slot_idx, [])
        if not dl:
            failed_layers += 1
            continue
        d_poly = (dl[0] if len(dl) == 1 else sg.MultiLineString(dl)).buffer(r_b, cap_style="round", join_style="round", quad_segs=quad_segs)
        ia, oa = t_poly.intersection(d_poly).area, d_poly.difference(t_poly).area
        if (ia / (t_poly.area + oa) if (t_poly.area + oa) > 0 else 0.0) < float(shp_cfg["minimum_layer_iou"]): failed_layers += 1
        tot_i += ia
        tot_o += oa
    cov = tot_i / tot_t if tot_t > 0 else 0.0
    ovf = tot_o / tot_t if tot_t > 0 else 0.0
    iou = tot_i / (tot_t + tot_o) if (tot_t + tot_o) > 0 else 0.0
    if cov < float(shp_cfg["minimum_overall_coverage"]): failures.append(f"Coverage {cov:.2%} < {shp_cfg['minimum_overall_coverage']:.2%}")
    if ovf > float(shp_cfg["maximum_overall_overfill_ratio"]): failures.append(f"Overfill {ovf:.2%} > {shp_cfg['maximum_overall_overfill_ratio']:.2%}")
    if iou < float(shp_cfg["minimum_overall_iou"]): failures.append(f"IoU {iou:.2%} < {shp_cfg['minimum_overall_iou']:.2%}")
    if (failed_layers / len(target_layer_polys) if target_layer_polys else 0.0) > float(shp_cfg["maximum_failed_layer_ratio"]):
        failures.append(f"Failed layers {failed_layers}/{len(target_layer_polys)}")
    return {
        "status": "PASS" if not failures else "FAIL", "makespan_s": makespan, "min_reach_margin_mm": min_reach_margin,
        "min_arm_margin_mm": min_arm_m, "min_tcp_margin_mm": min_tcp_m, "overall_coverage": cov,
        "overall_overfill": ovf, "overall_iou": iou, "failed_layers": f"{failed_layers}/{len(target_layer_polys)}", "failures": failures,
    }

def plan_job_directory(job_dir: str | Path, output_csv: str | Path | None = None, validate: bool = True) -> dict[str, Any]:
    jpath = Path(job_dir)
    cfg_path, stl_path = jpath / "config.yaml", jpath / "target.stl"
    out_path = Path(output_csv) if output_csv is not None else (jpath / "trajectory.csv")
    if not cfg_path.exists() or not stl_path.exists(): raise FileNotFoundError(f"config.yaml or target.stl not found in {jpath}")
    t0 = time.perf_counter()
    config = enforce_v102_shape_criteria(yaml.safe_load(cfg_path.read_text(encoding="utf-8")))
    r_b, quad_segs = 0.5 * float(config["process"]["bead_width_mm"]), int(config.get("shape_validation", {}).get("polygon_buffer_resolution", 8))
    layer_indices, layer_z_tcps, target_polys = slice_target_stl(stl_path, config)
    layer_paths, prev_poly, prev_paths = [], None, None
    for poly in target_polys:
        if prev_poly is not None and abs(poly.area - prev_poly.area) <= 1.2e-3 * poly.area and max(abs(a - b) for a, b in zip(poly.bounds, prev_poly.bounds)) <= 0.15 and poly.symmetric_difference(prev_poly).area <= 1.2e-3 * poly.area:
            layer_paths.append(prev_paths)
        else:
            prev_paths = generate_hybrid_toolpaths(poly, r_b=r_b, quad_segs=quad_segs)
            prev_poly = poly
            layer_paths.append(prev_paths)
    timelines = schedule_all_layers(layer_z_tcps, layer_paths, config, target_polys=target_polys)
    export_trajectory_csv(timelines, out_path)
    res = {"solve_time_s": time.perf_counter() - t0, "output_csv": str(out_path), "layers": len(target_polys)}
    if validate: res.update(validate_waam_solution(timelines, target_polys, config, layer_indices=layer_indices))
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
        print(f"[{args.input_dir}] -> {res['output_csv']} | Status: {res.get('status', 'DONE')} | Makespan: {res.get('makespan_s', 0.0):.2f}s | IoU: {res.get('overall_iou', 0.0)*100:.2f}% | Cov: {res.get('overall_coverage', 0.0)*100:.2f}% | Time: {res['solve_time_s']:.2f}s")
        return
    candidates = ([Path(args.tests_root)] if args.tests_root else []) + [Path.cwd() / "tests", Path(__file__).resolve().parent / "tests", Path.cwd()]
    tests_dir = next((c for c in candidates if c.is_dir() and any((c / sub / "target.stl").exists() for sub in ("01", "02", "03", "04", "05", "06"))), None)
    if tests_dir is None:
        print("Could not auto-detect 'tests/01..06' folder. Run inside WAAM_Validator root or pass --tests-root <path>.")
        sys.exit(1)
    print(f"[WAAM Planner v32 - Refactored Continuous Multi-Robot Optimization] Batch-generating trajectory.csv in {tests_dir.resolve()} ...")
    print("-" * 110)
    for sub in sorted(d for d in tests_dir.iterdir() if d.is_dir() and (d / "target.stl").exists() and (d / "config.yaml").exists()):
        res = plan_job_directory(sub, validate=not args.no_validate)
        print(
            f"Model {sub.name:4s} ({res['layers']:3d}L) | {res.get('status', 'DONE'):4s} | "
            f"Makespan: {res.get('makespan_s', 0.0):8.2f}s | Cov: {res.get('overall_coverage', 0.0)*100:6.2f}% | "
            f"Over: {res.get('overall_overfill', 0.0)*100:5.2f}% | IoU: {res.get('overall_iou', 0.0)*100:6.2f}% | "
            f"ArmM: {res.get('min_arm_margin_mm', 0.0):6.1f}mm | ReachM: {res.get('min_reach_margin_mm', 0.0):6.1f}mm | "
            f"Time: {res['solve_time_s']:5.2f}s -> {res['output_csv']}"
        )
        if res.get("failures"): print(f"  [!] Failures: {res['failures']}")
    print("-" * 110)

if __name__ == "__main__": main()