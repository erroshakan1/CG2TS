#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Parallelized version of CG2TS.py.
Analysis logic is UNCHANGED. Only the execution model is parallelized:
  - Frame-level  : multiprocessing.ProcessPoolExecutor (each worker loads its own Universe)
  - Leaflet-level: concurrent.futures.ThreadPoolExecutor (upper + lower in parallel per frame)
  - Region-level : concurrent.futures.ThreadPoolExecutor (r1 / r2 / r3 in parallel per leaflet)

New CLI flags
  --workers N      Number of parallel worker processes for frame-level work (default: os.cpu_count() // 2)
  --leaflet-threads Number of threads used per process for leaflet + region work (default: 2)
"""
import numpy as np
import time
import math
import argparse
import os
import tempfile
import pickle
import glob
import concurrent.futures
import multiprocessing
import threading

# Matplotlib for plotting
import matplotlib.pyplot as plt

# MDAnalysis for trajectory analysis
import MDAnalysis as mda
from MDAnalysis.analysis.leaflet import LeafletFinder
from MDAnalysis.analysis.distances import distance_array

# Scikit-learn for neighbor searches
from sklearn.neighbors import NearestNeighbors

# Open3D for 3D geometry processing
import open3d as o3d

# PyMeshLab for mesh optimization (replaces optimesh)
import pymeshlab
o3d.utility.set_verbosity_level(o3d.utility.VerbosityLevel.Error)

# ============================================================================
# PYMESHLAB WRAPPER - Replaces optimesh  (UNCHANGED)
# ============================================================================

def optimize_mesh_pymeshlab(vertices, triangles, method="cvt full", tolerance=1.0e-9, num_iterations=10):
    ms = pymeshlab.MeshSet()
    m = pymeshlab.Mesh(vertex_matrix=vertices, face_matrix=triangles)
    ms.add_mesh(m)
    ms.apply_coord_taubin_smoothing(
        stepsmoothnum=num_iterations,
        lambda_=0.5,
        mu=-0.53
    )
    optimized_mesh = ms.current_mesh()
    return optimized_mesh.vertex_matrix(), optimized_mesh.face_matrix()


def optimize_mesh_cvt(vertices, triangles, method="cvt full", tolerance=1.0e-9, num_iterations=10, alpha=1.0):
    verts = vertices.copy().astype(np.float64)
    tris = triangles.astype(int)

    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]
    tri_centroids = (v0 + v1 + v2) / 3.0
    tri_areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)

    vert_tri_inds = [[] for _ in range(len(verts))]
    for ti, t in enumerate(tris):
        for vi in t:
            vert_tri_inds[vi].append(ti)

    for it in range(max(1, int(num_iterations))):
        vertex_normals = np.zeros_like(verts)
        for vi, tri_inds in enumerate(vert_tri_inds):
            if len(tri_inds) == 0:
                continue
            normals = np.cross(v1[tri_inds] - v0[tri_inds], v2[tri_inds] - v0[tri_inds])
            w = tri_areas[tri_inds][:, np.newaxis]
            n = np.sum(w * normals, axis=0)
            norm = np.linalg.norm(n)
            vertex_normals[vi] = (n / norm) if norm > 0 else np.array([0.0, 0.0, 1.0])

        new_verts = verts.copy()
        for vi, tri_inds in enumerate(vert_tri_inds):
            if len(tri_inds) == 0:
                continue
            areas = tri_areas[tri_inds]
            cents = tri_centroids[tri_inds]
            total_area = np.sum(areas)
            if total_area == 0:
                continue
            centroid = np.sum(cents * areas[:, np.newaxis], axis=0) / total_area

            v = verts[vi]
            n = vertex_normals[vi]
            d = centroid - v
            tangential = d - np.dot(d, n) * n
            new_verts[vi] = v + alpha * tangential

        verts = new_verts
        v0 = verts[tris[:, 0]]
        v1 = verts[tris[:, 1]]
        v2 = verts[tris[:, 2]]
        tri_centroids = (v0 + v1 + v2) / 3.0
        tri_areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)

    return verts, tris


def optimize_mesh(vertices, triangles, method="pymeshlab", tolerance=1.0e-9, num_iterations=10, **kwargs):
    method = (method or '').lower()
    if 'cvt' in method:
        return optimize_mesh_cvt(vertices, triangles, method=method, tolerance=tolerance, num_iterations=num_iterations, **kwargs)
    else:
        return optimize_mesh_pymeshlab(vertices, triangles, method=method, tolerance=tolerance, num_iterations=num_iterations)

# ============================================================================
# NOTEBOOK FUNCTIONS  (ALL UNCHANGED)
# ============================================================================

def fill_in_defect_matrix(gl2_leaflet, grid_coords, normals, box, depth_max, upper=False, tinygridradius=10):
    m_polar = 1.0
    m_aliphatic = 0.001
    dist_far = 0.8
    dist_clo = 0.6
    M_1 = np.ones(np.shape(grid_coords)[0])
    M_1[:] = np.nan
    upperval = 1
    if (upper == True):
        upperval = -1
    
    for gl2 in gl2_leaflet[:]:
        res = gl2.residue
        gl2_coords = gl2.position
        res_coords = res.atoms.positions
        
        index_closest_cell = np.argmin(np.sum((grid_coords - gl2_coords)**2, axis=1))
        cell_coord = grid_coords[index_closest_cell]
        
        _ix_near = np.where(np.sum((grid_coords - gl2_coords)**2, axis=1) < tinygridradius**2)[0]
        normal = np.mean(normals[_ix_near], axis=0) if len(_ix_near) > 0 else normals[index_closest_cell]
        if np.any(np.isnan(normal)):
            normal = normals[index_closest_cell]
        if not np.isnan(normal[0]):
            avnormal = upperval * normal
            avnormal = avnormal / np.sqrt(np.sum(avnormal**2))
        
            grid_coords_m = grid_coords + (gl2_coords[2]-cell_coord[2])*avnormal
            grid_coords_m = grid_coords_m + depth_max*avnormal
            cell_coord = grid_coords_m[index_closest_cell]
        
            index_closest_cell2 = np.argmin(np.sum((grid_coords_m - gl2_coords)**2, axis=1))
            cell_coord2 = grid_coords_m[index_closest_cell2]
        
            dr_atom_ref = min_image_dist(res_coords, cell_coord2, box)
            normal_gl2 = normal
        
            cos_alpha = (np.inner(dr_atom_ref, normal_gl2) /
                              (np.linalg.norm(dr_atom_ref, axis=1) * 
                               np.linalg.norm(normal_gl2)))
            
            for a, atom in enumerate(res.atoms):
                atom_name = atom.name
                atom_radius, m_value = get_radius_and_defect_type(
                atom_name, cos_alpha[a], atom.resname)
                dist_lim = (dist_clo+atom_radius)**2
                dist_meet = (dist_far+atom_radius)**2
            
                ix_closest = np.argmin(np.sum((grid_coords_m - atom.position)**2, axis=1))
                dist = np.sqrt(np.sum((atom.position-grid_coords_m[ix_closest])**2))
                minorplus = np.linalg.norm(atom.position) - np.linalg.norm(grid_coords_m[ix_closest])
                dist = (minorplus / abs(minorplus)) * dist if minorplus != 0 else 0
            
                grid_coords_mm = grid_coords_m + (dist)*avnormal
                delta_x = np.sum((grid_coords_mm-atom.position)**2, axis=1)

                ix_lim = np.where(delta_x <= dist_lim)[0]
                ix_meet = np.unique(np.where(delta_x <= dist_meet)[0])
            
                for x1 in ix_lim:
                    if np.isnan(M_1[x1]):
                        M_1[x1] = 1 if m_value == m_polar else 0
                
                M_1[ix_meet] += m_value
    return M_1

def fill_in_defect_matrix7(gl2_leaflet, grid_coords, normals, box, depth_max, upper=False, tinygridradius=10, cutoff=0.6):
    m_polar = 1.0
    m_aliphatic = 0.001
    dist_clo = cutoff
    M_1 = np.ones(np.shape(grid_coords)[0])
    M_1[:] = np.nan
    upperval = 1
    if (upper == True):
        upperval = -1
    
    for gl2 in gl2_leaflet[:]:
        res = gl2.residue
        gl2_coords = gl2.position
        res_coords = res.atoms.positions
        
        index_closest_cell = np.argmin(np.sum((grid_coords - gl2_coords)**2, axis=1))
        cell_coord = grid_coords[index_closest_cell]
        
        _ix_near = np.where(np.sum((grid_coords - gl2_coords)**2, axis=1) < tinygridradius**2)[0]
        if len(_ix_near) > 0:
            normal = np.mean(normals[_ix_near], axis=0)
        else:
            normal = normals[index_closest_cell]
        # fallback if mean still yields NaN (e.g. all-zero normals)
        if np.any(np.isnan(normal)):
            normal = normals[index_closest_cell]

        avnormal = upperval * normal
        avnormal = avnormal / np.sqrt(np.sum(avnormal**2))
        
        grid_coords_m = grid_coords + (gl2_coords-cell_coord)*avnormal
        grid_coords_m = grid_coords_m + (depth_max if not upper else -depth_max) * avnormal
            
        index_closest_cell2 = np.argmin(np.sum((grid_coords_m - gl2_coords)**2, axis=1))
        cell_coord2 = grid_coords_m[index_closest_cell2]
        
        dr_atom_c = res_coords - cell_coord2
        normal_gl2 = normal
        cos_alpha = np.inner(dr_atom_c, normal_gl2)
            
        for a, atom in enumerate(res.atoms):
            atom_name = atom.name
            atom_radius, m_value = get_radius_and_defect_type(
                atom_name, cos_alpha[a], atom.resname)
            dist_lim = (dist_clo+atom_radius)**2

            ix_closest = np.argmin(np.sum((grid_coords - atom.position)**2, axis=1))
            dist = np.dot((atom.position-grid_coords[ix_closest]), avnormal)
        
            pos = atom.position - (dist)*avnormal
            delta_x = np.sum((grid_coords-pos)**2, axis=1)
            ix_lim = np.unique(np.where(delta_x <= dist_lim)[0])
                
            for x1 in ix_lim:
                if np.isnan(M_1[x1]):
                    M_1[x1] = 1 if m_value == m_polar else 0
            M_1[ix_lim] += m_value
    return M_1

def get_clusters_using_mesh_stitch(M_discrete_1, vertices, triangles, minmax):
    xmin, xmax, ymin, ymax = minmax
    
    ix_triangles_0 = np.where(M_discrete_1==0)[0]
    ix_triangles_1 = np.where(M_discrete_1==1)[0]
    ix_triangles_01 = np.concatenate((ix_triangles_0, ix_triangles_1))

    triangles_0 = triangles[ix_triangles_0]
    triangles_1 = triangles[ix_triangles_1]
    triangles_01 = triangles[ix_triangles_01]
    
    ix_vertices = np.where((vertices[:,0] <= (xmin+1)) | (vertices[:,0] >= (xmax-1)) | 
                           (vertices[:,1] <= (ymin+1)) | (vertices[:,1] >= (ymax-1)))[0]

    def filter_edge_triangles(triangles_in, vertices_on_edge):
        mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(vertices), o3d.utility.Vector3iVector(triangles_in))
        labels, _, _ = mesh.cluster_connected_triangles()
        labels = np.array(labels)
        del_ix = np.array([], dtype=int)
        for i in vertices_on_edge:
            if i in triangles_in:
                ix = np.where(triangles_in == i)[0]
                del_labels = np.unique(labels[ix])
                for dl in del_labels:
                    del_ix = np.append(del_ix, np.where(labels == dl)[0])
        return np.delete(triangles_in, np.unique(del_ix), axis=0)

    triangles_0 = filter_edge_triangles(triangles_0, ix_vertices)
    triangles_1 = filter_edge_triangles(triangles_1, ix_vertices)
    triangles_01 = filter_edge_triangles(triangles_01, ix_vertices)
    
    mesh_0 = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(vertices), o3d.utility.Vector3iVector(triangles_0))
    mesh_1 = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(vertices), o3d.utility.Vector3iVector(triangles_1))
    mesh_01 = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(vertices), o3d.utility.Vector3iVector(triangles_01))
    
    areas0 = stitch_clusters(mesh_0)
    areas1 = stitch_clusters(mesh_1)
    areas01 = stitch_clusters(mesh_01)
    
    return areas0, areas1, areas01, mesh_0, mesh_1, mesh_01

# ===================== polymer configuration (set from CLI) =================
# Filled in by main() from --peo-sel / --junction-sel / --pol-tail-sel.
POL_RESNAME      = 'POL'
PEO_NAMES        = set()    # polymer beads that act as head groups (PEO)
JUNCTION_NAMES   = set()    # PBd bead bonded to PEO -> polar/apolar interface
POL_TAIL_SEL     = None     # MDAnalysis selection for the deepest PBD bead
INCLUDE_POLYMER  = False    # if False the script behaves exactly as the original
# ===========================================================================

# ========================= bead radii ======================================
# Every radius here is the Lennard-Jones minimum half-distance
#
#       R = 2**(1/6) * sigma / 2
#
# where sigma is the Martini sigma of that bead paired with the aliphatic tail
# bead C1.  Pairing against C1 is what the question asks: a grid point is a
# defect when tail material is exposed, so the relevant distance is how far a
# bead keeps a tail bead away.  The two radii inherited from the original CG2TS
# follow this rule exactly:
#
#       GL1/GL2 (SN4a)-C1   sigma 0.430 nm -> 2.4133 A    (original: 2.413)
#       tail    (C1)  -C1   sigma 0.470 nm -> 2.6378 A    (original: 2.638)
#
# The head-group radius does not: 3.4796 A corresponds to sigma = 0.620 nm,
# the Martini 2 "IX super repulsive" level that was assigned to charged-apolar
# pairs.  In Martini 3 the Q1-C1 pair is sigma = 0.485 nm, i.e. 2.7220 A.  The
# original value is kept so that the lipid baseline remains comparable with
# published CG2TS results; it is common to every system and therefore largely
# cancels when compositions are compared.
#
# The polymer radii are derived from Martini 3, because a polymer radius is
# present only in the hybrid systems and so does not cancel:
#
#       PEO     (SN3a)-C1   sigma 0.430 nm -> 2.4133 A
#       PBD B   (TC2r)-C1   sigma 0.395 nm -> 2.2169 A
#       PBD S   (TC4r)-C1   sigma 0.395 nm -> 2.2169 A
#
# Taking the head-group radius for PEO, as earlier versions did, gives a small
# SN3a bead the exclusion disc of a charged regular bead: 3.4796 A instead of
# 2.4133 A, a factor of 2.1 in covered area per bead.
R_HEADGROUP = 3.4796   # NC3, NH3, PO4
R_INTERFACE = 2.413    # GL1, GL2, GLA, NAB
R_TAIL      = 2.638    # lipid tail beads
R_PEO       = 2.4133   # PEO beads of the copolymer
R_PBD       = 2.2169   # PBD beads of the copolymer, junction included
# ===========================================================================

def min_image_dist(a, b, box):
    d = a - b
    return d - box * np.rint(d / box)

def get_radius_and_defect_type(atom_name, cos_alpha, resname=None):
    """Radius and polarity weight of one bead.

    Polarity class and radius are decided separately.  The class says whether
    the bead covers the surface (m_polar) or exposes tail material; the radius
    says how much area it covers, and follows the bead's own Martini size.
    A junction bead is therefore polar like an interface bead but keeps the
    small PBD radius.

    resname is optional so that a call without it behaves as before.
    """
    m_polar = 1.0
    m_aliphatic = 0.001

    is_polymer  = INCLUDE_POLYMER and resname == POL_RESNAME
    is_peo      = is_polymer and atom_name in PEO_NAMES
    is_junction = is_polymer and atom_name in JUNCTION_NAMES

    is_headgroup = atom_name in ['NC3', 'NH3', 'PO4'] or is_peo
    is_interface = atom_name in ['GL1', 'GL2', 'GLA', 'NAB'] or is_junction

    if is_peo:
        atom_radius = R_PEO
    elif is_polymer:
        atom_radius = R_PBD
    elif is_headgroup:
        atom_radius = R_HEADGROUP
    elif is_interface:
        atom_radius = R_INTERFACE
    else:
        atom_radius = R_TAIL

    if is_headgroup or is_interface:
        m_value = m_polar
    elif cos_alpha > 0.0:
        m_value = 0.0
    else:
        m_value = m_aliphatic

    return atom_radius, m_value

def make_grid_flat_test3(gro, ag, lower=True, radius_norms=100, max_nn=30, seltail={'DTAP2': 'name C4*'}): 
    positions = ag.positions
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(positions[:,:3])
    pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=radius_norms, max_nn=max_nn))
    pcd.normalize_normals()

    resag = ag.resids
    resnames = ag.resnames
    tails = np.array([gro.select_atoms(f'(resid {ra} and ({seltail[resnames[ir]]}))').positions for ir, ra in enumerate(resag)]).reshape(-1, 3)
    
    tails_av = (tails[0::2] + tails[1::2])/2
    dir_norm = (tails_av - positions) / np.linalg.norm((tails_av - positions), axis=1)[:, np.newaxis]

    normals_3d = np.asarray(pcd.normals)
    dots = np.einsum('ij,ij->i', dir_norm, normals_3d)
    ix_normals_to_flip = np.where(dots < 0)
    normals_3d[ix_normals_to_flip] *= -1
    pcd.normals = o3d.utility.Vector3dVector(normals_3d)
    
    mesh_pois, _ = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pcd, depth=9)
    
    triangle_clusters, cluster_n_triangles, _ = mesh_pois.cluster_connected_triangles()
    triangles_to_remove = np.asarray(cluster_n_triangles)[np.asarray(triangle_clusters)] < 100
    mesh_pois.remove_triangles_by_mask(triangles_to_remove)
    
    mesh_pois.remove_non_manifold_edges()
    mesh_pois.remove_duplicated_vertices()
    mesh_pois.remove_duplicated_triangles()
    mesh_pois.compute_triangle_normals()
    mesh_pois.normalize_normals()
    return mesh_pois, pcd

def grid_plane_triangulated_m(grid_l1, size_triangle=1.0, num_it1=1, num_it2=1, method='cvt full', simp_cutoff=1.0):
    grid_l1.remove_non_manifold_edges()
    grid_l1.merge_close_vertices(simp_cutoff)
    grid_l1.remove_degenerate_triangles()
    grid_l1.remove_unreferenced_vertices()
    
    n_triangles = int(grid_l1.get_surface_area() / size_triangle)
    current_n_triangles = len(np.asarray(grid_l1.triangles))
    if current_n_triangles == 0: return grid_l1

    versions_of_4 = int(np.ceil(np.log(n_triangles / current_n_triangles) / np.log(4))) if n_triangles > current_n_triangles else 0
    target_triangles = int(n_triangles / (4**versions_of_4)) if versions_of_4 > 0 else n_triangles

    mesh_smp = grid_l1.simplify_quadric_decimation(target_number_of_triangles=target_triangles)
    mesh_smp.remove_non_manifold_edges()
    mesh_smp.merge_close_vertices(simp_cutoff)
    
    vertices, triangles = np.asarray(mesh_smp.vertices), np.asarray(mesh_smp.triangles)
    
    points, cells = optimize_mesh(vertices, triangles, method, 1.0e-9, num_it1)

    mesh_new = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(points), o3d.utility.Vector3iVector(cells))
    mesh_new.compute_triangle_normals()
    mesh_new.normalize_normals()

    if versions_of_4 > 0:
        grid_l1_new = mesh_new.subdivide_midpoint(number_of_iterations=versions_of_4)
    else:
        grid_l1_new = mesh_new

    vertices, triangles = np.asarray(grid_l1_new.vertices), np.asarray(grid_l1_new.triangles)
    points, cells = optimize_mesh(vertices, triangles, method, 1.0e-9, num_it2)

    mesh_new2 = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(points), o3d.utility.Vector3iVector(cells))
    mesh_new2.compute_triangle_normals()
    mesh_new2.normalize_normals()
    return mesh_new2

def get_centroid_of_triangles(vertices, triangles): 
    v0 = vertices[triangles[:, 0]]
    v1 = vertices[triangles[:, 1]]
    v2 = vertices[triangles[:, 2]]
    return (v0 + v1 + v2) / 3.0

def _leaflet_by_tail_direction(gro, anchor_sel, seltail, mode='z'):
    """Split a bilayer into leaflets by the local head->tail direction.

    For every anchor bead (GL2 for a lipid, the PBd-PEO junction for a chain)
    the vector to the midpoint of its own two deepest hydrophobic beads is
    computed under the minimum image convention.  Tails point towards the
    bilayer midplane, so the sign of that vector against a reference direction
    says which leaflet the anchor belongs to.

    mode='z'       flat patch: the reference direction is +z.  A +z tail
                   vector puts the anchor in the LOWER leaflet, -z in the
                   UPPER one.
    mode='radial'  closed vesicle: the reference direction is the outward
                   radial unit vector from the centroid of the anchor set.  A
                   tail pointing outward puts the anchor on the INNER surface
                   (reported as 'lower'), inward on the OUTER surface
                   (reported as 'upper', and the outer leaflet is the larger
                   of the two, which matches the convention of the graph
                   method, where the largest group was taken as 'upper').

    Both modes are exact and need no cutoff, unlike the graph based
    LeafletFinder.  Measured on these seven vesicles, LeafletFinder at cutoff
    10 separated the two leaflets in only 37-90 % of frames depending on the
    system; in the remaining frames it returned all ~4080 anchors as one group
    and a 2-atom remainder as the other, which either crashes the Poisson
    reconstruction or silently yields a surface cut through the whole
    membrane.  At cutoff 12 and above the two leaflets merge in almost every
    frame, and at cutoff 8 each leaflet itself breaks into hundreds of
    fragments.  There is no cutoff that works, so a vesicle run must use
    mode='radial'.
    """
    if mode not in ('z', 'radial'):
        raise ValueError('unknown leaflet mode: %s' % mode)
    anchors = gro.select_atoms(anchor_sel)
    if len(anchors) == 0:
        raise ValueError('leaflet anchor selection matched no atoms: %s' % anchor_sel)
    box = gro.dimensions[:3]
    centre = anchors.positions.mean(axis=0) if mode == 'radial' else None
    up_ix, lo_ix = [], []
    for a in anchors:
        res = a.residue
        tsel = seltail.get(res.resname)
        if tsel is None:
            continue
        t = res.atoms.select_atoms(tsel).positions
        if len(t) == 0:
            continue
        d = t.mean(axis=0) - a.position
        d = d - box * np.rint(d / box)
        if mode == 'z':
            outward = d[2]
        else:
            r = a.position - centre
            r = r - box * np.rint(r / box)
            r_norm = np.sqrt(np.sum(r**2))
            if r_norm < 1e-6:
                continue
            outward = np.dot(d, r / r_norm)
        (lo_ix if outward > 0 else up_ix).append(a.index)
    universe_atoms = gro.atoms
    upper = universe_atoms[up_ix]
    lower = universe_atoms[lo_ix]
    print('    [leaflet/%s] upper %d anchors, lower %d anchors'
          % (mode, len(upper), len(lower)))
    return upper, lower


def _one_anchor_per_residue(ag):
    """Keep a single anchor atom per residue.

    fill_in_defect_matrix7 projects the WHOLE residue for every anchor atom it
    is given, so a triblock carrying two junction beads in the same leaflet
    would otherwise be counted twice.
    """
    if len(ag) == 0:
        return ag
    seen, keep = set(), []
    for a in ag:
        if a.residue.ix not in seen:
            seen.add(a.residue.ix)
            keep.append(a.index)
    return ag.universe.atoms[keep]


MIN_LEAFLET_ANCHORS = 100


def _check_leaflet_sizes(upper, lower):
    """Refuse a degenerate leaflet instead of letting Open3D abort.

    Open3D's Poisson reconstruction crashes the whole process -- not a Python
    exception, a native abort -- when handed a point cloud of one or two
    points.  A leaflet that small is never physical here, so raise a normal
    exception that the worker can report and the frame can be skipped.
    """
    for tag, ag in (('upper', upper), ('lower', lower)):
        if len(ag) < MIN_LEAFLET_ANCHORS:
            raise ValueError(
                'degenerate %s leaflet: %d anchors (< %d). The leaflet split '
                'failed on this frame.' % (tag, len(ag), MIN_LEAFLET_ANCHORS))


def get_selection_phaseseparated(gro, cutoff_l, cutoff2, method='graph', seltail=None):
    if method in ('z', 'radial'):
        _extra = ['name GL2']
        if INCLUDE_POLYMER and JUNCTION_NAMES:
            _extra.append('(resname %s and name %s)'
                          % (POL_RESNAME, ' '.join(sorted(JUNCTION_NAMES))))
        upper, lower = _leaflet_by_tail_direction(gro, ' or '.join(_extra),
                                                  seltail, mode=method)
        upper = _one_anchor_per_residue(upper)
        lower = _one_anchor_per_residue(lower)
        _check_leaflet_sizes(upper, lower)
        return upper, lower

    L = LeafletFinder(gro, 'name GL2 or name GL1', cutoff=cutoff_l, pbc=True)
    if len(L.groups()) < 2:
        raise ValueError("Could not find two leaflets. Try adjusting --leaflet-cutoff.")
    
    leaflet_sizes = sorted([(i, l.n_atoms) for i, l in enumerate(L.groups())], key=lambda x: x[1], reverse=True)
    upper_idx, lower_idx = leaflet_sizes[0][0], leaflet_sizes[1][0]

    upper = L.group(upper_idx)
    lower = L.group(lower_idx)
    
    if np.mean(upper.positions[:,2]) < np.mean(lower.positions[:,2]):
        upper, lower = lower, upper
    
    _extra = ['name ROH', 'name EG1', 'name EG11']
    if INCLUDE_POLYMER and JUNCTION_NAMES:
        _extra.append('(resname %s and name %s)' % (POL_RESNAME, ' '.join(sorted(JUNCTION_NAMES))))
    _extra_sel = ' or '.join(_extra)
    gla = gro.select_atoms(_extra_sel)
    if len(gla) > 0:
        distup = distance_array(gla.positions, upper.positions)
        distlo = distance_array(gla.positions, lower.positions)
        
        ix_up = np.where(np.min(distup, axis=1) < cutoff2)[0]
        ix_lo = np.where(np.min(distlo, axis=1) < cutoff2)[0]
        
        up_resids = set(upper.resids) | set(gla.resids[ix_up])
        lo_resids = set(lower.resids) | set(gla.resids[ix_lo])
        
        _anch = '(%s or name GL2)' % _extra_sel
        upper = gro.select_atoms(f'{_anch} and resid {" ".join(map(str, up_resids))}')
        lower = gro.select_atoms(f'{_anch} and resid {" ".join(map(str, lo_resids))}')
        upper = _one_anchor_per_residue(upper)
        lower = _one_anchor_per_residue(lower)

    _check_leaflet_sizes(upper, lower)
    return upper, lower

def stitch_clusters(mesh):
    mesh.remove_unreferenced_vertices()
    labels, clusters, areas = mesh.cluster_connected_triangles()
    triangles = np.asarray(mesh.triangles)
    labels, areas = np.asarray(labels), np.asarray(areas)
    
    new_areas = []
    processed_labels = set()
    
    for i in range(len(clusters)):
        if i in processed_labels:
            continue
        
        connected_labels = {i}
        nodes_to_check = list(np.unique(triangles[labels == i]))
        
        while nodes_to_check:
            node = nodes_to_check.pop()
            tri_indices = np.where(np.any(triangles == node, axis=1))[0]
            
            for tri_idx in tri_indices:
                label = labels[tri_idx]
                if label not in connected_labels:
                    connected_labels.add(label)
                    processed_labels.add(label)
                    nodes_to_check.extend(list(np.unique(triangles[labels == label])))
        
        new_areas.append(sum(areas[list(connected_labels)]))
        processed_labels.update(connected_labels)
        
    return np.array(new_areas)

def get_cutoff(grid_coords, n_neighbours, pos, n_for_cutoff):
    if len(grid_coords) < n_neighbours + 1: return 0.6
    dist = average_distance_neighbours(grid_coords, n_neighbours)
    
    min_x, max_x = np.min(pos[:,0]), np.max(pos[:,0])
    min_y, max_y = np.min(pos[:,1]), np.max(pos[:,1])
    ix_core = np.where((grid_coords[:,0] > min_x+3) & (grid_coords[:,0] < max_x-3) &
                       (grid_coords[:,1] > min_y+3) & (grid_coords[:,1] < max_y-3))[0]
    
    if len(ix_core) == 0: return 0.6
    
    dist = dist[ix_core]
    return np.mean(np.mean(dist[:, -n_for_cutoff:], axis=1)) / 2

def average_distance_neighbours(gridcoords_nbrs, n_neighbors):
    nbrs = NearestNeighbors(n_neighbors=(n_neighbors+1)).fit(gridcoords_nbrs)
    distances, _ = nbrs.kneighbors(gridcoords_nbrs)
    return distances

def get_ranges_pos_neg_flat(triang_normals, minmax, plane_direction, grid_coords, buffer=30, dx=10, rangepos=(5, 50), rangeneg=(250, 355), view_plot=False):
    xyz_map = {'x': 0, 'y': 1, 'z': 2}
    xval, yval, zval = [xyz_map[c] for c in plane_direction.replace('_not', '')]

    min_x, max_x, min_y, max_y = minmax
    core_mask = (grid_coords[:, 1] > min_y + 5) & (grid_coords[:, 1] < max_y - 5)
    
    xbins = np.arange(int(min_x)-buffer, int(max_x)+buffer, dx)
    ybins = np.arange(int(min_y)-buffer, int(max_y)+buffer, dx)
    
    angles = np.zeros(len(grid_coords))

    for x in xbins:
        for y in ybins:
            mask = (grid_coords[:, xval] > x - dx/2) & (grid_coords[:, xval] <= x + dx/2) & \
                   (grid_coords[:, yval] > y - dx/2) & (grid_coords[:, yval] <= y + dx/2)
            
            if not np.any(mask): continue

            av_normal = np.mean(triang_normals[mask], axis=0)
            centroid = np.mean(grid_coords[mask], axis=0)
            
            angles[mask] = np.degrees(np.arccos(np.clip(av_normal[zval], -1.0, 1.0)))

    ix_rangepos = (angles >= rangepos[0]) & (angles < rangepos[1])
    ix_rangeneg = (angles >= rangeneg[0]) & (angles < rangeneg[1])
    ix_rangeflat = ~ (ix_rangepos | ix_rangeneg)

    return ix_rangepos, ix_rangeneg, ix_rangeflat

def write_file(arr, infile, replacement_line):
    if not os.path.exists(os.path.dirname(infile)):
        os.makedirs(os.path.dirname(infile))
    with open(infile, 'a') as f:
        for a in arr:
            f.write(f'{a}\n')

def initialize_files(savedir, filenames, replacement_line):
    for f_list in filenames:
        for infile in f_list:
            dirpath = os.path.dirname(savedir + infile)
            if dirpath and not os.path.exists(dirpath):
                os.makedirs(dirpath)
            with open(savedir + infile, 'w') as f:
                f.write(replacement_line + ' 0\n')


# ============================================================================
# PARALLELIZATION HELPERS
# ============================================================================

def _build_file_names(args):
    """Return (filenames_up, filenames_lo) tuple — pure, no side-effects."""
    prefix = 'areas'
    affixup = f'_{args.affix}{args.striangle:.1f}_up_{args.depth_max:.1f}_c{args.cutoff:.1f}.txt'
    affixlo = f'_{args.affix}{args.striangle:.1f}_lo_{args.depth_max:.1f}_c{args.cutoff:.1f}.txt'
    filenames_up = [f'{prefix}0{affixup}', f'{prefix}1{affixup}', f'{prefix}01{affixup}']
    filenames_lo = [f'{prefix}0{affixlo}', f'{prefix}1{affixlo}', f'{prefix}01{affixlo}']
    return filenames_up, filenames_lo


def _process_leaflet(gro, leaflet_ag, is_upper, vertices, triangles,
                     ts_dimensions, args):
    """
    Process a single leaflet.  Returns a dict:
        { fname_key: np.ndarray_of_areas, ... }
    where fname_key is e.g. 'up_0', 'up_1', 'up_01',
                             'r1_up_0', 'r2_lo_1', etc.
    This function is called inside a thread (one per leaflet).
    """
    seltail = {'DPPC': 'name C4*', 'DPPG': 'name C4*', 'CHOL': 'name C*',
               'DTAP2': 'name C4*', 'DTAP': 'name C4*'}
    if POL_TAIL_SEL:
        seltail[POL_RESNAME] = POL_TAIL_SEL
    side = 'up' if is_upper else 'lo'

    grid, pcd = make_grid_flat_test3(gro, leaflet_ag, lower=is_upper, seltail=seltail)

    regrid = grid_plane_triangulated_m(grid, size_triangle=args.striangle,
                                       num_it1=args.numit1, num_it2=args.numit2,
                                       method=args.method, simp_cutoff=2.0)

    vertices = np.asarray(regrid.vertices)
    triangles = np.asarray(regrid.triangles)
    if len(triangles) == 0:
        return {}

    grid_coords = get_centroid_of_triangles(vertices, triangles)
    normals = np.asarray(regrid.triangle_normals)

    current_cutoff = get_cutoff(grid_coords, 12, leaflet_ag.positions, 3)
    print(f"    [{side}] Calculated defect cutoff: {current_cutoff:.2f}")

    M_1 = fill_in_defect_matrix7(leaflet_ag, grid_coords, normals, ts_dimensions,
                                  args.depth_max, upper=is_upper, cutoff=current_cutoff)
    M_discrete_1 = np.where(M_1 >= 1, 2,
                   np.where(M_1 > 0, 1,
                   np.where(M_1 > -0.5, 0, -1)))

    minmax = np.array([np.min(leaflet_ag.positions[:,0]), np.max(leaflet_ag.positions[:,0]),
                       np.min(leaflet_ag.positions[:,1]), np.max(leaflet_ag.positions[:,1])])

    results = {}

    # ---------- Helper: run one stitch call ----------
    def _stitch(label, M_disc, tris):
        a0, a1, a01, _, _, _ = get_clusters_using_mesh_stitch(M_disc, vertices, tris, minmax)
        results[f'{label}_{side}_0']  = a0
        results[f'{label}_{side}_1']  = a1
        results[f'{label}_{side}_01'] = a01

    # Full-leaflet defects
    _stitch('full', M_discrete_1, triangles)
    print(f"    [{side}] Found {len(results.get('full_'+side+'_01', []))} total defect clusters.")

    # Curvature regions — compute indices first, then run stitches in parallel
    ixr1, ixr2, ixr3 = get_ranges_pos_neg_flat(normals, minmax, 'yz_notx', grid_coords)

    # --- Region stitches in parallel (3 threads) ---
    region_jobs = [
        ('r1', M_discrete_1[ixr1], triangles[ixr1]),
        ('r2', M_discrete_1[ixr2], triangles[ixr2]),
        ('r3', M_discrete_1[ixr3], triangles[ixr3]),
    ]
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
        futs = {ex.submit(_stitch, lbl, Md, tri): lbl for lbl, Md, tri in region_jobs}
        for fut in concurrent.futures.as_completed(futs):
            fut.result()  # re-raise exceptions if any

    return results


def _process_single_frame(frame_idx, tpr, xtc, args, leaflet_threads):
    # The script forces the 'spawn' start method, so each worker re-imports this
    # module with the module-level polymer configuration back at its defaults.
    # Re-apply it here from the args namespace the worker was handed.
    _apply_polymer_config(args, quiet=True)
    """
    Worker function executed inside a process.
    Loads its own Universe, seeks to frame_idx, does all analysis,
    and returns (frame_idx, result_dict) where result_dict maps
    filename → list_of_areas.
    """
    # Suppress Open3D verbosity in worker processes too
    o3d.utility.set_verbosity_level(o3d.utility.VerbosityLevel.Error)

    try:
        frame_start = time.time()
        gro = mda.Universe(tpr, xtc)
        gro.trajectory[frame_idx]
        ts = gro.trajectory.ts
        ts_dims = ts.dimensions.copy()
        print(f"\nProcessing frame {frame_idx}...")

        _seltail = {'DPPC': 'name C4*', 'DPPG': 'name C4*', 'CHOL': 'name C*',
                    'DTAP2': 'name C4*', 'DTAP': 'name C4*'}
        if POL_TAIL_SEL:
            _seltail[POL_RESNAME] = POL_TAIL_SEL
        upper, lower = get_selection_phaseseparated(gro, args.leaflet_cutoff, 12,
                                                    method=args.leaflet_method,
                                                    seltail=_seltail)

        # Process upper and lower leaflets in parallel (2 threads per process)
        with concurrent.futures.ThreadPoolExecutor(max_workers=leaflet_threads) as ex:
            fut_up = ex.submit(_process_leaflet, gro, upper, True,
                               None, None, ts_dims, args)
            fut_lo = ex.submit(_process_leaflet, gro, lower, False,
                               None, None, ts_dims, args)
            res_up = fut_up.result()
            res_lo = fut_lo.result()

        combined = {}
        combined.update(res_up)
        combined.update(res_lo)
        elapsed = time.time() - frame_start
        print(f"Frame {frame_idx} processed in {elapsed:.2f} seconds.")
        return frame_idx, combined, None   # (frame, data, error)

    except Exception as e:
        import traceback
        return frame_idx, {}, traceback.format_exc()


# ============================================================================
# MAIN
# ============================================================================

def _apply_polymer_config(args, quiet=False):
    """Set the module-level polymer configuration from the CLI."""
    global POL_RESNAME, PEO_NAMES, JUNCTION_NAMES, POL_TAIL_SEL, INCLUDE_POLYMER
    global R_PEO, R_PBD, R_HEADGROUP
    POL_RESNAME = args.pol_resname
    PEO_NAMES = set(args.peo_names.split())
    JUNCTION_NAMES = set(args.junction_names.split())
    POL_TAIL_SEL = args.pol_tail_sel or None
    R_PEO, R_PBD, R_HEADGROUP = args.r_peo, args.r_pbd, args.r_headgroup
    INCLUDE_POLYMER = bool(JUNCTION_NAMES)
    if quiet:
        if INCLUDE_POLYMER and (not PEO_NAMES or not POL_TAIL_SEL):
            raise SystemExit('incomplete polymer configuration in worker')
        return
    print('  Polymer included : %s' % INCLUDE_POLYMER)
    if INCLUDE_POLYMER:
        print('    resname        : %s' % POL_RESNAME)
        print('    PEO head beads : %d (%s ...)' % (len(PEO_NAMES), ' '.join(sorted(PEO_NAMES)[:4])))
        print('    junction beads : %s' % ' '.join(sorted(JUNCTION_NAMES)))
        print('    tail reference : %s' % POL_TAIL_SEL)
        print('    radii (A)      : PEO %.4f  PBD %.4f  head %.4f'
              % (R_PEO, R_PBD, R_HEADGROUP))
        if not PEO_NAMES:
            raise SystemExit('--junction-names given without --peo-names')
        if not POL_TAIL_SEL:
            raise SystemExit('--junction-names given without --pol-tail-sel')


def main(args):
    _apply_polymer_config(args)
    print("Starting analysis (parallelized)...")
    print(f"  Input TPR  : {args.tpr}")
    print(f"  Input XTC  : {args.xtc}")
    print(f"  Output dir : {args.savedir}")
    print(f"  Workers    : {args.workers}")
    print(f"  Leaflet threads per worker: {args.leaflet_threads}")

    if not args.savedir.endswith(os.sep):
        args.savedir += os.sep
    os.makedirs(args.savedir, exist_ok=True)

    # Probe trajectory length
    try:
        gro_probe = mda.Universe(args.tpr, args.xtc)
        n_frames_total = len(gro_probe.trajectory)
        print(f"  Trajectory frames: {n_frames_total}")
        del gro_probe
    except Exception as e:
        print(f"Error loading trajectory: {e}")
        return

    # Build frame list
    start = args.start_frame or 0
    end   = args.end_frame   if args.end_frame is not None else n_frames_total
    skip  = args.skip        if args.skip is not None else 1
    frame_list = list(range(start, end, skip))
    print(f"  Frames to process: {len(frame_list)}")

    # Initialize output files
    filenames_up, filenames_lo = _build_file_names(args)
    replacement_line = 'n frames ='
    all_file_sets = [
        filenames_up, filenames_lo,
        ['r1_'+f for f in filenames_up], ['r1_'+f for f in filenames_lo],
        ['r2_'+f for f in filenames_up], ['r2_'+f for f in filenames_lo],
        ['r3_'+f for f in filenames_up], ['r3_'+f for f in filenames_lo],
    ]
    initialize_files(args.savedir, all_file_sets, replacement_line)

    # Build a mapping: result key → output filename
    #   key pattern:  {full|r1|r2|r3}_{up|lo}_{0|1|01}
    prefix = 'full'
    key_to_file = {}
    for sfx, fname in zip(['0', '1', '01'], filenames_up):
        key_to_file[f'full_up_{sfx}'] = fname
    for sfx, fname in zip(['0', '1', '01'], filenames_lo):
        key_to_file[f'full_lo_{sfx}'] = fname
    for reg in ['r1', 'r2', 'r3']:
        for sfx, fname in zip(['0', '1', '01'], filenames_up):
            key_to_file[f'{reg}_up_{sfx}'] = f'{reg}_{fname}'
        for sfx, fname in zip(['0', '1', '01'], filenames_lo):
            key_to_file[f'{reg}_lo_{sfx}'] = f'{reg}_{fname}'

    # ---------- Parallel frame processing ----------
    n_workers = max(1, args.workers)
    total_start = time.time()

    # Frames are processed in batches of n_workers, each batch on its own pool.
    #
    # Why batches and not one pool for everything: Open3D's Poisson surface
    # reconstruction crashes natively on some frames, taking the worker process
    # down with it.  Python cannot catch that from inside the worker, so the
    # pool is declared broken and, with a single pool, the whole run ends and
    # every remaining frame is lost.  One bad frame in a five-hundred-frame
    # trajectory used to cost the entire run.
    #
    # With batches, a crash costs at most one batch.  The unfinished frames of
    # that batch are then retried one at a time on a pool of one, which says
    # exactly which frame is at fault: a frame that breaks a single-worker pool
    # is bad and is recorded and skipped, while the innocent frames of the same
    # batch still get processed.
    results_by_frame = {}
    bad_frames = []
    n_done = 0

    def _write(data):
        for key, areas in data.items():
            fname = key_to_file.get(key)
            if fname and len(areas) > 0:
                write_file(areas, args.savedir + fname, replacement_line)

    # _submit is called from several threads during isolation, so the counter
    # and the append-mode writes have to be serialised.
    io_lock = threading.Lock()

    def _submit(frames, workers):
        """Run these frames; return the frames that produced no result."""
        nonlocal n_done
        unfinished = set(frames)
        try:
            with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
                fut = {ex.submit(_process_single_frame, fi, args.tpr, args.xtc,
                                 args, args.leaflet_threads): fi
                       for fi in frames}
                for future in concurrent.futures.as_completed(fut):
                    frame_idx, data, err = future.result()
                    unfinished.discard(frame_idx)
                    if err:
                        with io_lock:
                            n_done += 1
                            print(f"  [WARN] Frame {frame_idx} failed:\n{err}")
                        continue
                    with io_lock:
                        n_done += 1
                        _write(data)
                        elapsed = time.time() - total_start
                        remaining = (elapsed / max(n_done, 1)
                                     * (len(frame_list) - n_done))
                        print(f"  Frame {frame_idx} done  "
                              f"[{n_done}/{len(frame_list)}]  "
                              f"ETA: {remaining:.0f}s", flush=True)
        except concurrent.futures.process.BrokenProcessPool:
            print(f"  [WARN] a worker died; {len(unfinished)} frame(s) of this "
                  f"batch were not finished", flush=True)
        return sorted(unfinished)

    def _isolate(frames, parallel):
        """Re-run each frame in a process pool of its own, several at a time.

        A native crash takes down only the pool it happens in, so one bad
        frame no longer holds up the rest of the batch. Isolating serially
        costs one frame time per frame -- 12 frames at ~210 s is 42 minutes
        every time a worker dies -- while this costs one frame time for the
        whole batch. The pools are driven from parent threads; the work
        itself still happens in separate processes.
        """
        bad = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=parallel) as tex:
            fut = {tex.submit(_submit, [fi], 1): fi for fi in frames}
            for future in concurrent.futures.as_completed(fut):
                fi = fut[future]
                if future.result():
                    # it broke a pool of its own, so this frame is a bad one
                    bad.append(fi)
                    with io_lock:
                        print(f"  [SKIP] frame {fi} crashes the analysis and "
                              f"is skipped", flush=True)
        return sorted(bad)

    for start in range(0, len(frame_list), n_workers):
        batch = frame_list[start:start + n_workers]
        leftover = _submit(batch, n_workers)
        if not leftover:
            continue
        print(f"  [INFO] isolating {len(leftover)} frame(s): {leftover}", flush=True)
        bad_frames.extend(_isolate(leftover, n_workers))

    if bad_frames:
        print(f"\n[WARN] {len(bad_frames)} frame(s) skipped after crashing: "
              f"{bad_frames}")
        with open(args.savedir + 'bad_frames.txt', 'w') as fh:
            fh.write('# frames skipped because the analysis crashed on them\n')
            for fi in bad_frames:
                fh.write('%d\n' % fi)
    print(f"\nAll frames complete. Total time: {time.time()-total_start:.1f}s")
    # n_done counts the futures that returned, so a crashed frame is already
    # absent from it and must not be subtracted again.
    print(f"  processed {n_done} of {len(frame_list)} frames")


# ============================================================================
# CLI
# ============================================================================

if __name__ == '__main__':
    # Required for ProcessPoolExecutor on Windows / macOS
    multiprocessing.set_start_method('spawn', force=True)

    parser = argparse.ArgumentParser(
        description="CG2TS – parallelized membrane defect analysis.")

    # Input files
    parser.add_argument('--tpr', type=str, required=True)
    parser.add_argument('--xtc', type=str, required=True)

    # Output
    parser.add_argument('--savedir', type=str, default='./cg2ts_output/')
    parser.add_argument('--affix',   type=str, default='DPPC')

    # Trajectory
    parser.add_argument('--start-frame', type=int, default=0)
    parser.add_argument('--end-frame',   type=int, default=None)
    parser.add_argument('--skip',        type=int, default=1)

    # Algorithm
    parser.add_argument('--leaflet-cutoff', type=float, default=12.0)
    parser.add_argument('--striangle',      type=float, default=1.0)
    parser.add_argument('--cutoff',         type=float, default=0.9)
    parser.add_argument('--depth-max',      type=float, default=4.5)
    parser.add_argument('--numit1',         type=int,   default=6)
    parser.add_argument('--numit2',         type=int,   default=5)
    parser.add_argument('--method',         type=str,   default='cvt full')
    # ---- polymer inclusion (new) ----
    parser.add_argument('--leaflet-method', type=str, default='graph',
                        choices=['graph', 'z', 'radial'],
                        help='graph = original LeafletFinder (needs --leaflet-cutoff and '
                             'fails on a closed vesicle at every cutoff tried); '
                             'z = head->tail direction, exact for a flat bilayer; '
                             'radial = head->tail against the outward radial direction, '
                             'exact for a closed vesicle')
    parser.add_argument('--pol-resname', type=str, default='POL',
                        help='residue name of the copolymer')
    parser.add_argument('--peo-names', type=str, default='',
                        help='space-separated PEO bead names treated as head groups, '
                             'e.g. "PG1 PG2 ..." or "P1 P2 ..."')
    parser.add_argument('--junction-names', type=str, default='',
                        help='space-separated PBd bead names bonded to PEO; these act as '
                             'the polar/apolar interface and as the leaflet anchor')
    parser.add_argument('--pol-tail-sel', type=str, default='',
                        help='MDAnalysis selection giving EXACTLY TWO deepest hydrophobic '
                             'beads per chain, e.g. "name B1 or name S1"')

    # ── Bead radii (R_min/2 against the C1 tail bead; see the block near the top) ─
    parser.add_argument('--r-peo', type=float, default=R_PEO,
                        help='radius of a PEO bead in A (default %(default)s, '
                             'SN3a-C1 sigma 0.430 nm). Use 3.4796 to reproduce the '
                             'earlier head-group value.')
    parser.add_argument('--r-pbd', type=float, default=R_PBD,
                        help='radius of a PBD bead in A (default %(default)s, '
                             'TC2r/TC4r-C1 sigma 0.395 nm). Use 2.638 for the earlier value.')
    parser.add_argument('--r-headgroup', type=float, default=R_HEADGROUP,
                        help='radius of a lipid head-group bead in A (default %(default)s, '
                             'inherited from the original CG2TS; Martini 3 Q1-C1 gives 2.7220).')

    # ── Parallelization ──────────────────────────────────────────────────────
    parser.add_argument(
        '--workers', type=int,
        default=max(1, (os.cpu_count() or 2) // 2),
        help='Number of parallel worker processes (default: cpu_count // 2).')
    parser.add_argument(
        '--leaflet-threads', type=int, default=2,
        help='Threads per worker process for leaflet + region analysis (default: 2).')

    # Display (kept for CLI compatibility; GUI disabled in parallel mode)
    parser.add_argument('--no-gui', action='store_true',
                        help='Disable visualization (auto-enabled in parallel mode).')
    parser.add_argument('--viz-offset', type=float, default=0.0)
    parser.add_argument('--viz-every',  type=int,   default=1)

    parsed_args = parser.parse_args()
    # GUI is incompatible with multiprocessing workers
    parsed_args.no_gui = True

    main(parsed_args)
