from scipy.spatial import Delaunay
from scipy.spatial import ConvexHull
import matplotlib.pyplot as plt
from torch.utils.data import Dataset, DataLoader
from tqdm.auto import tqdm
from collections import deque
from typing import Sequence

from util import *

#------------------Basic utility functions--------------------

def sample_jittered_grid(N, jitter=0.5, seed=None):
    rng = np.random.default_rng(seed)
    n_side = int(np.ceil(np.sqrt(N)))
    xs, ys = np.meshgrid(np.linspace(0, 1, n_side), np.linspace(0, 1, n_side))
    points = np.stack([xs.ravel(), ys.ravel()], axis=-1)

    # Add random jitter to each point
    points += rng.uniform(-jitter/n_side, jitter/n_side, points.shape)
    points = np.clip(points, 0, 1)

    # Select exactly N points
    return points[:N]

#this function creates and retunrs an adjacency matrix by taking the triangle list
def get_adj_from_delaunay(tri, N):
    """
    Arguments:
        tri: np.array of shape (T, 3): indices of vertices of triangles of the delaunay graph 
        N: int, number of nodes 
    Returns:
        adj: np.array of shape (N, N), the adjacency matrix

    """
    adj = np.zeros((N, N))
    for triangle in tri:
        adj[triangle[0], triangle[1]] = 1
        adj[triangle[1], triangle[0]] = 1
        adj[triangle[0], triangle[2]] = 1
        adj[triangle[2], triangle[0]] = 1
        adj[triangle[1], triangle[2]] = 1
        adj[triangle[2], triangle[1]] = 1
    return adj

def sample_delauney(N=20):
    """
    This function randomly generate N points uniformly on [0. 1]^2
    Computes and Returns its Delaunay triangulation (with convex hull)
        
    Arguments: 
        N: int, number of nodes
    Returns:
        points: np.array (N, 2) node position 
        tri: np.array (T, 3) triangle indices
    """
    points = sample_jittered_grid(N)
    tri = Delaunay(points).simplices
    return points, tri

"""
Functions that Generates Initial bad triangulation via randomly flipping edges in delaunay graph
"""
def orient(a, b, c):
    # twice signed area; >0 if CCW
    return (b[0]-a[0])*(c[1]-a[1]) - (b[1]-a[1])*(c[0]-a[0])

def segments_properly_intersect(p, q, r, s, eps=1e-14):
    # Excludes shared endpoints; used only in validator
    o1 = orient(p, q, r); o2 = orient(p, q, s)
    o3 = orient(r, s, p); o4 = orient(r, s, q)
    if (abs(o1) < eps and abs(o2) < eps and abs(o3) < eps and abs(o4) < eps):
        return False  # colinear case: we don't count touching/overlap here
    return (o1*o2 < -eps) and (o3*o4 < -eps)

def edge_key(i, j):  # undirected edge key
    return (i, j) if i < j else (j, i)

# ---------- adjacency helpers ----------
def build_edge_to_tris(tri):
    edge2tris = {}
    for t_idx, (a, b, c) in enumerate(tri):
        for e in (edge_key(a,b), edge_key(b,c), edge_key(c,a)):
            edge2tris.setdefault(e, []).append(t_idx)
    return edge2tris

# ---------- flipping (safe) ----------
def try_flip_edge(points, tri, e, t1, t2, eps=1e-14):
    """
    Attempt to flip diagonal 'e' shared by triangles t1 and t2.
    Only flips if the two triangles form a strictly convex quad
    and the new triangles are CCW (positive area).
    Returns True if flipped.
    """
    i, j = e
    a, b, c = tri[t1]
    d, e2, f = tri[t2]
    # find the opposite vertices k (in t1) and l (in t2)
    vs1 = {a, b, c}
    vs2 = {d, e2, f}
    if i not in vs1 or j not in vs1 or i not in vs2 or j not in vs2:
        return False  # inconsistent adjacency
    k = (vs1 - {i, j}).pop()
    l = (vs2 - {i, j}).pop()
    if k == l:
        return False

    P = points
    pi, pj, pk, pl = P[i], P[j], P[k], P[l]

    # The quad is (i,k,j,l) in some order. Require strict convexity:
    # k and l must lie on opposite sides of the edge (i,j)
    s1 = orient(pi, pj, pk)
    s2 = orient(pi, pj, pl)
    if s1 * s2 >= 0:
        return False  # not a convex quad (or degenerate)

    # Candidate new triangles (i,k,l) and (j,l,k). Must be CCW and non-degenerate.
    if orient(pi, pk, pl) <= eps:  # (i,k,l)
        return False
    if orient(pj, pl, pk) <= eps:  # (j,l,k)
        return False

    # Flip: replace the two old triangles with the two new ones
    tri[t1] = [i, k, l]
    tri[t2] = [j, l, k]
    return True

# ---------- validator (optional, but handy) ----------
def validate_triangulation(points, tri, eps=1e-14):
    P = points
    T = np.asarray(tri, dtype=int)

    # 1) positive orientation (no zero-area)
    for (a,b,c) in T:
        if orient(P[a], P[b], P[c]) <= eps:
            return False

    # 2) no duplicate triangles (as sets)
    seen = set()
    for (a,b,c) in T:
        key = tuple(sorted((a,b,c)))
        if key in seen:
            return False
        seen.add(key)

    # 3) no edge crossings between distinct triangles
    edges = []
    for (a,b,c) in T:
        edges += [(a,b), (b,c), (c,a)]
    # unique undirected edges
    edges = list({edge_key(i,j) for (i,j) in edges})

    for idx1 in range(len(edges)):
        i, j = edges[idx1]
        for idx2 in range(idx1+1, len(edges)):
            r, s = edges[idx2]
            # ignore if they share a vertex
            if len({i,j,r,s}) < 4:
                continue
            if segments_properly_intersect(P[i], P[j], P[r], P[s], eps=eps):
                return False
    return True

# ---------- main: simple, valid, low-quality ----------
def bad_triangulation_valid(points, n_flip_attempts=40, seed=None):
    """
    Produce a valid but low-quality triangulation by starting from Delaunay
    and applying a few safe diagonal flips in random convex quads.
    """
    points = np.asarray(points, dtype=float)
    if points.shape[0] < 3:
        return np.empty((0,3), dtype=int)

    tri = Delaunay(points).simplices.copy()
    rng = np.random.default_rng(seed)

    for _ in range(n_flip_attempts):
        edge2tris = build_edge_to_tris(tri)
        internal = [(e, ts) for e, ts in edge2tris.items() if len(ts) == 2]
        if not internal:
            break
        e, (t1, t2) = internal[rng.integers(len(internal))]
        try_flip_edge(points, tri, e, t1, t2)  # flips only when safe

    # (Optional) uncomment to assert validity during development
    # assert validate_triangulation(points, tri), "Triangulation became invalid!"

    return tri

def sample_bad_flipped_delaunay(N=20, n_flip_attempts=40, seed=None):
    """
    Generate N random points on [0,1]^2 and return (points, tri)
    where tri is valid but intentionally low quality.
    """
    points = sample_jittered_grid(N, seed=seed)
    tri = bad_triangulation_valid(points, n_flip_attempts=n_flip_attempts, seed=seed)
    return points, tri

"""
Very Ill-quality initial meshing via barycentric method
"""
EPS = 1e-12

# -------- geometry helpers --------
def orient(a, b, c):
    # >0 if a->b->c is CCW
    return (b[0]-a[0])*(c[1]-a[1]) - (b[1]-a[1])*(c[0]-a[0])

def ensure_ccw(P, tri):
    A, B, C = P[tri[0]], P[tri[1]], P[tri[2]]
    if orient(A, B, C) <= 0:
        tri[1], tri[2] = tri[2], tri[1]
    return tri

def barycentric(p, a, b, c):
    v0, v1, v2 = b - a, c - a, p - a
    d00, d01, d11 = np.dot(v0, v0), np.dot(v0, v1), np.dot(v1, v1)
    d20, d21 = np.dot(v2, v0), np.dot(v2, v1)
    denom = d00 * d11 - d01 * d01
    if abs(denom) < EPS:
        return None  # degenerate
    v = (d11 * d20 - d01 * d21) / denom
    w = (d00 * d21 - d01 * d20) / denom
    u = 1.0 - v - w
    return u, v, w

def classify_point_in_tri(P, p, tri, eps=1e-12):
    """Return ('inside', None) or ('edge', (i,j)) or ('outside', None).
       Edge is reported by the vertex indices (global) forming that edge."""
    a, b, c = tri
    A, B, C = P[a], P[b], P[c]
    uvw = barycentric(p, A, B, C)
    if uvw is None:
        return 'outside', None
    u, v, w = uvw

    # Strict inside
    if (u > eps) and (v > eps) and (w > eps):
        return 'inside', None

    # On-edge tests (allow tolerance)
    # On edge BC => u ~ 0; On edge CA => v ~ 0; On edge AB => w ~ 0
    if abs(u) <= eps and v >= -eps and w >= -eps:
        return 'edge', (b, c)
    if abs(v) <= eps and u >= -eps and w >= -eps:
        return 'edge', (c, a)
    if abs(w) <= eps and u >= -eps and v >= -eps:
        return 'edge', (a, b)

    return 'outside', None

# -------- adjacency helpers --------
def ekey(i, j):
    return (i, j) if i < j else (j, i)

def build_edge_to_tris(tris):
    e2t = {}
    for t_idx, (a, b, c) in enumerate(tris):
        for e in (ekey(a,b), ekey(b,c), ekey(c,a)):
            e2t.setdefault(e, []).append(t_idx)
    return e2t

# -------- main: valid, low-quality, no Delaunay --------
def bad_triangulation_unrelated(points, eps=1e-12):
    """
    Valid but low-quality triangulation (no Delaunay):
      1) Convex-hull fan from one hull vertex.
      2) Insert interior points by triangle/edge splits (planar).
    """
    P = np.asarray(points, dtype=float)
    N = P.shape[0]
    if N < 3:
        return np.empty((0, 3), dtype=int)

    # -- 1) hull fan (ConvexHull returns CCW cycle)
    hull = ConvexHull(P)
    H = hull.vertices
    hull_set = set(H.tolist())
    anchor = H[0]

    tris = []
    for i in range(1, len(H) - 1):
        tri = [anchor, H[i], H[i+1]]
        tris.append(ensure_ccw(P, tri))

    # -- 2) insert interior points
    interior = [i for i in range(N) if i not in hull_set]
    for pid in interior:
        p = P[pid]
        placed = False

        # Build adjacency fresh each insertion (simple, robust)
        e2t = build_edge_to_tris(tris)

        # First try: find a triangle strictly containing the point
        for t_idx in range(len(tris)):
            loc, edge = classify_point_in_tri(P, p, tris[t_idx], eps=eps)
            if loc == 'inside':
                a, b, c = tris[t_idx]
                # replace (a,b,c) -> (a,b,p), (b,c,p), (c,a,p)
                new_tris = [
                    ensure_ccw(P, [a, b, pid]),
                    ensure_ccw(P, [b, c, pid]),
                    ensure_ccw(P, [c, a, pid])
                ]
                tris[t_idx] = new_tris[0]
                tris.extend(new_tris[1:])
                placed = True
                break

        if placed:
            continue

        # Second try: point lies on an existing edge -> split both adjacent triangles
        # Rebuild adjacency (in case tris changed above; here it didn't, but safe)
        e2t = build_edge_to_tris(tris)
        for t_idx in range(len(tris)):
            loc, edge = classify_point_in_tri(P, p, tris[t_idx], eps=eps)
            if loc == 'edge':
                i, j = edge
                key = ekey(i, j)
                adj = e2t.get(key, [])
                if len(adj) == 1:
                    # Edge is on the hull: split the hull triangle into two
                    a, b, c = tris[t_idx]
                    # figure which edge we are on to split correctly
                    if ekey(b, c) == key:
                        # (a, [b,c])
                        tris[t_idx] = ensure_ccw(P, [a, b, pid])
                        tris.append(ensure_ccw(P, [a, pid, c]))
                    elif ekey(c, a) == key:
                        tris[t_idx] = ensure_ccw(P, [b, c, pid])
                        tris.append(ensure_ccw(P, [b, pid, a]))
                    else:  # ekey(a,b)
                        tris[t_idx] = ensure_ccw(P, [c, a, pid])
                        tris.append(ensure_ccw(P, [c, pid, b]))
                elif len(adj) == 2:
                    t1, t2 = adj
                    # Triangles share edge (i,j). Find their opposite vertices k and l.
                    a, b, c = tris[t1]
                    d, e2, f = tris[t2]
                    opp1 = (set((a, b, c)) - {i, j}).pop()
                    opp2 = (set((d, e2, f)) - {i, j}).pop()

                    # Replace t1 with (i, pid, opp1) and (pid, j, opp1) (two tris)
                    # Replace t2 with (j, pid, opp2) and (pid, i, opp2)
                    # Do it by overwriting t1 and t2, then appending two more.
                    tris[t1] = ensure_ccw(P, [i, pid, opp1])
                    tris[t2] = ensure_ccw(P, [j, pid, opp2])
                    tris.append(ensure_ccw(P, [pid, j, opp1]))
                    tris.append(ensure_ccw(P, [pid, i, opp2]))
                else:
                    # Shouldn't happen in a triangulation
                    raise RuntimeError("Non-manifold edge encountered.")

                placed = True
                break

        if not placed:
            # In general position this shouldn't happen. If it does,
            # slightly jitter the point and retry once to escape degeneracy.
            jitter = (np.random.random(2) - 0.5) * eps * 1e3
            P[pid] = p + jitter
            # restart insertion for this pid
            return bad_triangulation_unrelated(P, eps=eps)

    return np.asarray(tris, dtype=int)

# Convenience wrapper
def sample_bad_triangulation(N=20, seed=None):
    pts = sample_jittered_grid(N, seed=seed)
    tri = bad_triangulation_unrelated(pts)
    return pts, tri





