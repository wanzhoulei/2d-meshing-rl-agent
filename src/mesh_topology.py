from __future__ import annotations

from util import *
from data import * 
import numpy as np
import math

# =========================
# Utilities
# =========================

def third_vertex(tri_row: np.ndarray, a: int, b: int) -> int:
    """Return the vertex in tri_row that is not a or b."""
    x, y, z = int(tri_row[0]), int(tri_row[1]), int(tri_row[2])
    if x != a and x != b: return x
    if y != a and y != b: return y
    return z

def orient(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    """2D signed area (cross) of (a-p) x (b-p)."""
    return (a[0]-p[0])*(b[1]-p[1]) - (a[1]-p[1])*(b[0]-p[0])

def morton_codes(points: np.ndarray, U_edge_index: np.ndarray) -> np.ndarray:
    """64-bit Morton code of edge midpoints (normalize to [0,1]^2)."""
    i = U_edge_index[0]; j = U_edge_index[1]
    mids = 0.5*(points[i] + points[j])
    mins = mids.min(axis=0); maxs = mids.max(axis=0)
    span = np.maximum(maxs - mins, 1e-12)
    uv = (mids - mins) / span
    q = np.clip((uv * (2**32 - 1)).astype(np.uint32), 0, 2**32-1)
    x = q[:,0].astype(np.uint64); y = q[:,1].astype(np.uint64)

    def part1by1(n):
        n = (n | (n << 16)) & 0x0000FFFF0000FFFF
        n = (n | (n << 8))  & 0x00FF00FF00FF00FF
        n = (n | (n << 4))  & 0x0F0F0F0F0F0F0F0F
        n = (n | (n << 2))  & 0x3333333333333333
        n = (n | (n << 1))  & 0x5555555555555555
        return n

    mx = part1by1(x); my = part1by1(y)
    return (mx << 1) | my

def make_square_grid(nx: int, ny: int) -> tuple[np.ndarray, np.ndarray]:
    """Unit square grid [0,1]^2 with nx*ny cells, 2 triangles per cell."""
    xs = np.linspace(0.0, 1.0, nx+1)
    ys = np.linspace(0.0, 1.0, ny+1)
    X, Y = np.meshgrid(xs, ys, indexing='xy')
    points = np.stack([X.ravel(), Y.ravel()], axis=1)  # (N,2)
    def vid(ix, iy): return iy*(nx+1) + ix
    tris = []
    for iy in range(ny):
        for ix in range(nx):
            a = vid(ix, iy)
            b = vid(ix+1, iy)
            c = vid(ix, iy+1)
            d = vid(ix+1, iy+1)
            if (ix + iy) % 2 == 0:
                tris.append([a, b, c])
                tris.append([b, d, c])
            else:
                tris.append([a, d, c])
                tris.append([a, b, d])
    tri = np.array(tris, dtype=np.int32)
    return points, tri

# --- NEW: triangle MR (mean ratio) quality -----------------

def triangle_mr_quality(points: np.ndarray, tri: np.ndarray) -> np.ndarray:
    """
    Mean-ratio triangle quality in [0,1].
    q = 4*sqrt(3)*Area / (sum(edge_length^2))
    """
    T = tri.shape[0]
    q = np.zeros((T,), dtype=np.float64)
    root3 = math.sqrt(3.0)
    for t in range(T):
        a, b, c = tri[t]
        Pa, Pb, Pc = points[a], points[b], points[c]
        ab = Pb - Pa
        bc = Pc - Pb
        ca = Pa - Pc
        la2 = np.dot(ab, ab)
        lb2 = np.dot(bc, bc)
        lc2 = np.dot(ca, ca)
        denom = la2 + lb2 + lc2
        if denom <= 1e-16:
            q[t] = 0.0
            continue
        area2 = abs(orient(Pa, Pb, Pc))  # 2*Area
        area = 0.5 * area2
        q[t] = (4.0 * root3 * area) / denom
    # clip to [0,1] for numerical safety
    return np.clip(q, 0.0, 1.0)

# =========================
# Core topology builder
# =========================

class MeshTopology:
    """
    Maintains undirected edge topology with O(1) flippability updates.

    Public (NumPy):
      points      : (N,2) float64
      tri         : (T,3) int32
      U_edge_index: (2,U) int32          # undirected edges (i<j), fixed length/order
      edge_id     : dict[(i,j)->u]
      tri2edge    : (T,3) int32
      edge2tri    : (U,2) int32          # (t0,t1) or (t,-1) for boundary
      opp         : (U,2)  int32         # opposite vertices (w0,w1) or (-1,-1)
      upd_list    : (U,5)  int32         # ≤5 edges to refresh after flipping u
      upd_len     : (U,)   int32
      candidate_mask : (U,) bool         # interior + convex quad

      # --- NEW:
      edge_feat   : (U, K+3) float64     # [RBF_K, boundary_flag, flippable_flag, min_incident_MR]
      node_feat   : (N, 6) float64       # [deg, min/mean/max len / l~, mean MR, min MR]
      tri_quality : (T,) float64         # MR quality per triangle
      edge_lengths: (U,) float64         # current edge lengths
      l_mean_graph: float                # current mean edge length \tilde{l}
      l_mean_global: float               # fixed expected length \tilde{l}_g
    """

    def __init__(self,
                 points: np.ndarray,
                 tri: np.ndarray,
                 morton_order: bool = True,
                 rbf_K: int = 16):
        """
        Arguments:
            points: (N,2) float
            tri   : (T,3) int
            morton_order: whether to reorder edges by Morton code
            rbf_K : number of RBF basis functions for edge lengths (K)
        """
        assert points.ndim==2 and points.shape[1]==2, "points must be (N,2)"
        assert tri.ndim==2 and tri.shape[1]==3, "tri must be (T,3)"
        self.points = np.asarray(points, dtype=np.float64)
        self.tri = np.asarray(tri, dtype=np.int32)

        N = self.points.shape[0]
        self.rbf_K = int(rbf_K)

        # --- NEW: global expected length \tilde{l}_g = sqrt(Area / N) ---
        # Approximate Area by bounding box area
        mins = self.points.min(axis=0)
        maxs = self.points.max(axis=0)
        span = np.maximum(maxs - mins, 1e-12)
        area_est = float(span[0] * span[1])
        self.l_mean_global = math.sqrt(area_est / max(N, 1))

        # RBF centers and gamma fixed for life of this object
        if self.rbf_K <= 1:
            c_max = 3.0 * self.l_mean_global
            self.rbf_centers = np.array([0.5 * c_max], dtype=np.float64)
            self.rbf_sigma   = c_max if c_max > 0 else 1.0
        else:
            c_max = 3.0 * self.l_mean_global
            self.rbf_centers = np.linspace(0.0, c_max, self.rbf_K, dtype=np.float64)
            self.rbf_sigma   = (c_max / (self.rbf_K - 1)) if c_max > 0 else 1.0
        self.rbf_gamma = 1.0 / (2.0 * self.rbf_sigma * self.rbf_sigma)

        (self.U_edge_index,
         self.edge_id,
         self.tri2edge,
         self.edge2tri,
         self.opp) = self._build_edges_and_incidence()

        if morton_order:
            self._apply_morton_order()

        self.upd_list, self.upd_len = self._precompute_update_lists()
        self.candidate_mask = self._compute_candidate_mask()

        # --- NEW: build triangle qualities and node/edge features ---
        self.tri_quality = triangle_mr_quality(self.points, self.tri)  # (T,)
        self._rebuild_features()

        self._sanity_check()

    # ---- builders ----

    def _build_edges_and_incidence(self):
        T = self.tri.shape[0]
        edge_id = {}
        U_pairs = []
        tri2edge = np.empty((T,3), dtype=np.int32)

        # A) edges + tri2edge
        for t,(a,b,c) in enumerate(self.tri):
            pairs = [(a,b),(b,c),(c,a)]
            eids  = []
            for x,y in pairs:
                i,j = (x,y) if x<y else (y,x)
                key = (i,j)
                if key not in edge_id:
                    edge_id[key] = len(U_pairs)
                    U_pairs.append(key)
                eids.append(edge_id[key])
            tri2edge[t] = eids

        U_edge_index = np.array(U_pairs, dtype=np.int32).T  # (2,U)
        U = U_edge_index.shape[1]

        # B) edge2tri
        edge2tri = -np.ones((U,2), dtype=np.int32)
        fill = np.zeros(U, dtype=np.int8)
        for t,(a,b,c) in enumerate(self.tri):
            for (x,y) in [(a,b),(b,c),(c,a)]:
                i,j = (x,y) if x<y else (y,x)
                u = edge_id[(i,j)]
                edge2tri[u, fill[u]] = t
                fill[u] += 1

        # C) opp
        opp = -np.ones((U,2), dtype=np.int32)
        for u in range(U):
            t0,t1 = edge2tri[u]
            if t1 != -1:
                p,q = U_edge_index[:,u]
                w0 = third_vertex(self.tri[t0], p, q)
                w1 = third_vertex(self.tri[t1], p, q)
                opp[u] = (w0, w1)

        return U_edge_index, edge_id, tri2edge, edge2tri, opp

    def _apply_morton_order(self):
        """Reorder edges by Morton code; remap all edge-id arrays consistently."""
        U = self.U_edge_index.shape[1]
        codes = morton_codes(self.points, self.U_edge_index)
        perm = np.argsort(codes)
        inv  = np.empty_like(perm); inv[perm] = np.arange(U)

        self.U_edge_index = self.U_edge_index[:, perm]
        self.edge2tri     = self.edge2tri[perm]
        self.opp          = self.opp[perm]
        self.tri2edge     = inv[self.tri2edge]

        # Rebuild edge_id map to reflect new ids
        self.edge_id = {}
        for u in range(U):
            i, j = int(self.U_edge_index[0,u]), int(self.U_edge_index[1,u])
            self.edge_id[(i,j)] = u

    def _precompute_update_lists(self):
        """For each edge u, store up to 5 edges whose flippability can change when u flips."""
        U = self.U_edge_index.shape[1]
        upd_list = np.zeros((U,5), dtype=np.int32)
        upd_len  = np.zeros((U,), dtype=np.int32)

        for u in range(U):
            t0, t1 = self.edge2tri[u]
            if t1 == -1:
                upd_len[u] = 0
                upd_list[u].fill(u)  # harmless padding
                continue
            p, q = self.U_edge_index[:,u]
            w0, w1 = self.opp[u]
            nbr_pairs = {
                (min(p,w0), max(p,w0)),
                (min(q,w0), max(q,w0)),
                (min(p,w1), max(p,w1)),
                (min(q,w1), max(q,w1)),
            }
            ids = [u]
            for key in nbr_pairs:
                ids.append(self.edge_id[key])
            # dedup preserving order
            seen = set(); ids_dedup = []
            for v in ids:
                if v not in seen:
                    ids_dedup.append(v); seen.add(v)
            L = len(ids_dedup)
            upd_len[u] = L
            upd_list[u, :L] = ids_dedup
            if L < 5:
                upd_list[u, L:] = u
        return upd_list, upd_len

    def _flippable(self, u: int, eps: float = 1e-12) -> bool:
        """Rule: interior AND convex quad (strict)."""
        t0,t1 = self.edge2tri[u]
        if t1 == -1:
            return False
        p, q = self.U_edge_index[:,u]
        w0, w1 = self.opp[u]
        Pp, Pq, Pw0, Pw1 = self.points[p], self.points[q], self.points[w0], self.points[w1]
        s1 = orient(Pp, Pq, Pw0); s2 = orient(Pp, Pq, Pw1)
        s3 = orient(Pw0, Pw1, Pp); s4 = orient(Pw0, Pw1, Pq)
        if min(abs(s1),abs(s2),abs(s3),abs(s4)) < eps:
            return False
        return (s1*s2 < 0.0) and (s3*s4 < 0.0)

    def _compute_candidate_mask(self) -> np.ndarray:
        U = self.U_edge_index.shape[1]
        cand = np.zeros((U,), dtype=bool)
        for u in range(U):
            cand[u] = self._flippable(u)
        return cand

    # --- NEW: feature builder -----------------------------------

    def _rebuild_features(self):
        """
        Recompute:
          - edge_lengths (U,)
          - l_mean_graph (scalar)
          - tri_quality (if needed)
          - edge_feat  (U, K+3)
          - node_feat  (N, 6)
        Called at init and after each flip.
        """
        N = self.points.shape[0]
        U = self.U_edge_index.shape[1]
        T = self.tri.shape[0]

        # Edge lengths
        i = self.U_edge_index[0]
        j = self.U_edge_index[1]
        diff = self.points[i] - self.points[j]           # (U,2)
        self.edge_lengths = np.linalg.norm(diff, axis=1) # (U,)
        if U > 0:
            self.l_mean_graph = float(self.edge_lengths.mean())
        else:
            self.l_mean_graph = 1.0

        # Triangle MR quality (already computed in __init__, but recompute in case tri changed)
        self.tri_quality = triangle_mr_quality(self.points, self.tri)  # (T,)

        # Edge features: [RBF_K, boundary_flag, flippable_flag, min_incident_MR]
        edge_feat = np.zeros((U, self.rbf_K + 3), dtype=np.float64)
        centers = self.rbf_centers
        gamma   = self.rbf_gamma
        for u in range(U):
            lu = self.edge_lengths[u]
            # RBF on absolute length
            edge_feat[u, :self.rbf_K] = np.exp(-gamma * (lu - centers)**2)
            # boundary / flippable
            t0, t1 = self.edge2tri[u]
            boundary_flag = (t1 == -1)
            flippable_flag = bool(self.candidate_mask[u])
            # incident MR
            if t0 == -1 and t1 == -1:
                min_mr = 0.0
            elif t1 == -1:
                min_mr = float(self.tri_quality[t0])
            else:
                q0 = float(self.tri_quality[t0])
                q1 = float(self.tri_quality[t1])
                min_mr = min(q0, q1)
            edge_feat[u, self.rbf_K + 0] = 1.0 if boundary_flag else 0.0
            edge_feat[u, self.rbf_K + 1] = 1.0 if flippable_flag else 0.0
            edge_feat[u, self.rbf_K + 2] = min_mr
        self.edge_feat = edge_feat

        # Node features: [deg, min len/l~, mean len/l~, max len/l~, mean MR, min MR]
        node_feat = np.zeros((N, 6), dtype=np.float64)
        # Build adjacency lists
        edges_by_node = [[] for _ in range(N)]
        tris_by_node  = [[] for _ in range(N)]
        for u in range(U):
            a = int(self.U_edge_index[0,u])
            b = int(self.U_edge_index[1,u])
            edges_by_node[a].append(u)
            edges_by_node[b].append(u)
        for t in range(T):
            a,b,c = map(int, self.tri[t])
            tris_by_node[a].append(t)
            tris_by_node[b].append(t)
            tris_by_node[c].append(t)

        l_norm_denom = self.l_mean_graph if self.l_mean_graph > 1e-16 else 1.0
        for v in range(N):
            e_list = edges_by_node[v]
            t_list = tris_by_node[v]
            deg = len(e_list)
            node_feat[v,0] = deg
            if deg > 0:
                lens = self.edge_lengths[e_list]
                node_feat[v,1] = float(lens.min() / l_norm_denom)
                node_feat[v,2] = float(lens.mean() / l_norm_denom)
                node_feat[v,3] = float(lens.max() / l_norm_denom)
            else:
                node_feat[v,1:4] = 0.0
            if len(t_list) > 0:
                qvals = self.tri_quality[t_list]
                node_feat[v,4] = float(qvals.mean())
                node_feat[v,5] = float(qvals.min())
            else:
                node_feat[v,4:] = 0.0

        self.node_feat = node_feat

    # =========================
    # Public mutation
    # =========================

    def _third_not_ab(self, t: int, a: int, b: int) -> int:
        """Return the vertex in tri[t] that is not a or b (no trust in cached opp)."""
        A, B, C = map(int, self.tri[t])
        if A != a and A != b: return A
        if B != a and B != b: return B
        return C

    def _recompute_opp_for_edge(self, u: int):
        """Recompute opp[u] from current triangles."""
        t0, t1 = self.edge2tri[u]
        if t1 == -1:
            self.opp[u] = (-1, -1)
            return
        a, b = int(self.U_edge_index[0, u]), int(self.U_edge_index[1, u])
        w0 = self._third_not_ab(t0, a, b)
        w1 = self._third_not_ab(t1, a, b)
        self.opp[u] = (w0, w1)

    def _ensure_edge2tri_has(self, eid: int, t: int):
        """Make sure edge2tri[eid] contains triangle t (insert or replace -1)."""
        a, b = int(self.U_edge_index[0, eid]), int(self.U_edge_index[1, eid])
        # tri t must contain a and b
        va = set(map(int, self.tri[t]))
        assert a in va and b in va, f"Triangle {t} does not contain endpoints of edge {eid}."
        t0, t1 = int(self.edge2tri[eid,0]), int(self.edge2tri[eid,1])
        if t0 == t or t1 == t:
            return
        if t0 == -1:
            self.edge2tri[eid,0] = t
        elif t1 == -1:
            self.edge2tri[eid,1] = t
        else:
            # If both slots are used but one is wrong (can happen after flips), replace the farther one.
            # Prefer to keep the slot that also exists in the other triangle of this edge.
            # Here we conservatively overwrite slot 0.
            self.edge2tri[eid,0] = t

    def _rewire_edge2tri_local(self, t0: int, t1: int):
        """Rebuild edge2tri for all edges belonging to triangles t0 and t1."""
        local_edges = set(self.tri2edge[t0].tolist() + self.tri2edge[t1].tolist())
        for eid in local_edges:
            eid = int(eid)
            # Clear any wrong refs to t0/t1 first
            for slot in (0,1):
                tt = int(self.edge2tri[eid,slot])
                if tt != -1:
                    a, b = int(self.U_edge_index[0, eid]), int(self.U_edge_index[1, eid])
                    verts = set(map(int, self.tri[tt]))
                    if not (a in verts and b in verts):
                        self.edge2tri[eid,slot] = -1
            # Now ensure both triangles that actually contain this edge are present
            # Check t0
            a, b = int(self.U_edge_index[0, eid]), int(self.U_edge_index[1, eid])
            verts0 = set(map(int, self.tri[t0]))
            if a in verts0 and b in verts0:
                self._ensure_edge2tri_has(eid, t0)
            # Check t1
            verts1 = set(map(int, self.tri[t1]))
            if a in verts1 and b in verts1:
                self._ensure_edge2tri_has(eid, t1)

    def apply_flip(self, u: int):
        t0, t1 = self.edge2tri[u]
        assert t1 != -1, "Cannot flip boundary edge."
    
        # --- capture affected edges BEFORE the flip ---
        pre_edges = set(self.tri2edge[t0].tolist() + self.tri2edge[t1].tolist())
    
        # ----- robust flip body -----
        p, q = int(self.U_edge_index[0, u]), int(self.U_edge_index[1, u])
        w0 = self._third_not_ab(t0, p, q)
        w1 = self._third_not_ab(t1, p, q)
    
        def edge_id_in_triangle(t: int, a: int, b: int) -> int:
            A, B = (a, b) if a < b else (b, a)
            for eid in self.tri2edge[t]:
                i = int(self.U_edge_index[0, eid]); j = int(self.U_edge_index[1, eid])
                if i == A and j == B:
                    return int(eid)
            raise RuntimeError(f"Triangle {t} does not contain edge ({A},{B}).")
    
        e_pw0 = edge_id_in_triangle(t0, p, w0)
        e_qw0 = edge_id_in_triangle(t0, q, w0)
        e_pw1 = edge_id_in_triangle(t1, p, w1)
        e_qw1 = edge_id_in_triangle(t1, q, w1)
    
        old_key = (min(p, q), max(p, q))
        new_key = (min(w0, w1), max(w0, w1))
        if new_key in self.edge_id and self.edge_id[new_key] != u:
            raise RuntimeError("Flip would create a duplicate existing edge; invalid connectivity.")
    
        del self.edge_id[old_key]
        self.edge_id[new_key] = u
        self.U_edge_index[0, u], self.U_edge_index[1, u] = new_key[0], new_key[1]
    
        # rewrite triangles
        self.tri[t0] = np.array([w0, w1, p], dtype=np.int32)
        self.tri[t1] = np.array([w1, w0, q], dtype=np.int32)
    
        # set tri2edge explicitly
        self.tri2edge[t0, 0] = u
        self.tri2edge[t0, 1] = e_pw1
        self.tri2edge[t0, 2] = e_pw0
        self.tri2edge[t1, 0] = u
        self.tri2edge[t1, 1] = e_qw0
        self.tri2edge[t1, 2] = e_qw1
    
        # keep edge2tri consistent locally
        self._rewire_edge2tri_local(t0, t1)
    
        # recompute opp for edges touching t0 ∪ t1
        post_edges = set(self.tri2edge[t0].tolist() + self.tri2edge[t1].tolist())
        local_edges = pre_edges | post_edges
        for ve in local_edges:
            self._recompute_opp_for_edge(int(ve))
    
        # refresh candidate_mask for the union (dynamic, no stale upd_list)
        for ve in local_edges:
            self.candidate_mask[int(ve)] = self._flippable(int(ve))
    
        # optional local check
        self._sanity_check_local(u)

        # --- NEW: rebuild node/edge features globally after topology change ---
        self._rebuild_features()

    # =========================
    # Sanity checks
    # =========================

    def _sanity_check(self):
        """Global invariants at build time."""
        U = self.U_edge_index.shape[1]
        for u in range(U):
            i,j = int(self.U_edge_index[0,u]), int(self.U_edge_index[1,u])
            assert i<j, "U_edge_index must store i<j"
            assert self.edge_id[(i,j)] == u, "edge_id mismatch"
        assert self.edge2tri.shape == (U,2)
        for u in range(U):
            t0,t1 = self.edge2tri[u]
            w0,w1 = self.opp[u]
            if t1 == -1:
                assert w0==-1 and w1==-1, "boundary edge should have (-1,-1) opp"
            else:
                assert w0!=-1 and w1!=-1, "interior edge must have two opposite vertices"

    def _sanity_check_local(self, u: int):
        """Local checks after a flip."""
        i,j = int(self.U_edge_index[0,u]), int(self.U_edge_index[1,u])
        assert (i,j) in self.edge_id and self.edge_id[(i,j)] == u
        # recompute brute-force masks for the small neighborhood and compare
        neigh = []
        L = int(self.upd_len[u])
        for k in range(L):
            neigh.append(int(self.upd_list[u,k]))
        for v in set(neigh):
            bf = self._flippable(v)
            assert bf == self.candidate_mask[v], "candidate_mask desync in local neighborhood"
