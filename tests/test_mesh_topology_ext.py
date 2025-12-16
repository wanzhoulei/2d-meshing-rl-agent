"""
Extensive tests for mesh_topology2.MeshTopology (with node/edge embeddings).

Run with:
    python test_mesh_topology2_ext.py
"""

import math
import unittest
import numpy as np

from mesh_topology2 import MeshTopology, make_square_grid

from data import *
from util import *


# ============================================================================
# Helpers
# ============================================================================

def try_sample_bad_flipped_delaunay(n_points=60, n_flip_attempts=400):
    """Try to import and call sample_bad_flipped_delaunay, else fall back."""
    try:
        from sample_bad_flipped_delaunay import sample_bad_flipped_delaunay
        pts, tri = sample_bad_flipped_delaunay(n_points, n_flip_attempts=n_flip_attempts)
        return pts, tri, True
    except Exception:
        pts, tri = make_square_grid(6, 6)
        return pts, tri, False


def triangle_mr_quality(points: np.ndarray, tri: np.ndarray) -> np.ndarray:
    """
    Brute-force mean-ratio triangle quality, same formula as in MeshTopology.
    q ∈ [0,1].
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
        # 2 * area = |orient(Pa,Pb,Pc)|
        area2 = abs((Pb[0]-Pa[0])*(Pc[1]-Pa[1]) - (Pb[1]-Pa[1])*(Pc[0]-Pa[0]))
        area = 0.5 * area2
        q[t] = (4.0 * root3 * area) / denom
    return np.clip(q, 0.0, 1.0)


def brute_force_candidate_mask(topo: MeshTopology) -> np.ndarray:
    """Recompute flippability for all edges."""
    U = topo.U_edge_index.shape[1]
    mask = np.zeros((U,), dtype=bool)
    for u in range(U):
        mask[u] = topo._flippable(u)
    return mask


def adjacency_lists(topo: MeshTopology):
    """Return edges_by_node, tris_by_node."""
    N = topo.points.shape[0]
    U = topo.U_edge_index.shape[1]
    T = topo.tri.shape[0]
    edges_by_node = [[] for _ in range(N)]
    tris_by_node  = [[] for _ in range(N)]
    for u in range(U):
        a = int(topo.U_edge_index[0, u])
        b = int(topo.U_edge_index[1, u])
        edges_by_node[a].append(u)
        edges_by_node[b].append(u)
    for t in range(T):
        a, b, c = map(int, topo.tri[t])
        tris_by_node[a].append(t)
        tris_by_node[b].append(t)
        tris_by_node[c].append(t)
    return edges_by_node, tris_by_node


def check_edge_features_consistency(topo: MeshTopology, atol: float = 1e-6):
    """
    Check that edge scalars (boundary flag, flippable flag, min incident MR)
    agree with brute-force definitions.
    """
    U_idx = topo.U_edge_index
    edge2tri = topo.edge2tri
    cand = topo.candidate_mask
    edge_feat = topo.edge_feat
    tri_q = topo.tri_quality

    U = U_idx.shape[1]
    F_edge = edge_feat.shape[1]
    assert F_edge >= 3
    K = F_edge - 3  # RBF dims

    for u in range(U):
        t0, t1 = edge2tri[u]
        ef = edge_feat[u]

        # boundary flag
        boundary_flag = (t1 == -1)
        exp_boundary = 1.0 if boundary_flag else 0.0
        assert abs(ef[K + 0] - exp_boundary) < atol

        # flippable flag
        flippable = bool(cand[u])
        exp_flippable = 1.0 if flippable else 0.0
        assert abs(ef[K + 1] - exp_flippable) < atol

        # min incident MR
        if t0 == -1 and t1 == -1:
            exp_min_mr = 0.0
        elif t1 == -1:
            exp_min_mr = float(tri_q[t0])
        else:
            exp_min_mr = float(min(tri_q[t0], tri_q[t1]))
        assert abs(ef[K + 2] - exp_min_mr) < atol + 1e-7

    # RBF part in [0, 1]
    rbf = edge_feat[:, :K]
    assert np.all(rbf >= -1e-6) and np.all(rbf <= 1.0 + 1e-6)


def check_node_features_consistency(topo: MeshTopology, atol: float = 1e-6):
    """
    Check node features:
      [deg, min_len/ℓ, mean_len/ℓ, max_len/ℓ, mean_MR, min_MR]
    """
    node_feat = topo.node_feat
    N = topo.points.shape[0]
    l_mean = topo.l_mean_graph if getattr(topo, "l_mean_graph", 0.0) > 1e-16 else 1.0

    edges_by_node, tris_by_node = adjacency_lists(topo)

    for v in range(N):
        feat = node_feat[v]
        deg_exp = len(edges_by_node[v])    # degree
        assert abs(feat[0] - deg_exp) < atol

        e_list = edges_by_node[v]
        t_list = tris_by_node[v]

        if deg_exp > 0:
            lens = topo.edge_lengths[e_list]
            mn   = float(lens.min() / l_mean)
            mean = float(lens.mean() / l_mean)
            mx   = float(lens.max() / l_mean)
        else:
            mn = mean = mx = 0.0

        if len(t_list) > 0:
            qvals = topo.tri_quality[t_list]
            mr_mean = float(qvals.mean())
            mr_min  = float(qvals.min())
        else:
            mr_mean = mr_min = 0.0

        assert abs(feat[1] - mn)      < 1e-5
        assert abs(feat[2] - mean)    < 1e-5
        assert abs(feat[3] - mx)      < 1e-5
        assert abs(feat[4] - mr_mean) < 1e-5
        assert abs(feat[5] - mr_min)  < 1e-5


def check_tri_quality_consistency(topo: MeshTopology, rtol: float = 1e-6, atol: float = 1e-6):
    """Compare stored tri_quality with brute-force MR quality."""
    q_bf = triangle_mr_quality(topo.points, topo.tri)
    assert np.allclose(q_bf, topo.tri_quality, rtol=rtol, atol=atol)


def rigid_transform(points: np.ndarray, angle_rad: float, tx: float, ty: float) -> np.ndarray:
    """Apply a 2D rotation + translation."""
    R = np.array([
        [math.cos(angle_rad), -math.sin(angle_rad)],
        [math.sin(angle_rad),  math.cos(angle_rad)],
    ], dtype=np.float64)
    out = (R @ points.T).T
    out[:, 0] += tx
    out[:, 1] += ty
    return out


# ============================================================================
# TestCase
# ============================================================================

class TestMeshTopology2Ext(unittest.TestCase):

    def test_build_and_basic_invariants(self):
        pts, tri, used_bad = try_sample_bad_flipped_delaunay()
        topo = MeshTopology(pts, tri, morton_order=True, rbf_K=16)

        N = pts.shape[0]
        T = tri.shape[0]
        U = topo.U_edge_index.shape[1]

        # Basic shapes
        self.assertEqual(topo.tri.shape, (T, 3))
        self.assertEqual(topo.tri2edge.shape, (T, 3))
        self.assertEqual(topo.edge2tri.shape, (U, 2))
        self.assertEqual(topo.opp.shape,      (U, 2))
        self.assertEqual(topo.candidate_mask.shape, (U,))
        self.assertEqual(topo.edge_lengths.shape, (U,))
        self.assertEqual(topo.edge_feat.shape[0], U)
        self.assertEqual(topo.node_feat.shape[0], N)
        self.assertEqual(topo.tri_quality.shape, (T,))

        # U_edge_index must store i<j and agree with edge_id
        for u in range(U):
            i = int(topo.U_edge_index[0, u])
            j = int(topo.U_edge_index[1, u])
            self.assertLess(i, j)
            self.assertIn((i, j), topo.edge_id)
            self.assertEqual(topo.edge_id[(i, j)], u)

        # boundary edges must be non-flippable
        for u in range(U):
            t0, t1 = topo.edge2tri[u]
            if t1 == -1:
                self.assertFalse(topo.candidate_mask[u])

        print("[OK] basic build + invariants")

    def test_feature_consistency_initial(self):
        pts, tri, _ = try_sample_bad_flipped_delaunay()
        topo = MeshTopology(pts, tri, morton_order=True, rbf_K=12)

        # edge_lengths vs geometry
        i = topo.U_edge_index[0]
        j = topo.U_edge_index[1]
        diff = topo.points[i] - topo.points[j]
        dist = np.linalg.norm(diff, axis=1)
        self.assertTrue(np.allclose(dist, topo.edge_lengths, rtol=1e-6, atol=1e-6))

        # triangle quality
        check_tri_quality_consistency(topo)

        # edge + node features
        check_edge_features_consistency(topo)
        check_node_features_consistency(topo)

        print("[OK] initial feature consistency")

    def test_random_flips_with_feature_checks(self):
        rng = np.random.default_rng(0)
        pts, tri, _ = try_sample_bad_flipped_delaunay(n_points=80, n_flip_attempts=500)
        topo = MeshTopology(pts, tri, morton_order=True, rbf_K=16)

        U = topo.U_edge_index.shape[1]
        flips_done = 0
        max_flips = 300

        for step in range(max_flips):
            valid_edges = np.flatnonzero(topo.candidate_mask)
            if valid_edges.size == 0:
                break
            u = int(rng.choice(valid_edges))
            topo.apply_flip(u)
            flips_done += 1

            # Local sanity check
            topo._sanity_check_local(u)

            # Every 20 flips, do global checks and feature checks
            if flips_done % 20 == 0:
                topo._sanity_check()
                bf = brute_force_candidate_mask(topo)
                self.assertTrue(np.array_equal(bf, topo.candidate_mask),
                                "Global candidate_mask mismatch after flips.")
                check_tri_quality_consistency(topo)
                check_edge_features_consistency(topo)
                check_node_features_consistency(topo)

        print(f"[OK] random flips with checks – performed {flips_done} flips")

    def test_rbf_consistency_on_grid(self):
        """
        On a regular grid, many edges have exactly the same length.
        We expect their RBF encodings (first K dims of edge_feat) to match.
        """
        pts, tri = make_square_grid(6, 6)
        topo = MeshTopology(pts, tri, morton_order=True, rbf_K=10)

        edge_lengths = topo.edge_lengths
        edge_feat = topo.edge_feat
        K = edge_feat.shape[1] - 3

        # Group edges by quantized length
        quant = np.round(edge_lengths / (edge_lengths.mean() + 1e-12), decimals=6)
        groups = {}
        for u, qv in enumerate(quant):
            groups.setdefault(qv, []).append(u)

        # For all groups with >= 3 edges, check RBF equality
        for _, edges in groups.items():
            if len(edges) < 3:
                continue
            ref = edge_feat[edges[0], :K]
            for u in edges[1:]:
                diff = np.abs(ref - edge_feat[u, :K]).max()
                self.assertLess(diff, 1e-5)

        print("[OK] RBF consistency on grid")

    def test_rigid_transform_invariance(self):
        """
        Check that geometric quantities (edge_lengths, tri_quality, flags, scalar
        features) are invariant under rigid transforms (rotation+translation).
        """
        pts, tri, _ = try_sample_bad_flipped_delaunay(n_points=50, n_flip_attempts=300)
        topo0 = MeshTopology(pts, tri, morton_order=True, rbf_K=8)

        # Apply a rigid transform
        angle = 0.7
        tx, ty = 0.3, -0.4
        pts2 = rigid_transform(pts, angle, tx, ty)
        topo1 = MeshTopology(pts2, tri.copy(), morton_order=True, rbf_K=8)

        # Triangles are indexed the same, so tri_quality must match
        self.assertTrue(np.allclose(topo0.tri_quality, topo1.tri_quality, rtol=1e-6, atol=1e-6))

        # Candidate mask & scalar edge features must match per (i,j) key.
        # Because morton ordering can differ, we match via edge_id dict.
        # For each edge (i,j) in topo0:
        F_edge = topo0.edge_feat.shape[1]
        K = F_edge - 3  # RBF dims

        for (i, j), u0 in topo0.edge_id.items():
            u1 = topo1.edge_id[(i, j)]

            # edge length (single scalar)
            self.assertAlmostEqual(topo0.edge_lengths[u0], topo1.edge_lengths[u1], places=6)

            # candidate mask
            self.assertEqual(bool(topo0.candidate_mask[u0]), bool(topo1.candidate_mask[u1]))

            # scalar context part of edge features (boundary, flippable, min-MR)
            f0 = topo0.edge_feat[u0, K:]
            f1 = topo1.edge_feat[u1, K:]
            self.assertTrue(np.allclose(f0, f1, rtol=1e-6, atol=1e-6))

        # Node features: degree and MR stats should match per-node index.
        self.assertTrue(np.allclose(topo0.node_feat, topo1.node_feat, rtol=1e-6, atol=1e-6))

        print("[OK] rigid transform invariance checks")


# ============================================================================
# Main
# ============================================================================

if __name__ == "__main__":
    unittest.main(verbosity=2)
