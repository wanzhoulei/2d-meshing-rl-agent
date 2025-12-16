import numpy as np

from mesh_topology2 import MeshTopology, make_square_grid
import numpy as np
from data import *
from util import *

# -----------------------------------------------------------------------------
# Helper: build a reasonably "bad" mesh if generator is available,
#         otherwise fall back to a regular grid.
# -----------------------------------------------------------------------------

def _build_topology(rbf_K: int = 16) -> MeshTopology:
    try:
        from sample_bad_flipped_delaunay import sample_bad_flipped_delaunay
        pts, tri = sample_bad_flipped_delaunay(60, n_flip_attempts=400)
    except Exception:
        pts, tri = make_square_grid(6, 6)
    topo = MeshTopology(pts, tri, morton_order=True, rbf_K=rbf_K)
    return topo

# -----------------------------------------------------------------------------
# Helper: brute-force recomputation of expected scalar features
# -----------------------------------------------------------------------------

def _triangle_mr_quality(points: np.ndarray, tri: np.ndarray) -> np.ndarray:
    """Mean-ratio triangle quality, same formula as in mesh_topology2."""
    import math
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
        # 2*Area = |orient(Pa,Pb,Pc)|
        area2 = abs((Pb[0]-Pa[0])*(Pc[1]-Pa[1]) - (Pb[1]-Pa[1])*(Pc[0]-Pa[0]))
        area = 0.5 * area2
        q[t] = (4.0 * root3 * area) / denom
    return np.clip(q, 0.0, 1.0)

def _verify_features(topo: MeshTopology, atol: float = 1e-6):
    """
    Check:
      - shapes of edge_feat, node_feat, tri_quality
      - edge_lengths vs geometry
      - edge_feat's boundary / flippable / min-MR fields
      - node_feat's degree / length stats / MR stats
      - tri_quality vs brute-force
    """
    points = topo.points
    tri    = topo.tri
    U_idx  = topo.U_edge_index
    edge2tri = topo.edge2tri
    cand  = topo.candidate_mask

    N = points.shape[0]
    T = tri.shape[0]
    U = U_idx.shape[1]

    # Shapes
    assert topo.tri2edge.shape == (T, 3)
    assert topo.edge2tri.shape == (U, 2)
    assert topo.opp.shape      == (U, 2)
    assert topo.edge_feat.shape[0] == U
    assert topo.node_feat.shape[0] == N
    assert topo.tri_quality.shape  == (T,)
    assert topo.edge_lengths.shape == (U,)

    # RBF dimension K
    F_edge = topo.edge_feat.shape[1]
    assert F_edge >= 3
    K = F_edge - 3        # K RBFs + 3 scalar contexts

    # --- Check edge_lengths vs geometry ---
    i = U_idx[0]
    j = U_idx[1]
    diff = points[i] - points[j]
    dist = np.linalg.norm(diff, axis=1)
    assert np.allclose(dist, topo.edge_lengths, rtol=1e-6, atol=1e-6)

    # --- Check tri_quality vs brute-force ---
    q_bf = _triangle_mr_quality(points, tri)
    assert np.allclose(q_bf, topo.tri_quality, rtol=1e-6, atol=1e-6)

    # --- Check edge_feat's scalar fields ---
    for u in range(U):
        t0, t1 = edge2tri[u]
        boundary_flag = (t1 == -1)
        flippable_flag = bool(cand[u])
        if t0 == -1 and t1 == -1:
            min_mr = 0.0
        elif t1 == -1:
            min_mr = float(topo.tri_quality[t0])
        else:
            min_mr = float(min(topo.tri_quality[t0], topo.tri_quality[t1]))

        ef = topo.edge_feat[u]

        # boundary flag
        assert abs(ef[K + 0] - (1.0 if boundary_flag else 0.0)) < atol
        # flippable flag
        assert abs(ef[K + 1] - (1.0 if flippable_flag else 0.0)) < atol
        # min incident MR
        assert abs(ef[K + 2] - min_mr) < atol + 1e-7

    # --- Check node_feat contents ---
    node_feat = topo.node_feat                # (N,6)
    l_mean = topo.l_mean_graph if topo.l_mean_graph > 1e-16 else 1.0

    # Build adjacency lists and tri-lists
    edges_by_node = [[] for _ in range(N)]
    tris_by_node  = [[] for _ in range(N)]
    for u in range(U):
        a = int(U_idx[0, u])
        b = int(U_idx[1, u])
        edges_by_node[a].append(u)
        edges_by_node[b].append(u)
    for t in range(T):
        a, b, c = map(int, tri[t])
        tris_by_node[a].append(t)
        tris_by_node[b].append(t)
        tris_by_node[c].append(t)

    for v in range(N):
        feat = node_feat[v]
        deg_exp = len(edges_by_node[v])
        assert abs(feat[0] - deg_exp) < atol

        e_list = edges_by_node[v]
        t_list = tris_by_node[v]

        if deg_exp > 0:
            lens = topo.edge_lengths[e_list]
            mn  = float(lens.min() / l_mean)
            mean = float(lens.mean() / l_mean)
            mx  = float(lens.max() / l_mean)
        else:
            mn = mean = mx = 0.0

        if len(t_list) > 0:
            qvals = topo.tri_quality[t_list]
            mr_mean = float(qvals.mean())
            mr_min  = float(qvals.min())
        else:
            mr_mean = mr_min = 0.0

        assert abs(feat[1] - mn)   < 1e-5
        assert abs(feat[2] - mean) < 1e-5
        assert abs(feat[3] - mx)   < 1e-5
        assert abs(feat[4] - mr_mean) < 1e-5
        assert abs(feat[5] - mr_min)  < 1e-5

# -----------------------------------------------------------------------------
# Basic build/mask/feature test
# -----------------------------------------------------------------------------

def test_build_and_features():
    topo = _build_topology(rbf_K=8)  # use a small K just to check shape logic

    N = topo.points.shape[0]
    U = topo.U_edge_index.shape[1]
    T = topo.tri.shape[0]

    # Basic shapes
    assert topo.tri2edge.shape[0] == T
    assert topo.edge2tri.shape == (U,2)
    assert topo.opp.shape      == (U,2)
    assert topo.candidate_mask.shape == (U,)

    # Boundary edges must be non-flippable
    for u in range(U):
        t0,t1 = topo.edge2tri[u]
        if t1 == -1:
            assert topo.candidate_mask[u] == False

    # Check features consistency
    _verify_features(topo)
    print("[OK] test_build_and_features")

# -----------------------------------------------------------------------------
# Random flips test + feature consistency
# -----------------------------------------------------------------------------

def test_random_flips(num_flips: int = 200, seed: int = 0):
    rng = np.random.default_rng(seed)
    topo = _build_topology(rbf_K=16)

    flips_done = 0
    U = topo.U_edge_index.shape[1]

    for step in range(num_flips):
        valid_edges = np.flatnonzero(topo.candidate_mask)
        if valid_edges.size == 0:
            break
        u = int(rng.choice(valid_edges))
        topo.apply_flip(u)
        flips_done += 1

        # Every 20 flips, do deeper consistency checks
        if flips_done % 20 == 0:
            topo._sanity_check()

            # Brute-force candidate mask
            bf = np.array(
                [topo._flippable(k) for k in range(U)],
                dtype=bool
            )
            assert np.array_equal(bf, topo.candidate_mask), "Global mask mismatch after flips"

            # Feature consistency
            _verify_features(topo)

    print(f"[OK] test_random_flips - completed {flips_done} flips")

# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

if __name__ == "__main__":
    test_build_and_features()
    test_random_flips()
    print("[ALL TESTS PASSED]")
