# =========================
# reward test suite
# =========================
import numpy as np
import torch

from mesh_topology import MeshTopology
from reward import *


def _make_square_grid(nx=6, ny=5, jitter=0.0, seed=0):
    """
    Build a rectangular grid triangulation with consistent diagonals.

    Arguments:
        nx (int): number of grid points along x
        ny (int): number of grid points along y
        jitter (float): Gaussian noise std added to coordinates
        seed (int): RNG seed

    Returns:
        points (np.ndarray): shape (N,2), float64
        tri    (np.ndarray): shape (T,3), int64
    """
    rng = np.random.default_rng(seed)
    xs = np.linspace(0.0, 1.0, nx)
    ys = np.linspace(0.0, 1.0, ny)
    X, Y = np.meshgrid(xs, ys)
    P = np.stack([X.ravel(), Y.ravel()], axis=1)
    if jitter > 0:
        P += rng.normal(scale=jitter, size=P.shape)

    def vid(i, j): return j * nx + i

    tris = []
    for j in range(ny - 1):
        for i in range(nx - 1):
            v00 = vid(i,   j)
            v10 = vid(i+1, j)
            v01 = vid(i,   j+1)
            v11 = vid(i+1, j+1)
            # Split each cell on diagonal v00->v11
            tris.append([v00, v10, v11])
            tris.append([v00, v11, v01])
    return P.astype(np.float64), np.asarray(tris, dtype=np.int64)


def _pack_topologies(topos):
    """
    Pad & pack a list of MeshTopology objects to fixed-size tensors for the packed API.

    Arguments:
        topos (list[MeshTopology]): list of mesh topologies

    Returns:
        P_batch (torch.Tensor): [B, N_max, 2], float64
        tri_batch (torch.Tensor): [B, T_max, 3], long
        Ue_batch (torch.Tensor): [B, 2, U_max], long
        e2t_batch (torch.Tensor): [B, U_max, 2], long (unused edges filled with -1)
    """
    B = len(topos)
    N_list = [t.points.shape[0] for t in topos]
    T_list = [t.tri.shape[0] for t in topos]
    U_list = [t.U_edge_index.shape[1] for t in topos]
    N_max, T_max, U_max = max(N_list), max(T_list), max(U_list)

    P_batch   = torch.zeros((B, N_max, 2), dtype=torch.float64)
    tri_batch = torch.zeros((B, T_max, 3), dtype=torch.long)
    Ue_batch  = torch.zeros((B, 2, U_max), dtype=torch.long)
    e2t_batch = torch.full((B, U_max, 2), -1, dtype=torch.long)

    for b, topo in enumerate(topos):
        N, T, U = topo.points.shape[0], topo.tri.shape[0], topo.U_edge_index.shape[1]
        P_batch[b, :N]       = torch.as_tensor(topo.points, dtype=torch.float64)
        tri_batch[b, :T]     = torch.as_tensor(topo.tri, dtype=torch.long)
        Ue_batch[b, :, :U]   = torch.as_tensor(topo.U_edge_index, dtype=torch.long)
        e2t_batch[b, :U, :]  = torch.as_tensor(topo.edge2tri, dtype=torch.long)

    return P_batch, tri_batch, Ue_batch, e2t_batch


def _first_k_valid_edges_per_mesh(topo, k=8, seed=0):
    """
    Pick up to k flippable edges from one mesh.

    Arguments:
        topo (MeshTopology): mesh topology
        k (int): number to sample (upper bound)
        seed (int): RNG seed

    Returns:
        np.ndarray: shape (K,), chosen edge indices
    """
    rng = np.random.default_rng(seed)
    valid = np.flatnonzero(topo.candidate_mask)
    rng.shuffle(valid)
    return valid[:min(k, valid.size)].astype(np.int64)


def _edge_indices_to_pairs(topo, edge_indices):
    """
    Map edge indices to canonical (i,j) pairs i<j.

    Arguments:
        topo (MeshTopology): mesh topology with U_edge_index
        edge_indices (np.ndarray): shape (K,)

    Returns:
        list[tuple[int,int]]: K canonical vertex pairs
    """
    Ue = topo.U_edge_index
    pairs = []
    for u in edge_indices:
        i, j = int(Ue[0, u]), int(Ue[1, u])
        if i > j: i, j = j, i
        pairs.append((i, j))
    return pairs


def _pairs_to_edge_indices(topo, pairs):
    """
    Map canonical (i,j) pairs i<j to edge indices using topo.edge_id.

    Arguments:
        topo (MeshTopology): mesh topology with edge_id dict
        pairs (Iterable[tuple[int,int]]): canonical pairs

    Returns:
        np.ndarray: shape (K,), edge indices in this mesh
    """
    idxs = []
    for (i, j) in pairs:
        if i > j: i, j = j, i
        idxs.append(int(topo.edge_id[(i, j)]))
    return np.asarray(idxs, dtype=np.int64)


def _test_packed_one_action_per_mesh():
    print("[TEST] packed: one action per mesh")
    meshes = []
    pts1, tri1 = _make_square_grid(6, 5, jitter=5e-4, seed=1)
    meshes.append(MeshTopology(pts1, tri1, morton_order=True))
    pts2, tri2 = _make_square_grid(7, 4, jitter=1e-3, seed=2)
    meshes.append(MeshTopology(pts2, tri2, morton_order=True))
    try:
        from sample_bad_flipped_delaunay import sample_bad_flipped_delaunay
        pts3, tri3 = sample_bad_flipped_delaunay(60, n_flip_attempts=200)
    except Exception:
        pts3, tri3 = _make_square_grid(5, 7, jitter=8e-4, seed=3)
    meshes.append(MeshTopology(pts3, tri3, morton_order=True))

    P_batch, tri_batch, Ue_batch, e2t_batch = _pack_topologies(meshes)

    actions, mesh_ids = [], []
    for b, topo in enumerate(meshes):
        valid = np.flatnonzero(topo.candidate_mask)
        assert valid.size > 0, f"No flippable edges in mesh {b}"
        actions.append(int(valid[0]))
        mesh_ids.append(b)

    actions_t = torch.as_tensor(actions, dtype=torch.long)
    mesh_ids_t = torch.as_tensor(mesh_ids, dtype=torch.long)

    r, fb, fa = mr_min_local_reward_packed(
        P_batch, tri_batch, Ue_batch, e2t_batch, actions_t, mesh_ids_t
    )
    assert r.shape == actions_t.shape
    assert torch.isfinite(r).all() and torch.isfinite(fb).all() and torch.isfinite(fa).all()
    print("  rewards:", r.cpu().numpy())
    print("[OK] packed: one action per mesh")


def _test_packed_many_actions_mixed():
    print("[TEST] packed: many actions across meshes")
    pts1, tri1 = _make_square_grid(6, 6, jitter=1e-3, seed=10)
    pts2, tri2 = _make_square_grid(7, 5, jitter=1e-3, seed=11)
    m1 = MeshTopology(pts1, tri1, morton_order=True)
    m2 = MeshTopology(pts2, tri2, morton_order=True)
    meshes = [m1, m2]

    P_batch, tri_batch, Ue_batch, e2t_batch = _pack_topologies(meshes)

    a1 = _first_k_valid_edges_per_mesh(m1, k=min(10, np.flatnonzero(m1.candidate_mask).size), seed=0)
    a2 = _first_k_valid_edges_per_mesh(m2, k=min(12, np.flatnonzero(m2.candidate_mask).size), seed=1)

    actions = np.concatenate([a1, a2])
    mesh_ids = np.concatenate([np.zeros_like(a1), np.ones_like(a2)])

    actions_t = torch.as_tensor(actions, dtype=torch.long)
    mesh_ids_t = torch.as_tensor(mesh_ids, dtype=torch.long)

    r, fb, fa = mr_min_local_reward_packed(
        P_batch, tri_batch, Ue_batch, e2t_batch, actions_t, mesh_ids_t
    )
    assert r.shape[0] == actions_t.shape[0]
    assert torch.isfinite(r).all()

    # Split-call consistency
    k1 = a1.shape[0]
    r1, fb1, fa1 = mr_min_local_reward_packed(
        P_batch, tri_batch, Ue_batch, e2t_batch,
        actions_t[:k1], mesh_ids_t[:k1]
    )
    r2, fb2, fa2 = mr_min_local_reward_packed(
        P_batch, tri_batch, Ue_batch, e2t_batch,
        actions_t[k1:], mesh_ids_t[k1:]
    )
    r_cat = torch.cat([r1, r2], dim=0)
    assert torch.allclose(r, r_cat, atol=1e-12), "Packed results differ from split evaluation."
    print("[OK] packed: many actions across meshes")


def _test_packed_rigid_invariance():
    print("[TEST] packed: rigid-motion invariance (edge remapping by (i,j))")
    pts, tri = _make_square_grid(7, 6, jitter=1e-3, seed=42)
    topo = MeshTopology(pts, tri, morton_order=True)

    base_actions = _first_k_valid_edges_per_mesh(topo, k=12, seed=0)
    assert base_actions.size > 0

    # Rigid transform: rotate + translate + uniform scale
    rng = np.random.default_rng(123)
    theta = rng.uniform(0, 2*np.pi)
    s = rng.uniform(0.5, 2.0)
    R = np.array([[np.cos(theta), -np.sin(theta)],
                  [np.sin(theta),  np.cos(theta)]])
    t = rng.uniform(-1.0, 1.0, size=(1, 2))
    pts2 = (s * (pts @ R.T)) + t

    topo2 = MeshTopology(pts2, tri.copy(), morton_order=True)

    # Remap edges by vertex pairs (order can differ under morton ordering)
    base_pairs = _edge_indices_to_pairs(topo, base_actions)
    mapped_actions = _pairs_to_edge_indices(topo2, base_pairs)

    # Pack topologies
    P_batch, tri_batch, Ue_batch, e2t_batch = _pack_topologies([topo, topo2])

    # Evaluate corresponding actions on each mesh
    actions = np.concatenate([base_actions, mapped_actions])              # [2K]
    mesh_ids = np.concatenate([np.zeros_like(base_actions),
                               np.ones_like(mapped_actions)])            # [2K]
    actions_t = torch.as_tensor(actions, dtype=torch.long)
    mesh_ids_t = torch.as_tensor(mesh_ids, dtype=torch.long)

    r, fb, fa = mr_min_local_reward_packed(
        P_batch, tri_batch, Ue_batch, e2t_batch, actions_t, mesh_ids_t
    )
    K = base_actions.size
    r1, r2   = r[:K],  r[K:]
    fb1, fb2 = fb[:K], fb[K:]
    fa1, fa2 = fa[:K], fa[K:]

    # MR and its delta should be rigid-motion invariant
    assert torch.allclose(r1,  r2,  atol=1e-12), "Reward changed under rigid transform"
    assert torch.allclose(fb1, fb2, atol=1e-12), "f_before changed under rigid transform"
    assert torch.allclose(fa1, fa2, atol=1e-12), "f_after changed under rigid transform"
    print("[OK] packed: rigid invariance")


if __name__ == "__main__":
    torch.set_default_dtype(torch.float64)
    _test_packed_one_action_per_mesh()
    _test_packed_many_actions_mixed()
    _test_packed_rigid_invariance()
    print("[ALL PACKED REWARD TESTS PASSED]")