import torch
from mesh_topology import *
from util import *
from data import *

@torch.no_grad()
def _edge_len2_t(P: torch.Tensor, A: torch.Tensor, B:torch.Tensor):
    """
    This method computes the squared distance between two points (batched)

    Arguments:
        P: tensor (B, N_max, 2), patched node positions for B meshes in a batch 
        A: tensor (B), vertex indices for enpoint A for B meshes in a batch
        B: tensor (B), vertex indices for endpoint B for B meshes in a batch

    Returns:
        torch (B), squared lengthes per mesh 
    """
    raise_if = (P.ndim != 3) or (P.size(-1) != 2) or (A.ndim != 1) or (B.ndim != 1) or (A.shape != B.shape)
    if raise_if:
        raise ValueError("Shapes must be: P [B,N_max,2], A [B], B [B].")

    d = P[B, :] - P[A, :] #shape (B, 2)
    return (d * d).sum(dim=-1) #shape (B)

@torch.no_grad()
def tri_area_abs_t(Pa: torch.Tensor, Pb: torch.Tensor, Pc: torch.Tensor):
    """
    This function computes the areas of (B) triangles

    Arguments:
        Pa: tensor (B, 2), coordinates of point A of B triangles in the batch
        Pb: tensor (B, 2), coordinates of point B of B triangles in the batch
        Pc: tensor (B, 2), coordinates of point C of B triangles in the batch
    Returns:
        area: tensor (B), areas of B triangles
    """
    #dimension check 
    if not (Pa.shape == Pb.shape == Pc.shape and Pa.ndim == 2 and Pa.size(-1) == 2):
        raise ValueError("Pa, Pb, Pc must be [K,2] and same shape.")
    ax, ay = Pa.unbind(-1) #shape (B)
    bx, by = Pb.unbind(-1)
    cx, cy = Pc.unbind(-1)
    #compute the cross product
    cross = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
    return 0.5 * cross.abs()

@torch.no_grad()
def quality_mean_ratio_packed(
    P_batch: torch.Tensor, 
    a: torch.Tensor, 
    b: torch.Tensor, 
    c: torch.Tensor, 
    batch: torch.Tensor, 
    eps = 1e-15
):
    """
    Given K triangles from B meshes, this function computes the Mean-Ratio (MR) quality of each of those K triangles
    MR = 4sqrt(3) * Area / (|AB|^2 + |BC|^2 + |AC|^2) \in [0, 1]

    Arguments:
        P_patch: tensor (B, N_max, 2), padded node positions for all B meshes in a batch
        a: tensor (K), point A vertex indices (in its own mesh nodes) for K triangles
        b: tensor (K), point B vertex indices (in its own mesh nodes) for K triangles
        c: tensor (K), point C vertex indices (in its own mesh nodes) for K triangles
        batch: tensor (K), meshing index for each triangle (which mesh it belongs to), values between 0 - B-1
        eps: small value to avoid division by 0
    Returns:
        MR: tensor (K), the MR qualities of all K triangles
    """
    #dimension checks
    if not (P_batch.ndim == 3 and P_batch.size(-1) == 2):
        raise ValueError("P_batch must be [B, N_max, 2].")
    K = a.numel()
    if not (b.numel() == K and c.numel() == K and batch.numel() == K):
        raise ValueError("a, b, c, batch must have the same length K.")

    #find the absolute vertices positions for all K triangles from their own mesh graphs
    Pa = P_batch[batch, a]  # [K, 2]
    Pb = P_batch[batch, b]  # [K, 2]
    Pc = P_batch[batch, c]  # [K, 2]
    #find the triangle areas for all K triangles 
    A = tri_area_abs_t(Pa, Pb, Pc) #shape (K)
    # Squared edge lengths
    dab = (Pb - Pa) # (K, 2)
    dbc = (Pc - Pb)
    dca = (Pa - Pc)
    s2 = (dab * dab).sum(-1) + (dbc * dbc).sum(-1) + (dca * dca).sum(-1)  # (K)
    
    zero = torch.zeros_like(s2)
    k = torch.sqrt(torch.tensor(3.0, device=P_batch.device, dtype=P_batch.dtype))
    mr = torch.where(s2 <= eps, zero, (4.0 * k * A) / s2)

    return mr

@torch.no_grad()
def third_vertex_from_triangle_row(tri_rows: torch.Tensor, a: torch.Tensor, b: torch.Tensor):
    """
    Utility function. Given three vertex indices of each triangle and two vertices of them, return the thrid vertex's index

    Arguments:
        tri_rows: tensor (K, 3), vertices indices of K triangles (in their own meshing)
        a: tensor (K), first known index of each of those K triangles 
        b: tensor (K), second known index of each of those K triangles
    Returns:
        tensor (K), the third vertex index of those K triangles
    """
    #dimension checks
    if not (tri_rows.ndim == 2 and tri_rows.size(-1) == 3):
        raise ValueError("tri_rows must be [K,3].")
    if not (a.shape == b.shape == (tri_rows.size(0),)):
        raise ValueError("a and b must be [K] matching tri_rows batch.")

    x, y, z = tri_rows.unbind(-1) #shape K, three of those vertex indices for K triangles
    cond_x = (x != a) & (x != b) #bool mask of len (K), whether the third vertex is x
    cond_y = (y != a) & (y != b) #bool mask of len (K), whether the third vertex is y
    w = torch.where(cond_x, x, torch.where(cond_y, y, z))
    return w

@torch.no_grad()
def mr_min_local_reward_packed(
    P_batch: torch.Tensor,
    tri_batch: torch.Tensor,
    U_edge_index_batch: torch.Tensor,
    edge2tri_batch: torch.Tensor,
    actions: torch.Tensor,
    mesh_ids: torch.Tensor,
    alpha: float = 1.0,
):
    """
    This function calculates the local reward for K actions on K triangles over B meshes
    Reward = f_after - f_before, where f = min(Q(t1), Q(t2))

    Arguments:
        P_batch: tensor (B, N_max, 2), padded node positions of B meshes 
        tri_batch: tensor (B, T_max, 3), padded triangle vertex indices for B meshes
        U_edge_index_batch: tensor (B, 2, U_max), padded undirected edge (i<j) endpoints indices, for B meshes
        edge2tri_batch: tensor (B, U_max, 2), padded incident triangle indices for all undirected edges for B meshes 
            edge2tri_batch[b, i, :], are two indices of incident triangles of the ith endge in the bth mesh (-1 if boundary)
        actions: tensor (K), edge indices to flip, in its own meshing 
        mesh_ids: tensor (K), mesh id per action, val [0-B-1], in which mesh does each action happens?
        alpha: float (default 1.0), reward scaling factor
    Returns:
        reward: tensor (K), local reward value for each of those K actions
        f_before: tensor (K), min MR of two incident triangles before flipping 
        f_after: tensor (K), min MR of two incident triangles after flipping
    """
    # Basic shape checks
    if not (P_batch.ndim == 3 and P_batch.size(-1) == 2):
        raise ValueError("P_batch must be [B, N_max, 2].")
    if not (tri_batch.ndim == 3 and tri_batch.size(-1) == 3):
        raise ValueError("tri_batch must be [B, T_max, 3].")
    if not (U_edge_index_batch.ndim == 3 and U_edge_index_batch.size(1) == 2):
        raise ValueError("U_edge_index_batch must be [B, 2, U_max].")
    if not (edge2tri_batch.ndim == 3 and edge2tri_batch.size(-1) == 2):
        raise ValueError("edge2tri_batch must be [B, U_max, 2].")
    if not (actions.ndim == 1 and mesh_ids.ndim == 1 and actions.shape == mesh_ids.shape):
        raise ValueError("actions and mesh_ids must be [K] and same shape.")

    #obtain some meta info
    B = P_batch.size(0) #batch size
    K = actions.numel() #number of actions (triangles)
    device = P_batch.device #device the data lives in
    dtype = P_batch.dtype #data type of inputs

    b = mesh_ids.to(torch.long)                   # (K) mesh ids those K actions belong to
    u = actions.to(torch.long)                    # (K) actions we take for K triangles 

    t0_t1 = edge2tri_batch[b, u]                  # (K, 2) two incident triangle indices of the flipping edges in their own meshing 
    t0 = t0_t1[:, 0]                              # (K), one of those traingle index
    t1 = t0_t1[:, 1]                              # (K), the other triangle index
    #sanity check that all edges we are flipping are not boundary edge
    if not torch.all(t1 != -1):
        raise AssertionError("Some actions reference boundary/non-flippable edges (t1 == -1).")

    #find the two endpoints indices (p, q) of the K edges we are flipping in their own meshing
    pq = U_edge_index_batch[b, :, u]              # (K, 2) 
    p = pq[:, 0] #(K)
    q = pq[:, 1] #(K)

    #the three vertices indices of those K pairs of incident triangles, which we will destroy later
    tri0 = tri_batch[b, t0]                       # (K, 3), first incident triangle vertices indices 
    tri1 = tri_batch[b, t1]                       # (K, 3), second incident triangle vertices indices 

    #two opposite vertex index of the endpoints (p, q), in their own meshing 
    w0 = third_vertex_from_triangle_row(tri0, p, q)  # (K)
    w1 = third_vertex_from_triangle_row(tri1, p, q)  # (K)

    #compute f_before, the MR quality before we flip: min(Q(p, q, w0), Q(p, q, w1))
    fb0 = quality_mean_ratio_packed(P_batch, p, q, w0, b)  # (K)
    fb1 = quality_mean_ratio_packed(P_batch, p, q, w1, b)  # (K)
    f_before = torch.minimum(fb0, fb1)                     # (K)

    #compute f_after, the Mr  quality after the hypothetical flip: min(Q(p, w_1, w0), Q(q, w_0, w1))
    #Note: we do not actually flip anything, all are hyperthetical 
    fa0 = quality_mean_ratio_packed(P_batch, w0, w1, p, b) # (K)
    fa1 = quality_mean_ratio_packed(P_batch, w1, w0, q, b) # (K)
    f_after = torch.minimum(fa0, fa1)                      # (K)

    #compute the scaled reward
    rewards = alpha * (f_after - f_before)

    #ensure datatype uniformity
    rewards = rewards.to(dtype)
    f_before = f_before.to(dtype)
    f_after  = f_after.to(dtype)

    return rewards, f_before, f_after