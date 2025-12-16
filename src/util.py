import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.collections import LineCollection

#utility functions
def pairwise_index_select(x, edge_index):
    """
    Batched pairwise gather.

    Arguments:
        x:           (B, N, D) node features
        edge_index:  (B, 2, E) endpoints per graph
    Returns:
        xi, xj:      (B, E, D)
    """
    B, N, D = x.shape
    _, _, E = edge_index.shape
    i = edge_index[:, 0, :]  # (B, E)
    j = edge_index[:, 1, :]  # (B, E)
    b = torch.arange(B, device=x.device).view(B, 1).expand(B, E)  # (B, E)
    xi = x[b, i, :]  # (B, E, D)
    xj = x[b, j, :]  # (B, E, D)
    return xi, xj

def scatter_add(src, index, dim_size):
    """
    Batched scatter add on nodes using flatten-trick (no Python loops).

    Arguments:
        src:      (B, E, D)
        index:    (B, E) destination node index per edge
        dim_size: int N (nodes per graph)
    Returns:
        out:      (B, N, D)
    """
    B, E, D = src.shape
    N = dim_size
    out = src.new_zeros(B * N, D)
    # flatten indices with batch offsets
    batch_offsets = (torch.arange(B, device=src.device) * N).view(B, 1)  # (B,1)
    flat_index = (index + batch_offsets).reshape(-1)                      # (B*E,)
    out.index_add_(0, flat_index, src.reshape(B * E, D))
    return out.view(B, N, D)

def edge_lengths(x, edge_index, eps=1e-9):
    """
    Given node positions, compute length of each edge 

    Arguments:
        x: tensor (B, N, 2)
            2d coordinates of N nodes from B batches
        edge_index: tensor (B, 2, E)
            Vertex node indices of all E edges 
        eps: float
            epsilon min threshold of the distance to ensure numerical stability 
    Returns:
        d:     tensor (B, E)
            tensor of edge lengths in the order given in edge_index for different batches
    """
    xi, xj = pairwise_index_select(x, edge_index)  # (B,E,2)
    d = torch.linalg.norm(xi - xj, dim=-1)        # (B,E)
    return d.clamp_min(eps)

def make_directed_view(U_edge_index, both_directions=True):
    """
    This function maps a list of undirected edge to directed edge

    Arguments:
        U_edge_index: tensor (B, 2, U) 
            The undirected edge list, with each undirected edge stored once (e.g., i<j)
    Returns:
        D_edge_index: tensor (B, 2, D)
            The directed edge list, i.e. with all edges duplicated from U_edge_index
        dir2undir: tensor (B, D) 
            mapping each directed edge index -> undirected edge index
    """
    B, _, U = U_edge_index.shape
    ui = U_edge_index[:, 0, :]  # (B,U)
    uj = U_edge_index[:, 1, :]  # (B,U)
    if both_directions:
        D_i = torch.cat([ui, uj], dim=1)  # (B,2U)
        D_j = torch.cat([uj, ui], dim=1)  # (B,2U)
        dir2undir = torch.arange(U, device=U_edge_index.device).view(1, U).repeat(B, 1)
        dir2undir = torch.cat([dir2undir, dir2undir], dim=1)  # (B,2U)
    else:
        D_i, D_j = ui, uj
        dir2undir = torch.arange(U, device=U_edge_index.device).view(1, U).repeat(B, 1)
    D_edge_index = torch.stack([D_i, D_j], dim=1)  # (B,2,U) or (B,2,2U)
    return D_edge_index, dir2undir

#helper to build node/edge masks from Ns, Us
def make_batch_masks(Ns, Us, device, U_max_global=None):
    """
    Build boolean masks for padded batches
    Arguments:
        Ns: list/ 1d tensor of length B with #nodes per graph
        Us: list/ 1d tensor of length B with #edges per graph
        decice: torch.device
    Returns:
        node_mask: tensor (B, N_max) bool, which are valid and padded nodes
        edge_mask: tensor (B, U_max) bool, which are valid and padded edges 

    """
    #transform inputs to tensor 
    Ns = torch.as_tensor(Ns, device=device, dtype=torch.long)
    Us = torch.as_tensor(Us, device=device, dtype=torch.long)
    B = Ns.size(0)
    N_max = int(Ns.max().item()) #maximum node numbers across all graphs
    U_max = int(Us.max().item()) #maximum edge numbers across all graphs
    if U_max_global is not None: U_max = U_max_global

    node_ids = torch.arange(N_max, device=device).unsqueeze(0) # shape (1, N_max): [0, 1, 2, 3...., N_max-1]
    edge_ids = torch.arange(U_max, device=device).unsqueeze(0) # shape (1, U_max): [0, 1, 2, 3, .., U_max -1]

    #compute the masks
    node_mask = node_ids < Ns.unsqueeze(1) # (B, N_max) 1 if valid node, 0 if padded node
    edge_mask = edge_ids < Us.unsqueeze(1) # (B, U_max) 1 if valid edge, 0 if padded edge

    return node_mask, edge_mask

#utility plotting function for a delaunay graph 
def plot_graph(points, tri):
    """
    Arguments:
        points: 2d points of shape (N, 2)
        tri: numpy.array of shape (T, 3). indices of all vertices of all triangles
    Returns:
        Shows the delaunay graph
    """
    plt.triplot(points[:,0], points[:,1], tri)
    plt.plot(points[:,0], points[:,1], 'o')
    plt.gca().set_aspect('equal')
    plt.show()

def plot_edges_with_flippables(points,
                               U_edge_index,
                               candidate_mask,
                               tri=None,
                               show_points=True,
                               show_tri=False,
                               lw=1.0,
                               alpha_edges=0.9,
                               figsize=(6,6), 
                               highlight_edge_index = None):
    """
    Visualize undirected edges with flippable edges in red and others in blue.

    Arguments:
        points         : (N, 2) array of xy coordinates
        U_edge_index   : (2, U) array of undirected edge endpoints (i<j)
        candidate_mask : (U,) boolean array; True = flippable
        tri            : (T, 3) triangle indices, optional (for faint background)
        show_points    : draw node dots
        show_tri       : draw triangle wireframe as very light background
        lw             : edge line width
        alpha_edges    : edge alpha
        figsize        : figure size
    """
    points = np.asarray(points)
    U_edge_index = np.asarray(U_edge_index)
    candidate_mask = np.asarray(candidate_mask)

    assert points.ndim == 2 and points.shape[1] == 2, "points must be (N,2)"
    assert U_edge_index.ndim == 2 and U_edge_index.shape[0] == 2, "U_edge_index must be (2,U)"
    assert candidate_mask.ndim == 1 and candidate_mask.shape[0] == U_edge_index.shape[1], \
        "candidate_mask must be (U,) matching U_edge_index"

    # Build all edge segments (U, 2, 2): [(x_i,y_i), (x_j,y_j)]
    i = U_edge_index[0]
    j = U_edge_index[1]
    segs = np.stack([points[i], points[j]], axis=1)  # (U, 2, 2)

    # Split into flippable vs others
    segs_flip = segs[candidate_mask]
    segs_rest = segs[~candidate_mask]

    fig, ax = plt.subplots(figsize=figsize)

    # Optional faint triangle wireframe in the back
    if show_tri and tri is not None:
        ax.triplot(points[:,0], points[:,1], tri, color='0.85', linewidth=0.6, alpha=0.6, zorder=0)

    # Non-flippable edges (blue)
    if len(segs_rest) > 0:
        lc_rest = LineCollection(segs_rest, colors='tab:blue', linewidths=lw, alpha=alpha_edges, zorder=1)
        ax.add_collection(lc_rest)

    # Flippable edges (red)
    if len(segs_flip) > 0:
        lc_flip = LineCollection(segs_flip, colors='tab:red', linewidths=lw+0.3, alpha=alpha_edges, zorder=2)
        ax.add_collection(lc_flip)

    # Optional node dots
    if show_points:
        ax.plot(points[:,0], points[:,1], 'o', ms=4, color='black', alpha=0.7, zorder=3)

    #if highlight
    if highlight_edge_index:
        i, j = U_edge_index[:, highlight_edge_index]
        pointi = points[i]; pointj = points[j]
        ax.plot([pointi[0], pointj[0]], [pointi[1], pointj[1]], c='green')

    ax.set_aspect('equal')
    ax.set_xlim(points[:,0].min()-0.1, points[:,0].max()+0.1)
    ax.set_ylim(points[:,1].min()-0.1, points[:,1].max()+0.1)
    ax.set_title("Edges: red = flippable, blue = not flippable")
    plt.show()

def split_episodes_from_buffers(reward_buffer, episode_buffer):
    """
    Split rewards into per-episode sequences based on episode_buffer.

    Args:
        reward_buffer: Tensor or ndarray of shape (T, B)
            reward_buffer[t, b] = reward at time t in env b.
        episode_buffer: Tensor or ndarray of shape (T, B)
            episode_buffer[t, b] = episode index for env b at time t
            (assumed non-decreasing in t for each b).

    Returns:
        episodes: list of 1D np.ndarray
            Each element is the reward sequence for one episode, across
            all envs and time steps, in the order they appear when
            scanning envs then time.
    """
    # Convert to numpy (no-op if already ndarray)
    if isinstance(reward_buffer, torch.Tensor):
        reward_np = reward_buffer.detach().cpu().numpy()
    else:
        reward_np = np.asarray(reward_buffer)

    if isinstance(episode_buffer, torch.Tensor):
        ep_np = episode_buffer.detach().cpu().numpy()
    else:
        ep_np = np.asarray(episode_buffer)

    T, B = reward_np.shape
    episodes = []

    for b in range(B):
        rewards_b = reward_np[:, b]    # shape (T,)
        eps_b = ep_np[:, b]           # shape (T,)

        # Find indices where the episode id changes: ep[t] != ep[t-1]
        # change_positions are the *starts* of new episodes (except the first)
        change_positions = np.nonzero(np.diff(eps_b) != 0)[0] + 1

        # Episode start indices: first step (0) plus all change positions
        starts = np.concatenate(([0], change_positions))
        # Episode end indices (exclusive): all change positions plus T
        ends = np.concatenate((change_positions, [T]))

        for s, e in zip(starts, ends):
            # Optional sanity check: skip empty segments
            if e <= s:
                continue

            # rewards for this episode in env b
            ep_rewards = rewards_b[s:e]

            # If you want to ignore segments that might be "padding",
            # you could add additional checks here, e.g. based on eps_b[s:e].
            episodes.append(ep_rewards.copy())

    return episodes