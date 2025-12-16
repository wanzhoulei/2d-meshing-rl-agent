from __future__ import annotations
import numpy as np
import torch
from typing import List, Dict, Optional, Tuple

from mesh_topology import *
from data import *
from util import *
from reward import *

def pack_topology_batch(topos: List[MeshTopology]):
    """
    A utility function that takes a list of MeshTopology objects and
    returns a dict of all tensors needed in the reward function and model computation 

    Arguments:
        topos: List[MeshTopology], len (B)
    Returns:
        dict{
            P_batch: tensor (B, N_max, 2), padded node positions for B meshes 
            tri_batch: tensor (B, T_max, 3), padded triangle vertices indices in their own mesh for B meshes 
            U_edge_index_batch: tensor (B, 2, U_max), padded edge end points indices in their own meshes for B meshes 
            edge2tri_batch: tensor (B, U_max, 2), padded edge-incident triangle indices in their own meshes 
            candidate_mask: tensor (B, U_max), padded flipping validity mask for all edges 

            node_feat_batch: tensor (B, N_max, d_h), padded batched initial node features
            edge_feat_batch: tensor (B, U_max, d_e), 

            sizes: dict with lists [N_i], [T_i], [U_i], node number, triangle number, edge number for each mesh, and N_max, T_max, U_max
        }
    """
    B = len(topos)
    Ns = [t.points.shape[0] for t in topos]
    Ts = [t.tri.shape[0]     for t in topos]
    Us = [t.U_edge_index.shape[1] for t in topos]

    N_max = max(Ns) if B > 0 else 0
    T_max = max(Ts) if B > 0 else 0
    U_max = max(Us) if B > 0 else 0

    #find feature dims, assuming all meshes using same embdding dims
    if B > 0:
        d_h = topos[0].node_feat.shape[1]
        d_e = topos[0].edge_feat.shape[1]
    else:
        d_h = 0
        d_e = 0

    #initialize as empty container for geometries and topologies
    P_batch = torch.zeros(B, N_max, 2, dtype=torch.float64)
    tri_batch = torch.full((B, T_max, 3), 0, dtype=torch.int64)
    Ue_batch = torch.full((B, 2, U_max), 0, dtype=torch.int64)
    e2t_batch = torch.full((B, U_max, 2), 0, dtype=torch.int64)
    cand_batch = torch.zeros(B, U_max, dtype=torch.bool)

    #for features 
    node_feat_batch = torch.zeros(B, N_max, d_h, dtype=torch.float64) if d_h > 0 else None
    edge_feat_batch = torch.zeros(B, U_max, d_e, dtype=torch.float64) if d_e > 0 else None

    for b, topo in enumerate(topos):
        N, T, U = topo.points.shape[0], topo.tri.shape[0], topo.U_edge_index.shape[1]
        P_batch[b, :N] = torch.from_numpy(topo.points)
        tri_batch[b, :T] = torch.from_numpy(topo.tri.astype(np.int64))
        Ue_batch[b, :, :U] = torch.from_numpy(topo.U_edge_index.astype(np.int64))
        e2t_batch[b, :U, :] = torch.from_numpy(topo.edge2tri.astype(np.int64))
        cand_batch[b, :U] = torch.from_numpy(topo.candidate_mask)

        #feature extraction 
        if node_feat_batch is not None:
            node_feat_batch[b, :N] = torch.from_numpy(topo.node_feat.astype(np.float64))
        if edge_feat_batch is not None:
            edge_feat_batch[b, :U] = torch.from_numpy(topo.edge_feat.astype(np.float64))

    out =  dict(
        P_batch=P_batch,
        tri_batch=tri_batch,
        U_edge_index_batch=Ue_batch,
        edge2tri_batch=e2t_batch,
        candidate_mask=cand_batch,
        sizes=dict(Ns=Ns, Ts=Ts, Us=Us, N_max=N_max, T_max=T_max, U_max=U_max),
    )
    
    if node_feat_batch is not None:
        out["node_feat_batch"] = node_feat_batch
    if edge_feat_batch is not None:
        out["edge_feat_batch"] = edge_feat_batch
    
    return out

class MeshRefineVecEnv:
    """
    A vectorized env for mesh refinement via edge flips. 
    Parallelizes B independent meshes. Each step takes a per-env action:
        - action[b] is an undirected edge index u in b'th env
        
    Termination conditoins (per env):
        - No candidate edges remain or 
        - Cumulative return hasn't imptoved by >= eps within patience steps
        
    Once terminated before hotizon, the specific env is automatically 
    reset to a fresh mesh and continues running until the end of horizon

    Observations (per env) are dictionaries:
      {
        "points": (N,2) float64,
        "tri": (T,3) int32,
        "U_edge_index": (2,U) int32,
        "edge2tri": (U,2) int32,
        "candidate_mask": (U,) bool
        "node_feat": (N, d_h) float64
        "edge_feat": (U, d_e) float64
      }    

    """
    #constructor 
    def __init__(self, 
        num_envs: int, 
        seed: Optional[int] = None, #optioanl seeding 
        make_mesh: str = "bad_delaunay", #initial mesh tech: bad_delaunay or bad unrelated
        N: int = 50, #number of nodes in each graph 
        morton_order: bool=True, 
        flip_rate: float=2, # rate*N edges will be flipped in bad_delaunay
        #termination conditions
        eps_return: float = 1e-5, 
        patience: int = 50,
        max_steps_per_episode: int = 2000, #horizon length 
        alpha = 1.0):
        """
        Arguments:
            num_envs: int, number of envs, (meshes) in this parallel env
            seed: int, optional, random seed
            make_mesh: str, initial meshing tech name 
            N: int, number of nodes in each graph 
            morton_order: bool, whether to use morton order 
            eps_return: float, the cumulative return increase tolerance 
            patience: int, the patience of waiting the return to increase 
            max_steps_per_episode: int, horizon length
            alpha: float, scaling factor in the reward 
        Returns:
            A MeshRefineVecEnv object
        """
        
        #write all those attributes in 
        self.num_envs = int(num_envs)
        self.rng = np.random.default_rng(seed)
        self.make_mesh = make_mesh
        self.N = N
        self.morton_order = morton_order
        self.flip_rate = flip_rate

        #termination controls conditions 
        self.eps_return = float(eps_return)
        self.patience = int(patience)
        self.max_steps_per_episode = int(max_steps_per_episode)

        #initilaize env states
        self.topos: List[MeshTopology] = [] #list of env as topo
        self.cum_return = np.zeros(self.num_envs, dtype=np.float64) #cumulative return list
        self.best_return = np.full(self.num_envs, -1e30, dtype=np.float64) #best return list
        self.no_improve = np.zeros(self.num_envs, dtype=np.int32) #number of steps with no return >= eps
        self.steps = np.zeros(self.num_envs, dtype=np.int32) #number of steps taken
        self.episode_id = np.zeros(self.num_envs, dtype=np.int64) #number of episode in each env

        self.alpha = alpha

        self._reset_all()

    def _new_mesh(self):
        """
        This function generates a single new mesh topo obj using the designated method
        """

        if self.make_mesh == "bad_delaunay":
            pts, tri = sample_bad_flipped_delaunay(self.N, n_flip_attempts=int(self.flip_rate * self.N))
        elif self.make_mesh == "bad_unrelated":
            pts, tri = sample_bad_triangulation(self.N, seed=int(self.rng.integers(2**31-1)))
        else:
            raise ValueError("Unknown make_mesh option.")
        return MeshTopology(pts, tri, morton_order=self.morton_order)

    #reset method 
    def _reset_one(self, b: int):
        """
        This method resets the bth env

        Arguments:
            b: int, the bth env that needs to be reset 

        It creates and assigns a new mesh 
        zeros out the cumulative return for that env
        set best return to default value
        zeros out number of steps with no improvement
        zeros out the steps taken 
        increment the number episode happened in this env
        """
        self.topos[b] = self._new_mesh()
        self.cum_return[b] = 0.0
        self.best_return[b] = -1e30
        self.no_improve[b] = 0
        self.steps[b] = 0
        self.episode_id[b] += 1

    #reset all method
    def _reset_all(self):
        """
        This method resets all env to default state
        Is used at the beginning of running the envs
        """
        self.topos = [self._new_mesh() for _ in range(self.num_envs)]
        self.cum_return[:] = 0.0
        self.best_return[:] = -1e30
        self.no_improve[:] = 0
        self.steps[:] = 0

    def reset(self, which=None):
        """
        This method sets a subset (or all) of the envs to default states 
        And returns the current observation (as list of dict) of those resetted envs

        Arguments:
            which: list[int], indices of envs to reset
        Returns:
            List[Dict[str, np.ndarray]]: list of latest observations of newly set envs
        """
        if which is None:
            which = list(range(self.num_envs))
        for b in which:
            self._reset_one(b)
        return self._obs(which)

    def _obs(self, which=None):
        """
        This function returns latest observation of a subset (or all) of those envs

        Arguments:
            which: list[int], indices of envs intersted 
        Returns:
            list[Dict[str, np.array]], list of observation dictionay:
                points; tri; U_edge_index; edge2tri; candidate_mask; node_feat; edge_feat
        """
        if which is None:
            which = list(range(self.num_envs))
        obs = []
        for b in which:
            topo = self.topos[b]
            ob = dict(
                points = topo.points, #(N, 2)
                tri = topo.tri, #(T, 3)
                U_edge_index = topo.U_edge_index, #(2, U)
                edge2tri = topo.edge2tri, #(U, 2)
                candidate_mask = topo.candidate_mask.copy(), #(U)

                node_feat = topo.node_feat.copy(), #(N, d_h)
                edge_feat = topo.edge_feat.copy() #(U, d_e)
            )
            obs.append(ob)
        return obs

    def _done_mask(self):
        """
        This method checks each env and decide whether it is done
        It is done if:
            1. No valid candidate OR
            2. The cumulative return plateaus
            3. The current episode exceeds max steps per episode 
        Returns:
            numpy.array of len(num_env), true or false
        """
        done = np.zeros(self.num_envs, dtype=bool)
        for b, topo in enumerate(self. topos):
            no_candidate = not np.any(topo.candidate_mask)
            plateau = (self.no_improve[b] >= self.patience)
            step_cap = (self.steps[b] >= self.max_steps_per_episode)
            done[b] = no_candidate or plateau or step_cap
        return done

    def step(self, actions):
        """
        Takes one vectorized step, across B envs 

        Arguments: 
            actions: (B), int array, per-env edge indices 
        Returns:
            obs_next: list[dict], list of B observation dictionaries
                contains states after applying flips or resetting for those done envs
                
            rewards: (B), per-env reward of flipping 
            dones: (B), per-env mask of whether the state (after flipping) is done
            infos: list[dict], list of B dicts with debugging info
        """
        assert actions.shape == (self.num_envs,)
        topos = self.topos; B = self.num_envs

        #cautiously, we again check the validities of each action 
        #if it is not valid, we skip the flip and assign a zero reward 
        valid_mask = np.zeros(B, dtype=bool) #(B) validity mask
        for b in range(B):
            u = int(actions[b])
            U = topos[b].U_edge_index.shape[1]
            valid_mask[b] = (0 <= u <= U) and topos[b].candidate_mask[u]

        # Prepare packed structures only for those with valid actions
        valid_idx = np.flatnonzero(valid_mask)

        ##----------------REWARD CALCULATION-------------------
        if valid_idx.size > 0:
            Pk = pack_topology_batch([topos[b] for b in valid_idx])
            # actions remapped into their local batch index order
            actions_k = torch.as_tensor([int(actions[b]) for b in valid_idx], dtype=torch.long)
            mesh_ids_k = torch.arange(valid_idx.size, dtype=torch.long)  # each env is its own mesh in this pack

            with torch.no_grad():
                r_k, fb_k, fa_k = mr_min_local_reward_packed(
                    Pk["P_batch"], Pk["tri_batch"], Pk["U_edge_index_batch"], 
                    Pk["edge2tri_batch"], actions_k, mesh_ids_k, alpha=self.alpha
                )
            #compute the full rewards for all envs as np array
            rewards_full = np.zeros(B, dtype=np.float64)
            rewards_full[valid_idx] = r_k.cpu().numpy() #shape (B)
        else: #no valid flip
            rewards_full = np.zeros(B, dtype=np.float64)

        ##----------------APPLY FLIP----------------------
        for b in valid_idx:
            topos[b].apply_flip(int(actions[b]))
                                
        ##----------------UPDATE PER-ENV STATES and CONDITIONS-----------
        infos = []
        for b in range(B):
            self.steps[b] += 1
            r = float(rewards_full[b])
            self.cum_return[b] += r
            improved = (self.cum_return[b] - self.best_return[b]) >= self.eps_return
            if improved:
                self.best_return[b] = self.cum_return[b]
                self.no_improve[b] = 0
            else:
                self.no_improve[b] += 1

            infos.append(dict(
                episode_id=int(self.episode_id[b]),
                step=int(self.steps[b]),
                cumulative_return=float(self.cum_return[b]),
                best_return=float(self.best_return[b]),
                no_improve_steps=int(self.no_improve[b]),
                action_valid=bool(valid_mask[b])
            ))
        ##----------------DONE COMPUTATION------------------
        dones = self._done_mask() #shape (B)

        ##----------------Finished Envs---------------------
        #reset finished envs and append their terminal obs to info dictionary 
        done_indices = np.flatnonzero(dones)
        if done_indices.size > 0:
            term_obs = self._obs(done_indices)
            for k, b in enumerate(done_indices):
                infos[b]["terminal_observation"] = term_obs[k]
                infos[b]["terminated_by"] = self._termination_reason(b)
                self._reset_one(b)

        #compute and return next observation after step and reset 
        obs_next = self._obs()
        return obs_next, rewards_full, dones, infos

    def _termination_reason(self, b: int):
        """
        Given a env index, returns the reason of termination 
        If not terminated, it returns "none"

        Arguments:
            b: int, the index of env intersted
        Returns:
            str, reason(s) of termination
        """
        topo = self.topos[b]
        reasons = []
        if not np.any(topo.candidate_mask):
            reasons.append("no_candidates")
        if self.no_improve[b] >= self.patience:
            reasons.append("plateau")
        if self.steps[b] >= self.max_steps_per_episode:
            reasons.append("max_steps")
        return ",".join(reasons) if reasons else "none"

    #convenience methos 
    def current_packed_batch(self) -> Dict[str, torch.Tensor]:
        """
        Return a *packed* snapshot of the current parallel batch (useful for reward previews
        or policy-side precomputation).
        """
        return pack_topology_batch(self.topos)

    def observation_spaces_summary(self) -> str:
        return (
            "Observation (per env):\n"
            "  points         : (N,2) float64\n"
            "  tri            : (T,3) int32\n"
            "  U_edge_index   : (2,U) int32\n"
            "  edge2tri       : (U,2) int32\n"
            "  candidate_mask : (U,) bool\n"
            "Sizes vary per env; pack_topology_batch() pads for batched reward."
        )
             

#basic testing codes        
if __name__ == "__main__":
    torch.set_default_dtype(torch.float64)

    env = MeshRefineVecEnv(
        num_envs=64,
        seed=0,
        make_mesh="bad_delaunay",   # or "bad_unrelated"
        N=20,
        eps_return=1e-6,
        patience=1000,
        max_steps_per_episode=100,
    )
    print(env.observation_spaces_summary())

    obs = env.reset()
    
    for roll in range(100):
        # sample a valid edge per env (uniform among candidates)
        actions = []
        for b in range(env.num_envs):
            cand = obs[b]["candidate_mask"]
            idxs = np.flatnonzero(cand)
            if idxs.size == 0:
                actions.append(0)  # dummy; will be marked invalid and return 0 reward; env will terminate and reset
            else:
                actions.append(int(np.random.choice(idxs)))
        actions = np.asarray(actions, dtype=int)

        obs, rew, done, info = env.step(actions)
        # Optional print every few steps
        if (roll+1) % 10 == 0:
            print(f"Step {roll+1}: mean reward {rew.mean():.6f} | done {done.sum()}/{env.num_envs}")
