import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm.auto import tqdm

from model import *
from env import *
from data import *
from reward import *
from util import *
from mesh_topology import *

def PolicyRollout(
    envs, actor, critic,
    T, N, d_h, rbf_K,
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu"),
    display_every=10,
):
    """
    Run a rollout of length T over `envs` using `actor` and `critic`.

    Arguments:
        envs: MeshRefineVecEnv object, that represents a sequence of parallel ens
        actor: actor model
        critic: critic model
        T: number of total time steps to take across all envs 
        N: number of nodes in each graph
        d_h: node embedding dimension
        rbf_K: number of rbf centers used 
        device: device type
        display_every: int = 10, display every steps

    Returns:
        buffers: dict of all recorded tensors
        avg_reward: scalar float, mean reward over all envs and all steps
    """
    B = envs.num_envs                  # number of parallel envs
    U_global_max = 3 * N               # your global upper bound for edges

    # ---- Allocate buffers ----
    # node positions
    P_buffer = torch.zeros(T, B, N, 2, dtype=torch.float64)

    # edge indices (int)
    U_edge_index_buffer = torch.zeros(
        T, B, 2, U_global_max, dtype=torch.long
    )

    # node features
    node_feat_buffer = torch.zeros(
        T, B, N, d_h, dtype=torch.float64
    )

    # edge features
    edge_feat_buffer = torch.zeros(
        T, B, U_global_max, rbf_K + 3, dtype=torch.float64
    )

    # actions (int indices)
    action_buffer = torch.zeros(T, B, dtype=torch.long)

    # rewards, values, log_probs, dones
    reward_buffer = torch.zeros(T, B, dtype=torch.float64)
    value_buffer  = torch.zeros(T, B, dtype=torch.float64)
    logit_buffer  = torch.zeros(T, B, dtype=torch.float64)   # log π_old(a|s)
    done_buffer   = torch.zeros(T, B, dtype=torch.float64)   # 0/1 as float

    # candidate masks
    candidate_mask_buffer = torch.zeros(
        T, B, U_global_max, dtype=torch.bool
    )

    # sizes
    Ns_buffer = torch.zeros(T, B, dtype=torch.long)
    Us_buffer = torch.zeros(T, B, dtype=torch.long)

    #use evaluation mode of both models
    actor.eval()
    critic.eval()

    # ---- Rollout loop ----
    for t in range(T):
        # get packed batch from envs
        envs_dict = envs.current_packed_batch()

        x0 = envs_dict["P_batch"].to(device).double()              # (B, N, 2)
        U_edge_index_batch = envs_dict["U_edge_index_batch"].to(device)  # (B, 2, U_t_max), long
        candidate_mask_batch = envs_dict["candidate_mask"].to(device).bool()  # (B, U_t_max)
        node_feat_batch = envs_dict["node_feat_batch"].to(device).double()    # (B, N, d_h)
        edge_feat_batch = envs_dict["edge_feat_batch"].to(device).double()    # (B, U_t_max, K+3)
        sizes_dict = envs_dict["sizes"]  # dict with "Ns", "Us" (likely tensors on device or cpu)

        # make sure Ns and Us are tensors on device
        Ns = torch.as_tensor(sizes_dict["Ns"], dtype=torch.long, device=device)
        Us = torch.as_tensor(sizes_dict["Us"], dtype=torch.long, device=device)

        U_t_max = U_edge_index_batch.shape[2]  # current max edges this step

        # masks for critic at this time step
        node_masks, edge_masks = make_batch_masks(Ns, Us, x0.device)  # (B, N_max) & (B, U_t_max)

        with torch.no_grad():
            # actor: returns h_L, e_L, logits, updated coords x_L
            h_L, e_L, logits, x_L = actor(
                x0, node_feat_batch, U_edge_index_batch, edge_feat_batch,
                candidate_mask_batch, Ns=Ns, Us=Us
            )

            # probs over edges (B, U_t_max)
            probs = torch.softmax(logits, dim=1)

            # sample actions (B,)
            actions = torch.multinomial(probs, num_samples=1).squeeze(1)

            # log π(a_t | s_t) for chosen actions (B,)
            log_prob_action = torch.log(
                probs.gather(1, actions.unsqueeze(1)).squeeze(1)
            )

            # critic: value for each env (B,)
            values = critic(e_L, edge_masks)

        # step envs with actions (usually works with tensor; if not, use actions.cpu().numpy())
        obs_next, rewards, dones, infos = envs.step(actions)

        # ---- Write into buffers (on CPU to save GPU memory) ----
        # positions
        P_buffer[t] = x0.cpu()

        # edge indices: only fill first U_t_max; rest remain zero/padded
        U_edge_index_buffer[t, :, :, :U_t_max] = U_edge_index_batch.cpu()

        # node features
        node_feat_buffer[t] = node_feat_batch.cpu()

        # edge features
        edge_feat_buffer[t, :, :U_t_max, :] = edge_feat_batch.cpu()

        # actions (long)
        action_buffer[t] = actions.cpu()

        # rewards, values, log_probs
        reward_buffer[t] = torch.as_tensor(rewards, dtype=torch.float64)
        value_buffer[t]  = values.cpu().to(torch.float64)
        logit_buffer[t]  = log_prob_action.cpu().to(torch.float64)

        # dones (convert True/False to 1.0/0.0)
        done_buffer[t] = torch.as_tensor(dones, dtype=torch.float64)

        # candidate mask (bool)
        candidate_mask_buffer[t, :, :U_t_max] = candidate_mask_batch.cpu()

        # Ns, Us
        Ns_buffer[t] = Ns.cpu()
        Us_buffer[t] = Us.cpu()

        # Optional logging
        if display_every is not None and (t + 1) % display_every == 0:
            mean_r = float(rewards.mean())
            num_done = int(dones.sum())
            print(
                f"Step {t+1}/{T}: mean reward {mean_r:.6f} | done {num_done}/{envs.num_envs}"
            )

    # ---- Compute overall average reward ----
    avg_reward = reward_buffer.mean().item()
    print(f"\nAverage reward over {T} steps and {B} envs: {avg_reward:.6f}")

    buffers = {
        "P_buffer": P_buffer,
        "U_edge_index_buffer": U_edge_index_buffer,
        "node_feat_buffer": node_feat_buffer,
        "edge_feat_buffer": edge_feat_buffer,
        "action_buffer": action_buffer,
        "reward_buffer": reward_buffer,
        "value_buffer": value_buffer,
        "logit_buffer": logit_buffer,
        "done_buffer": done_buffer,
        "candidate_mask_buffer": candidate_mask_buffer,
        "Ns_buffer": Ns_buffer,
        "Us_buffer": Us_buffer,
    }

    return buffers, avg_reward

def compute_gae_from_buffers(buffers, gamma=0.99, gae_lambda=0.95):
    """
    Compute GAE advantages and returns from rollout buffers.

    Args:
        buffers: dict returned by PolicyRollout, must contain:
            - "reward_buffer": (T, B)
            - "value_buffer" : (T, B)
            - "done_buffer"  : (T, B) with 1.0 if episode ended at t
        gamma: discount factor
        gae_lambda: GAE lambda

    Returns:
        advantages_norm: (T, B) normalized advantages
        returns        : (T, B) target returns = A_t + V_t
        advantages     : (T, B) raw (unnormalized) advantages
    """
    reward_buffer = buffers["reward_buffer"]  # (T, B), float64
    value_buffer  = buffers["value_buffer"]   # (T, B), float64
    done_buffer   = buffers["done_buffer"]    # (T, B), float64

    T, B = reward_buffer.shape
    device = reward_buffer.device
    dtype  = reward_buffer.dtype

    # initialize containers
    advantages = torch.zeros(T, B, dtype=dtype, device=device)
    returns    = torch.zeros(T, B, dtype=dtype, device=device)

    # V_t and V_{t+1}
    V = value_buffer
    V_next = torch.zeros_like(V)
    V_next[:-1] = V[1:]
    V_next[-1]  = 0.0  # bootstrap value at end (or use last-next-state value if you have it)

    adv_next = torch.zeros(B, dtype=dtype, device=device)  # A_T^m = 0

    # backward pass over time
    for t in reversed(range(T)):
        done_t    = done_buffer[t]             # (B,)
        not_done  = 1.0 - done_t               # (B,)

        # temporal difference
        delta = reward_buffer[t] + gamma * not_done * V_next[t] - V[t]  # (B,)

        # GAE recursion
        adv = delta + gamma * gae_lambda * not_done * adv_next          # (B,)

        advantages[t] = adv
        adv_next = adv

    # returns target for value function
    returns = advantages + V   # (T, B)

    # normalize advantages over all (T,B)
    adv_mean = advantages.mean()
    adv_std  = advantages.std()
    advantages_norm = (advantages - adv_mean) / (adv_std + 1e-8)

    return advantages_norm, returns, advantages

def flatten_time_batch(tensor):
    """
    This function flattens a tensor: (T, B, ...) -> (T*B, ...)
    """
    T, B = tensor.shape[:2]
    return tensor.reshape(T*B, *tensor.shape[2:])

def PPO_update(
    actor, critic, optimizer_actor, optimizer_critic, 
    buffers, advantages, returns, 
    K_epochs = 4, minibatch_size = 2048, eps_clip = 0.2, c_v=0.5, c_ent=0.01, max_grad_norm=0.5, device='cpu'
):
    """
    Conduct K_epochs of PPO update on actor and critic model

    Arguments:
        actor: nn.Module, actor model
        critic: nn.Module: critic model
        optimizer_actor: optimizer of the actor
        optimizer_critic: optimizer of the critic
        buffers: dict that contains all buffers
        advantages: tensor (T, B), either normalized or unnormalized advantages 
        returns: tensor (T, B), targets for the critic network 
        K_epochs: int = 4, number of epochs to run
        minibatch_size: int = 2048, minibatch sizes, how many (t, b) pairs contained in each batch 
        eps_clip: float = 0.2, the clip parameter when computing the L_actor 
        c_v: float = 0.5, the weight for the value loss
        c_ent: float = 0.01, the weight for the entropy loss
        device: str = "cpu", device type 
    """
    # ---- flatten & move to device ----
    x_flat        = flatten_time_batch(buffers["P_buffer"]).to(device).float()             # (T*B, N, 2)
    node_flat     = flatten_time_batch(buffers["node_feat_buffer"]).to(device).float()     # (T*B, N, d_h)
    edge_flat     = flatten_time_batch(buffers["edge_feat_buffer"]).to(device).float()     # (T*B, U_max, d_e)
    U_flat        = flatten_time_batch(buffers["U_edge_index_buffer"]).to(device).long()   # (T*B, 2, U_max)
    cand_flat     = flatten_time_batch(buffers["candidate_mask_buffer"]).to(device)        # (T*B, U_max)
    Us_flat       = flatten_time_batch(buffers["Us_buffer"]).to(device).long()             # (T*B,)
    actions_flat  = flatten_time_batch(buffers["action_buffer"]).to(device).long()         # (T*B,)
    old_logp_flat = flatten_time_batch(buffers["logit_buffer"]).to(device).float()         # (T*B,)
    adv_flat      = flatten_time_batch(advantages).to(device).float()           # (T*B,)
    returns_flat  = flatten_time_batch(returns).to(device).float()              # (T*B,)

    #re-normalize advantages over entire batch (incase the input is not normalized)
    adv_flat = (adv_flat - adv_flat.mean()) / (adv_flat.std() + 1e-8)

    num_samples = x_flat.size(0) #size of those samples = B * T

    #use train mode of both models
    actor.train()
    critic.train()

    #store mean losses
    loss_list = []; actor_loss_list = []; value_loss_list = []; entropy_loss_list = []

    for epoch in range(K_epochs):
        #permuted indices
        indices = torch.randperm(num_samples, device=device)
        #printout message
        print("----------In Epoch ({}/{})----------".format(str(epoch+1), str(K_epochs)))
        #average
        loss_avg = 0; actor_loss_avg = 0; value_loss_avg = 0; entropy_loss_avg = 0
        num_batches = 0

        for start in tqdm(range(0, num_samples, minibatch_size)):
            num_batches += 1
            #find the batch indices
            end = start + minibatch_size
            if end > num_samples - 1: end = num_samples - 1
            mb_idx = indices[start:end]

            #slice the buffer to get the batched inputs
            x_b = x_flat[mb_idx].double() # (B_mb, N, 2)
            node_b = node_flat[mb_idx].double() # (B_mb, N, d_h) batched node features
            edge_b = edge_flat[mb_idx].double() # (B_mb, U_max_global, d_e)
            U_b = U_flat[mb_idx] # (B_mb, 2, U_max_global) edge end points indices
            cand_b = cand_flat[mb_idx] # (B_mb, U_max_global)
            Us_b = Us_flat[mb_idx] # (B_mb,)
            actions_b = actions_flat[mb_idx] # (B_mb,)
            old_logp_b = old_logp_flat[mb_idx].double() # (B_mb,)
            adv_b = adv_flat[mb_idx].double() # (B_mb,)
            ret_b = returns_flat[mb_idx].double() # (B_mb,)

            B_mb, N_nodes, _ = x_b.shape
            #number of nodes is fixed 
            Ns_b = torch.full((B_mb,), N_nodes, dtype=torch.long, device=device)

            #forward actor 
            h_L, e_L, logits_new, x_L = actor(
                x_b, node_b, U_b, edge_b, cand_b, Ns=Ns_b, Us=Us_b
            )

            #compute the log prob and prob from the logits
            log_probs_all = torch.log_softmax(logits_new, dim=1) # (B_mb, U_max_global)
            probs_all = log_probs_all.exp() # (B_mb, U_max_global)

            #log probability for chosen actions
            logp_new = log_probs_all.gather(1, actions_b.unsqueeze(1)).squeeze(1)  # (B_mb,)

            # entropy (mean over batch)
            entropy = -(probs_all * log_probs_all).sum(dim=1).mean()

            #forward critic
            U_max_global = log_probs_all.size(1)
            node_mask_b, edge_mask_b = make_batch_masks(Ns_b, Us_b, device=device, U_max_global=U_max_global)
            values_new = critic(e_L, edge_mask_b) # (B_mb, )

            # ------ COMPUTE PPO LOSS -------
            # rejection sampling ratio
            ratios = torch.exp(logp_new - old_logp_b) # (B_mb, )
            #compute actor loss
            surr1 = ratios * adv_b
            surr2 = torch.clamp(ratios, 1.0 - eps_clip, 1.0 + eps_clip) * adv_b
            actor_loss = -torch.min(surr1, surr2).mean()

            #compute value loss
            value_loss = 0.5 * (values_new - ret_b).pow(2).mean()

            #assemble total loss
            loss = actor_loss + c_v * value_loss - c_ent * entropy

            #take a step forward for both optimizers
            optimizer_actor.zero_grad()
            optimizer_critic.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(actor.parameters(), max_grad_norm)
            nn.utils.clip_grad_norm_(critic.parameters(), max_grad_norm)
            optimizer_actor.step()
            optimizer_critic.step()

            #print out current losses in this batch
            print(f"Loss: {loss.item():.3f} | Actor loss: {actor_loss.item():.3f} | Value loss: {value_loss.item():.3f} | Entropy loss: {entropy.item():.3f}")
            loss_avg += loss.item(); actor_loss_avg += actor_loss.item()
            value_loss_avg += value_loss.item(); entropy_loss_avg += entropy.item()
        loss_list.append(loss_avg / num_batches)
        actor_loss_list.append(actor_loss_avg / num_batches)
        value_loss_list.append(value_loss_avg / num_batches)
        entropy_loss_list.append(entropy_loss_avg / num_batches)
    return loss_list, actor_loss_list, value_loss_list, entropy_loss_list

import torch

def PolicyEvaluation(
    envs, actor,
    T, N, d_h, rbf_K,
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu"),
    display_every=10, greedy = False
):
    """
    Run a greedy evaluation rollout of length T over `envs` using `actor`.

    Differences from PolicyRollout:
      - No critic involved.
      - Actions are chosen greedily: argmax over logits/probs.
      - Still tracks the some same movement-related buffers (positions, edges, actions, rewards, etc.),

    Arguments:
        envs: MeshRefineVecEnv object, representing a sequence of parallel envs
        actor: actor model
        T: number of total time steps to take across all envs 
        N: number of nodes in each graph
        d_h: node embedding dimension
        rbf_K: number of RBF centers used 
        device: device type
        display_every: int, display progress every this many steps (or None to disable)
        greedy: whether to use greedy sampling 

    Returns:
        buffers: dict of all recorded tensors (excluding value_buffer)
        avg_reward: scalar float, mean reward over all envs and all steps
        tri_list: List[tensor], a list of tri indices
    """
    B = envs.num_envs                  # number of parallel envs
    U_global_max = 3 * N               # global upper bound for edges

    # ---- Allocate buffers ----
    # node positions
    P_buffer = torch.zeros(T, B, N, 2, dtype=torch.float64)

    # edge indices (int)
    U_edge_index_buffer = torch.zeros(
        T, B, 2, U_global_max, dtype=torch.long
    )

    # actions (int indices)
    action_buffer = torch.zeros(T, B, dtype=torch.long)

    # rewards, log_probs, dones
    reward_buffer = torch.zeros(T, B, dtype=torch.float64)
    logit_buffer  = torch.zeros(T, B, dtype=torch.float64)   # log π(a|s) for chosen action
    done_buffer   = torch.zeros(T, B, dtype=torch.float64)   # 0/1 as float

    # sizes
    Ns_buffer = torch.zeros(T, B, dtype=torch.long)
    Us_buffer = torch.zeros(T, B, dtype=torch.long)

    #episode buffer
    episode_buffer = torch.zeros(T, B, device=device, dtype=torch.long)

    # ---- Evaluation mode ----
    actor.eval()

    episode_counts = torch.zeros(B, device=device, dtype=torch.long)
    #store the tri_list
    tri_list = []

    # ---- Rollout loop ----
    for t in range(T):
        # get packed batch from envs
        envs_dict = envs.current_packed_batch()

        x0 = envs_dict["P_batch"].to(device).double()              # (B, N, 2)
        U_edge_index_batch = envs_dict["U_edge_index_batch"].to(device)  # (B, 2, U_t_max), long
        candidate_mask_batch = envs_dict["candidate_mask"].to(device).bool()  # (B, U_t_max)
        node_feat_batch = envs_dict["node_feat_batch"].to(device).double()    # (B, N, d_h)
        edge_feat_batch = envs_dict["edge_feat_batch"].to(device).double()    # (B, U_t_max, K+3)
        sizes_dict = envs_dict["sizes"]

        #append the tri_list
        tri_list.append(envs_dict["tri_batch"])

        # ensure Ns, Us are tensors on device
        Ns = torch.as_tensor(sizes_dict["Ns"], dtype=torch.long, device=device)
        Us = torch.as_tensor(sizes_dict["Us"], dtype=torch.long, device=device)

        U_t_max = U_edge_index_batch.shape[2]  # current max edges this step

        

        with torch.no_grad():
            # actor: returns h_L, e_L, logits, updated coords x_L
            h_L, e_L, logits, x_L = actor(
                x0, node_feat_batch, U_edge_index_batch, edge_feat_batch,
                candidate_mask_batch, Ns=Ns, Us=Us
            )

            # probs over edges (B, U_t_max)
            probs = torch.softmax(logits, dim=1)

            # actions (B,) instead of sampling
            if greedy:
                actions = probs.argmax(dim=1)
            else:
                actions = torch.multinomial(probs, num_samples=1).squeeze(1)

            # log π(a_t | s_t) for chosen actions (B,)
            log_prob_action = torch.log(
                probs.gather(1, actions.unsqueeze(1)).squeeze(1)
            )

        # step envs with greedy actions
        obs_next, rewards, dones, infos = envs.step(actions)
        #increment episode count
        episode_counts += torch.as_tensor(dones, dtype=torch.long)
        episode_buffer[t] = episode_counts.clone()

        # ---- Write into buffers (on CPU) ----
        P_buffer[t] = x0.cpu()

        U_edge_index_buffer[t, :, :, :U_t_max] = U_edge_index_batch.cpu()

        action_buffer[t] = actions.cpu()

        reward_buffer[t] = torch.as_tensor(rewards, dtype=torch.float64)
        logit_buffer[t]  = log_prob_action.cpu().to(torch.float64)
        done_buffer[t]   = torch.as_tensor(dones, dtype=torch.float64)

        Ns_buffer[t] = Ns.cpu()
        Us_buffer[t] = Us.cpu()

        # Optional logging
        if display_every is not None and (t + 1) % display_every == 0:
            mean_r = float(rewards.mean())
            num_done = int(dones.sum())
            print(
                f"[Eval] Step {t+1}/{T}: mean reward {mean_r:.6f} | "
                f"done {num_done}/{envs.num_envs}"
            )

    # ---- Compute overall average reward ----
    avg_reward = reward_buffer.mean().item()
    print(f"\n[Eval] Average reward over {T} steps and {B} envs: {avg_reward:.6f}")

    buffers = {
        "P_buffer": P_buffer,
        "U_edge_index_buffer": U_edge_index_buffer,
        "action_buffer": action_buffer,
        "reward_buffer": reward_buffer,
        "logit_buffer": logit_buffer,
        "done_buffer": done_buffer,
        "Ns_buffer": Ns_buffer,
        "Us_buffer": Us_buffer,
        "episode_buffer": episode_buffer
    }

    return buffers, avg_reward, tri_list