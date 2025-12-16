import torch
from matplotlib import pyplot as plt

from env import *
from PPO import *
from model import *


#hyperparameter settings
#set sampling parameters for initial states 
N = 50; flip_rate = 1
#set initial feature embedding parameters 
rbf_K = 16 #-> edge feature dim K+3; node feature 6

#env parameters 
m = 64 #64 envs to run simultanuously
eps_return = 1e-6
patience = 1000
max_steps_per_episode = 200
#total number of steps to take 
T = 400

#model structure parameters
#actor hyperparameters
d_h, d_e = 6, rbf_K + 3 #node and edge feature dimensions
L_EGNN = 3 #number of edge augmented e(n) GNN layers 
use_coord_update = True
msg_hid = 16 #hidden layer length 
droprate = 0.1 #dropout rate
#critic hyperparameters
d_g = 32 #global embedding dimension 
MLP_phi_hidden = [24, 24, 32] #hidden layers sizes 
MLP_val_hidden = [32, 16, 8]
MLP_phi_droprate = 0.1
MLP_val_droprate = 0.1
agg = "sum" #aggregation method, either sum or mean

##PPO Parameters
gamma = 0.99 
gae_lambda = 0.95

##create the actor and critic models
"""
Actor model:
    Takes batched x, h0, U_edge_index, e0, candidate_mask; Ns, Us
    Outputs batched h_L, e_L, logits, x_L
"""
actor = MeshRefineBackbone(d_h, d_e, L_EGNN, use_coord_update, msg_hid, droprate)

"""
Critic model:
    Takes batched final edge embedding e_L: (B, U, d_e); edge_mask: (B, U)
    Outputs: Mesh Values (B)
"""
critic = ValueHeadSimple(d_e, d_g, MLP_phi_hidden, MLP_val_hidden, 
                         MLP_phi_droprate = MLP_phi_droprate, 
                         MLP_val_droprate = MLP_val_droprate,
                         agg = agg)

actor = actor.double()
critic = critic.double()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
actor.to(device)
critic.to(device)

lr_actor = 3e-4
lr_critic = 1e-3  # often a bit larger than actor

optimizer_actor = torch.optim.Adam(actor.parameters(), lr=lr_actor, eps=1e-5)
optimizer_critic = torch.optim.Adam(critic.parameters(), lr=lr_critic, eps=1e-5)

#initialize m initial envs
envs = MeshRefineVecEnv(
        num_envs=m,
        N=N,
        patience=patience,
        eps_return = eps_return,
        max_steps_per_episode=max_steps_per_episode)

#compute several rounds of training 
rounds = 10
avg_reward_list = []
for r in range(rounds):
    print("============At Round {}==============".format(r))
    #rollout the policy
    buffers, avg_reward = PolicyRollout(envs, actor, critic,
        T, N, d_h, rbf_K, display_every=20)
    avg_reward_list.append(avg_reward)
    #compute the advantages and returns 
    advantages_norm, returns, advantages = compute_gae_from_buffers(buffers, gamma=gamma, gae_lambda = gae_lambda)
    #PPO Updates
    loss_list, actor_loss_list, value_loss_list, entropy_loss_list =  PPO_update(actor, critic, optimizer_actor, optimizer_critic, 
            buffers, advantages, returns, 
            K_epochs = 10, minibatch_size = 2048, eps_clip = 0.2, c_v=0.5, c_ent=0.01, max_grad_norm=0.5, device=device)
    print("Current Average reward of the model: ", avg_reward)

plt.plot(avg_reward_list, "*-")
plt.grid()
plt.xlabel("Round Number")
plt.ylabel("Average Reward")
plt.show()

