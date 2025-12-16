import os
import torch
from matplotlib import pyplot as plt

from env import *
from PPO import *
from model import *

N = 50
rbf_K = 16           # -> edge feature dim K+3; node feature 6
m = 64               # 64 envs in parallel
eps_return = 1e-6
patience = 300
max_steps_per_episode = 300
T = 600              # steps per rollout

K_epochs = 5

# model structure parameters
d_h, d_e = 6, rbf_K + 3
L_EGNN = 3
use_coord_update = True
msg_hid = 16
droprate = 0.1

d_g = 32
MLP_phi_hidden = [24, 24, 32]
MLP_val_hidden = [32, 16, 8]
MLP_phi_droprate = 0.1
MLP_val_droprate = 0.1
agg = "sum"

# PPO parameters
gamma = 0.99
gae_lambda = 0.95
lr_actor = 3e-4
lr_critic = 1e-3

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

rounds = 10          # rounds per flip rate
flip_rates = [1, 2, 3, 4, 5, 6]

# -------------------------------
# Logging root directory
# -------------------------------
base_logdir = "logs_flip_sweep"
os.makedirs(base_logdir, exist_ok=True)

# -------------------------------
# Create ONE shared actor & critic
# -------------------------------
actor = MeshRefineBackbone(d_h, d_e, L_EGNN, use_coord_update, msg_hid, droprate)
critic = ValueHeadSimple(
    d_e, d_g,
    MLP_phi_hidden, MLP_val_hidden,
    MLP_phi_droprate=MLP_phi_droprate,
    MLP_val_droprate=MLP_val_droprate,
    agg=agg,
)

actor = actor.double().to(device)
critic = critic.double().to(device)

optimizer_actor = torch.optim.Adam(actor.parameters(), lr=lr_actor, eps=1e-5)
optimizer_critic = torch.optim.Adam(critic.parameters(), lr=lr_critic, eps=1e-5)

# store everything if you want at the end
all_results = {}

# -------------------------------
# Loop over flip rates, training cumulatively
# -------------------------------
for flip_rate in flip_rates:
    print("\n" + "=" * 60)
    print(f"Training on flip_rate = {flip_rate} (continuing from previous weights)")
    print("=" * 60)

    # Per-flip-rate log dir
    run_dir = os.path.join(base_logdir, f"flip_{flip_rate}")
    os.makedirs(run_dir, exist_ok=True)

    # (Re)create envs for this flip_rate
    # NOTE: adapt flip_rate arg name if your MeshRefineVecEnv signature is different
    envs = MeshRefineVecEnv(
        num_envs=m,
        N=N,
        patience=patience,
        eps_return=eps_return,
        max_steps_per_episode=max_steps_per_episode,
        flip_rate=flip_rate,   # <--- adjust if needed
    )

    avg_reward_list = []          # one scalar per round
    value_loss_rounds = []        # list of lists: [ [epoch losses], ... ]
    actor_loss_rounds = []
    entropy_loss_rounds = []

    for r in range(rounds):
        print(f"\n------------ Round {r} (flip_rate={flip_rate}) ------------")

        # ------- Rollout -------
        actor.eval()
        critic.eval()
        buffers, avg_reward = PolicyRollout(
            envs, actor, critic,
            T, N, d_h, rbf_K,
            device=device,
            display_every=20,
        )
        avg_reward_list.append(avg_reward)
        print(f"[flip={flip_rate}] Round {r}: rollout avg reward = {avg_reward:.6f}")

        # ------- GAE -------
        advantages_norm, returns, advantages = compute_gae_from_buffers(
            buffers, gamma=gamma, gae_lambda=gae_lambda
        )

        # ------- PPO Update -------
        actor.train()
        critic.train()
        loss_list, actor_loss_list, value_loss_list, entropy_loss_list = PPO_update(
            actor, critic,
            optimizer_actor, optimizer_critic,
            buffers,
            advantages_norm,  # use normalized advantages for PPO
            returns,
            K_epochs=K_epochs,
            minibatch_size=2048,
            eps_clip=0.2,
            c_v=0.5,
            c_ent=0.01,
            max_grad_norm=0.5,
            device=device,
        )

        # Log per-round stats
        mean_value_loss  = float(torch.tensor(value_loss_list).mean().item())
        mean_actor_loss  = float(torch.tensor(actor_loss_list).mean().item())
        mean_entropy     = float(torch.tensor(entropy_loss_list).mean().item())

        print(
            f"[flip={flip_rate}] Round {r}: "
            f"mean value loss = {mean_value_loss:.6f}, "
            f"mean actor loss = {mean_actor_loss:.6f}, "
            f"mean entropy    = {mean_entropy:.6f}"
        )

        value_loss_rounds.append(value_loss_list)
        actor_loss_rounds.append(actor_loss_list)
        entropy_loss_rounds.append(entropy_loss_list)

    # -------------------------------
    # Save model snapshot after THIS flip_rate
    # -------------------------------
    torch.save(actor.state_dict(), os.path.join(run_dir, f"actor_after_flip{flip_rate}.pt"))
    torch.save(critic.state_dict(), os.path.join(run_dir, f"critic_after_flip{flip_rate}.pt"))
    print(f"Saved models for flip_rate={flip_rate} to {run_dir}")

    # -------------------------------
    # Save raw logs (for later analysis)
    # -------------------------------
    log_data = {
        "flip_rate": flip_rate,
        "avg_reward_list": avg_reward_list,
        "value_loss_rounds": value_loss_rounds,   # shape: [round][epoch]
        "actor_loss_rounds": actor_loss_rounds,
        "entropy_loss_rounds": entropy_loss_rounds,
    }
    torch.save(log_data, os.path.join(run_dir, f"logs_flip{flip_rate}.pt"))
    print(f"Saved log data for flip_rate={flip_rate} to logs_flip{flip_rate}.pt")

    # -------------------------------
    # Plot & save avg reward curve (per round)
    # -------------------------------
    plt.figure()
    plt.plot(avg_reward_list, "o-")
    plt.grid(True)
    plt.xlabel("Round")
    plt.ylabel("Average Reward per Rollout")
    plt.title(f"Flip rate {flip_rate} – Avg Reward per Round")
    plt.savefig(os.path.join(run_dir, f"avg_reward_flip{flip_rate}.png"),
                dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved reward plot: avg_reward_flip{flip_rate}.png")

    # -------------------------------
    # Plot & save value-loss trace (all epochs across all rounds)
    # value_loss_rounds: list of length = rounds, each is list of length K_epochs
    # Flatten to one long trace
    # -------------------------------
    value_loss_trace = [vl for round_losses in value_loss_rounds for vl in round_losses]

    plt.figure()
    plt.plot(value_loss_trace, "-")
    plt.grid(True)
    plt.xlabel("Epoch index (flattened over rounds)")
    plt.ylabel("Value Loss")
    plt.title(f"Flip rate {flip_rate} – Value Loss Trace")
    plt.savefig(os.path.join(run_dir, f"value_loss_flip{flip_rate}.png"),
                dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved value loss plot: value_loss_flip{flip_rate}.png")

    # record in global dict too
    all_results[flip_rate] = log_data

# Save all aggregated results (optional)
torch.save(all_results, os.path.join(base_logdir, "all_results_flip_rate_sweep.pt"))
print(f"\nSaved aggregated results to {os.path.join(base_logdir, 'all_results_flip_rate_sweep.pt')}")
