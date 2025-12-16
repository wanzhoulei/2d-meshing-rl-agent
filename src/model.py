import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from util import *

##this is a utlity class for MLP that we can use easily to build MLP
class MLP(nn.Module):
    """
    A utility MLP class
    """

    def __init__(self, in_dim, hid_dim, out_dim, num_layers=2, act=nn.SiLU, dropout=0.0):
        """Constructor
        Arguments:
            in_dim: int, input dimension 
            hid_dim: int, hidden layer dimension (fixed)
            out_dim: int, output dimension
            num_layers: int, number of hidden layers
            act: function, activation to use 
            dropout: float, dropout rate in each layer (fixed uniform in each layer), if zero, no dropout

        Returns:
            model: a nn.Module object that is the MLP
        """
        super().__init__()
        layer = [] #temp container to store all intermediate layer
        dims = [in_dim] + [hid_dim]*num_layers + [out_dim]
        for i in range(len(dims)-1):
            #the linear layer 
            layer.append(nn.Linear(dims[i], dims[i+1]))
            #if i -> i+1 is not the last layer, append activation and dropout
            if i+1 != len(dims)-1:
                #the activation function 
                layer.append(act())
                #optionally append dropout layer 
                if dropout != 0:
                    layer.append(nn.Dropout(dropout))
        #instantiate a nn.Sequential obj
        self.net = nn.Sequential(*layer)

    def forward(self, x):
        """The forward evaluation function 
        Arguments:
            x: tensor (B, in_dim) 
                batched inputs
        Returns:
            out: tensor (B, out_dim)
        """

        return self.net(x)
    
class EdgeAugEGNNLayer(nn.Module):
    """
    One layer of Edge-augmented EGNN with:
      e_{ij}^{l+1} = Phi_e( e_{ij}^l, Psi(h_i^l) + Psi(h_j^l) )        # undirected state
      m_{ij}^l     = Phi_m( h_i^l, h_j^l, d_{ij}^l, e_{ij}^{l+1} )      # directed messages
      x_i^{l+1}    = x_i^l + (1/|Ni|) sum_{j in Ni} (x_i^l - x_j^l)*Phi_x(m_{ij}^l)  (optional)
      m_i^l        = sum_{j in Ni} m_{ij}^l
      e_i^l        = sum_{j in Ni} Phi_u(e_{ij}^{l+1})
      h_i^{l+1}    = Phi_h( h_i^l, m_i^l, e_i^l )
    """
    def __init__(self, d_h, d_e, use_coord_update=True, msg_hidden=32, drop=0.0):
        super().__init__()
        self.use_coord_update = use_coord_update
        self.psi   = MLP(d_h, msg_hidden, d_h, num_layers=3, dropout=drop)
        self.phi_e = MLP(d_h + d_e, msg_hidden, d_e, num_layers=3, dropout=drop)
        self.phi_m = MLP(2*d_h + d_e + 1, msg_hidden, d_h, num_layers=3, dropout=drop)
        self.phi_x = MLP(d_h, msg_hidden, 1, num_layers=3, dropout=drop)
        self.phi_u = MLP(d_e, msg_hidden, d_h, num_layers=3, dropout=drop)
        self.phi_h = MLP(3*d_h, msg_hidden, d_h, num_layers=3, dropout=drop)
        self.ln_h  = nn.LayerNorm(d_h)
        self.ln_e  = nn.LayerNorm(d_e)

    def forward(self, x, h, U_edge_index, e, node_mask=None, edge_mask=None):
        """
        The batched forward method. It handles padded inputs 
        
        x:            (B, N, 2), N is padded 
        h:            (B, N, d_h) N is padded 
        U_edge_index: (B, 2, U) undirected edges (store each {i,j} once, e.g., i<j), U is padded 
        e:            (B, U, d_e) shared edge features per undirected edge, U is padded
        node_mask: (B, N) bool, true for real nodes, false for padded 
        edge_mask: (B, U) bool, true for real edges, false for padded 

        returns:
          x_next: (B, N, 2) padded
          h_next: (B, N, d_h) padded 
          e_next: (B, U, d_e) padded 
        """
        B, N, _   = x.shape
        _, _, U   = U_edge_index.shape
        _, _, d_h = h.shape
        _, _, d_e = e.shape

        #default node and edge masks are all valid
        if node_mask is None:
            node_mask = torch.ones(B, N, dtype=torch.bool, device=x.device)
        if edge_mask is None:
            edge_mask = torch.ones(B, U, dtype=torch.bool, device=x.device)

        # Directed view: (B,2,D), (B,D) with D=2U
        D_edge_index, dir2undir = make_directed_view(U_edge_index, both_directions=True)  # (B,2,2U), (B,2U)
        D = D_edge_index.size(-1)
        i = D_edge_index[:, 0, :]  # (B,D)
        j = D_edge_index[:, 1, :]  # (B,D)

        #mask for directed edges: dublicate undirected mask in both directions 
        D_mask = edge_mask.unsqueeze(-1).expand(B, U, 2).reshape(B, D) #shape (B, 2U)

        # Distances on directed edges: (B,D,1)
        d_ij = edge_lengths(x, D_edge_index).unsqueeze(-1)      # (B,D,1)
        #zero out padded edges before normalization 
        d_ij = d_ij * D_mask.unsqueeze(-1) #padded edges -> 0 distance
        #normalization using only valid edges 
        valid_edge_counts = D_mask.sum(dim=1, keepdim=True).clamp_min(1)
        mean_d = d_ij.sum(dim=1, keepdim=True) / valid_edge_counts.unsqueeze(-1)
        mean_d = mean_d.clamp_min(1e-9)
        d_ij = d_ij / mean_d

        # Edge update on undirected edges
        ui = U_edge_index[:, 0, :]  # (B,U)
        uj = U_edge_index[:, 1, :]  # (B,U)
        bU = torch.arange(B, device=h.device).view(B, 1).expand(B, U)
        
        hi_u = h[bU, ui, :]  # (B,U,d_h)
        hj_u = h[bU, uj, :]  # (B,U,d_h)
        psi_sum = self.psi(hi_u) + self.psi(hj_u)               # (B,U,d_h)
        
        e_input = torch.cat([e, psi_sum], dim=-1)               # (B,U,d_e+d_h)
        e_next  = e + self.phi_e(e_input)                       # residual, (B,U,d_e)
        e_next  = self.ln_e(e_next)

        #zero out padded edges 
        e_next = e_next * edge_mask.unsqueeze(-1) # (B, U, d_e)

        # Directed messages m_ij
        bD  = torch.arange(B, device=h.device).view(B, 1).expand(B, D)
        hi  = h[bD, i, :]                                       # (B,D,d_h)
        hj  = h[bD, j, :]                                       # (B,D,d_h)
        e_on_dir = e_next[bD, dir2undir, :]                     # (B,D,d_e)
        m_input  = torch.cat([hi, hj, d_ij, e_on_dir], dim=-1)  # (B,D,2d_h+1+d_e)
        m_ij     = self.phi_m(m_input)                          # (B,D,d_h)

        #zero out messages on padded directed edges 
        m_ij = m_ij * D_mask.unsqueeze(-1)

        # Optional coordinate update
        if self.use_coord_update:
            s_ij = self.phi_x(m_ij).squeeze(-1)                 # (B,D)
            # degree per destination i: scatter ones
            ones = torch.ones(B, D, 1, device=h.device, dtype=h.dtype)
            deg  = scatter_add(ones, i, N).squeeze(-1)          # (B,N)
            deg  = deg.clamp_min(1.0)
            xi, xj = x[bD, i, :], x[bD, j, :]                   # (B,D,2)
            delta  = (xi - xj) * s_ij.unsqueeze(-1)             # (B,D,2)
            dx     = scatter_add(delta, i, N)                   # (B,N,2)
            x_next = x + dx / deg.unsqueeze(-1)                 # (B,N,2)
        else:
            x_next = x

        # Aggregate directed messages into nodes
        m_i = scatter_add(m_ij, i, N)                           # (B,N,d_h)

        # Edge feature aggregation to both endpoints
        u_ij = self.phi_u(e_next)                               # (B,U,d_h)

        # Build per-endpoint scatter for ui and uj
        # First endpoint accumulation
        e_i_1 = scatter_add(u_ij, ui, N)                       # (B,N,d_h)
        # Second endpoint accumulation
        e_i_2 = scatter_add(u_ij, uj, N)                       # (B,N,d_h)
        e_i   = e_i_1 + e_i_2                                  # (B,N,d_h)

        # Node update
        h_input = torch.cat([h, m_i, e_i], dim=-1)             # (B,N,3d_h)
        h_next  = h + self.phi_h(h_input)                      # residual
        # LayerNorm over last dim works per node independently
        h_next  = self.ln_h(h_next)

        #zero out padded nodes so garbage never leaks 
        h_next = h_next * node_mask.unsqueeze(-1) #(B, N, d_h)
        x_next = x_next * node_mask.unsqueeze(-1) #(B, N, 2)

        return x_next, h_next, e_next

class MeshRefineBackbone(nn.Module):
    """
    Stack L layers of edge augmented EGNN 
    Computes per-edge logits of whether to flip (per *undirected* edge)

    Forward returns:
        - h_L: tensor (B, N, d_h), final node feature for B meshes
        - e_L: tensor (B, U, d_e), final edge feature (U = # undirected edges)
        - logits: tensor (B, U), only meaningful when candidate_mask == True, otherwise set to -inf
        - x_L: tensor (B, N, 2), final node position 
    """

    def __init__(self, d_h, d_e, L, use_coord_update=True, msg_hid=32, drop=0.0, head_num_layer=5):
        """Constructor
        Arguments:
            d_h: int, node feature dimension
            d_e: int, edge feature dimension 
            L: int, number of edge-augmented EGNN layers
            use_coord_update: Bool, default True, whether to move the node positions 
            msg_hid: int, hidden layer dimension 
            drop: float, dropout rate in each intermediate layer
        """
        super().__init__()
        self.layers = nn.ModuleList([
            EdgeAugEGNNLayer(d_h, d_e, use_coord_update, msg_hid, drop) for _ in range(L)
        ])
        # per-edge MLP: z_ij = MLP_h(e_ij^L)
        self.edge_head = MLP(d_e, msg_hid, 1, num_layers=head_num_layer, dropout=drop)

    @staticmethod
    def normalize_edge_lengths(x, edge_index, e, scale='mean'):
        d = edge_lengths(x, edge_index)  # (B, E)
        if scale == 'mean':
            s = d.mean(dim=1, keepdim=True).clamp_min(1e-9)
        elif scale == 'median':
            s = d.median(dim=1, keepdim=True).values.clamp_min(1e-9)
        else:
            s = torch.ones(d.size(0), 1, device=x.device)
        return d / s  # (B, E)

    def forward(self, x, h0, U_edge_index, e0, candidate_mask=None, Ns=None, Us=None):
        """
        This forward method handles padded inputs. Padded nodes and edges are not involved in the computation. 
        The outputs are also padded with 0.

        Arguments:
            x: tensor (B, N_max, 2), initial node positions, padded
            h0: tensor (B, N_max, d_h), initial node features, padded
            U_edge_index: tensor (B, 2, U_max) undirected edges (store each {i,j} once, e.g., i<j), padded
            e0: tensor (B, U_max, d_e), initial edge features (shared per undirected edge), padded
            candidate_mask: tensor (B, U_max) boolean mask (True for edges we can flip). If None, all True. padded 
            Ns: list or 1d tensor of length B, number of nodes per graph 
            Us: list or 1d tensor of length B, number of edges per graph

        Returns: 
            h_L: tensor (B, N_max, d_h), final node features, padded
            e_L: tensor (B, U_max, d_e), final edge features, padded
            logits: tensor (B, U_max) logits for each edge, padded, -inf if the edge is not flippable or padded
            x_L: tensor (B, N_max, 2), final node positions, padded 
        """
        B = x.size(0)
        device = x.device
        U_max = U_edge_index.size(-1)
        N_max = x.size(1)

        #build node and edge masks from Ns, Us, if provided 
        if Ns is not None and Us is not None:
            node_mask, edge_mask = make_batch_masks(Ns, Us, device)
            #make sure masks match tensor shapes 
            if node_mask.size(1) < N_max:
                pad_n = N_max - node_mask.size(1)
                node_mask = torch.cat(
                    [node_mask, torch.zeros(B, pad_n, dtype=torch.bool, device=device)], dim = 1
                )
            elif node_mask.size(1) > N_max:
                node_mask = node_mask[:, :N_max]
                
            if edge_mask.size(1) < U_max:
                pad_u = U_max - edge_mask.size(1)
                edge_mask = torch.cat(
                    [edge_mask, torch.zeros(B, pad_u, dtype=torch.bool, device=device)], dim = 1
                )
            elif edge_mask.size(1) > U_max:
                edge_mask = edge_mask[:, :U_max]
        else: #if Ns Us not provided, we assume all nodes and edges are valid
            node_mask = torch.ones(B, N_max, dtype=torch.bool, device=device)
            edge_mask = torch.ones(B, U_max, dtype=torch.bool, device=device)

        #default candidate masks are all flippable
        if candidate_mask is None:
            candidate_mask = torch.ones(B, U_edge_index.size(-1), dtype=torch.bool, device=x.device)
        else:
            candidate_mask = candidate_mask.to(torch.bool)

        #set all padded edges unflippable
        candidate_mask = candidate_mask & edge_mask

        x_l, h_l, e_l = x, h0, e0
        for layer in self.layers:
            x_l, h_l, e_l = layer(
                x_l, h_l, U_edge_index, e_l, 
                node_mask = node_mask, 
                edge_mask = edge_mask,
            )   # all batched

        # per-edge head: (B,U,1) -> (B,U)
        all_logits = self.edge_head(e_l).squeeze(-1)              # (B,U_max)
        neg_inf = torch.finfo(all_logits.dtype).min
        
        logits = torch.where(candidate_mask, all_logits, torch.full_like(all_logits, neg_inf))
        
        return h_l, e_l, logits, x_l
    
#idea 3: baseline very simple critic value head 
class ValueHeadSimple(nn.Module):
    """
    This is the simple value head design. 
    global embedding g = \sum_{i=1}^U (MLP1(e_i^L)), aggregation of MLP transformed edge final features
    Value = MLP2(g) as scalar 
    """
    def __init__(
        self, 
        d_e: int, #edge embedding dimension 
        d_g: int, #global embedding dimension
        ##MLP structural parameters
        MLP_phi_hidden, #hidden layers sizes 
        MLP_val_hidden, 
        MLP_phi_act = nn.ReLU,
        MLP_val_act = nn.ReLU,
        MLP_phi_droprate = None, 
        MLP_val_droprate = None, 
        #aggregation
        agg: str = "sum", #aggregation method, either sum or mean
    ):
        """
        Arguments:
            d_e: int, final edge embedding dimension 
            d_g: target global embedding dimension 
            agg: str, aggregation method, either sum or mean
            MLP_phi_act: activation function used in MLP_phi
            MLP_val_act: activation function used in MLP_val
            MLP_phi_hidden: list[int], hidden layer sizes in MLP_phi
            MLP_val_hidden: list[int], hidden layer sizes in MLP_val
            MLP_phi_droprate: list[float], dropout rate after each hidden layer in MLP_phi, default none 
            MLP_val_droprate: list[float], dropout rate after each hidden layer in MLP_val, default none 
        """
        super().__init__()
        if type(MLP_phi_droprate) == float:
            MLP_phi_droprate = [MLP_phi_droprate] * len(MLP_phi_hidden)
        if type(MLP_val_droprate) == float:
            MLP_val_droprate = [MLP_val_droprate] * len(MLP_val_hidden)
            
        #input validity checks
        if agg not in ("mean", "sum"):
            raise RuntimeError("Aggregation method not defined.")
        if MLP_phi_droprate and len(MLP_phi_droprate) != len(MLP_phi_hidden):
            raise RuntimeError("Dropout length does not match number of hidden layers in MLP_phi")
        if MLP_val_droprate and len(MLP_val_droprate) != len(MLP_val_hidden):
            raise RuntimeError("Dropout length does not match number of hidden layers in MLP_val")
    
        self.agg = agg
        self.MLP_phi_act = MLP_phi_act
        self.MLP_val_act = MLP_val_act
    
        #per edge projector MLP_phi
        layer_dims = [d_e, *MLP_phi_hidden, d_g]
        layers = []
        for i in range(len(layer_dims)-2):
            layers.append(nn.Linear(layer_dims[i], layer_dims[i+1]))
            layers.append(self.MLP_phi_act())
            if MLP_phi_droprate:
                layers.append(nn.Dropout(MLP_phi_droprate[i]))
        layers.append(nn.Linear(layer_dims[-2], layer_dims[-1]))
        layers.append(nn.Sigmoid())
        self.mlp_phi = nn.Sequential(*layers)
    
        #global value MLP_val
        layer_dims = [d_g, *MLP_val_hidden, 1]
        layers = []
        for i in range(len(layer_dims)-2):
            layers.append(nn.Linear(layer_dims[i], layer_dims[i+1]))
            layers.append(self.MLP_val_act())
            if MLP_val_droprate:
                layers.append(nn.Dropout(MLP_val_droprate[i]))
        layers.append(nn.Linear(layer_dims[-2], layer_dims[-1]))
        self.mlp_val = nn.Sequential(*layers)

    def forward(self, e_L: torch.Tensor, edge_mask = None) -> torch.Tensor:
        """
        This forward method can handle padded inputs. 
        
        Args:
            e_L: (B, U_max, d_e) batched edge embeddings, padded
            edge_mask: (B, U_max) bool, true for real edges, false for padded edges
            
        Returns:
            V: (B,) scalar values
        """
        
        assert e_L.dim() == 3, f"Expected (B, U, d_e), got {tuple(e_L.shape)}"
        B, U, d_e = e_L.shape

        #if the edge mask is not zero, zero out padded edge final features 
        if edge_mask is not None:
            edge_mask = edge_mask.to(e_L.device).unsqueeze(-1) #(B, U_max, 1)
            e_L = e_L * edge_mask
        
        z = self.mlp_phi(e_L.view(B * U, d_e)).view(B, U, -1)  # (B,U_max,d_g)

        #if mask is not none, we need to zero out global features of z when padded 
        if edge_mask is not None:
            z = z * edge_mask
            if self.agg == "sum":
                g = z.sum(dim=1) # (B, d_g)
            else:
                counts = edge_mask.sum(dim=1).clamp_min(1.0)
                g = z.sum(dim=1) / counts #masked mean
        else:
            g = z.sum(dim=1) if self.agg == "sum" else z.mean(dim=1)  # (B,d_g)

        V = self.mlp_val(g).squeeze(-1)  # (B,)
        return V

    
if __name__ == "__main__":
    #testing code for MLP
    print("------Testing MLP------")
    mlp_model = MLP(10, 20, 2, 3, dropout=0.1)
    print(mlp_model)
    x = torch.rand(64, 10)
    print(mlp_model(x).shape)
    print()

    # N nodes, E edges
    print("------Testing EdgeAugGNNLayer------")
    N, E = 200, 600
    d_h, d_e = 128, 128
    B = 64

    layer = EdgeAugEGNNLayer(d_h, 
            d_e, 
            use_coord_update = True, 
            msg_hidden = 128,
            drop = 0.0)

    x   = torch.randn(B, N, 2) # coords
    h0  = torch.randn(B, N, d_h) # initial node feats (yours)
    e0  = torch.randn(B, E, d_e) # initial edge feats (yours)
    edge_index = torch.randint(0, N, (B, 2, E))   # your graph edges (i,j)
    x_next, h_next, e_next = layer(x, h0, edge_index, e0)
    print(x_next.shape)
    print(h_next.shape)
    print(e_next.shape)
    print()

    #testing code
    print("------Testing Backbone------")
    # N nodes, E edges
    N, E = 20, 60
    d_h, d_e = 128, 64

    x   = torch.randn(B, N, 2)                     # coords
    h0  = torch.randn(B, N, d_h)                   # initial node feats (yours)
    e0  = torch.randn(B, E, d_e)                   # initial edge feats (yours)
    edge_index = torch.randint(0, N, (B, 2, E))   # your graph edges (i,j)
    candidate_mask = torch.rand(B, E) > 0.5

    model = MeshRefineBackbone(d_h, d_e, L=4, use_coord_update=False, msg_hid=128, drop=0.1)
    hL, eL, logits, xL = model(x, h0, edge_index, e0, candidate_mask)

    # Path 1 policy over edges (later in RL):
    probs = torch.softmax(logits, dim=0)  # masked edges are effectively zero prob
    print(probs.shape)
    print(probs)

    print("--------Testing Value Head-----------")
    d_e = 64
    d_g = 128
            
    MLP_phi_hidden = [64, 64, 128]
    MLP_val_hidden = [64, 32, 16]
    MLP_phi_droprate = 0.1
    MLP_val_droprate = 0.1

    critic = ValueHeadSimple(d_e, d_g, MLP_phi_hidden, MLP_val_hidden, MLP_phi_droprate=MLP_phi_droprate, MLP_val_droprate=MLP_val_droprate)

    B = 64; U = 100
    e_L = torch.rand(B, U, d_e)
    print(critic(e_L).shape)


