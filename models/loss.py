import torch
import torch.nn.functional as F

def contrastive_loss(embed_0, embed_1, ratio):
    embed_0 = F.normalize(embed_0, dim=2)
    embed_1 = F.normalize(embed_1, dim=2)

    cosine_sim = torch.matmul(embed_0, embed_1.permute(0,2,1))
    cosine_sim = torch.exp(cosine_sim).flatten(1)

    # Calculate the number of vectors to align
    batch_size, seq_len, _ = embed_0.size()
    num_to_align = int(seq_len * ratio)

    diagonal_indices = [i * seq_len + i for i in range(num_to_align)]

    group_1 = cosine_sim[:, diagonal_indices]
    mask = torch.ones(cosine_sim.size(), dtype=torch.bool)
    mask[:, diagonal_indices] = False
    group_0 = cosine_sim[mask]

    con_loss = -torch.log(group_1.sum()/group_0.sum())

    return con_loss

def sga_loss(slots_m, slots_u1, slots_u2, num_slots=5):
    # intra-sim
    intra_sim_m = cosine_sim(slots_m, slots_m)
    intra_sim_u1 = [cosine_sim(embed, embed) for embed in slots_u1]
    intra_sim_u2 = [cosine_sim(embed, embed) for embed in slots_u2]
    select_m = slots_selection(intra_sim_m)
    select_u1 = [slots_selection(sim) for sim in intra_sim_u1]
    select_u2 = [slots_selection(sim) for sim in intra_sim_u2]

    # inter-sim
    inter_sim_u1 = [cosine_sim(slots_m, embed) for embed in slots_u1]
    inter_sim_u2 = [cosine_sim(slots_m, embed) for embed in slots_u2]
    selected_u1 = [sga_selection(sim, num_slots) for sim in inter_sim_u1]
    selected_u2 = [sga_selection(sim, num_slots) for sim in inter_sim_u2]
    
    group_1 = torch.cat([torch.stack(selected_u1, dim=0), torch.stack(selected_u2, dim=0)], dim=0)
    group_0 = torch.cat([select_m.unsqueeze(0), torch.stack(select_u1, dim=0), torch.stack(select_u2, dim=0)], dim=0)

    con_loss = -torch.log(group_1.sum()/group_0.sum())

    return con_loss

def cosine_sim(tensor1, tensor2):
    tensor1 = F.normalize(tensor1, dim=2)
    tensor2 = F.normalize(tensor2, dim=2)
    cosine_sim = torch.matmul(tensor1, tensor2.permute(0,2,1))
    cosine_sim = torch.exp(cosine_sim)
    return cosine_sim

def sga_selection(cosine_sim, k):
    upper_triangular = torch.triu(cosine_sim)
    flattened_upper_triangular = upper_triangular.flatten(1)
    top_values, _ = torch.topk(flattened_upper_triangular, k)
    return top_values.flatten()

def slots_selection(cosine_sim):
    batch_size, seq_len, _ = cosine_sim.size()
    cosine_sim = cosine_sim.flatten(1)
    diagonal_indices = [i * seq_len + i for i in range(seq_len)]

    mask = torch.ones(cosine_sim.size(), dtype=torch.bool)
    mask[:, diagonal_indices] = False
    group_0 = cosine_sim[mask]
    return group_0



# ada_slot loss:
def _active_mask(x, eps=0.0):
    # x: [B, N, D]
    # returns mask: [B, N] True for non-zero slots
    # If masked slots are exactly zeros, eps=0 is fine; if tiny noise exists, raise eps a bit.
    return (x.abs().sum(dim=-1) > eps)

def _greedy_bipartite_match(sim):
    
    idx = torch.argmax(sim, dim=0)  # [N]
    # use idx to select one element from each column
    B, N = sim.shape
    # selected
    matches = sim[idx, torch.arange(N, device=sim.device)]  # [N]
    return (1 - matches).mean()

def _repulsion_loss(norm_feats):
    # norm_feats: [M, D], already L2-normalized
    # Penalize high cosine similarity among different slots
    m = norm_feats.size(0)
    if m <= 1:
        return norm_feats.new_zeros(())
    gram = norm_feats @ norm_feats.T  # [M, M], diag=1
    # take off-diagonals
    off_mask = ~torch.eye(m, dtype=torch.bool, device=norm_feats.device)
    off_vals = gram[off_mask]
    # Hinge on similarity above margin
    return F.relu(off_vals).mean()

def match_and_contrast(
    A_tuple, B_tuple,
    weight_pull=1.0,
    weight_repulsion=0.5,
):
    """
    A: [B, Na, D]
    B: [B, Nb, D]
    """
    A = A_tuple[0]
    B = B_tuple[0]
    assert A.dim() == 3 and B.dim() == 3 and A.size(0) == B.size(0) and A.size(2) == B.size(2)
    Bsz, Na, D = A.shape

    losses = []
    a_mask = A_tuple[1]
    b_mask = B_tuple[1]
    
    for i in range(Bsz):
        a_active_mask = a_mask[i]  # [Na]
        b_active_mask = b_mask[i]  # [Nb]

        a_idx_all = torch.nonzero(a_active_mask, as_tuple=False).squeeze(1)  # [ma]
        b_idx_all = torch.nonzero(b_active_mask, as_tuple=False).squeeze(1)  # [mb]

        A_i = A[i, a_idx_all]  # [ma, D]
        B_i = B[i, b_idx_all]  # [mb, D]

        # Normalize for cosine similarity
        A_i_n = F.normalize(A_i, dim=-1)
        B_i_n = F.normalize(B_i, dim=-1)

        # Similarity matrix
        sim = A_i_n @ B_i_n.T  # [ma, mb], cosine similarity

        # Greedy 1-to-1 matching to pick exactly mb pairs (since act_a >= act_b)
        loss_pull = _greedy_bipartite_match(sim)

        # Intra-set repulsion among active slots (optional but often helpful)
        loss_rep_a = _repulsion_loss(A_i_n)
        loss_rep_b = _repulsion_loss(B_i_n)

        losses.append(weight_pull*loss_pull + weight_repulsion*loss_rep_a + weight_repulsion*loss_rep_b)
    
    return  torch.stack(losses).mean()

def ada_sga_loss(slots_m, slots_u1, slots_u2):
    losses1 = []
    losses2 = []
    for u1 in slots_u1:
        losses1.append(match_and_contrast(slots_m, u1))
    for u2 in slots_u2:
        losses2.append(match_and_contrast(slots_m, u2))
    loss = (torch.stack(losses1).mean() + torch.stack(losses2).mean())/2
    return loss