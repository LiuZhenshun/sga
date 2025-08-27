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