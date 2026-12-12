from copy import deepcopy

import torch
import torch.nn as nn
import torch.jit
import torchvision
import math
import random
import numpy as np


class DRKE(nn.Module):
    def __init__(self, model, args, optimizer, steps=1, episodic=False, ent_margin=0.6, margin_e0=0.4*math.log(1000)):
        super().__init__()
        self.model = model
        self.optimizer = optimizer
        self.args = args
        if args.wandb_log:
            import wandb
        self.steps = steps
        self.episodic = episodic

        self.ent_margin = ent_margin
        self.margin_e0 = margin_e0

        self.model_state, self.optimizer_state = \
            copy_model_and_optimizer(self.model, self.optimizer)
        self.use_prior_correction = args.use_prior_correction

        self.memory_bank = []

    def forward(self, x, iter_, targets=None, flag=True, group=None, select_flag=True):
        if self.episodic:
            self.reset()
        
        
        if flag:
            outputs, unselected_rel_idx, updated_select_flag = forward_and_adapt_DRKE(
                x, iter_, self.model, self.args, self.optimizer, self.ent_margin,
                self.margin_e0, targets, flag, group, select_flag, self.memory_bank
            )
        else:
            outputs = forward_and_adapt_DRKE(
                x, iter_, self.model, self.args, self.optimizer, self.ent_margin,
                self.margin_e0, targets, flag, group, select_flag, self.memory_bank
            )
        

        if flag:
            return outputs, unselected_rel_idx, updated_select_flag
        else:
            return outputs

    def reset(self):
        if self.model_state is None or self.optimizer_state is None:
            raise Exception("cannot reset without saved model/optimizer state")
        load_model_and_optimizer(self.model, self.optimizer, self.model_state, self.optimizer_state)
        self.memory_bank = []


@torch.jit.script
def K_Adaptive_Calibrated_Entropy(top_k: int, m: int, gamma: float, beta: float, x: torch.Tensor) -> torch.Tensor:
    probs = x.softmax(dim=-1)
    ent_idx = torch.sort(probs, dim=-1, descending=True)[1]
    top_m_probs = torch.gather(probs, dim=-1, index=ent_idx[:, :m])
    diff = (top_m_probs[:, :-1] - top_m_probs[:, 1:]).clamp(min=0)
    diff = diff.sum(dim=-1)
    factor = (1.0 / (1.0 + beta* (diff.pow(gamma)))).unsqueeze(-1)
    prob_calibrated = probs.pow(factor)
    prob_calibrated = prob_calibrated / prob_calibrated.sum(dim=-1, keepdim=True)
    top_k_pred = torch.gather(prob_calibrated, dim=-1, index=ent_idx[:, :top_k])
    top_k_pred = top_k_pred / top_k_pred.sum(dim=-1, keepdim=True)
    prime_ent = (-top_k_pred * torch.log(top_k_pred + 1e-6)).sum(dim=-1)
    return prime_ent

def compute_plpd(inputs, outputs,model):
    patch_len = 4
    resize_t = torchvision.transforms.Resize(((inputs.shape[-1]//patch_len)*patch_len,(inputs.shape[-1]//patch_len)*patch_len))
    resize_o = torchvision.transforms.Resize((inputs.shape[-1],inputs.shape[-1]))
    inputs = resize_t(inputs)
    batch, channels, height, width = inputs.shape
    patch_h, patch_w = height // patch_len, width // patch_len
    inputs = inputs.reshape(batch, channels, patch_len, patch_h, patch_len, patch_w)
    inputs = inputs.permute(0, 2, 4, 1, 3, 5).reshape(
        batch, patch_len * patch_len, channels, patch_h, patch_w
    )
    perm_idx = torch.argsort(
        torch.rand(batch, patch_len * patch_len, device=inputs.device), dim=-1
    )
    batch_idx = torch.arange(batch, device=inputs.device).unsqueeze(-1)
    inputs = inputs[batch_idx, perm_idx]
    inputs = inputs.reshape(batch, patch_len, patch_len, channels, patch_h, patch_w)
    inputs = inputs.permute(0, 3, 1, 4, 2, 5).reshape(batch, channels, height, width)
    inputs = resize_o(inputs)
    with torch.no_grad():
        outputs_prime = model(inputs)
    
    prob_outputs = outputs.softmax(1)
    prob_outputs_prime = outputs_prime.softmax(1)

    cls1 = prob_outputs.argmax(dim=1)

    plpd = torch.gather(prob_outputs, dim=1, index=cls1.reshape(-1,1)) - torch.gather(prob_outputs_prime, dim=1, index=cls1.reshape(-1,1))
    plpd = plpd.reshape(-1)
    return plpd
    
@torch.enable_grad()  # ensure grads in possible no grad context for testing
def forward_and_adapt_DRKE(
    x, iter_, model, args, optimizer, ent_margin, margin,
    targets=None, flag=True, group=None, select_flag=True, memory_bank=None
):
    """Forward and adapt model input data.
    Measure entropy of the model prediction, take gradients, and update params.
    """

    if not flag:
        with torch.no_grad():
            return model(x)

    # Keep the first forward graph so selected current samples can reuse their entropy.
    all_outputs = model(x)
    current_entropys = K_Adaptive_Calibrated_Entropy(args.top_k, args.m, args.gamma, args.beta, all_outputs)
    with torch.no_grad():
        current_plpd = compute_plpd(x.detach(), all_outputs, model)

    current_candidate_mask = (current_entropys.detach() < ent_margin) & (current_plpd > args.plpd_threshold)
    current_valid_indices = torch.where(current_candidate_mask)[0]
    current_scores = current_entropys.detach()[current_valid_indices] - current_plpd[current_valid_indices]
    current_sorted = torch.argsort(current_scores)
    current_selected_indices = current_valid_indices[current_sorted[:args.test_batch_size]]

    # If current selected is insufficient, sample candidates from memory bank.
    mem_selected_entries = []
    sampled_mem_bank_positions = []
    if memory_bank:
        sample_count = min(len(memory_bank), args.test_batch_size)
        sampled_mem_bank_positions = random.sample(range(len(memory_bank)), sample_count)
        mem_x = torch.stack([memory_bank[idx] for idx in sampled_mem_bank_positions], dim=0).to(x.device)

        with torch.no_grad():
            mem_outputs = model(mem_x)
            mem_plpd = compute_plpd(mem_x.detach(), mem_outputs, model)
        mem_entropys = K_Adaptive_Calibrated_Entropy(args.top_k, args.m, args.gamma, args.beta, mem_outputs)
        mem_mask = (mem_entropys.detach() < ent_margin) & (mem_plpd > args.plpd_threshold)
        mem_valid_indices = torch.where(mem_mask)[0]
        if mem_valid_indices.numel() > 0:
            mem_scores = mem_entropys.detach()[mem_valid_indices] - mem_plpd[mem_valid_indices]
            mem_sorted = torch.argsort(mem_scores)
            mem_selected_local = mem_valid_indices[mem_sorted[:args.test_batch_size]]
            mem_selected_entries = [
                (sampled_mem_bank_positions[int(local_idx.item())], float((mem_entropys.detach()[local_idx] - mem_plpd[local_idx]).item()))
                for local_idx in mem_selected_local
            ]

    # Merge current selected and memory selected, keep original score-based ranking.
    merge_entries = []
    for idx in current_selected_indices:
        score = float((current_entropys.detach()[idx] - current_plpd[idx]).item())
        merge_entries.append(("current", int(idx.item()), score))
    for bank_pos, score in mem_selected_entries:
        merge_entries.append(("memory", int(bank_pos), score))
    merge_entries.sort(key=lambda t: t[2])
    merge_entries = merge_entries[:args.test_batch_size]

    selected_current_idx = [entry[1] for entry in merge_entries if entry[0] == "current"]
    selected_memory_pos = [entry[1] for entry in merge_entries if entry[0] == "memory"]

    optimize_entropy_chunks = []
    if selected_current_idx:
        selected_current_tensor = torch.tensor(selected_current_idx, device=x.device, dtype=torch.long)
        optimize_entropy_chunks.append(current_entropys[selected_current_tensor])
    if selected_memory_pos:
        selected_memory_x = torch.stack([memory_bank[pos] for pos in selected_memory_pos], dim=0).to(x.device)
        selected_memory_outputs = model(selected_memory_x)
        selected_memory_entropys = K_Adaptive_Calibrated_Entropy(
            args.top_k, args.m, args.gamma, args.beta, selected_memory_outputs
        )
        optimize_entropy_chunks.append(selected_memory_entropys)

    num_selected = sum(chunk.shape[0] for chunk in optimize_entropy_chunks)

    for param_group in optimizer.param_groups:
        param_group['lr'] = optimizer.defaults['lr']

    if num_selected > 0:
        optimize_entropys = torch.cat(optimize_entropy_chunks, dim=0)

        if args.reweight_ent:
            coeff = (args.ent_weight * (1 / ((torch.exp(((optimize_entropys.clone().detach()) - margin)))**args.alpha)))
            optimize_entropys = optimize_entropys.mul(coeff)
        loss = optimize_entropys.mean(0)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

    # Remove memory samples used for update from bank.
    if selected_memory_pos:
        selected_memory_pos_set = set(selected_memory_pos)
        memory_bank[:] = [sample for idx, sample in enumerate(memory_bank) if idx not in selected_memory_pos_set]

    # Current samples not used for update are pushed into memory bank.
    selected_current_set = set(selected_current_idx)
    current_unselected_indices = [idx for idx in range(x.shape[0]) if idx not in selected_current_set]
    if current_unselected_indices:
        to_store = x[torch.tensor(current_unselected_indices, device=x.device, dtype=torch.long)].detach().cpu()
        for s in to_store:
            memory_bank.append(s)

    unselected_rel_indices = current_unselected_indices
    
    return all_outputs, unselected_rel_indices, True



def load_model_and_optimizer(model, optimizer, model_state, optimizer_state):
    """Restore the model and optimizer states from copies."""
    model.load_state_dict(model_state, strict=True)
    optimizer.load_state_dict(optimizer_state)


def copy_model_and_optimizer(model, optimizer):
    """Copy the model and optimizer states for resetting after adaptation."""
    model_state = deepcopy(model.state_dict())
    optimizer_state = deepcopy(optimizer.state_dict())
    return model_state, optimizer_state
