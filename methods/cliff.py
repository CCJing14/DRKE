import torch
import torch.nn as nn
import torch.jit
from copy import deepcopy
from utils.stats_counter import increment_forward, increment_backward

class Cliff(nn.Module):
    """
    Cliff: Leveraging Ambiguous Samples for Enhanced Test-Time Adaptation [cite: 6, 7]
    protential sample [cite: 14, 16]。
    """
    def __init__(self, model, optimizer, steps=1, episodic=False, 
                 tau_ent=0.4, lambda_gap=0.8, k=3):
        super().__init__()
        self.model = model
        self.optimizer = optimizer
        self.steps = steps
        self.episodic = episodic
        
        # Cliff [cite: 279, 280]
        self.tau_ent = tau_ent      # entropy threshold [cite: 279]
        self.lambda_gap = lambda_gap # gap threshold [cite: 279]
        self.k = k                  # proential num [cite: 280]
        
        self.model_state, self.optimizer_state = \
            copy_model_and_optimizer(self.model, self.optimizer)

    def forward(self, x):
        if self.episodic:
            self.reset()

        for _ in range(self.steps):
            outputs = forward_and_adapt(x, self.model, self.optimizer, 
                                        self.tau_ent, self.lambda_gap, self.k)
        return outputs

    def reset(self):
        if self.model_state is None or self.optimizer_state is None:
            raise Exception("cannot reset without saved model/optimizer state")
        load_model_and_optimizer(self.model, self.optimizer,
                                 self.model_state, self.optimizer_state)

@torch.enable_grad()
def forward_and_adapt(x, model, optimizer, tau_ent, lambda_gap, k):
    """
    forward and adapt [cite: 121, 217]。
    """
    #  Forward
    outputs = model(x)
    increment_forward(x.size(0))
    
    # metric [cite: 148, 178]
    probs = torch.softmax(outputs, dim=1)
    # entropy Lent [cite: 148]
    ents = -(probs * torch.log(probs + 1e-6)).sum(1)
    
    # protential [cite: 182]
    topk_probs, topk_indices = torch.topk(probs, k=k, dim=1)
    
    # Gap = min(potential) - max(other) [cite: 179]
    mask = torch.ones_like(probs, dtype=torch.bool)
    mask.scatter_(1, topk_indices, False)
    other_probs = probs[mask].view(probs.size(0), -1)
    
    min_potential = topk_probs.min(dim=1)[0]
    max_other = other_probs.max(dim=1)[0]
    gaps = min_potential - max_other
    
    # Dynamic Recognition [cite: 184]
    is_ent = ents < tau_ent
    # Dynamic Gap Threshold [cite: 184]
    tau_gap = lambda_gap * (probs.max(1)[0] - probs.min(1)[0])
    is_am = (ents > tau_ent) & (gaps < tau_gap)
    
    # Loss [cite: 247]
    loss = torch.tensor(0., device=x.device)
    found_samples = False
    
    # Low Entropy [cite: 251]
    if is_ent.any():
        # weight [cite: 200]
        weight_ent = 1 / torch.exp(ents[is_ent] - 0.5) 
        loss_ent = (ents[is_ent] * weight_ent).mean()
        loss += loss_ent
        found_samples = True
        
    #  Gap Raising Loss (GRL) [cite: 252]
    if is_am.any():
        #  [cite: 191]
        weight_am = 1 / torch.exp(-gaps[is_am])
        am_logits = outputs[is_am]
        am_topk_indices = topk_indices[is_am]
        
        # Eq 14 [cite: 225]
        mask_am = torch.ones_like(am_logits, dtype=torch.bool)
        mask_am.scatter_(1, am_topk_indices, False)
        
        # log(sum(exp(others))) + log(sum(exp(-potentials)))
        term1 = torch.logsumexp(am_logits[mask_am].view(am_logits.size(0), -1), dim=1)
        term2 = torch.logsumexp(-am_logits.gather(1, am_topk_indices), dim=1)
        
        loss_gr = ((term1 + term2) * weight_am).mean()
        loss += loss_gr
        found_samples = True

    # Adapt [cite: 217]
    if found_samples:
        loss.backward()
        increment_backward(x.size(0))
        optimizer.step()
    
    optimizer.zero_grad()
    return outputs

def collect_params(model):
    params = []
    names = []
    for nm, m in model.named_modules():
        if isinstance(m, (nn.BatchNorm2d, nn.GroupNorm, nn.LayerNorm)):
            for np, p in m.named_parameters():
                if np in ['weight', 'bias']:
                    params.append(p)
                    names.append(f"{nm}.{np}")
    return params, names

def copy_model_and_optimizer(model, optimizer):
    model_state = deepcopy(model.state_dict())
    optimizer_state = deepcopy(optimizer.state_dict())
    return model_state, optimizer_state

def load_model_and_optimizer(model, optimizer, model_state, optimizer_state):
    model.load_state_dict(model_state, strict=True)
    optimizer.load_state_dict(optimizer_state)

def configure_model(model):
    model.train()
    model.requires_grad_(False)
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.requires_grad_(True)
            m.track_running_stats = False
            m.running_mean = None
            m.running_var = None
        if isinstance(m, (nn.GroupNorm, nn.LayerNorm)):
            m.requires_grad_(True)
    return model