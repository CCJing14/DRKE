import torch
import torch.nn as nn
import copy
import torch.nn.functional as F
from utils.iabn import convert_iabn, InstanceAwareBatchNorm2d, InstanceAwareBatchNorm1d
from utils.memory_note import PBRS

class NOTE(nn.Module):
    """NOTE online adapts a model by entropy minimization on a rebalanced memory buffer. [cite: 5, 21]"""
    def __init__(self, model, optimizer, steps=1, temp_factor=1.0, update_every_x=64, num_class=1000):
        super().__init__()
        self.model = model
        self.optimizer = optimizer
        self.steps = steps
        self.temp_factor = temp_factor
        self.update_every_x = update_every_x 
        
        # PBRS memory
        self.mem = PBRS(capacity=self.update_every_x, num_class=num_class) 
        self.current_iter = 0

    def forward(self, x):
        # Inference
        with torch.no_grad():
            self.model.eval()
            outputs = self.model(x)
            pseudo_cls = outputs.max(1)[1]

        # memory
        for i in range(x.shape[0]):
            self.mem.add_instance([x[i].detach(), pseudo_cls[i], 0, 0, 0])
        
        self.current_iter += x.shape[0]

        # Adapt
        if self.current_iter % self.update_every_x == 0:
            # grad
            with torch.enable_grad():
                self.model.train()
                for _ in range(self.steps):
                    mem_data = self.mem.get_memory()
                    if len(mem_data[0]) > 0:
                        # use memory data
                        feats = torch.stack(mem_data[0]).cuda()
                         
                        preds = self.model(feats)
                        loss = self.softmax_entropy(preds).mean()
                        
                        # adapt
                        self.optimizer.zero_grad()
                        loss.backward()
                        self.optimizer.step()
        
        return outputs

    def softmax_entropy(self, x: torch.Tensor) -> torch.Tensor:
        """temperature scaling [cite: 17, 21]"""
        softmax = F.softmax(x / self.temp_factor, dim=1)
        return -(softmax * torch.log(softmax + 1e-6)).sum(1)

def configure_model(model, iabn_k=4.0, skip_thres=1):
    """convert IABN  """
    model = convert_iabn(model, iabn_k=iabn_k, skip_thres=skip_thres) 
    model.train()
    
    model.requires_grad_(False)
    
    for m in model.modules():
        #  IABN 
        if isinstance(m, (InstanceAwareBatchNorm2d, InstanceAwareBatchNorm1d)):
            if m.affine:
                m._bn.weight.requires_grad_(True)
                m._bn.bias.requires_grad_(True)
            #  Batch-free
            m._bn.track_running_stats = True
            m._bn.momentum = 0.01 
            
        #  GN, LN
        elif isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.GroupNorm, nn.LayerNorm)):
            m.weight.requires_grad_(True)
            m.bias.requires_grad_(True)
            if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
                m.track_running_stats = True
                m.momentum = 0.01

    return model

def collect_params(model):
    params = []
    names = []
    for nm, m in model.named_modules():
        if isinstance(m, (InstanceAwareBatchNorm2d, InstanceAwareBatchNorm1d)):
            if m.affine:
                params.append(m._bn.weight)
                names.append(f"{nm}._bn.weight")
                params.append(m._bn.bias)
                names.append(f"{nm}._bn.bias")
        elif isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.GroupNorm, nn.LayerNorm)):
            for np, p in m.named_parameters():
                if np in ['weight', 'bias']:
                    params.append(p)
                    names.append(f"{nm}.{np}")
    return params, names