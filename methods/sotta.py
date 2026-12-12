import torch
import torch.nn as nn
import torch.nn.functional as F
from utils.base_adapter_sotta import BaseAdapter
from utils import memory_sotta
from utils.loss_function_sotta import HLoss
from utils.sam_sotta import SAM 
from copy import deepcopy

class SoTTA(BaseAdapter):
    def __init__(self, model, optimizer, memory_type='HUS', memory_size=64, update_frequency=64, 
                 conf_threshold=0.5, temperature=1.0, steps=1):
        super(SoTTA, self).__init__(model, optimizer)
        
        # memory type
        if memory_type == 'HUS':
            # HUS : capacity and threshold
            self.mem = memory_sotta.HUS(capacity=memory_size, threshold=conf_threshold)
        elif memory_type == 'ConfFIFO':
            # ConfFIFO : capacity and threshold
            self.mem = memory_sotta.ConfFIFO(capacity=memory_size, threshold=conf_threshold)
        else:
            # FIFO : capacity
            self.mem = memory_sotta.FIFO(capacity=memory_size)
            
        self.memory_type = memory_type
        self.update_frequency = update_frequency
        self.current_instance_count = 0
        self.conf_threshold = conf_threshold 
        self.temperature = temperature
        self.steps = steps # Corresponds to conf.args.epoch in the official implementation
        self.entropy_loss = HLoss(self.temperature)

    @torch.enable_grad()
    def forward_and_adapt(self, batch_data, model, optimizer):
        device = batch_data.device
        
        # memory
        for i in range(batch_data.size(0)):
            current_x = batch_data[i]
            
            if self.memory_type == 'FIFO':
                # FIFO : [feat, cls, dl] 
                current_instance = [current_x, 0, 0] 
                self.mem.add_instance(current_instance)
            
            elif self.memory_type in ['HUS', 'ConfFIFO']:
                # pesudo
                with torch.no_grad():
                    model.eval()
                    # unsqueeze(0) 
                    logit = model(current_x.unsqueeze(0))
                    pseudo_cls = logit.max(1, keepdim=False)[1][0].item()
                    pseudo_conf = F.softmax(logit, dim=1).max(1, keepdim=False)[0][0].item()
                
                # [f, pseudo_cls, d, pseudo_conf]
                current_instance = [current_x, pseudo_cls, 0, pseudo_conf]
                self.mem.add_instance(current_instance)

            self.current_instance_count += 1

            if self.current_instance_count % self.update_frequency == 0:
                self.update_model(model, optimizer)

        model.eval()
        return model(batch_data)

    def update_model(self, model, optimizer):
        model.train()
        
        #  get_memory() 
        # HUS/ConfFIFO get_memory() return [feats, cls, dls]
        mem_data = self.mem.get_memory()
        feats = mem_data[0] 

        # BN ：prevent batch=1 .train() wrong 
        if len(feats) <= 1:
            return

        feats_tensor = torch.stack(feats).to(next(model.parameters()).device)
        
        for _ in range(self.steps):
            self.step(model, optimizer, feats_tensor)

    def step(self, model, optimizer, feats):
        """
        ESM 
        """
        # First Order
        preds = model(feats)
        loss_first = self.entropy_loss(preds)
        
        optimizer.zero_grad()
        loss_first.backward()


            # SAM
        optimizer.first_step(zero_grad=True)

        preds_perturbed = model(feats)
        loss_second = self.entropy_loss(preds_perturbed)

        loss_second.backward()
        optimizer.second_step(zero_grad=True)

def configure_model(model):
    model.requires_grad_(False)
    for module in model.modules():
        if isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d, 
                                nn.InstanceNorm1d, nn.InstanceNorm2d,
                                nn.LayerNorm, nn.GroupNorm)):
            
            if isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d)):
                module.track_running_stats = False
                module.running_mean = None
                module.running_var = None

            if module.weight is not None:
                module.weight.requires_grad_(True)
            if module.bias is not None:
                module.bias.requires_grad_(True)
    return model

def sotta_collect_params(model, freeze_top=False):
    """Collect the affine scale + shift parameters from norm layers.
    Walk the model's modules and collect all normalization parameters.
    Return the parameters and their names.
    Note: other choices of parameterization are possible!
    """
    params = []
    names = []
    for nm, m in model.named_modules():
        # skip top layers for adaptation: layer4 for ResNets and blocks9-11 for Vit-Base
        if freeze_top:
            if 'layer4' in nm:
                continue
            if 'blocks.9' in nm:
                continue
            if 'blocks.10' in nm:
                continue
            if 'blocks.11' in nm:
                continue
            if 'norm.' in nm:
                continue
            if nm in ['norm']:
                continue

        if isinstance(m, (nn.BatchNorm2d, nn.LayerNorm, nn.GroupNorm)):
            for np, p in m.named_parameters():
                if np in ['weight', 'bias']:  # weight is scale, bias is shift
                    params.append(p)
                    names.append(f"{nm}.{np}")

    return params, names