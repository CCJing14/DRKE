"""
Copyright to ReCAP Authors, ICML 2025 Poster.
built upon on Tent code.
"""

from copy import deepcopy

import torch
import torch.nn as nn
import torch.jit
import math
import numpy as np
import matplotlib.pyplot as plt
import torchvision
from einops import rearrange


class CountSketchProjector:
    def __init__(self, d_in, d_out, proj_dim=8192, seed=42):
        torch.manual_seed(seed)
        self.proj_dim = proj_dim
        self.hash_a = torch.randint(0, proj_dim, (d_in,))
        self.sign_a = torch.randint(0, 2, (d_in,)) * 2 - 1
        self.hash_b = torch.randint(0, proj_dim, (d_out,))
        self.sign_b = torch.randint(0, 2, (d_out,)) * 2 - 1

    def project(self, a, b):
        batch_size = a.shape[0]
        device = a.device

        sketch_a = torch.zeros(batch_size, self.proj_dim, device=device)
        a_signed = a * self.sign_a.to(device).unsqueeze(0)
        hash_a_exp = self.hash_a.to(device).unsqueeze(0).expand(batch_size, -1)
        sketch_a.scatter_add_(1, hash_a_exp, a_signed)

        sketch_b = torch.zeros(batch_size, self.proj_dim, device=device)
        b_signed = b * self.sign_b.to(device).unsqueeze(0)
        hash_b_exp = self.hash_b.to(device).unsqueeze(0).expand(batch_size, -1)
        sketch_b.scatter_add_(1, hash_b_exp, b_signed)

        fft_a = torch.fft.rfft(sketch_a, dim=-1)
        fft_b = torch.fft.rfft(sketch_b, dim=-1)
        fft_ab = fft_a * fft_b
        sketch_ab = torch.fft.irfft(fft_ab, n=self.proj_dim, dim=-1)
        return sketch_ab


class OPUSFeatureExtractor:
    def __init__(self, model, proj_dim=8192):
        self.model = model
        self.proj_dim = proj_dim
        self.activations = {}
        self.gradients = {}
        self.projectors = {}
        self.hooks = []

        self.target_layer = None
        for name, module in self.model.named_modules():
            if isinstance(module, nn.Linear):
                self.target_layer = name

        if self.target_layer:
            self._register_hooks()

    def _register_hooks(self):
        for name, module in self.model.named_modules():
            if name == self.target_layer:
                module.weight.requires_grad_(True)
                self.projectors[name] = CountSketchProjector(
                    d_in=module.in_features, d_out=module.out_features, proj_dim=self.proj_dim
                )

                def fwd_hook(mod, inp, out, layer_name=name):
                    self.activations[layer_name] = inp[0].detach()

                self.hooks.append(module.register_forward_hook(fwd_hook))

                def bwd_hook(mod, grad_inp, grad_out, layer_name=name):
                    self.gradients[layer_name] = grad_out[0].detach()

                self.hooks.append(module.register_full_backward_hook(bwd_hook))

    def clear_cache(self):
        self.activations.clear()
        self.gradients.clear()

    def get_sketches(self):
        sketches = {}
        if self.target_layer and self.target_layer in self.activations and self.target_layer in self.gradients:
            a = self.activations[self.target_layer]
            b = self.gradients[self.target_layer]
            if len(a.shape) > 2:
                a = a.mean(dim=1)
            if len(b.shape) > 2:
                b = b.mean(dim=1)
            sketches[self.target_layer] = self.projectors[self.target_layer].project(a, b)
        return sketches


def evaluate_opus_marginal_utility(cand_sketches, selected_indices, unselected_indices, oracle_indices, lr):
    if not cand_sketches:
        return 0.0, 0.0, "N/A"
    layer = list(cand_sketches.keys())[0]
    sketches = cand_sketches[layer]

    phi_history = torch.zeros_like(sketches[0])
    utilities_selected = []
    utilities_unselected = []

    if len(oracle_indices) > 0:
        psi_proxy = sketches[oracle_indices].mean(dim=0)
        proxy_source = "Oracle"
    elif len(selected_indices) > 0:
        psi_proxy = sketches[selected_indices].mean(dim=0)
        proxy_source = "ReCAP_Selected"
    else:
        psi_proxy = sketches.mean(dim=0)
        proxy_source = "Global_Mean"

    for idx in selected_indices:
        phi_z = sketches[idx]
        alignment = lr * torch.dot(phi_z, psi_proxy)
        redundancy = (lr ** 2) * torch.dot(phi_z, phi_history)
        utilities_selected.append((alignment - redundancy).item())
        phi_history += phi_z

    for idx in unselected_indices:
        phi_z = sketches[idx]
        alignment = lr * torch.dot(phi_z, psi_proxy)
        redundancy = (lr ** 2) * torch.dot(phi_z, phi_history)
        utilities_unselected.append((alignment - redundancy).item())

    u_sel_avg = sum(utilities_selected) / len(utilities_selected) if utilities_selected else 0.0
    u_unsel_avg = sum(utilities_unselected) / len(utilities_unselected) if utilities_unselected else 0.0
    return u_sel_avg, u_unsel_avg, proxy_source


@torch.jit.script
def softmax_entropy(x: torch.Tensor) -> torch.Tensor:
    return -(x.softmax(1) * x.log_softmax(1)).sum(1)


def update_ema(ema, new_data):
    if ema is None:
        return new_data
    else:
        with torch.no_grad():
            return 0.9 * ema + (1 - 0.9) * new_data



class ReCAP(nn.Module):

    def __init__(self, model, optimizer, sigmas, batch_size, steps=1, episodic=False, margin = 0.8 * math.log(1000), \
        reset_constant_em=0.2, margin_L0 = 0.7 * math.log(1000), weight_reg = 0.5, reweight_threshold = 2.0, weight_tau = 1.2):
        super().__init__()
        self.model = model
        self.optimizer = optimizer
        self.steps = steps
        assert steps > 0, "ReCAP requires >= 1 step(s) to forward and update"
        self.episodic = episodic
        self.batch_size = batch_size

        self.reset_constant_em = reset_constant_em  # threshold e_m for model recovery scheme, follow SAR
        self.ema = None  # to record the moving average of model output entropy, as model recovery criteria

        # note: if the model is never reset, like for continual adaptation,
        # then skipping the state copy would save memory
        self.model_state, self.optimizer_state = \
            copy_model_and_optimizer(self.model, self.optimizer)

        self.margin = margin  # margin \tau_RE in Eqn. (9)
        self.margin_L0 = margin_L0 # L_0 in Eqn. (9)
        self.weight_reg = weight_reg
        self.reweight_threshold = reweight_threshold
        self.weight_tau = weight_tau
        self.sigma_t = sigmas

        try:
            self.W = model.fc.weight # ResNet
        # except:
        #     self.W = model.head.weight # ViT
        except:
            try:
                self.W = model.head.weight # ViT
            except:
                self.W = model.linear.weight # ResNet_c

        self.W_cpu = self.W.cpu()
        self._refresh_prob_aug()
        self.extractor = OPUSFeatureExtractor(self.model, proj_dim=8192)

    def _refresh_prob_aug(self, scale = 0.1):
        with torch.no_grad():
            sigma_t = self.sigma_t.view(1, 1, -1)
            region = sigma_t * self.weight_tau / scale
            sqrt_region = torch.sqrt(region).cpu()
            diff = (self.W_cpu.unsqueeze(0) - self.W_cpu.unsqueeze(1)) * sqrt_region
            self.prob_aug = torch.exp(0.5 * torch.einsum('ijb,ijb->ij', diff, diff))
            self.prob_aug = self.prob_aug.cuda()
            self.normW = 0.1 / 2 * (scale ** 2)  * (torch.norm(self.W, dim=1) ** 2)

    @torch.jit.script
    def softmax_entropy(x: torch.Tensor) -> torch.Tensor:
        return -(x.softmax(1) * x.log_softmax(1)).sum(1)

    def L_RE(self, x: torch.Tensor) -> torch.Tensor:
        prob_anchor = x.softmax(1)
        prob_aug = (prob_anchor.unsqueeze(1) * self.prob_aug).sum(2)
        prob = (x + self.normW).softmax(1)
        return (-prob * torch.log(prob_anchor) + prob * torch.log(prob_aug)).sum(1)

    def L_RI(self, x: torch.Tensor) -> torch.Tensor:
        prob_anchor = x.softmax(1)
        prob_aug = (prob_anchor.unsqueeze(1) * self.prob_aug).sum(2)
        return (prob_anchor * torch.log(prob_aug)).sum(1)


    @torch.enable_grad()  # ensure grads in possible no grad context for testing
    def forward_and_adapt_recap(self, x, ema, targets=None):
        
        self.optimizer.zero_grad()
        
        outputs = self.model(x)

        u_sel_avg, u_unsel_avg, proxy_source = 0.0, 0.0, "N/A"
        if self.extractor is not None and x.shape[0] > 0:
            dummy_loss = softmax_entropy(outputs).sum()
            dummy_loss.backward(retain_graph=True)
            cand_sketches = self.extractor.get_sketches()
            self.extractor.clear_cache()
            self.optimizer.zero_grad()

            with torch.no_grad():
                l_re_for_selection = self.L_RE(outputs)
                selected_indices = torch.where(l_re_for_selection < self.margin)[0].tolist()
                all_indices = set(range(x.shape[0]))
                unselected_indices = list(all_indices - set(selected_indices))
                preds = outputs.argmax(dim=1)
                if targets is not None:
                    oracle_indices = torch.where(preds == targets)[0].tolist()
                else:
                    oracle_indices = selected_indices
                current_lr = self.optimizer.param_groups[0]['lr']
                u_sel_avg, u_unsel_avg, proxy_source = evaluate_opus_marginal_utility(
                    cand_sketches, selected_indices, unselected_indices, oracle_indices, current_lr
                )
        
        L_RE = self.L_RE(outputs)
        L_RI = self.L_RI(outputs)


        loss = (L_RE + self.weight_reg * L_RI).mean(0) # ReCAP replacement for entropy loss

        if not np.isnan(loss.item()):
            ema = update_ema(ema, loss.item() / 2) # record moving average loss values for model recovery
        
        loss.backward()
        self.optimizer.step()
        self.optimizer.zero_grad()

        reset_flag = False
        if ema is not None:
            if ema < 0.2:
                print("ema < 0.2, now reset the model")
                reset_flag = True

        return outputs, ema, reset_flag, u_sel_avg, u_unsel_avg, proxy_source


    def forward(self, x, no_adapt=False, targets=None, return_opus=False):
        if self.episodic:
            self.reset()

        if no_adapt:
            outputs = self.model(x)
            if return_opus:
                return outputs, 0.0, 0.0, "N/A"
            return outputs

        for _ in range(self.steps):
            outputs, ema, reset_flag, u_sel_avg, u_unsel_avg, proxy_source = self.forward_and_adapt_recap(
                x, self.ema, targets=targets
            )

            if reset_flag:
                self.reset()
            self.ema = ema  # update moving average value of loss
 
        if return_opus:
            return outputs, u_sel_avg, u_unsel_avg, proxy_source
        return outputs

    def get_features(self, x):
        x = self.model.forward_features(x)
        try:
            x = self.model.global_pool(x) # ResNet
        except:
            x = x[:, 0, :]  # ViT
        return x
        
    def reset(self):
        if self.model_state is None or self.optimizer_state is None:
            raise Exception("cannot reset without saved model/optimizer state")
        load_model_and_optimizer(self.model, self.optimizer,
                                 self.model_state, self.optimizer_state)
        self.ema = None



def collect_params(model):
    """Collect the affine scale + shift parameters from norm layers.
    Walk the model's modules and collect all normalization parameters.
    Return the parameters and their names.
    Note: other choices of parameterization are possible!
    """
    params = []
    names = []
    for nm, m in model.named_modules():
        # skip top layers for adaptation: layer4 for ResNets and blocks9-11 for Vit-Base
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


def collect_params_dict(model):
    """Collect the affine scale + shift parameters from norm layers.
    Walk the model's modules and collect all normalization parameters.
    Return a dictionary of parameters with their names as keys.
    Note: other choices of parameterization are possible!
    """
    params_dict = {}
    for nm, m in model.named_modules():
        # skip top layers for adaptation: layer4 for ResNets and blocks9-11 for Vit-Base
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
                    params_dict[f"{nm}.{np}"] = p

    return params_dict




def copy_model_and_optimizer(model, optimizer):
    """Copy the model and optimizer states for resetting after adaptation."""
    model_state = deepcopy(model.state_dict())
    optimizer_state = deepcopy(optimizer.state_dict())
    return model_state, optimizer_state


def load_model_and_optimizer(model, optimizer, model_state, optimizer_state):
    """Restore the model and optimizer states from copies."""
    model.load_state_dict(model_state, strict=True)
    optimizer.load_state_dict(optimizer_state)


def configure_model(model):
    """Configure model for use with ReCAP."""
    # train mode, because ReCAP optimizes the model to minimize entropy
    model.train()
    # disable grad, to (re-)enable only what ReCAP updates
    model.requires_grad_(False)
    # configure norm for ReCAP updates: enable grad + force batch statisics (this only for BN models)
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.requires_grad_(True)
            # force use of batch stats in train and eval modes
            m.track_running_stats = False
            m.running_mean = None
            m.running_var = None
        # LayerNorm and GroupNorm for ResNet-GN and Vit-LN models
        if isinstance(m, (nn.LayerNorm, nn.GroupNorm)):
            m.requires_grad_(True)
    return model


def check_model(model):
    """Check model for compatability with ReCAP."""
    is_training = model.training
    assert is_training, "ReCAP needs train mode: call model.train()"
    param_grads = [p.requires_grad for p in model.parameters()]
    has_any_params = any(param_grads)
    has_all_params = all(param_grads)
    assert has_any_params, "ReCAP needs params to update: " \
                           "check which require grad"
    assert not has_all_params, "ReCAP should not update all params: " \
                               "check which require grad"
    has_norm = any([isinstance(m, (nn.BatchNorm2d, nn.LayerNorm, nn.GroupNorm)) for m in model.modules()])
    assert has_norm, "ReCAP needs normalization layer parameters for its optimization"
