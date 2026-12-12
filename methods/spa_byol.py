# Copied from aaai_rebuttal/sup_baselines/SPA/models/byol_wrapper.py; original source is unchanged.
import torch
import torch.nn as nn

class BYOLWrapper(nn.Module):
    def __init__(self, model, projector_dim):
        super().__init__()
        self.model = model
        self.predictor = nn.Linear(projector_dim, projector_dim, bias=False)
        nn.init.eye_(self.predictor.weight)

    def forward(self, x, use_predictor=False):
        if not use_predictor:
            return self.model(x)
        else:
            features = self.model.forward_features(x)
            try: # for resnet50-gn
                features = self.model.global_pool(features)
                x = self.predictor(features)
                x = self.model.fc(x)
            except: # for vitbase-ln
                features = features[:, 0]
                x = self.model.fc_norm(features)
                x = self.predictor(x)
                x = self.model.head(x)
            return x

def enable_activation_checkpointing(model):
    """Recompute ViT blocks during backward without changing the SPA objective.

    Non-reentrant checkpointing also supports frozen patch embeddings and keeps
    gradients for every trainable normalization layer. Parameter names are intact.
    """
    from torch.utils.checkpoint import checkpoint
    for block in model.blocks:
        original_forward = block.forward

        def forward(*args, _forward=original_forward, **kwargs):
            return checkpoint(_forward, *args, use_reentrant=False, **kwargs)

        block.forward = forward
    return model
