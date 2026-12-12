import torch
import torch.nn as nn
import torch.nn.functional as F
import copy
from methods.sar import SAR

class AETTA(SAR):
    """
    AETTA: Label-Free Accuracy Estimation for Test-Time Adaptation
    """
    def __init__(self, model, optimizer, steps=1, episodic=False, 
                 n_dropout=10, alpha=3, reset_threshold=0.2):
        super(AETTA, self).__init__(model, optimizer, steps, episodic)
        
        self.n_dropout = n_dropout #  N=10 [cite: 17, 763]
        self.alpha = alpha         #  alpha=3 [cite: 236, 763]
        self.reset_threshold = reset_threshold
        
        #  [cite: 53, 820]
        self.model_state_0 = copy.deepcopy(model.state_dict())
        self.optimizer_state_0 = copy.deepcopy(optimizer.state_dict())
        
        #  E_max [cite: 226, 764]
        num_classes = model.module.fc.out_features if hasattr(model, 'module') else 1000
        self.e_max = torch.log(torch.tensor(float(num_classes)))

    @torch.no_grad()
    def estimate_accuracy(self, x):
        """Algorithm 1 [cite: 237-246]"""
        self.model.eval()
        logits = self.model(x)
        pred = logits.argmax(dim=1)
        
        pd_count = 0
        softmax_sum = torch.zeros_like(F.softmax(logits, dim=1))
        
        #  Dropout [cite: 78, 254]
        self.enable_dropout()
        for _ in range(self.n_dropout):
            logits_d = self.model(x)
            pd_count += (pred != logits_d.argmax(dim=1)).float().mean().item()
            softmax_sum += F.softmax(logits_d, dim=1)
        self.disable_dropout()
        
        pdd = pd_count / self.n_dropout # [cite: 84]
        avg_softmax = softmax_sum / (self.n_dropout * x.size(0))
        e_avg = -torch.sum(avg_softmax * torch.log(avg_softmax + 1e-6)) # [cite: 224]
        
        #  [cite: 232]
        weight = torch.pow(e_avg / self.e_max, -self.alpha)
        est_acc = 1.0 - (weight * pdd).item()
        return max(0.0, est_acc)

    def enable_dropout(self):
        for m in self.model.modules():
            if isinstance(m, nn.Dropout): m.train()

    def disable_dropout(self):
        for m in self.model.modules():
            if isinstance(m, nn.Dropout): m.eval()

    def reset_model(self):
        """reset [cite: 53, 479]"""
        self.model.load_state_dict(self.model_state_0)
        self.optimizer.load_state_dict(self.optimizer_state_0)

    def forward(self, x):
        """
         SAR
        """
        # AETTA reset
        if self.estimate_accuracy(x) < self.reset_threshold:
            self.reset_model()
            
        # adapt sar [cite: 254, 606]
        return super(AETTA, self).forward(x)