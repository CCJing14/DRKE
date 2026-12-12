"""Energy TTA — aligned with TEA/core/adazoo/energy.py + core/param.py."""
from copy import deepcopy
import os

import torch
import torch.nn as nn
from torchvision.utils import save_image

from methods.tea_param import (
    collect_params,
    configure_model,
    copy_model_and_optimizer,
    load_model_and_optimizer,
)

# TEA cfgs/cifar10/energy.yaml defaults
TEA_EBM_BUFFER_SIZE = 10000
TEA_EBM_SGLD_LR = 0.1
TEA_EBM_SGLD_STD = 0.01
TEA_EBM_STEPS = 20
TEA_EBM_REINIT_FREQ = 0.05


def energy_im_sz_for_dset(dset):
    if dset in ('cifar10-c', 'cifar100-c'):
        return 32
    return 224


def init_random(bs, im_sz=32, n_ch=3):
    return torch.FloatTensor(bs, n_ch, im_sz, im_sz).uniform_(-1, 1)


class EnergyModel(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.f = model

    def classify(self, x):
        return self.f(x)

    def forward(self, x, y=None):
        logits = self.classify(x)
        if y is None:
            return logits.logsumexp(1), logits
        return torch.gather(logits, 1, y[:, None]), logits


def sample_p_0(reinit_freq, replay_buffer, bs, im_sz, n_ch, device, y=None):
    if len(replay_buffer) == 0:
        return init_random(bs, im_sz=im_sz, n_ch=n_ch), []
    buffer_size = len(replay_buffer)
    inds = torch.randint(0, buffer_size, (bs,))
    buffer_samples = replay_buffer[inds]
    random_samples = init_random(bs, im_sz=im_sz, n_ch=n_ch)
    choose_random = (torch.rand(bs) < reinit_freq).float()[:, None, None, None]
    samples = choose_random * random_samples + (1 - choose_random) * buffer_samples
    return samples.to(device), inds


def sample_q(f, replay_buffer, n_steps, sgld_lr, sgld_std, reinit_freq, batch_size, im_sz, n_ch, device, y=None):
    f.eval()
    bs = batch_size if y is None else y.size(0)
    init_sample, buffer_inds = sample_p_0(
        reinit_freq=reinit_freq, replay_buffer=replay_buffer, bs=bs,
        im_sz=im_sz, n_ch=n_ch, device=device, y=y)
    init_samples = deepcopy(init_sample)
    x_k = torch.autograd.Variable(init_sample, requires_grad=True)
    for _ in range(n_steps):
        f_prime = torch.autograd.grad(f(x_k, y=y)[0].sum(), [x_k], retain_graph=True)[0]
        x_k.data += sgld_lr * f_prime + sgld_std * torch.randn_like(x_k)
    f.train()
    final_samples = x_k.detach()
    if len(replay_buffer) > 0:
        replay_buffer[buffer_inds] = final_samples.cpu()
    return final_samples, init_samples.detach()


class Energy(nn.Module):
    def __init__(
        self, model, optimizer, steps=1, episodic=False,
        buffer_size=TEA_EBM_BUFFER_SIZE, sgld_steps=TEA_EBM_STEPS,
        sgld_lr=TEA_EBM_SGLD_LR, sgld_std=TEA_EBM_SGLD_STD,
        reinit_freq=TEA_EBM_REINIT_FREQ, if_cond='uncond',
        n_classes=10, im_sz=32, n_ch=3, path=None, logger=None,
    ):
        super().__init__()
        self.energy_model = EnergyModel(model)
        self.replay_buffer = init_random(buffer_size, im_sz=im_sz, n_ch=n_ch)
        self.replay_buffer_old = deepcopy(self.replay_buffer)
        self.optimizer = optimizer
        self.steps = steps
        assert steps > 0, "energy requires >= 1 step(s) to forward and update"
        self.episodic = episodic
        self.sgld_steps = sgld_steps
        self.sgld_lr = sgld_lr
        self.sgld_std = sgld_std
        self.reinit_freq = reinit_freq
        self.if_cond = if_cond
        self.n_classes = n_classes
        self.im_sz = im_sz
        self.n_ch = n_ch
        self.path = path
        self.logger = logger
        self.model_state, self.optimizer_state = copy_model_and_optimizer(
            self.energy_model, self.optimizer)

    def forward(self, x, if_adapt=True, counter=None, if_vis=False, return_energy=False):
        if self.episodic:
            self.reset()

        batch_energy = None
        if if_adapt:
            for i in range(self.steps):
                outputs, batch_energy = forward_and_adapt(
                    x, self.energy_model, self.optimizer,
                    self.replay_buffer, self.sgld_steps, self.sgld_lr, self.sgld_std,
                    self.reinit_freq, if_cond=self.if_cond, n_classes=self.n_classes)
                if i % 1 == 0 and if_vis:
                    visualize_images(
                        path=self.path, replay_buffer_old=self.replay_buffer_old,
                        replay_buffer=self.replay_buffer, energy_model=self.energy_model,
                        sgld_steps=self.sgld_steps, sgld_lr=self.sgld_lr, sgld_std=self.sgld_std,
                        reinit_freq=self.reinit_freq, batch_size=100, n_classes=self.n_classes,
                        im_sz=self.im_sz, n_ch=self.n_ch, device=x.device, counter=counter, step=i)
        else:
            self.energy_model.eval()
            with torch.no_grad():
                outputs = self.energy_model.classify(x)
                batch_energy = torch.logsumexp(outputs, dim=1)

        if return_energy:
            return outputs, batch_energy.detach()
        return outputs

    def reset(self):
        if self.model_state is None or self.optimizer_state is None:
            raise Exception("cannot reset without saved model/optimizer state")
        load_model_and_optimizer(
            self.energy_model, self.optimizer, self.model_state, self.optimizer_state)


@torch.enable_grad()
def visualize_images(path, replay_buffer_old, replay_buffer, energy_model,
                     sgld_steps, sgld_lr, sgld_std, reinit_freq,
                     batch_size, n_classes, im_sz, n_ch, device=None, counter=None, step=None):
    num_cols = 10
    repeat_times = batch_size // n_classes
    y = torch.arange(n_classes).repeat(repeat_times).to(device)
    x_fake, _ = sample_q(
        energy_model, replay_buffer, n_steps=sgld_steps, sgld_lr=sgld_lr, sgld_std=sgld_std,
        reinit_freq=reinit_freq, batch_size=batch_size, im_sz=im_sz, n_ch=n_ch, device=device, y=y)
    images = x_fake.detach().cpu()
    save_image(images, os.path.join(path, 'sample.png'), padding=2, nrow=num_cols)

    num_cols = 40
    images_init = replay_buffer_old.cpu()
    images = replay_buffer.cpu()
    images_diff = replay_buffer.cpu() - replay_buffer_old.cpu()
    if step == 0:
        save_image(images_init, os.path.join(path, 'buffer_init.png'), padding=2, nrow=num_cols)
    save_image(images, os.path.join(path, 'buffer-' + str(counter) + "-" + str(step) + '.png'), padding=2, nrow=num_cols)
    save_image(images_diff, os.path.join(path, 'buffer_diff.png'), padding=2, nrow=num_cols)


@torch.enable_grad()
def forward_and_adapt(x, energy_model, optimizer, replay_buffer, sgld_steps, sgld_lr, sgld_std, reinit_freq, if_cond='uncond', n_classes=10):
    batch_size = x.shape[0]
    n_ch = x.shape[1]
    im_sz = x.shape[2]
    device = x.device

    if if_cond == 'uncond':
        x_fake, _ = sample_q(
            energy_model, replay_buffer,
            n_steps=sgld_steps, sgld_lr=sgld_lr, sgld_std=sgld_std, reinit_freq=reinit_freq,
            batch_size=batch_size, im_sz=im_sz, n_ch=n_ch, device=device, y=None)
    elif if_cond == 'cond':
        y = torch.randint(0, n_classes, (batch_size,)).to(device)
        x_fake, _ = sample_q(
            energy_model, replay_buffer,
            n_steps=sgld_steps, sgld_lr=sgld_lr, sgld_std=sgld_std, reinit_freq=reinit_freq,
            batch_size=batch_size, im_sz=im_sz, n_ch=n_ch, device=device, y=y)
    else:
        raise ValueError(f"Unsupported if_cond={if_cond}, expected 'uncond' or 'cond'.")

    out_real = energy_model(x)
    energy_real = out_real[0].mean()
    energy_fake = energy_model(x_fake)[0].mean()

    loss = -(energy_real - energy_fake)
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()
    outputs = energy_model.classify(x)
    batch_energy = torch.logsumexp(outputs, dim=1)
    return outputs, batch_energy


def resolve_ebm_ada_param(model_name, ebm_ada_param_str):
    ada_param = [x.strip() for x in str(ebm_ada_param_str).split(',') if x.strip()]
    if not ada_param:
        ada_param = ['bn']
    if ada_param == ['bn'] and 'gn' in model_name:
        ada_param = ['gn']
    return ada_param


def setup_energy(net, args, logger):
    """Mirror TEA core/setada.setup_energy using ConsTTA args."""
    ada_param = resolve_ebm_ada_param(args.model, args.ebm_ada_param)
    net = configure_model(net, ada_param=ada_param)
    params, param_names = collect_params(net, ada_param=ada_param, logger=logger)
    if len(params) == 0:
        raise ValueError(
            f"Energy collect_params returned empty list. model={args.model}, ada_param={ada_param}")
    optimizer = torch.optim.SGD(params, args.lr, momentum=0.9)

    im_sz = energy_im_sz_for_dset(args.dset) if args.ebm_im_size <= 0 else args.ebm_im_size
    buffer_size = TEA_EBM_BUFFER_SIZE if args.ebm_buffer_size is None else args.ebm_buffer_size
    sgld_lr = args.ebm_sgld_lr
    if_cond = args.ebm_if_cond
    if if_cond not in ('uncond', 'cond'):
        raise ValueError(f"Unsupported --ebm_if_cond={if_cond}")

    adapt_model = Energy(
        net, optimizer,
        steps=args.steps,
        episodic=args.ebm_episodic,
        buffer_size=buffer_size,
        sgld_steps=args.ebm_steps,
        sgld_lr=sgld_lr,
        sgld_std=args.ebm_sgld_std,
        reinit_freq=args.ebm_reinit_freq,
        if_cond=if_cond,
        n_classes=args.num_class,
        im_sz=im_sz,
        n_ch=args.ebm_n_ch,
        path=args.output,
        logger=logger,
    )
    logger.info(f"Energy EBM: buffer={buffer_size}, sgld_steps={args.ebm_steps}, "
                f"sgld_lr={sgld_lr}, sgld_std={args.ebm_sgld_std}, im_sz={im_sz}, ada_param={ada_param}")
    logger.info(param_names)
    return adapt_model
