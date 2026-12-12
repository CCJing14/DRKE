import argparse
import math

def get_args():
    parser = argparse.ArgumentParser(description='Cons exps')

    parser.add_argument('--data_root', default='./data/', help='root for all dataset')
    parser.add_argument('--dset', default='mnist', type=str, help='ImageNet-C')
    parser.add_argument('--output', default='./output/dir', help='the output directory of this experiment')
    parser.add_argument('--wandb_interval', default=100, type=int,
                        help='print outputs to wandb at given interval.')
    parser.add_argument('--wandb_log', default=0, type=int)

    parser.add_argument('--seed', default=2024, type=int, help='seed for initializing training. ')
    parser.add_argument('--gpu', default='0', type=str, help='GPU id to use.')
    parser.add_argument('--debug', default=False, type=bool, help='debug or not.')
    parser.add_argument('--continual', default=False, type=bool, help='continual tta or fully tta')

    parser.add_argument('--num_class', default=1000, type=int, help='number of classes')

    # dataloader
    parser.add_argument('--workers', default=2, type=int, help='number of data loading workers (default: 4)')
    parser.add_argument('--test_batch_size', default=64, type=int, help='mini-batch size for testing, before default value is 4')
    parser.add_argument('--if_shuffle', default=True, type=bool, help='if shuffle the test set.')

    # corruption settings
    parser.add_argument('--level', default=5, type=int, help='corruption level of test(val) set.')
    parser.add_argument('--corruption', default='gaussian_noise', type=str, help='corruption type of test(val) set.')

    # eata settings
    parser.add_argument('--eata_fishers', default=0, type=int)
    parser.add_argument('--fisher_size', default=2000, type=int, help='number of samples to compute fisher information matrix.') # 2000 500
    parser.add_argument('--fisher_alpha', type=float, default=2000., help='the trade-off between entropy and regularization loss') # 2000 100 5000 1
    parser.add_argument('--e_margin', type=float, default=0.4, help='entropy margin E_0 for filtering reliable samples')
    parser.add_argument('--d_margin', type=float, default=0.05, help='\epsilon for filtering redundant samples')

    # Exp Settings
    parser.add_argument('--method', default='drke', type=str, help='no_adapt, tent, eata, sar, deyo,ceta,come,recap,note,rotta,sotta,drke')
    parser.add_argument('--model', default='resnet50_bn_torch', type=str, help='resnet50_gn_timm or resnet50_bn_torch or vitbase_timm or resnet18_bn')
    parser.add_argument('--exp_type', default='normal', type=str, help='normal, label_shifts')
    parser.add_argument('--patch_len', default=4, type=int, help='The number of patches per row/column')
    

    # SAR parameters
    parser.add_argument('--sar_margin_e0', default=0.4, type=float, help='the threshold for reliable minimization in SAR.')
    parser.add_argument('--imbalance_ratio', default=500000, type=float, help='imbalance ratio for label shift exps, selected from [1, 1000, 2000, 3000, 4000, 5000, 500000], 1  denotes totally uniform and 500000 denotes (almost the same to Pure Class Order).')

    # DeYO parameters
    parser.add_argument('--aug_type', default='patch', type=str, help='patch, pixel, occ')
    parser.add_argument('--occlusion_size', default=112, type=int)
    parser.add_argument('--row_start', default=56, type=int)
    parser.add_argument('--column_start', default=56, type=int)

    parser.add_argument('--deyo_margin', default=0.5, type=float,
                        help='Entropy threshold for sample selection $\tau_\mathrm{Ent}$ in Eqn. (8)')
    parser.add_argument('--deyo_margin_e0', default=0.4, type=float, help='Entropy margin for sample weighting $\mathrm{Ent}_0$ in Eqn. (10)')
    parser.add_argument('--plpd_threshold', default=0.2, type=float,
                        help='PLPD threshold for sample selection $\tau_\mathrm{PLPD}$ in Eqn. (8)')
    
    parser.add_argument('--fishers', default=0, type=int)
    parser.add_argument('--filter_ent', default=1, type=int)
    parser.add_argument('--filter_marginal_ent', default=1, type=int)
    parser.add_argument('--filter_plpd', default=1, type=int)
    parser.add_argument('--filter_drop', default=1, type=int)
    parser.add_argument('--filter_slr', default=1, type=int)
    parser.add_argument('--reweight_ent', default=1, type=int)
    parser.add_argument('--reweight_plpd', default=0, type=int)
    parser.add_argument('--reweight_slr', default=1, type=int)
    parser.add_argument('--reweight_drop', default=1, type=int)
    parser.add_argument('--use_weighting', default=1, type=int)
    parser.add_argument('--use_consistency', default=1, type=int)
    parser.add_argument('--use_prior_correction', default=0, type=int)
    
    parser.add_argument('--wbmodel_name', default='waterbirds_pretrained_model.pickle', type=str, help='Waterbirds pre-trained model path')
    parser.add_argument('--cmmodel_name', default='ColoredMNIST_model.pickle', type=str, help='ColoredMNIST pre-trained model path')
    parser.add_argument('--lr_mul', default=1, type=float, help='5 for Waterbirds, ColoredMNIST')


    # ReCAP parameters
    parser.add_argument('--weight_lr', default=1.0, type=float)
    parser.add_argument('--recap_margin', default=0.8, type=float, help='Regional-Entropy threshold \tau_RE for sample selection in Eqn. (9); only samples with L_RE(x) < \tau_RE contribute to adaptation.')
    parser.add_argument('--recap_margin_L0', default=0.7, type=float, help='Reference entropy L_0 in Eqn. (9) that converts Regional-Entropy to the weighting coefficient \alpha(x) = 1 / exp(L_RE(x) - L_0).')
    parser.add_argument('--weight_tau', default=1.2, type=float, help='Region scale \tau in Eqn. (4); enlarges or shrinks the Gaussian neighborhood ')
    parser.add_argument('--weight_reg', default=0.5, type=float, help='Trade-off \lambda in Eqn. (9) between Regional Entropy L_RE and Regional Instability ')
    parser.add_argument('--reweight_threshold', default=2.0, type=float, help='Upper bound for the re-weighting coefficient \alpha(x); clips extreme values to avoid gradient explosion during adaptation.')

    # frequency
    parser.add_argument('--entr_threshold', default=3.4538776394910684, type=float, help='Entropy margin')
    parser.add_argument('--margin_threshold', default=0.25, type=float, help='PLPD margin')

    parser.add_argument('--difficulty_threshold', default=2.2, type=float, help='PLPD margin')

    parser.add_argument('--top_k', default=1000, type=int, help='top-k entropy')

    parser.add_argument('--ent_weight', default=1.0, type=float, help='PLPD margin')
    parser.add_argument('--plpd_weight', default=1.0, type=float, help='PLPD margin')

    parser.add_argument('--gamma', type=float, default=7.0, help='CETA loss')

    parser.add_argument('--n_bins', default=15, type=int, help='ece nbins')
    parser.add_argument('--reset_constant_em', default=100000.0, type=float, help='reset threshold')
    parser.add_argument('--m', default=5, type=int, help='top m calibration')
    parser.add_argument('--loss_type', default='calibrated', type=str, help='calibrated,top-k')
    parser.add_argument('--alpha', default=1.2, type=float, help='loss weight param')
    parser.add_argument('--beta', default=0.1, type=float, help='sharpenss weight')
    parser.add_argument('--time_compute', default=0, type=int, help='time compute')
    parser.add_argument('--ent_margin', default=0.5, type=float,
                        help='Entropy threshold for sample selection $\tau_\mathrm{Ent}$ in Eqn. (8)')
    parser.add_argument('--ent_margin_e0', default=0.4, type=float, help='Entropy margin for sample weighting $\mathrm{Ent}_0$ in Eqn. (10)')
    return parser.parse_args()
