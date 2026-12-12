# DRKE: Dynamic Sample Reactivation with K-Adaptive Calibrated Entropy for Test-Time Adaptation

## Environments  

Create and activate a Conda environment with Python 3.8, then install the required dependencies:

> $ conda create -n drke python=3.8 -y
> 
> $ conda activate drke
> 
> $ pip install -r requirements.txt

## Baselines  
[TENT 🔗](https://arxiv.org/abs/2006.10726) (ICLR 2021)  
[EATA 🔗](https://arxiv.org/abs/2204.02610) (ICML 2022)  
[SAR 🔗](https://arxiv.org/abs/2302.12400) (ICLR 2023)  
[DeYO 🔗](https://github.com/Jhyun17/DeYO) (ICLR 2024)

## Dataset
You can download ImageNet-C from a link [ImageNet-C 🔗](https://zenodo.org/record/2235448).  

Your [data_root] will be as follows:
```bash
data_root
├── ImageNet-C
│   ├── brightness
│   ├── contrast
│   └── ...
```
If you don't want to pre-train, you can just copy and paste the [dataset_name]_model.pickle from './pretrained/' directory.

## Acknowledgment
The code is inspired by the [Tent 🔗](https://github.com/DequanWang/tent), [EATA 🔗](https://github.com/mr-eggplant/EATA), [SAR 🔗](https://github.com/mr-eggplant/SAR), and [DeYO 🔗](https://github.com/Jhyun17/DeYO).
