import os
import sys
import logging
import random

import numpy as np
import torch

import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, ConcatDataset, Subset
import torchvision.transforms as transforms


def set_random_seed(seed):
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

def generate_mix_data(id_data, ood_data, ood_rate):
    """
    Merge two PyTorch datasets with a specified out-of-distribution rate.

    Args:
        id_data (torch.utils.data.Dataset): PyTorch dataset containing in-distribution samples.
        ood_data (torch.utils.data.Dataset): PyTorch dataset containing out-of-distribution samples.
        ood_rate (float): The rate of out-of-distribution samples relative to in-distribution samples.

    Returns:
        torch.utils.data.Dataset: Merged dataset with a flag indicating the origin of each sample.
    """
    
    ood_num_samples = int(len(id_data) * ood_rate)

    
    
    ood_subset_indices = random.sample(range(len(ood_data)), min(ood_num_samples, len(ood_data)))
    ood_subset = Subset(ood_data, ood_subset_indices)
    
    
    id_flag = torch.zeros(len(id_data), dtype=torch.int64)
    ood_flag = torch.ones(len(ood_subset), dtype=torch.int64)
    
    
    merged_data = ConcatDataset([id_data, ood_subset])
    flags = torch.cat([id_flag, ood_flag])
    
    class MergedDataset(torch.utils.data.Dataset):
        def __init__(self, data, flags):
            self.data = data
            self.flags = flags
        
        def __getitem__(self, index):
            sample, flag = self.data[index], self.flags[index]
            return sample, flag
        
        def __len__(self):
            return len(self.data)
    
    
    return MergedDataset(merged_data, flags)

def merge_datasets(dataset_list):
    """
    Merge a list of PyTorch datasets into a single dataset with equal sampling from each dataset.

    Args:
        dataset_list (list): A list of PyTorch datasets.

    Returns:
        ConcatDataset: A concatenated dataset.
    """
    
    min_num_samples = min(len(dataset) for dataset in dataset_list)

    
    subset_list = [Subset(dataset, torch.randperm(len(dataset))[:min_num_samples]) for dataset in dataset_list]

    
    merged_dataset = ConcatDataset(subset_list)

    return merged_dataset

def generate_balanced_data(id_data, ood_data,ood_rate=0.5):
    """
    Merge two PyTorch datasets with a 1:1 ratio.

    Args:
        id_data (torch.utils.data.Dataset): PyTorch dataset containing in-distribution samples.
        ood_data (torch.utils.data.Dataset): PyTorch dataset containing out-of-distribution samples.

    Returns:
        torch.utils.data.Dataset: Merged dataset with a flag indicating the origin of each sample.
    """
    if  (ood_rate > 1):
        raise ValueError("ood_rate must be between 0 and 1")
    id_rate = 1-ood_rate

    if(ood_rate==0):
        sum_simple = len(id_data)
    else:
        sum_simple = min(len(id_data)/id_rate,len(ood_data)/ood_rate)        
    
    id_sample_count = int(sum_simple * id_rate)
    ood_sample_count = int(sum_simple * ood_rate)
    
    
    if len(id_data) > id_sample_count:
        id_subset_indices = random.sample(range(len(id_data)), id_sample_count)
        id_subset = Subset(id_data, id_subset_indices)
    else:
        id_subset = id_data
    
    
    if len(ood_data) > ood_sample_count:
        ood_subset_indices = random.sample(range(len(ood_data)), ood_sample_count)
        ood_subset = Subset(ood_data, ood_subset_indices)
    else:
        ood_subset = ood_data
    
    
    id_flag = torch.zeros(len(id_subset), dtype=torch.int64)
    ood_flag = torch.ones(len(ood_subset), dtype=torch.int64)
    
    
    merged_data = ConcatDataset([id_subset, ood_subset])
    flags = torch.cat([id_flag, ood_flag])
    
    
    class MergedDataset(Dataset):
        def __init__(self, data, flags):
            self.data = data
            self.flags = flags
        
        def __getitem__(self, index):
            sample, flag = self.data[index], self.flags[index]
            return sample, flag
        
        def __len__(self):
            return len(self.data)
    
    
    return MergedDataset(merged_data, flags)

def create_ood_dataset(ood_root):
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    transform_pipeline = transforms.Compose([
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        normalize
    ])
    datasets_dict = {
        "Ninco": dset.ImageFolder(root=os.path.join(ood_root, "NINCO/NINCO_OOD_classes"), transform=transform_pipeline),
        "iNaturalist": dset.ImageFolder(root=os.path.join(ood_root, "iNaturalist/train_val_images"), transform=transform_pipeline),
        "SSB_Hard": dset.ImageFolder(root=os.path.join(ood_root, "ssb_hard_3"), transform=transform_pipeline),
        "Texture": dset.ImageFolder(root=os.path.join(ood_root, "dtd/images"), transform=transform_pipeline),
        "Openimage_O": dset.ImageFolder(root=os.path.join(ood_root, "openimage_o_3"), transform=transform_pipeline)
    }
    
    OOD_dataset = merge_datasets(list(datasets_dict.values()))
    
    return OOD_dataset, datasets_dict