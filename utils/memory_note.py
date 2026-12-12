import random
import copy
import torch
import torch.nn.functional as F
import numpy as np

class FIFO():
    def __init__(self, capacity):
        self.data = [[], [], []]
        self.capacity = capacity
        pass

    def get_memory(self):
        return self.data

    def get_occupancy(self):
        return len(self.data[0])

    def add_instance(self, instance):
        assert (len(instance) == 3)

        if self.get_occupancy() >= self.capacity:
            self.remove_instance()

        for i, dim in enumerate(self.data):
            dim.append(instance[i])

    def remove_instance(self):
        for dim in self.data:
            dim.pop(0)
        pass

class Reservoir(): # Time uniform
    def __init__(self, capacity):
        # Note: The original code called super on a nonexistent parent class; this was corrected to initialize directly
        self.data = [[], [], []]
        self.capacity = capacity
        self.counter = 0

    def get_memory(self):
        return self.data

    def get_occupancy(self):
        return len(self.data[0])

    def add_instance(self, instance):
        assert (len(instance) == 3)
        is_add = True
        self.counter += 1

        if self.get_occupancy() >= self.capacity:
            is_add = self.remove_instance()

        if is_add:
            for i, dim in enumerate(self.data):
                dim.append(instance[i])

    def remove_instance(self):
        m = self.get_occupancy()
        n = self.counter
        u = random.uniform(0, 1)
        if u <= m / n:
            tgt_idx = random.randrange(0, m)  # target index to remove
            for dim in self.data:
                dim.pop(tgt_idx)
        else:
            return False
        return True

class PBRS():
    def __init__(self, capacity, num_class=1000):
        """
        num_class: Total number of classes; defaults to 1000 for ImageNet
        """
        self.num_class = num_class
        # Initialize the data structure: create a separate list for each class [feat, pseudo_cls, domain]
        self.data = [[[], [], []] for _ in range(self.num_class)] 
        self.counter = [0] * self.num_class
        self.marker = [''] * self.num_class
        self.capacity = capacity

    def print_class_dist(self):
        print(self.get_occupancy_per_class())

    def print_real_class_dist(self):
        occupancy_per_class = [0] * self.num_class
        for i, data_per_cls in enumerate(self.data):
            # Assume instance[3] stores the true label
            if len(data_per_cls) > 3:
                for cls in data_per_cls[3]:
                    occupancy_per_class[cls] += 1
        print(occupancy_per_class)

    def get_memory(self):
        data = self.data
        tmp_data = [[], [], []]
        for data_per_cls in data:
            feats, cls, dls = data_per_cls
            tmp_data[0].extend(feats)
            tmp_data[1].extend(cls)
            tmp_data[2].extend(dls)
        return tmp_data

    def get_occupancy(self):
        occupancy = 0
        for data_per_cls in self.data:
            occupancy += len(data_per_cls[0])
        return occupancy

    def get_occupancy_per_class(self):
        occupancy_per_class = [0] * self.num_class
        for i, data_per_cls in enumerate(self.data):
            occupancy_per_class[i] = len(data_per_cls[0])
        return occupancy_per_class

    def update_loss(self, loss_list):
        for data_per_cls in self.data:
            # The original code unpacked 5 elements here, but only 3 were defined at initialization; adjust according to the stored data
            # Assume instance has length 5: [feat, pseudo_cls, domain, real_cls, loss]
            if len(data_per_cls) >= 5:
                losses = data_per_cls[4]
                for i in range(len(losses)):
                    losses[i] = loss_list.pop(0)

    def add_instance(self, instance):
        # Ensure the provided instance contains the necessary information (e.g., the pseudo-label at index 1)
        assert (len(instance) >= 2)
        cls = instance[1]
        self.counter[cls] += 1
        is_add = True

        if self.get_occupancy() >= self.capacity:
            is_add = self.remove_instance(cls)

        if is_add:
            # Store each component of the instance in the corresponding class list
            for i in range(min(len(instance), len(self.data[cls]))):
                self.data[cls][i].append(instance[i])

    def get_largest_indices(self):
        occupancy_per_class = self.get_occupancy_per_class()
        max_value = max(occupancy_per_class)
        largest_indices = []
        for i, oc in enumerate(occupancy_per_class):
            if oc == max_value:
                largest_indices.append(i)
        return largest_indices

    def remove_instance(self, cls):
        largest_indices = self.get_largest_indices()
        # If the new sample is not from a majority class in memory, randomly replace one sample from a majority class
        if cls not in largest_indices: 
            largest = random.choice(largest_indices)
            tgt_idx = random.randrange(0, len(self.data[largest][0]))
            for dim in self.data[largest]:
                dim.pop(tgt_idx)
        else:
            # If it belongs to a majority class, replace a sample of the same class with reservoir sampling probability
            m_c = self.get_occupancy_per_class()[cls]
            n_c = self.counter[cls]
            u = random.uniform(0, 1)
            if u <= m_c / n_c:
                tgt_idx = random.randrange(0, len(self.data[cls][0]))
                for dim in self.data[cls]:
                    dim.pop(tgt_idx)
            else:
                return False
        return True