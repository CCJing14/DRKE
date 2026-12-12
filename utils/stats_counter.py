# Global counters for forward and backward calls (at batch and sample levels)
stats = {
    'forward_count': 0,       # Number of batch-level forward passes
    'backward_count': 0,      # Number of batch-level backward passes
    'forward_sample_count': 0,  # Number of sample-level forward passes
    'backward_sample_count': 0  # Number of sample-level backward passes
}

def increment_forward(batch_size=1):
    """Increment the forward call count
    
    Args:
        batch_size: Batch size, used to calculate the sample-level count
    """
    stats['forward_count'] += 1
    stats['forward_sample_count'] += batch_size

def increment_backward(batch_size=1):
    """Increment the backward call count
    
    Args:
        batch_size: Batch size, used to calculate the sample-level count
    """
    stats['backward_count'] += 1
    stats['backward_sample_count'] += batch_size

def get_stats():
    """Get the current statistics"""
    return stats.copy()

def reset_stats():
    """Reset the statistics"""
    stats['forward_count'] = 0
    stats['backward_count'] = 0
    stats['forward_sample_count'] = 0
    stats['backward_sample_count'] = 0