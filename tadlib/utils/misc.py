import torch
import torch.distributed as dist


class AverageMeter(object):
    """Computes and stores the average and current value.
    Used to compute dataset stats from mini-batches
    """

    def __init__(self):
        self.initialized = False
        self.val = None
        self.avg = None
        self.sum = None
        self.count = 0.0

    def initialize(self, val, n):
        self.val = val
        self.avg = val
        self.sum = val * n
        self.count = n
        self.initialized = True

    def update(self, val, n=1):
        if not self.initialized:
            self.initialize(val, n)
        else:
            self.add(val, n)

    def add(self, val, n):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def reduce_loss(loss_dict):
    # reduce loss when distributed training, only for logging
    for loss_name, loss_value in loss_dict.items():
        if isinstance(loss_value, torch.Tensor):
            loss_value = loss_value.data.clone()
            if dist.is_available() and dist.is_initialized():
                dist.all_reduce(loss_value.div_(dist.get_world_size()))
        else:
            loss_value = torch.tensor(loss_value)
        loss_dict[loss_name] = loss_value
    return loss_dict