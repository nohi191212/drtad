import copy
import torch
import tqdm
from .experiment import ExperimentManager
from ..utils.misc import AverageMeter, reduce_loss
from ..utils.tools import check_params


def _to_device(data_dict, device):
    """Move tensor values (including nested lists of tensors) to *device* in-place."""
    for key, value in data_dict.items():
        if isinstance(value, torch.Tensor):
            data_dict[key] = value.to(device, non_blocking=True)
        elif isinstance(value, (list, tuple)):
            data_dict[key] = [
                v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v
                for v in value
            ]
    return data_dict


def train_one_epoch(
    train_loader,
    model,
    optimizer,
    scheduler,
    curr_epoch,
    exp_manager: ExperimentManager,
    model_ema=None,
    clip_grad_l2norm=-1,
    logging_interval=20,
):
    """Training the model for one epoch"""

    exp_manager.info("[Train]: Epoch {:d} started".format(curr_epoch))
    num_iters = len(train_loader)
    device = next(model.parameters()).device

    model.train()
    for iter_idx, data_dict in enumerate(train_loader):
        optimizer.zero_grad()
        curr_det_lr = scheduler.get_last_lr()[-1]

        # move tensors to GPU
        data_dict = _to_device(data_dict, device)

        # forward
        losses = model(**data_dict, return_loss=True)

        # check_params(loss=losses['cost'], model=model, q=True)

        # backward
        losses["cost"].backward()

        # gradient clipping (to stabilize training if necessary)
        if clip_grad_l2norm > 0.0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad_l2norm)

        # update parameters
        optimizer.step()

        # update scheduler
        scheduler.step()

        # update ema
        if model_ema is not None:
            model_ema.update(model)

        # track all losses
        losses = reduce_loss(losses)  # only for log
        for key, value in losses.items():
            exp_manager.update_loss(key, value.item())
        # exp_manager.loss_to_csv()

        # logging each logging_interval
        iter_times = iter_idx + 1
        if (iter_times % logging_interval) == 0 or (iter_times == num_iters):
            # print to terminal
            block1 = "[Train]: [{:03d}][{:05d}/{:05d}]".format(curr_epoch, iter_times, num_iters)
            block2 = "Loss={:.4f}".format(exp_manager.avg_loss(key="cost", steps=logging_interval))
            block3 = ["{:s}={:.4f}".format(key, exp_manager.avg_loss(key=key, steps=logging_interval)) 
                      for key in exp_manager.get_loss_names() if key != "cost"]
            block4 = "lr_det={:.1e}".format(curr_det_lr)
            block5 = "mem={:.0f}MB".format(torch.cuda.max_memory_allocated() / 1024.0 / 1024.0)
            exp_manager.info("  ".join([block1, block2, "  ".join(block3), block4, block5]))
            
    # logging the epoch loss
    block1 = f"Epoch {curr_epoch} finished,"
    block2 = "Loss={:.4f}".format(exp_manager.avg_loss(key="cost", steps=num_iters))
    block3 = ["{:s}={:.4f}".format(key, exp_manager.avg_loss(key=key, steps=num_iters)) 
              for key in exp_manager.get_loss_names() if key != "cost"]
    block4 = "lr_det={:.1e}".format(curr_det_lr)
    exp_manager.info("  ".join([block1, block2, "  ".join(block3), block4]))



def val_one_epoch(
    val_loader,
    model,
    logger,
    rank,
    curr_epoch,
    model_ema=None,
    use_amp=False,
):
    """Validating the model for one epoch: compute the loss"""

    # load the ema dict for evaluation
    if model_ema != None:
        current_dict = copy.deepcopy(model.state_dict())
        model.load_state_dict(model_ema.module.state_dict())

    logger.info("[Val]: Epoch {:d} Loss".format(curr_epoch))
    losses_tracker = {}
    device = next(model.parameters()).device

    model.eval()
    for data_dict in tqdm.tqdm(val_loader, disable=(rank != 0)):
        data_dict = _to_device(data_dict, device)
        with torch.cuda.amp.autocast(dtype=torch.float16, enabled=use_amp):
            with torch.no_grad():
                losses = model(**data_dict, return_loss=True)

        # track all losses
        losses = reduce_loss(losses)  # only for log
        for key, value in losses.items():
            if key not in losses_tracker:
                losses_tracker[key] = AverageMeter()
            losses_tracker[key].update(value.item())

    # print to terminal
    block1 = "[Val]: [{:03d}]".format(curr_epoch)
    block2 = "Loss={:.4f}".format(losses_tracker["cost"].avg)
    block3 = ["{:s}={:.4f}".format(key, value.avg) for key, value in losses_tracker.items() if key != "cost"]
    logger.info("  ".join([block1, block2, "  ".join(block3)]))
    logger.record(dict(loss=losses_tracker["cost"].avg, losses=losses_tracker), mode='epoch')
    
    # record the loss for plotting
    # logger.val_det_losses.append(losses_tracker["cls_loss"].avg + losses_tracker["reg_loss"].avg)
    # logger.val_cls_losses.append(losses_tracker["cls_loss"].avg)
    # logger.val_reg_losses.append(losses_tracker["reg_loss"].avg)


    # load back the normal model dict
    if model_ema != None:
        model.load_state_dict(current_dict)
    if "cls_loss" in losses_tracker and "reg_loss" in losses_tracker:
        return losses_tracker["cls_loss"].avg + losses_tracker["reg_loss"].avg
    else:
        return losses_tracker["cost"].avg
