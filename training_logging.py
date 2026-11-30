"""Project-local training progress/scalars; keep DiffSynth sources unchanged.

The loop follows DiffSynth's runner, exposing its progress bar to the logger.
Progress, scalar steps and checkpoint names still count microbatches, including
when gradient accumulation is enabled.
"""
from __future__ import annotations

import time
from pathlib import Path

import torch
from tqdm.auto import tqdm

from diffsynth.core import OffloadTrainingManager
from diffsynth.diffusion.logger import ModelLogger
from diffsynth.diffusion.runner import (
    exclude_quantized_params_from_ddp_sync,
    get_optimizer_class,
    initialize_deepspeed_gradient_checkpointing,
    save_training_args,
)


class TrainingModelLogger(ModelLogger):
    """Use the same scalar values for the main-process pbar and all log sinks."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.last_metrics = {}
        self._last_flush = None

    def init_loggers(self):
        super().init_loggers()
        if self.enable_tensorboard_log:
            log_dir = (Path(self.output_path) / "tensorboard_log").resolve()
            print(f"Training TensorBoard directory: {log_dir}\n"
                  "Scalars: loss, keep_ratio, content_output/{keep_ratio,prune_ratio}, "
                  "text_style/{keep_ratio,prune_ratio} when token pruning is enabled. Steps count microbatches.", flush=True)

    def _scalars(self, accelerator, model, loss):
        metrics = dict(getattr(accelerator.unwrap_model(model), "token_prune_metrics", {}))
        if loss is not None:
            metrics["loss"] = loss
        if "token_prune/keep_ratio" in metrics:
            metrics["keep_ratio"] = metrics["token_prune/keep_ratio"]
        for group in ("content_output", "text_style"):
            for name in ("keep_ratio", "prune_ratio"):
                source = f"token_prune/{group}/{name}"
                if source in metrics:
                    metrics[f"{group}/{name}"] = metrics[source]
        if not metrics:
            return {}
        names = sorted(metrics)
        values = torch.stack([torch.as_tensor(metrics[name], device=accelerator.device)
                              .detach().float().mean() for name in names])
        # All ranks participate, including on accumulation microsteps. The keep
        # ratio is already token-weighted across ranks by TokenPrune.budget_loss;
        # averaging its identical copies preserves that value. Task/total losses
        # become means across ranks instead of just rank 0's sample loss.
        values = accelerator.reduce(values, reduction="mean")
        if not accelerator.is_main_process:
            return {}
        return dict(zip(names, values.cpu().tolist()))

    def on_step_end(self, accelerator, model, save_steps=None, progress_bar=None, **kwargs):
        metrics = self._scalars(accelerator, model, kwargs.pop("loss", None))
        # Reuse the original microbatch counter, loss logging and saving logic.
        super().on_step_end(accelerator, model, save_steps=save_steps, loss=metrics.get("loss"), **kwargs)
        if not accelerator.is_main_process:
            return
        self.last_metrics = metrics
        for key, value in metrics.items():
            if key != "loss":  # The base logger already wrote this scalar once.
                for logger in self.loggers:
                    logger.log(key, value, self.num_steps)
        if progress_bar is not None:
            fields = (("loss", "loss"), ("co_prune", "content_output/prune_ratio"),
                      ("ts_prune", "text_style/prune_ratio")) if "content_output/prune_ratio" in metrics \
                else (("loss", "loss"), ("keep_ratio", "keep_ratio"))
            progress_bar.set_postfix({label: f"{metrics[key]:.4f}" for label, key in fields
                                     if key in metrics}, refresh=False)
        # Make step 1 visible immediately, then flush on the first completed
        # microstep after five seconds. Do not wait for a checkpoint or shutdown.
        now = time.monotonic()
        if self._last_flush is None or now - self._last_flush >= 5:
            for logger in self.loggers:
                writer = getattr(logger, "writer", None)
                if writer is not None and hasattr(writer, "flush"):
                    writer.flush()
            self._last_flush = now


def launch_training_task_with_logging(
    accelerator, dataset, model, model_logger,
    learning_rate=1e-5, weight_decay=1e-2, num_workers=1, save_steps=None, num_epochs=1,
    enable_model_cpu_offload=False, enable_optimizer_cpu_offload=False,
    cpu_offload_split_threshold=None, customized_optimizer=None, args=None, **kwargs,
):
    """Original training semantics with one main-process bar carrying scalars.

    DiffSynth's runner has no progress callback; keep this local loop instead of
    monkey-patching its module globals or changing the installed package.
    """
    if args is not None:
        learning_rate = args.learning_rate
        weight_decay = args.weight_decay
        num_workers = args.dataset_num_workers
        save_steps = args.save_steps
        num_epochs = args.num_epochs
        enable_model_cpu_offload = args.enable_model_cpu_offload
        enable_optimizer_cpu_offload = args.enable_optimizer_cpu_offload
        cpu_offload_split_threshold = args.cpu_offload_split_threshold
        customized_optimizer = args.customized_optimizer

    if accelerator.is_main_process:
        save_training_args(args)
        if not model_logger.loggers_initialized:
            model_logger.init_loggers()

    optimizer_class = get_optimizer_class(customized_optimizer)
    optimizer = optimizer_class(model.trainable_modules(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ConstantLR(optimizer)
    dataloader = torch.utils.data.DataLoader(dataset, shuffle=True, collate_fn=lambda x: x[0], num_workers=num_workers)

    if enable_model_cpu_offload:
        optimizer, dataloader, scheduler = accelerator.prepare(optimizer, dataloader, scheduler)
        model.pipe.device = accelerator.device
        offload_manager = OffloadTrainingManager(model, accelerator.device, enable_optimizer_cpu_offload, cpu_offload_split_threshold)
    else:
        model.to(device=accelerator.device)
        exclude_quantized_params_from_ddp_sync(accelerator, model)
        model, optimizer, dataloader, scheduler = accelerator.prepare(model, optimizer, dataloader, scheduler)

    initialize_deepspeed_gradient_checkpointing(accelerator)
    for epoch_id in range(num_epochs):
        with tqdm(dataloader, desc=f"Epoch {epoch_id + 1}/{num_epochs}", dynamic_ncols=True,
                  disable=not accelerator.is_main_process) as progress_bar:
            for data in progress_bar:
                with accelerator.accumulate(model):
                    loss = model({}, inputs=data) if dataset.load_from_cache else model(data)
                    accelerator.backward(loss)
                    if enable_model_cpu_offload:
                        offload_manager.after_backward()
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()
                    model_logger.on_step_end(accelerator, model, save_steps, loss=loss, progress_bar=progress_bar)
        if save_steps is None:
            model_logger.on_epoch_end(accelerator, model, epoch_id)

    model_logger.on_training_end(accelerator, model, save_steps)
