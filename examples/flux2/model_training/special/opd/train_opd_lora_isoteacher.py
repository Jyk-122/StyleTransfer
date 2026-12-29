"""On-policy, interval-matching LoRA distillation with a separate frozen teacher.

The student owns the trainable adapter and the KV/token-merging patches. The
teacher owns a fresh DiT with a fused style LoRA; only frozen conditioning
outputs are reused. No adapter switching or changes to DiffSynth are needed.
"""
import inspect
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[5]))

import accelerate
import torch

from diffsynth.core import load_state_dict
from diffsynth.pipelines.flux2_image import Flux2ImagePipeline
from examples.flux2.model_training.train import (
    Flux2ImageTrainingModule, build_dataset, flux2_parser,
)
from fixed_prompt import without_text_encoder_configs
from image_sizes import reference_size_settings
from patch_style_kv_cache import JointConditionLayoutUnit, attach_style_kv_cache
from training_logging import TrainingModelLogger, launch_training_task_with_logging


def parse_schedule(sigmas, timesteps, name):
    """Validate optional FLUX evaluation nodes. The terminal zero is implicit."""
    def parse(values):
        if values is None or (isinstance(values, str) and not values.strip()):
            return None
        if isinstance(values, str):
            values = [float(value.strip()) for value in values.split(",")]
        return torch.as_tensor(values, dtype=torch.float32, device="cpu").clone()

    sigmas, timesteps = parse(sigmas), parse(timesteps)
    if sigmas is None and timesteps is None:
        return None
    if sigmas is None:
        sigmas = timesteps / 1000
    if timesteps is None:
        timesteps = sigmas * 1000
    if (sigmas.ndim != 1 or not sigmas.numel() or timesteps.shape != sigmas.shape
            or not torch.isfinite(sigmas).all() or not torch.isfinite(timesteps).all()
            or not ((sigmas > 0) & (sigmas <= 1)).all()
            or not (sigmas[:-1] > sigmas[1:]).all()
            or not torch.isclose(sigmas[0], torch.tensor(1.0), atol=1e-6, rtol=0)
            or not torch.allclose(timesteps, sigmas * 1000, atol=1e-3, rtol=0)):
        raise ValueError(f"{name}: use descending sigmas starting at 1, excluding 0, "
                         "with matching timesteps = 1000 * sigmas")
    return sigmas, timesteps


def sample_distill_indices(num_steps, num_distill_steps, min_distill_idx):
    if not 0 <= min_distill_idx < num_steps:
        raise ValueError("opd_min_distill_idx must be in [0, student steps)")
    if not 1 <= num_distill_steps <= num_steps - min_distill_idx:
        raise ValueError("opd_num_distill_steps must fit the eligible student steps")
    return (torch.randperm(num_steps - min_distill_idx)[:num_distill_steps]
            + min_distill_idx).tolist()


def align_teacher_interval(teacher_sigmas, teacher_timesteps, sigma_start, timestep_start, sigma_end):
    """Insert the student start and retain only teacher nodes inside its interval."""
    inside = (teacher_sigmas < sigma_start) & (teacher_sigmas > sigma_end)
    sigmas = torch.cat((sigma_start.reshape(1), teacher_sigmas[inside]))
    timesteps = torch.cat((timestep_start.reshape(1), teacher_timesteps[inside]))
    ends = torch.cat((sigmas[1:], sigma_end.reshape(1)))
    return sigmas, timesteps, ends


class OPDTrainingModule(Flux2ImageTrainingModule):
    def __init__(
        self, teacher_lora_path, teacher_lora_alpha=1.0,
        teacher_model_paths=None, teacher_model_id_with_origin_paths=None,
        teacher_style_kv_mode="isolated", student_lora_alpha=None,
        teacher_steps=4, student_steps=2,
        teacher_sigmas=None, teacher_timesteps=None, teacher_cfg=1.0,
        student_sigmas=None, student_timesteps=None, student_cfg=1.0,
        num_distill_steps=1, min_distill_idx=0, **kwargs,
    ):
        if not teacher_lora_path:
            raise ValueError("An independently validated --opd_teacher_lora_path is required")
        if teacher_style_kv_mode not in ("off", "isolated"):
            raise ValueError("Teacher KV mode must be off or isolated")
        if teacher_cfg != 1 or student_cfg != 1:
            raise ValueError("This Klein text/style KV training entry supports teacher/student CFG 1")
        if kwargs.get("task", "sft") != "sft":
            raise ValueError("Independent-teacher OPD requires raw-image --task sft")
        if kwargs.get("lora_base_model", "dit") != "dit" or kwargs.get("trainable_models"):
            raise ValueError("Independent-teacher OPD trains only one DiT LoRA")
        # These options have different losses/checkpoint/weight ownership semantics.
        unsupported = ("preset_lora_path", "preset_lora_model", "resume_from_checkpoint",
                       "template_model_id_or_path", "enable_lora_hot_loading", "fp8_models",
                       "offload_models", "quant_options", "layer_prune_scores", "target_params_b",
                       "token_prune_keep_ratio", "token_prune_content_output_keep_ratio",
                       "token_prune_text_style_keep_ratio", "token_prune_content_output_budget_weight",
                       "token_prune_text_style_budget_weight")
        for name in unsupported:
            if kwargs.get(name) is not None and kwargs[name] is not False:
                raise ValueError(f"{name} is unsupported in this OPD entry; use plain DiT LoRA + KV/token merging")
        if "edit_image" not in (kwargs.get("extra_inputs") or "").split(","):
            raise ValueError("Use --extra_inputs edit_image with [content, style] references")
        kwargs["lora_base_model"] = "dit"
        if kwargs.get("kv_mode") != "on":
            kwargs["style_kv_mode"] = kwargs.get("style_kv_mode") or "isolated"
        self.teacher_schedule = parse_schedule(teacher_sigmas, teacher_timesteps, "teacher")
        self.student_schedule = parse_schedule(student_sigmas, student_timesteps, "student")
        if teacher_steps < 1 or student_steps < 1:
            raise ValueError("Teacher/student step counts must be positive")
        self.teacher_steps = len(self.teacher_schedule[0]) if self.teacher_schedule else teacher_steps
        self.student_steps = len(self.student_schedule[0]) if self.student_schedule else student_steps
        # Validate without consuming the RNG used to initialize LoRA/noise.
        if not 0 <= min_distill_idx < self.student_steps:
            raise ValueError("opd_min_distill_idx must be in [0, student steps)")
        if not 1 <= num_distill_steps <= self.student_steps - min_distill_idx:
            raise ValueError("opd_num_distill_steps must fit the eligible student steps")
        self.num_distill_steps, self.min_distill_idx = num_distill_steps, min_distill_idx
        self.teacher_cfg, self.student_cfg = teacher_cfg, student_cfg
        self.teacher_style_kv_mode = teacher_style_kv_mode
        self.teacher_lora_path = str(teacher_lora_path)
        self.teacher_lora_alpha = teacher_lora_alpha
        from_teacher = kwargs.get("lora_checkpoint") is None
        if from_teacher:
            kwargs["lora_checkpoint"] = self.teacher_lora_path
        if student_lora_alpha is None:
            student_lora_alpha = teacher_lora_alpha if from_teacher else 1.0
        if not all(math.isfinite(value) for value in (teacher_lora_alpha, student_lora_alpha)):
            raise ValueError("Teacher/student LoRA loading strengths must be finite")
        self.student_lora_path = str(kwargs["lora_checkpoint"])
        self.student_lora_alpha = student_lora_alpha
        super().__init__(**kwargs)
        self._validate_student_checkpoint()
        # Bake inference loading strength into B, keeping PEFT scaling at 1.
        # A subsequently exported checkpoint therefore loads normally at alpha=1.
        with torch.no_grad():
            for name, param in self.pipe.dit.named_parameters():
                if ".lora_B.default.weight" in name:
                    param.mul_(student_lora_alpha)

        if teacher_model_paths is None and teacher_model_id_with_origin_paths is None:
            teacher_model_paths = kwargs.get("model_paths")
            teacher_model_id_with_origin_paths = kwargs.get("model_id_with_origin_paths")
        configs = self.parse_model_configs(teacher_model_paths, teacher_model_id_with_origin_paths,
                                          device=kwargs.get("device", "cpu"))
        # The student encodes both references and text once. No teacher tokenizer
        # or text encoder is needed. Custom bundled configs may also load a VAE;
        # discard it immediately rather than retaining a second frozen copy.
        configs = without_text_encoder_configs(configs)
        self.teacher_pipe = Flux2ImagePipeline.from_pretrained(
            torch_dtype=self.pipe.torch_dtype, device=self.pipe.device,
            model_configs=configs, tokenizer_config=None,
        )
        if self.teacher_pipe.dit is None:
            raise ValueError("Teacher model configs must contain a FLUX.2 DiT")
        self.teacher_pipe.text_encoder = self.teacher_pipe.text_encoder_qwen3 = None
        self.teacher_pipe.vae = self.teacher_pipe.tokenizer = None
        teacher_lora = self.teacher_pipe.lora_loader().convert_state_dict(
            load_state_dict(self.teacher_lora_path))
        targets = {name.removesuffix(".lora_B.weight") for name in teacher_lora
                   if name.endswith(".lora_B.weight")}
        if not targets or not targets.issubset(dict(self.teacher_pipe.dit.named_modules())):
            raise ValueError("Teacher LoRA does not match the independently loaded DiT")
        self.teacher_pipe.load_lora(self.teacher_pipe.dit, state_dict=teacher_lora,
                                    alpha=teacher_lora_alpha, hotload=False)
        self.teacher_pipe.freeze_except([])
        if teacher_style_kv_mode != "off":
            attach_style_kv_cache(self.teacher_pipe, teacher_style_kv_mode)
        # Only the layout unit is needed on already encoded inputs. Keep it
        # independent even when the student's attention layout is identical.
        self.teacher_layout_unit = next(
            (u for u in self.teacher_pipe.units if isinstance(u, JointConditionLayoutUnit)), None)
        self.teacher_pipe.units = []
        self.teacher_pipe.scheduler.training = self.pipe.scheduler.training = False
        self._reported_schedules = set()

    def _validate_student_checkpoint(self):
        state = self.mapping_lora_state_dict(self.pipe.lora_loader().convert_state_dict(
            load_state_dict(self.student_lora_path)))
        expected = {name for name, p in self.pipe.dit.named_parameters() if p.requires_grad}
        if not expected or set(state) != expected:
            raise ValueError("Student checkpoint must exactly match lora_rank/lora_target_modules; "
                             "use the same LoRA targets as the initialization checkpoint")

    def train(self, mode=True):
        super().train(mode)
        if hasattr(self, "teacher_pipe"):
            self.teacher_pipe.eval()
        return self

    def configure_schedules(self, height, width):
        for pipe, schedule, steps in ((self.pipe, self.student_schedule, self.student_steps),
                                      (self.teacher_pipe, self.teacher_schedule, self.teacher_steps)):
            pipe.scheduler.set_timesteps(steps, dynamic_shift_len=(height // 16) * (width // 16))
            if schedule is not None:
                pipe.scheduler.sigmas, pipe.scheduler.timesteps = (values.clone() for values in schedule)
        shape = (height, width)
        if shape not in self._reported_schedules:
            for role, pipe in (("teacher", self.teacher_pipe), ("student", self.pipe)):
                print(f"OPD {role} {height}x{width}: sigmas={pipe.scheduler.sigmas.tolist()}, "
                      f"timesteps={pipe.scheduler.timesteps.tolist()} (terminal sigma=0)", flush=True)
            self._reported_schedules.add(shape)

    @torch.no_grad()
    def prepare_inputs(self, data):
        shared, posi, nega = self.get_pipeline_inputs(data)
        # OPD starts from noise; the dataset target only determines output size.
        # There is no supervised target-image encoding or flow-matching loss.
        shared.update(input_image=None, cfg_scale=self.student_cfg)
        shared, posi, nega = self.transfer_data_to_device(
            (shared, posi, nega), self.pipe.device, self.pipe.torch_dtype)
        for unit in self.pipe.units:
            shared, posi, nega = self.pipe.unit_runner(unit, self.pipe, shared, posi, nega)
        self.configure_schedules(shared["height"], shared["width"])
        student_inputs = shared, posi, nega
        # Tensor outputs are frozen/read-only; mutable containers and latent
        # assignments are separate. No cache or trajectory is shared.
        teacher_inputs = tuple(dict(values) for values in student_inputs)
        teacher_inputs[0].update(cfg_scale=self.teacher_cfg, use_gradient_checkpointing=False,
                                 use_gradient_checkpointing_offload=False)
        if self.teacher_layout_unit is not None:
            teacher_inputs = self.teacher_pipe.unit_runner(
                self.teacher_layout_unit, self.teacher_pipe, *teacher_inputs)
        return student_inputs, teacher_inputs

    def predict(self, pipe, inputs, latents, timestep, cfg_scale, with_grad=False):
        shared, posi, nega = (dict(values) for values in inputs)
        shared.update(latents=latents, cfg_scale=cfg_scale,
                      use_gradient_checkpointing=with_grad and self.use_gradient_checkpointing,
                      use_gradient_checkpointing_offload=with_grad and self.use_gradient_checkpointing_offload)
        pipe.load_models_to_device(pipe.in_iteration_models)
        models = {name: getattr(pipe, name) for name in pipe.in_iteration_models}
        timestep = timestep.reshape(1).to(device=pipe.device, dtype=pipe.torch_dtype)
        return pipe.cfg_guided_model_fn(pipe.model_fn, cfg_scale, shared, posi, nega,
                                        **models, timestep=timestep)

    @torch.no_grad()
    def student_trajectory(self, inputs):
        latents = inputs[0]["latents"]
        trajectory = [latents]
        for idx, timestep in enumerate(self.pipe.scheduler.timesteps):
            prediction = self.predict(self.pipe, inputs, latents, timestep, self.student_cfg)
            # Use the unrounded schedule node, just like pipeline.step at inference.
            latents = self.pipe.scheduler.step(prediction, timestep, latents)
            trajectory.append(latents)
        return trajectory

    @torch.no_grad()
    def teacher_target(self, inputs, latents, idx):
        student = self.pipe.scheduler
        sigma_start = student.sigmas[idx]
        sigma_end = student.sigmas[idx + 1] if idx + 1 < len(student.sigmas) else torch.tensor(0.)
        sigmas, timesteps, ends = align_teacher_interval(
            self.teacher_pipe.scheduler.sigmas, self.teacher_pipe.scheduler.timesteps,
            sigma_start, student.timesteps[idx], sigma_end)
        displacement = torch.zeros_like(latents, dtype=torch.float32)
        for sigma, timestep, end in zip(sigmas, timesteps, ends):
            prediction = self.predict(self.teacher_pipe, inputs, latents, timestep, self.teacher_cfg)
            delta = float(end - sigma)
            # Accumulate the equivalent Euler displacement in FP32, avoiding
            # cancellation when subtracting nearby BF16 latent endpoints.
            displacement.add_(prediction.float(), alpha=delta)
            latents = latents + prediction * delta
        return displacement / float(sigma_end - sigma_start)

    def forward(self, data, inputs=None):
        if inputs is not None:
            raise ValueError("OPD requires raw images, not cached SFT training inputs")
        student_inputs, teacher_inputs = self.prepare_inputs(data)
        trajectory = self.student_trajectory(student_inputs)
        indices = sample_distill_indices(self.student_steps, self.num_distill_steps, self.min_distill_idx)
        losses = []
        for idx in indices:
            latents = trajectory[idx].detach()
            target = self.teacher_target(teacher_inputs, latents, idx)
            prediction = self.predict(self.pipe, student_inputs, latents,
                                      self.pipe.scheduler.timesteps[idx], self.student_cfg, with_grad=True)
            losses.append(torch.nn.functional.mse_loss(prediction.float(), target))
        return torch.stack(losses).mean()

    def save_opd_report(self, output_path):
        def schedule(values):
            return None if values is None else dict(sigmas=values[0].tolist(), timesteps=values[1].tolist())
        report = dict(
            algorithm="on_policy_interval_velocity_matching", teacher_lora_path=self.teacher_lora_path,
            teacher_lora_alpha=self.teacher_lora_alpha, teacher_style_kv_mode=self.teacher_style_kv_mode,
            teacher_token_merging=False, teacher_steps=self.teacher_steps, teacher_cfg=self.teacher_cfg,
            teacher_schedule=schedule(self.teacher_schedule), student_steps=self.student_steps,
            student_cfg=self.student_cfg, student_schedule=schedule(self.student_schedule), student_kv_mode=self.kv_mode,
            student_lora_path=self.student_lora_path, student_lora_alpha=self.student_lora_alpha,
            num_distill_steps=self.num_distill_steps, min_distill_idx=self.min_distill_idx,
            automatic_schedule="FLUX.2, dynamic_shift_len=(height//16)*(width//16)",
            checkpoint="student LoRA only; loading alpha=1; replaces initialization LoRA",
        )
        path = Path(output_path) / "opd.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def opd_parser():
    parser = flux2_parser()
    parser.description = __doc__
    # Match this project's Klein-4B train.sh; callers can supply other targets.
    lora_targets = ("to_q,to_k,to_v,to_out.0,add_q_proj,add_k_proj,add_v_proj,to_add_out,"
                    "linear_in,linear_out,to_qkv_mlp_proj," +
                    ",".join(f"single_transformer_blocks.{i}.attn.to_out" for i in range(20)))
    parser.set_defaults(lora_base_model="dit", data_file_keys="image,edit_image",
                        extra_inputs="edit_image", learning_rate=1e-5, lora_target_modules=lora_targets)
    parser.add_argument("--opd_teacher_lora_path", required=True)
    parser.add_argument("--opd_teacher_lora_alpha", type=float, default=1.0)
    parser.add_argument("--opd_teacher_model_paths", default=None, help="Optional teacher DiT paths in JSON.")
    parser.add_argument("--opd_teacher_model_id_with_origin_paths", default=None,
                        help="Optional teacher DiT configs; default: same base weights as student.")
    parser.add_argument("--opd_teacher_style_kv_mode", choices=("off", "isolated"), default="isolated")
    parser.add_argument("--opd_student_lora_alpha", type=float, default=None,
                        help="Baked into student B weights. Default: teacher alpha for implicit teacher init, "
                             "otherwise 1 for an explicit --lora_checkpoint (including OPD continuation).")
    for role, steps in (("teacher", 4), ("student", 2)):
        parser.add_argument(f"--opd_{role}_steps", type=int, default=steps)
        parser.add_argument(f"--opd_{role}_sigmas", default=None,
                            help="Explicit descending nodes, excluding terminal 0; overrides step count.")
        parser.add_argument(f"--opd_{role}_timesteps", default=None,
                            help="Optional explicit timesteps = 1000 * sigmas.")
        parser.add_argument(f"--opd_{role}_cfg", type=float, choices=(1.0,), default=1.0)
    parser.add_argument("--opd_num_distill_steps", type=int, default=1)
    parser.add_argument("--opd_min_distill_idx", type=int, default=0)
    return parser


def main(argv=None):
    args = opd_parser().parse_args(argv)
    if args.style_kv_mode is None:
        args.style_kv_mode = "off" if args.kv_mode == "on" else "isolated"
    if args.enable_model_cpu_offload or args.enable_optimizer_cpu_offload:
        raise ValueError("This independent-teacher entry does not support the single-pipe CPU offload runner")
    if args.dataset_metadata_path is None:
        raise ValueError("OPD requires --dataset_metadata_path with raw [content, style] references")
    if args.remove_prefix_in_ckpt not in (None, "pipe.dit."):
        raise ValueError("OPD exports standard LoRA keys with --remove_prefix_in_ckpt pipe.dit.")
    args.remove_prefix_in_ckpt = "pipe.dit."
    dataset = build_dataset(args)
    accelerator = accelerate.Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        kwargs_handlers=[accelerate.DistributedDataParallelKwargs(find_unused_parameters=args.find_unused_parameters)],
    )
    training_kwargs = {name: getattr(args, name) for name in inspect.signature(Flux2ImageTrainingModule.__init__).parameters
                       if hasattr(args, name)}
    training_kwargs.update(reference_sizes=reference_size_settings(args),
                           device="cpu" if args.initialize_model_on_cpu else accelerator.device)
    opd_kwargs = {name.removeprefix("opd_"): value for name, value in vars(args).items() if name.startswith("opd_")}
    model = OPDTrainingModule(**opd_kwargs, **training_kwargs)
    if accelerator.is_main_process:
        model.save_structured_prune_report(args.output_path)
        model.save_token_merge_report(args.output_path)
        model.save_opd_report(args.output_path)
    model_logger = TrainingModelLogger(
        args.output_path, remove_prefix_in_ckpt=args.remove_prefix_in_ckpt,
        enable_tensorboard_log=args.enable_tensorboard_log, enable_swanlab_log=args.enable_swanlab_log,
        swanlab_project=args.swanlab_project, enable_wandb_log=args.enable_wandb_log,
        wandb_project=args.wandb_project, enable_csv_log=args.enable_csv_log,
    )
    launch_training_task_with_logging(accelerator, dataset, model, model_logger, args=args)


if __name__ == "__main__":
    main()
