import torch, os, argparse, accelerate
import sys
import json
import math
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from image_sizes import (add_reference_size_arguments, reference_size_settings,
                         validate_height_width, ReferenceImageLoader)
from token_merge_options import add_token_merge_arguments, validate_token_merge_options
from diffsynth.core import UnifiedDataset
from diffsynth.pipelines.flux2_image import Flux2ImagePipeline, ModelConfig
from diffsynth.diffusion import *
from training_logging import TrainingModelLogger as TokenPruneModelLogger, launch_training_task_with_logging
os.environ["TOKENIZERS_PARALLELISM"] = "false"


class Flux2ImageTrainingModule(DiffusionTrainingModule):
    def __init__(
        self,
        model_paths=None, model_id_with_origin_paths=None,
        tokenizer_path=None,
        trainable_models=None,
        lora_base_model=None, lora_target_modules="", lora_rank=32, lora_checkpoint=None,
        preset_lora_path=None, preset_lora_model=None,
        use_gradient_checkpointing=True,
        use_gradient_checkpointing_offload=False,
        extra_inputs=None,
        fp8_models=None,
        offload_models=None,
        quant_options=None,
        template_model_id_or_path=None,
        resume_from_checkpoint=None, remove_prefix_in_ckpt=None,
        enable_lora_hot_loading=False,
        device="cpu",
        task="sft",
        prompt_embedding_path=None,
        reference_sizes=None,
        style_kv_mode=None,
        layer_prune_scores=None, target_params_b=None,
        token_prune_keep_ratio=None, token_prune_budget_weight=1.0,
        token_prune_temperature=1.0, token_prune_initial_keep_probability=0.95,
        token_prune_content_output_keep_ratio=None, token_prune_text_style_keep_ratio=None,
        token_prune_content_output_budget_weight=None, token_prune_text_style_budget_weight=None,
        token_merge_algorithm="tomesd", token_merge_ratio_mlp=0.0, token_merge_ratio_attn=0.0, token_merge_layers="all",
        kv_mode="off",
        token_merge_mlp_destination="fixed", token_merge_seed=0, token_merge_mlp_schedule=None,
        structured_prune_mask=None,
    ):
        super().__init__()
        self.kv_mode = kv_mode
        pruning = layer_prune_scores is not None or target_params_b is not None
        token_pruning = any(r is not None for r in (token_prune_keep_ratio, token_prune_content_output_keep_ratio,
                                                    token_prune_text_style_keep_ratio))
        merge_options = dict(algorithm=token_merge_algorithm, ratio_mlp=token_merge_ratio_mlp,
                             ratio_attn=token_merge_ratio_attn, layers=token_merge_layers,
                             mlp_destination=token_merge_mlp_destination, seed=token_merge_seed,
                             mlp_schedule=token_merge_mlp_schedule)
        merging = validate_token_merge_options(**merge_options)
        structured = structured_prune_mask is not None
        if kv_mode not in ("off", "on"):
            raise ValueError("--kv-mode must be off or on")
        if kv_mode == "on":
            if style_kv_mode not in (None, "off") or pruning or token_pruning or structured or merging is not None:
                raise ValueError("Run --kv-mode on separately from --style-kv-mode, pruning and token merging")
            if task != "sft" or "edit_image" not in (extra_inputs or "").split(","):
                raise ValueError("--kv-mode on requires raw-image sft with --extra_inputs edit_image [content, style]")
        if merging is not None or structured:
            feature = "Structured pruning" if structured else "Token merging"
            if pruning or token_pruning:
                raise ValueError(f"Run {feature.lower()} separately from token/layer pruning")
            if style_kv_mode == "off" or task != "sft":
                raise ValueError(f"{feature} requires text_style_kvcache isolated mode with raw-image sft")
            if lora_base_model != "dit" or trainable_models:
                raise ValueError(f"{feature} adaptation trains one DiT LoRA with a frozen backbone")
            if preset_lora_path is not None or resume_from_checkpoint is not None or enable_lora_hot_loading:
                raise ValueError(f"{feature} uses one LoRA initialized by --lora_checkpoint; "
                                 "do not combine preset LoRA, resume_from_checkpoint or LoRA hot loading")
        group_options = dict(content_output_keep_ratio=token_prune_content_output_keep_ratio,
                             text_style_keep_ratio=token_prune_text_style_keep_ratio,
                             content_output_budget_weight=token_prune_content_output_budget_weight,
                             text_style_budget_weight=token_prune_text_style_budget_weight)
        if not token_pruning and any(w is not None for w in (token_prune_content_output_budget_weight,
                                                            token_prune_text_style_budget_weight)):
            raise ValueError("Group budget weights require both group keep ratios")
        if token_pruning:
            from patch_token_prune import validate_token_prune_options
            validate_token_prune_options(token_prune_keep_ratio, token_prune_budget_weight,
                                         token_prune_temperature, token_prune_initial_keep_probability, **group_options)
            if pruning:
                raise ValueError("Run token pruning separately from static layer pruning")
            if style_kv_mode == "off" or task != "sft":
                raise ValueError("Token pruning requires text_style_kvcache isolated mode with raw-image sft")
            if lora_base_model != "dit" or trainable_models:
                raise ValueError("Token pruning trains routers and one DiT LoRA with a frozen backbone")
            if preset_lora_path is not None or resume_from_checkpoint is not None or enable_lora_hot_loading:
                raise ValueError("Token pruning uses one trainable LoRA initialized by --lora_checkpoint; "
                                 "do not combine preset LoRA, resume_from_checkpoint or LoRA hot loading")
        if pruning:
            if layer_prune_scores is None or target_params_b is None:
                raise ValueError("Layer pruning requires both --layer-prune-scores and --target-params-b")
            if isinstance(target_params_b, bool) or not math.isfinite(target_params_b) or target_params_b <= 0:
                raise ValueError("--target-params-b must be finite and positive")
            if style_kv_mode == "off":
                raise ValueError("Layer-pruned training requires text_style_kvcache: --style-kv-mode isolated")
            if lora_base_model != "dit" or trainable_models:
                raise ValueError("Layer-pruned training requires --lora_base_model dit with a frozen backbone")
            if preset_lora_path is not None or resume_from_checkpoint is not None or enable_lora_hot_loading:
                raise ValueError("Layer-pruned training uses one trainable LoRA initialized by --lora_checkpoint; "
                                 "do not combine it with preset_lora_path, resume_from_checkpoint or LoRA hot loading")
        if style_kv_mode is None:
            style_kv_mode = "isolated" if pruning or token_pruning or structured or merging is not None else "off"
        if style_kv_mode not in ("off", "isolated") or (style_kv_mode != "off" and task != "sft"):
            raise ValueError("Style KV training supports --style-kv-mode isolated with raw-image sft only")
        if style_kv_mode != "off" and "edit_image" not in (extra_inputs or "").split(","):
            raise ValueError("Style KV training requires --extra_inputs edit_image in [content, style] order")
        if reference_sizes is not None and task.endswith(":train"):
            raise ValueError("Reference sizes must be set with raw images (sft or :data_process); "
                             "regenerate preprocessed data before :train")
        self.reference_sizes = reference_sizes
        if structured:
            from patch_structured_prune import attach_structured_prune, read_structured_mask
            mask = read_structured_mask(structured_prune_mask)
        # Load models
        model_configs = self.parse_model_configs(model_paths, model_id_with_origin_paths, fp8_models=fp8_models, offload_models=offload_models, quant_options=quant_options, device=device)
        self.fixed_prompt_text = None
        if prompt_embedding_path is not None:
            # This optional project helper lives outside the DiffSynth package.
            from fixed_prompt import load_prompt_cache, without_text_encoder_configs, attach_fixed_prompt
            if task.endswith(":train") or any("text_encoder" in name for name in (trainable_models or "", lora_base_model or "")):
                raise ValueError("Use the fixed prompt cache with raw-data DiT training (sft), not text-encoder training or :train")
            cache = load_prompt_cache(prompt_embedding_path, dtype="bfloat16")
            self.fixed_prompt_text = cache["prompt"]
            model_configs = without_text_encoder_configs(model_configs)
            tokenizer_config = None
        else:
            tokenizer_config = self.parse_path_or_model_id(tokenizer_path, default_value=ModelConfig(model_id="black-forest-labs/FLUX.2-dev", origin_file_pattern="tokenizer/"))
        self.pipe = Flux2ImagePipeline.from_pretrained(torch_dtype=torch.bfloat16, device=device, model_configs=model_configs, tokenizer_config=tokenizer_config)
        if prompt_embedding_path is not None:
            attach_fixed_prompt(self.pipe, cache)
        self.pipe = self.load_training_template_model(self.pipe, template_model_id_or_path, use_gradient_checkpointing, use_gradient_checkpointing_offload)
        self.pipe = self.split_pipeline_units(task, self.pipe, trainable_models, lora_base_model, remove_unnecessary_params=True)
        self.resume_from_checkpoint(resume_from_checkpoint, remove_prefix_in_ckpt)
        if enable_lora_hot_loading: self.pipe.dit = self.pipe.enable_lora_hot_loading(self.pipe.dit)

        # Training mode
        # Initialize the one LoRA on the full model using the existing loader.
        self.switch_pipe_to_training_mode(
            self.pipe, trainable_models,
            lora_base_model, lora_target_modules, lora_rank, lora_checkpoint,
            preset_lora_path, preset_lora_model,
            task=task,
        )
        from patch_layer_prune import attach_layer_prune
        self.layer_prune = attach_layer_prune(self.pipe, layer_prune_scores, target_params_b)
        if self.layer_prune is not None:
            if not any(p.requires_grad for p in self.pipe.dit.parameters()):
                raise ValueError("Layer skipping left no trainable LoRA targets; increase the budget or adjust targets")
            print(f"Layer skipping: {self.layer_prune.active_parameters:,} active / "
                  f"{self.layer_prune.original_parameters:,} loaded base parameters; "
                  f"{len(self.layer_prune.kept_layers)} active layers, "
                  f"{self.layer_prune.active_lora_parameters:,} trainable LoRA parameters")
        if kv_mode == "on":
            from patch_kvcache import attach_kvcache
            attach_kvcache(self.pipe, training=True)
        elif style_kv_mode != "off":
            from patch_style_kv_cache import attach_style_kv_cache
            attach_style_kv_cache(self.pipe, style_kv_mode)
        self.structured_prune = attach_structured_prune(self.pipe, mask) if structured else None
        self.token_prune = None
        self.token_prune_metrics = {}
        if token_pruning:
            from patch_token_prune import attach_token_prune
            self.token_prune = attach_token_prune(
                self.pipe, keep_ratio=token_prune_keep_ratio, budget_weight=token_prune_budget_weight,
                temperature=token_prune_temperature, initial_keep_probability=token_prune_initial_keep_probability,
                checkpoint=lora_checkpoint, trainable=True, **group_options)
        from patch_token_merge import attach_token_merge
        self.token_merge = attach_token_merge(self.pipe, **merge_options)

        # Other configs
        self.use_gradient_checkpointing = use_gradient_checkpointing
        self.use_gradient_checkpointing_offload = use_gradient_checkpointing_offload
        self.extra_inputs = extra_inputs.split(",") if extra_inputs is not None else []
        self.fp8_models = fp8_models
        self.task = task
        self.task_to_loss = {
            "sft:data_process": lambda pipe, *args: args,
            "direct_distill:data_process": lambda pipe, *args: args,
            "sft": lambda pipe, inputs_shared, inputs_posi, inputs_nega: FlowMatchSFTLoss(pipe, **inputs_shared, **inputs_posi),
            "sft:train": lambda pipe, inputs_shared, inputs_posi, inputs_nega: FlowMatchSFTLoss(pipe, **inputs_shared, **inputs_posi),
            "direct_distill": lambda pipe, inputs_shared, inputs_posi, inputs_nega: DirectDistillLoss(pipe, **inputs_shared, **inputs_posi),
            "direct_distill:train": lambda pipe, inputs_shared, inputs_posi, inputs_nega: DirectDistillLoss(pipe, **inputs_shared, **inputs_posi),
        }

    def export_trainable_state_dict(self, state_dict, remove_prefix=None):
        state = super().export_trainable_state_dict(state_dict, remove_prefix=remove_prefix)
        if self.structured_prune is not None:
            state = self.structured_prune.export_lora(state)
        return state

    def save_structured_prune_report(self, output_path):
        if self.structured_prune is None:
            return
        from eval.common import write_json
        path = Path(output_path) / "structured_prune.json"
        report = {**self.structured_prune.stats(), "style_kv_mode": "isolated"}
        if path.exists() and json.loads(path.read_text(encoding="utf-8")).get("mask_sha256") != report["mask_sha256"]:
            raise ValueError(f"Existing {path} uses a different structured mask; use a separate --output_path")
        write_json(path, report)
        print(self.structured_prune.describe(), flush=True)

    def save_layer_prune_report(self, output_path):
        """Call on the main process before training, alongside training_args.json."""
        if self.layer_prune is None:
            return
        path = Path(output_path) / "layer_prune.json"
        report = {**self.layer_prune.stats(), "lora_layer_indices": "original", "style_kv_mode": "isolated"}
        if path.exists():
            previous = json.loads(path.read_text(encoding="utf-8"))
            for key in ("mode", "importance_sha256", "target_parameters", "active_parameters"):
                if previous.get(key) != report[key]:
                    raise ValueError(f"Existing {path} uses a different pruning setup; use a separate --output_path")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    def save_token_merge_report(self, output_path):
        if self.token_merge is None:
            return
        path = Path(output_path) / "token_merge.json"
        report = {**self.token_merge.config(), "style_kv_mode": "isolated"}
        if path.exists() and json.loads(path.read_text(encoding="utf-8")) != report:
            raise ValueError(f"Existing {path} uses a different merging setup; use a separate --output_path")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    def get_pipeline_inputs(self, data):
        prompt = data["prompt"] if self.fixed_prompt_text is None else data.get("prompt", self.fixed_prompt_text)
        if self.fixed_prompt_text is not None and prompt != self.fixed_prompt_text:
            raise ValueError("Metadata prompt does not match the fixed cache")
        inputs_posi = {"prompt": prompt}
        inputs_nega = {"negative_prompt": ""}
        inputs_shared = {
            # Assume you are using this pipeline for inference,
            # please fill in the input parameters.
            "input_image": data["image"],
            "height": data["image"].size[1],
            "width": data["image"].size[0],
            # Please do not modify the following parameters
            # unless you clearly know what this will cause.
            "embedded_guidance": 1.0,
            "cfg_scale": 1,
            "rand_device": self.pipe.device,
            "use_gradient_checkpointing": self.use_gradient_checkpointing,
            "use_gradient_checkpointing_offload": self.use_gradient_checkpointing_offload,
        }
        inputs_shared = self.parse_extra_inputs(data, self.extra_inputs, inputs_shared)
        if self.reference_sizes is not None:
            if "edit_image" not in inputs_shared:
                raise ValueError("Reference size options require --extra_inputs edit_image")
            inputs_shared["edit_image_auto_resize"] = False
        return inputs_shared, inputs_posi, inputs_nega

    def forward(self, data, inputs=None):
        if inputs is None: inputs = self.get_pipeline_inputs(data)
        inputs = self.transfer_data_to_device(inputs, self.pipe.device, self.pipe.torch_dtype)
        for unit in self.pipe.units:
            inputs = self.pipe.unit_runner(unit, self.pipe, *inputs)
        loss = self.task_to_loss[self.task](self.pipe, *inputs)
        if self.token_prune is not None:
            budget_loss, keep_ratio = self.token_prune.budget_loss()
            weighted_budget = self.token_prune.weighted_budget_loss
            self.token_prune_metrics = {
                "task_loss": loss.detach(), "token_prune/budget_loss": budget_loss.detach(),
                "token_prune/weighted_budget_loss": weighted_budget.detach(),
                "token_prune/keep_ratio": keep_ratio.detach(),
                "token_prune/argmax_keep_ratio": self.token_prune.argmax_keep_ratio.detach(),
                **self.token_prune.group_metrics(),
            }
            if self.token_prune.keep_ratio is not None:
                self.token_prune_metrics["token_prune/target_keep_ratio"] = self.token_prune.keep_ratio
            loss = loss + weighted_budget
        return loss


def flux2_parser():
    parser = argparse.ArgumentParser(description="Simple example of a training script.")
    parser = add_general_config(parser)
    parser = add_image_size_config(parser)
    parser = add_reference_size_arguments(parser)
    parser.add_argument("--tokenizer_path", type=str, default=None, help="Path to tokenizer.")
    parser.add_argument("--prompt_embedding_path", type=str, default=None, help="Fixed Klein-4B prompt cache; skip text encoder and tokenizer.")
    parser.add_argument("--style-kv-mode", "--style_kv_mode", choices=("off", "isolated"), default=None,
                        help="Joint text/style isolation with gradients. Defaults to isolated when pruning/merging, otherwise off.")
    parser.add_argument("--kv-mode", "--kv_mode", choices=("off", "on"), default="off",
                        help="Train fixed-timestep text/style/content conditioning with gradients (CFG 1).")
    add_token_merge_arguments(parser)
    parser.add_argument("--structured-prune-mask", "--structured_prune_mask", type=str,
                        help="Head/channel mask from prune.structured_prune. Train one compact DiT LoRA.")
    parser.add_argument("--layer-prune-scores", "--layer_prune_scores", type=str, default=None,
                        help="Amber/TinyFusion importance .safetensors; skip low-scored blocks without changing layer IDs.")
    parser.add_argument("--target-params-b", "--target_params_b", type=float, default=None,
                        help="Active DiT base parameter budget in billions; all weights stay loaded. Requires --layer-prune-scores.")
    parser.add_argument("--token-prune-keep-ratio", type=float, default=None,
                        help="Enable token routing; target mean keep ratio over all tokens/layers, in (0,1].")
    parser.add_argument("--token-prune-content-output-keep-ratio", type=float, default=None,
                        help="Separate content/output target; requires the text/style target. Replaces the global target.")
    parser.add_argument("--token-prune-text-style-keep-ratio", type=float, default=None,
                        help="Separate text/style target; requires the content/output target. Replaces the global target.")
    parser.add_argument("--token-prune-content-output-budget-weight", type=float, default=None,
                        help="Content/output penalty weight; defaults to --token-prune-budget-weight in grouped mode.")
    parser.add_argument("--token-prune-text-style-budget-weight", type=float, default=None,
                        help="Text/style penalty weight; defaults to --token-prune-budget-weight in grouped mode.")
    parser.add_argument("--token-prune-budget-weight", type=float, default=1.0,
                        help="Weight of (mean hard-ST gate - target keep ratio)^2.")
    parser.add_argument("--token-prune-temperature", type=float, default=1.0,
                        help="Positive Gumbel-Softmax temperature; inference uses deterministic argmax.")
    parser.add_argument("--token-prune-initial-keep-probability", type=float, default=0.95,
                        help="Initial keep probability for new routers; ignored when loading saved routers.")
    parser.add_argument("--initialize_model_on_cpu", default=False, action="store_true", help="Whether to initialize models on CPU.")
    return parser


def build_dataset(args):
    reference_sizes = reference_size_settings(args)
    validate_height_width(args.height, args.width, "target")
    if args.max_pixels < 256:
        raise ValueError("Target max_pixels must be at least 256")
    if reference_sizes is not None:
        if args.dataset_metadata_path is None or args.task.endswith(":train"):
            raise ValueError("Reference sizes require raw image metadata; regenerate preprocessed data first")
        if "edit_image" not in args.data_file_keys.split(",") or "edit_image" not in (args.extra_inputs or "").split(","):
            raise ValueError("Reference size options require edit_image in --data_file_keys and --extra_inputs")
    return UnifiedDataset(
        base_path=args.dataset_base_path,
        metadata_path=args.dataset_metadata_path,
        repeat=args.dataset_repeat,
        data_file_keys=args.data_file_keys.split(","),
        main_data_operator=UnifiedDataset.default_image_operator(
            base_path=args.dataset_base_path, max_pixels=args.max_pixels,
            height=args.height, width=args.width, height_division_factor=16, width_division_factor=16,
        ),
        special_operator_map={"edit_image": ReferenceImageLoader(args.dataset_base_path, reference_sizes)}
        if reference_sizes is not None else None,
    )


if __name__ == "__main__":
    parser = flux2_parser()
    args = parser.parse_args()
    token_pruning = any(r is not None for r in (args.token_prune_keep_ratio, args.token_prune_content_output_keep_ratio,
                                               args.token_prune_text_style_keep_ratio))
    merging = validate_token_merge_options(args.token_merge_algorithm, args.token_merge_ratio_mlp,
                                           args.token_merge_ratio_attn, args.token_merge_layers,
                                           args.token_merge_mlp_destination, args.token_merge_seed,
                                           mlp_schedule=args.token_merge_mlp_schedule)
    if token_pruning or merging is not None or args.structured_prune_mask is not None:
        if args.remove_prefix_in_ckpt not in (None, "pipe.dit."):
            raise ValueError("Pruning/merging checkpoints use --remove_prefix_in_ckpt pipe.dit. for direct LoRA loading")
        args.remove_prefix_in_ckpt = "pipe.dit."
    dataset = build_dataset(args)

    accelerator = accelerate.Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        # Entire streams/blocks can be empty after routing on an individual rank.
        kwargs_handlers=[accelerate.DistributedDataParallelKwargs(
            find_unused_parameters=args.find_unused_parameters or token_pruning)],
    )
    model = Flux2ImageTrainingModule(
        model_paths=args.model_paths,
        model_id_with_origin_paths=args.model_id_with_origin_paths,
        tokenizer_path=args.tokenizer_path,
        prompt_embedding_path=args.prompt_embedding_path,
        reference_sizes=reference_size_settings(args),
        style_kv_mode=args.style_kv_mode,
        kv_mode=args.kv_mode,
        layer_prune_scores=args.layer_prune_scores,
        structured_prune_mask=args.structured_prune_mask,
        target_params_b=args.target_params_b,
        token_prune_keep_ratio=args.token_prune_keep_ratio,
        token_prune_budget_weight=args.token_prune_budget_weight,
        token_prune_temperature=args.token_prune_temperature,
        token_prune_initial_keep_probability=args.token_prune_initial_keep_probability,
        token_prune_content_output_keep_ratio=args.token_prune_content_output_keep_ratio,
        token_prune_text_style_keep_ratio=args.token_prune_text_style_keep_ratio,
        token_prune_content_output_budget_weight=args.token_prune_content_output_budget_weight,
        token_prune_text_style_budget_weight=args.token_prune_text_style_budget_weight,
        token_merge_algorithm=args.token_merge_algorithm,
        token_merge_ratio_mlp=args.token_merge_ratio_mlp,
        token_merge_ratio_attn=args.token_merge_ratio_attn,
        token_merge_layers=args.token_merge_layers,
        token_merge_mlp_destination=args.token_merge_mlp_destination,
        token_merge_seed=args.token_merge_seed,
        token_merge_mlp_schedule=args.token_merge_mlp_schedule,
        trainable_models=args.trainable_models,
        lora_base_model=args.lora_base_model,
        lora_target_modules=args.lora_target_modules,
        lora_rank=args.lora_rank,
        lora_checkpoint=args.lora_checkpoint,
        preset_lora_path=args.preset_lora_path,
        preset_lora_model=args.preset_lora_model,
        use_gradient_checkpointing=args.use_gradient_checkpointing,
        use_gradient_checkpointing_offload=args.use_gradient_checkpointing_offload,
        extra_inputs=args.extra_inputs,
        fp8_models=args.fp8_models,
        offload_models=args.offload_models,
        quant_options=args.quant_options,
        template_model_id_or_path=args.template_model_id_or_path,
        resume_from_checkpoint=args.resume_from_checkpoint,
        remove_prefix_in_ckpt=args.remove_prefix_in_ckpt,
        enable_lora_hot_loading=args.enable_lora_hot_loading,
        task=args.task,
        device="cpu" if (args.initialize_model_on_cpu or args.enable_model_cpu_offload) else accelerator.device,
    )
    if accelerator.is_main_process:
        model.save_layer_prune_report(args.output_path)
        model.save_structured_prune_report(args.output_path)
        model.save_token_merge_report(args.output_path)
        if model.token_merge is not None:
            print(model.token_merge.describe(), "Checkpoints retain the standard LoRA keys.", flush=True)
        if model.token_prune is not None:
            path = Path(args.output_path) / "token_prune.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(model.token_prune.config(), indent=2) + "\n", encoding="utf-8")
            targets = (f"content/output={model.token_prune.group_targets['content_output']:g}, "
                       f"text/style={model.token_prune.group_targets['text_style']:g}") \
                if model.token_prune.budget_mode == "grouped" else f"global={model.token_prune.keep_ratio:g}"
            print(f"Token pruning: target keep ratios {targets}; "
                  f"{model.token_prune.config()['router_parameters']:,} router parameters. "
                  "Checkpoints contain the same LoRA plus routers.", flush=True)
    model_logger = TokenPruneModelLogger(
        args.output_path,
        remove_prefix_in_ckpt=args.remove_prefix_in_ckpt,
        enable_tensorboard_log=args.enable_tensorboard_log,
        enable_swanlab_log=args.enable_swanlab_log,
        swanlab_project=args.swanlab_project,
        enable_wandb_log=args.enable_wandb_log,
        wandb_project=args.wandb_project,
        enable_csv_log=args.enable_csv_log,
    )
    launcher_map = {
        "sft:data_process": launch_data_process_task,
        "direct_distill:data_process": launch_data_process_task,
        "sft": launch_training_task_with_logging,
        "sft:train": launch_training_task_with_logging,
        "direct_distill": launch_training_task_with_logging,
        "direct_distill:train": launch_training_task_with_logging,
    }
    launcher_map[args.task](accelerator, dataset, model, model_logger, args=args)
