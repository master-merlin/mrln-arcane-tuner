# Test-only excerpt of the GitHub repository inclusionAI/Ming-Image at commit
# 041945f5c36d20cbf0fc6debc0a810a747e19644 (repository licence MIT, Copyright (c) 2026 inclusionAI),
# the reference sampling path of diffusion/generator.py, verbatim but for the lines marked below:
#   * `ToClipMLP`, `ConditionedTransformer`: lines 17-91;
#   * `ReferenceGenerator.__init__`: NOT upstream down to its marked block, which is lines 208-222
#     verbatim (the conditioned transformer, the scheduler with its forced dynamic-shifting flag,
#     the pipeline); it takes the already built VAE and transformer that lines 135-206 load;
#   * `ReferenceGenerator.device`: lines 224-226; `ReferenceGenerator.sample`: lines 254-298;
#   * `_Profile` is NOT upstream: it stands in for inference_profile.InferenceProfile's
#     `resolve_sampling_parameters` with explicit steps and CFG.
# The import block is reduced to what the excerpt uses. No math line is changed.

from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers import FlowMatchEulerDiscreteScheduler

from .pipeline import ImageGenerationPipeline


class ToClipMLP(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        #self.activation_fn = ACT2FN[config.hidden_act]
        self.fc1 = nn.Linear(input_dim, 2048)
        self.layer_norm1 = nn.LayerNorm(2048)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(2048, output_dim)
        self.layer_norm2 = nn.LayerNorm(output_dim)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = self.fc1(hidden_states)
        hidden_states = self.layer_norm1(hidden_states)
        hidden_states = self.relu(hidden_states)
        hidden_states = self.fc2(hidden_states)
        hidden_states = self.layer_norm2(hidden_states)
        return hidden_states

class ConditionedTransformer(nn.Module):
    def __init__(self, transformer, vision_dim=1152, use_identity_mlp=False, text_encoder_norm=False):
        super().__init__()
        self.transformer = transformer
        self.mlp = ToClipMLP(vision_dim, 2560) if not use_identity_mlp else nn.Identity()
        self.mlp.to(dtype=self.dtype)
        # self.mlp_pool = ToClipMLP(vision_dim, 768)
        self.config = self.transformer.config
        self.in_channels = self.transformer.in_channels
        self.text_encoder_norm = text_encoder_norm

        # must be used together
        #if text_encoder_norm or use_identity_mlp:
        #    assert use_identity_mlp and text_encoder_norm

    
    @property
    def dtype(self):
        return next(self.transformer.parameters()).dtype

    def forward(self, hidden_states,
                    timestep,
                    encoder_hidden_states,
                    return_dict,
                    encoder_attention_mask=None,
                    extra_vit_input=None,
                    ref_hidden_states=None,
                    encoder_hidden_states_2=None,
                     **kargs):

        if encoder_hidden_states is not None:
            if isinstance(encoder_hidden_states, list):
                encoder_hidden_states = torch.stack(encoder_hidden_states, dim=0)

            if self.text_encoder_norm:
                encoder_hidden_states = F.normalize(encoder_hidden_states, dim=-1) * 1000.0  # 1000 matches the original text encoder norm
            
            encoder_hidden_states = self.mlp(encoder_hidden_states)
            
            if extra_vit_input is not None:
                encoder_hidden_states = torch.cat((encoder_hidden_states, extra_vit_input), dim=1)

            encoder_hidden_states = list(encoder_hidden_states.unbind(dim=0))
            
        hidden_states = self.transformer(
                    x=hidden_states,
                    cap_feats=encoder_hidden_states,
                    t=timestep,
                    return_dict=False,
                    ref_x=ref_hidden_states,
                    cap_feats_2=encoder_hidden_states_2,
                     **kargs
                )
        return hidden_states

    def enable_gradient_checkpointing(self):
        self.transformer.enable_gradient_checkpointing()


class _Profile:
    """Not upstream: explicit steps and CFG, as ``resolve_sampling_parameters`` returns them."""

    def resolve_sampling_parameters(self, *, steps=None, cfg=None):
        return SimpleNamespace(steps=steps, cfg=float(cfg))


class ReferenceGenerator(torch.nn.Module):
    def __init__(self, *, transformer, vae, scheduler_path, vision_dim, use_identity_mlp,
                 text_encoder_norm, mlp_state_dict, device):
        super().__init__()
        # Not upstream: what lines 135-206 leave behind for an AutoencoderKLQwenImage checkpoint.
        self.inference_profile = _Profile()
        self.scheduler_path = scheduler_path
        self.vae = vae
        self.vae_sample_mode = "argmax"
        self.train_model = transformer
        # -- verbatim lines 208-222 --
        self.train_model = ConditionedTransformer(self.train_model, vision_dim=vision_dim, use_identity_mlp=use_identity_mlp, text_encoder_norm=text_encoder_norm)

        assert mlp_state_dict is not None
        self.train_model.mlp.load_state_dict(mlp_state_dict, strict=True)

        self.noise_scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(self.scheduler_path, subfolder="scheduler")
        self.noise_scheduler.config['use_dynamic_shifting'] = True

        self.pipelines = ImageGenerationPipeline(
            vae=self.vae,
            transformer=self.train_model,  
            text_encoder=None, 
            tokenizer=None,                          
            scheduler=self.noise_scheduler,
        ).to(device)


    @property
    def device(self):
        return next(self.train_model.parameters()).device

    def sample(self, encoder_hidden_states, steps=None, cfg=None, cfg_mode=1, seed=42, height=512, width=512, use_dynamic_shifting=False, extra_vit_input=None, ref_x=None, directvlm_hidden_states=None, num_frames_per_prompt=1):
        sampling = self.inference_profile.resolve_sampling_parameters(
            steps=steps,
            cfg=cfg,
        )
        steps = sampling.steps
        cfg = sampling.cfg
        negative_prompt_embeds = None
        if encoder_hidden_states is not None:
            encoder_hidden_states = encoder_hidden_states.to(
                device=self.device, dtype=self.train_model.dtype
            )
            encoder_hidden_states = list(encoder_hidden_states.unbind(dim=0))
            negative_prompt_embeds= [en * 0 for en in encoder_hidden_states]
        
        encoder_hidden_states_2 = directvlm_hidden_states
        negative_prompt_embeds_2 = None
        if encoder_hidden_states_2 is not None:
            encoder_hidden_states_2 = encoder_hidden_states_2.to(
                device=self.device, dtype=self.train_model.dtype
            )
            encoder_hidden_states_2 = list(encoder_hidden_states_2.unbind(dim=0))
            negative_prompt_embeds_2= [en * 0 for en in encoder_hidden_states_2]

        image = self.pipelines(
            prompt_embeds=encoder_hidden_states,
            negative_prompt_embeds=negative_prompt_embeds,
            prompt_embeds_2=encoder_hidden_states_2,
            negative_prompt_embeds_2=negative_prompt_embeds_2,
            guidance_scale=cfg,
            #guidance_scale_mode=cfg_mode,
            generator=torch.manual_seed(seed),
            num_inference_steps=steps,
            height=height,
            width=width,
            max_sequence_length=512,
            device=self.device,
            #extra_vit_input=extra_vit_input,
            ref_hidden_states=ref_x,
            #use_dynamic_shifting=use_dynamic_shifting,
            sample_mode=self.vae_sample_mode,
            num_frames_per_prompt=num_frames_per_prompt,
        ).images

        return image  
