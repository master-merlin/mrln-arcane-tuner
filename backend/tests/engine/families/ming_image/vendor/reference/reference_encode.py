# Copyright (c) Ant Group. All rights reserved.
#
# Test-only excerpt of the GitHub repository inclusionAI/Ming-Image at commit
# 041945f5c36d20cbf0fc6debc0a810a747e19644 (repository licence MIT, Copyright (c) 2026 inclusionAI),
# the reference caption-conditioning path, verbatim but for the lines marked below:
#   * `find_first_index_of_consecutive_ones`, `merge_consecutive_ones`: bailingmm_utils.py lines 422-497;
#   * `ReferenceConditioner.append_input_ids_with_multiscale_learnable_tokens`,
#     `.appand_learnable_tokens`, `.get_condition_embeds_for_image_gen`: modeling_bailingmm2.py
#     lines 512-765 (methods of `BailingMM2NativeForConditionalGeneration`);
#   * `ReferenceConditioner.__init__` is NOT upstream: it sets the attributes those methods read
#     from already built modules, as `load_image_gen_modules` (modeling_bailingmm2.py lines 343-424)
#     builds them: `query_tokens_dict`, `scale_indices`, `connector` with every layer's
#     `self_attn.is_causal = False`, `proj_in`, `proj_out`, `proj_directvlm`, and the mlp/config.json
#     flags.
# The import block is reduced to what the excerpt uses. No math line is changed.

from copy import deepcopy

import torch
import torch.nn as nn


def find_first_index_of_consecutive_ones(lst):
    """
    Given a list of 0s and 1s, return the index of the first 1 of each
    consecutive run of 1s.

    Args:
        lst (list): list of 0s and 1s

    Returns:
        list: indices of the first 1 of each consecutive run of 1s
    """
    result = []
    i = 0
    n = len(lst)
    
    while i < n:
        if lst[i] == 1:
            # find the start of a consecutive run of 1s
            result.append(i)
            # skip the remainder of the consecutive run of 1s
            while i < n and lst[i] == 1:
                i += 1
        else:
            i += 1
    
    return result

def merge_consecutive_ones(lst, n):
    """
    Given a list of 0s and 1s, merge every n consecutive 1s of each run
    (length >= 1) into a single 1. Each run must have a length divisible by n.
    The relative order of 0s and 1s is preserved.

    Args:
        lst: list of 0s and 1s
        n: positive integer merge unit size

    Returns:
        list: the merged list
    """
    assert isinstance(lst, list), "input must be a list"
    assert isinstance(n, int) and n > 0, "n must be a positive integer"
    
    # iterate over the list, extract runs of 1s, and verify each run length is divisible by n
    i = 0
    while i < len(lst):
        if lst[i] == 1:
            count = 0
            start = i
            # count the run of consecutive 1s
            while i < len(lst) and lst[i] == 1:
                count += 1
                i += 1
            # every run of 1s must be divisible by n
            assert count % n == 0, f"run of 1s at index {start} has length {count}, not divisible by n={n}"
        else:
            i += 1

    # build the new list by merging groups
    result = []
    i = 0
    while i < len(lst):
        if lst[i] == 0:
            result.append(0)
            i += 1
        else:
            # process a run of 1s
            count = 0
            while i < len(lst) and lst[i] == 1:
                count += 1
                i += 1
            # merge every n 1s into a single 1
            result.extend([1] * (count // n))
    
    return result



class ReferenceConditioner(nn.Module):
    """The reference condition path over prebuilt parts (``model`` is a reference
    ``BailingMoeV2ForCausalLM``; ``connector`` a ``Qwen2ForCausalLM``)."""

    def __init__(self, *, config, model, connector, proj_in, proj_out, proj_directvlm,
                 query_tokens_dict, metax_config):
        super().__init__()
        self.config = config
        self.model = model
        self.img_gen_scales = metax_config.get("img_gen_scales", [4, 8, 16])
        self.connector_norm = metax_config.get("connector_norm", True)
        self.use_vlm_directvlm_condition = metax_config.get("use_vlm_directvlm_condition", False)
        self.use_learnable_token_condition = metax_config.get("use_learnable_token_condition", True)
        self.selected_hidden_states_layers = metax_config.get("selected_hidden_states_layers")
        self.scale_indices = []
        current_idx = 0
        for scale in self.img_gen_scales:
            current_idx += scale * scale
            self.scale_indices.append(current_idx)
        self.query_tokens_dict = query_tokens_dict
        self.connector = connector
        for layer in self.connector.model.layers:
            layer.self_attn.is_causal = False
        self.proj_in = proj_in
        self.proj_out = proj_out
        self.proj_directvlm = proj_directvlm

    def append_input_ids_with_multiscale_learnable_tokens(
        self,
        text_ids,
        attention_mask,
        scales,
        start_token_id,
        end_token_id,
        patch_token_id,
    ):
        default_scaled_tokens = []
        default_scaled_attn_masks = []
        default_gen_masks = []
        for scale in scales:
            default_scaled_tokens.append(start_token_id)
            default_scaled_tokens.extend([patch_token_id for _ in range(scale * scale)])
            default_scaled_tokens.append(end_token_id)
            default_scaled_attn_masks.extend([1 for _ in range(scale * scale + 2)])
            default_gen_masks.append(0)
            default_gen_masks.extend([1 for _ in range(scale * scale)])
            default_gen_masks.append(0)
        
        text_ids_list = text_ids.cpu().tolist()
        attention_mask_list = attention_mask.cpu().tolist()

        new_text_ids_list = []
        new_attention_mask_list = []
        gen_mask_list = []
        new_labels_list = []
        for text_ids_one_batch, attention_mask_one_batch in zip(
            text_ids_list, attention_mask_list
        ):
            assert len(text_ids_one_batch) == len(attention_mask_one_batch)

            padding_start = 0
            for idx, value in enumerate(attention_mask_one_batch):
                if value == 0:
                    break
                
                padding_start += 1

            new_text_ids_list.append(text_ids_one_batch[:padding_start] + deepcopy(default_scaled_tokens) + text_ids_one_batch[padding_start:])
            new_labels_list.append([ -100 for _ in range(padding_start)] + [1 for _ in range(len(default_scaled_tokens))] + [-100 for _ in range(len(text_ids_one_batch[padding_start:]))] )

            new_attention_mask_list.append(attention_mask_one_batch[:padding_start] + deepcopy(default_scaled_attn_masks) + attention_mask_one_batch[padding_start:])
            gen_mask_list.append(
                [0 for _ in range(len(attention_mask_one_batch[:padding_start]))] + \
                deepcopy(default_gen_masks) + \
                [0 for _ in range(len(attention_mask_one_batch[padding_start:]))]
            )

        text_ids_append_lq = torch.tensor(new_text_ids_list, dtype=text_ids.dtype).to(text_ids.device)
        attention_mask_append_lq = torch.tensor(new_attention_mask_list, dtype=attention_mask.dtype).to(attention_mask.device)
        gen_mask = torch.tensor(gen_mask_list, dtype=attention_mask.dtype).to(attention_mask.device)
        labels = torch.tensor(new_labels_list, dtype=text_ids.dtype).to(text_ids.device)

        assert attention_mask_append_lq.shape == text_ids_append_lq.shape
        assert labels.shape == text_ids_append_lq.shape
        assert gen_mask.shape == text_ids_append_lq.shape
        return text_ids_append_lq, labels, attention_mask_append_lq, gen_mask

    def appand_learnable_tokens(
        self,
        text_ids,
        gen_mask,
        image_embeds,
        image_grid_thw,
        patch_token_id,
    ):
        query_tokens_embeds = torch.cat(
            [self.query_tokens_dict[f"{scale}x{scale}"] for scale in self.img_gen_scales], 
            dim=0,
        )
        if image_embeds is not None:
            query_tokens_embeds = query_tokens_embeds.to(image_embeds.dtype).to(image_embeds.device)

        assert text_ids.shape == gen_mask.shape
        text_ids_aslist = text_ids.cpu().view(-1).tolist()
        gen_mask_aslist = gen_mask.cpu().view(-1).tolist()
        is_patch_list = [1 if i == patch_token_id else 0 for i in text_ids_aslist]
        idxes_start_of_patch = find_first_index_of_consecutive_ones(is_patch_list)
        isgen_indicators = merge_consecutive_ones([1 if gen_mask_aslist[i] else 0 for i in idxes_start_of_patch], len(self.img_gen_scales))
        if any([i == 0 for i in isgen_indicators]):
            assert image_grid_thw is not None
            assert image_grid_thw.ndim == 2
            assert image_embeds is not None
            assert image_embeds.ndim == 2

        new_image_grid_thw = []
        new_image_embeds = []
        cum_image_token = 0
        cnt_input_image = 0

        for is_gen in isgen_indicators:
            if is_gen:
                for scale in self.img_gen_scales:
                    new_image_grid_thw.append([1, 2, scale * scale * 2])
                
                new_image_embeds.append(query_tokens_embeds)
            else:
                thw = image_grid_thw[cnt_input_image].tolist()
                assert thw[0] == 1
                assert thw[1] % 2 == 0 # h
                assert thw[2] % 2 == 0 # w
                n_image_token = (thw[1] // 2) * (thw[2] // 2)
                image_embed_one = image_embeds[cum_image_token : cum_image_token + n_image_token, :]
                new_image_embeds.append(image_embed_one)
                new_image_grid_thw.append(thw)
                cnt_input_image += 1
                cum_image_token += n_image_token

        if image_grid_thw is not None:
            assert cnt_input_image == image_grid_thw.shape[0]
            assert cum_image_token == image_embeds.shape[0]
        else:
            assert cnt_input_image == 0
            assert cum_image_token == 0

        new_image_grid_thw = torch.tensor(new_image_grid_thw, dtype=text_ids.dtype).to(text_ids.device)
        new_image_embeds = torch.cat(new_image_embeds, dim=0).to(text_ids.device)

        total_patch_token = 0
        for bid in range(new_image_grid_thw.shape[0]):
            thw = new_image_grid_thw[bid].tolist()
            assert thw[0] == 1
            assert thw[1] % 2 == 0
            assert thw[2] % 2 == 0
            patch_h = thw[1] // 2
            patch_w = thw[2] // 2
            n_patch_token = patch_h * patch_w
            total_patch_token += n_patch_token
        
        # if torch.distributed.get_rank() == 0:
        #     embed()
        # torch.distributed.barrier()
        
        assert total_patch_token == new_image_embeds.shape[0], f"{total_patch_token}, vs. {new_image_embeds.shape}"
        
        return new_image_grid_thw, new_image_embeds

    def get_condition_embeds_for_image_gen(
        self,
        input_ids, 
        attention_mask,
        image_embeds, 
        position_ids,
        use_cache,
        image_grid_thw,
        llm_hidden_states,
    ):
        input_ids, labels, attention_mask, gen_mask = self.append_input_ids_with_multiscale_learnable_tokens(
            input_ids,
            attention_mask,
            self.img_gen_scales,
            self.config.llm_config.image_patch_token + 1,
            self.config.llm_config.image_patch_token + 2,
            self.config.llm_config.image_patch_token,
        )
        
        if llm_hidden_states is None:
            image_grid_thw, image_embeds = self.appand_learnable_tokens(
                input_ids,
                gen_mask,
                image_embeds,
                image_grid_thw,
                self.config.llm_config.image_patch_token,
            )
            
            with torch.cuda.amp.autocast(dtype=torch.bfloat16):
                if image_embeds is None or input_ids.size(1) == 1:
                    words_embeddings = self.model.get_input_embeddings()(input_ids.clip(0, self.model.get_input_embeddings().weight.shape[0] - 1))
                    image_mask = None
                    audio_mask = None
                else:
                    words_embeddings, image_mask, audio_mask = self.model.model.prompt_wrap_navit(
                        input_ids=input_ids.clip(0, self.model.get_input_embeddings().weight.shape[0] - 1),
                        config=self.model.model.config, 
                        query_embeds_image=image_embeds, 
                    )
                
                assert input_ids.size(1) == words_embeddings.size(1), "{} vs {}".format(
                    input_ids.size,
                    words_embeddings.size,
                )

                # if torch.distributed.get_rank() == 3:
                #     embed()
                # torch.distributed.barrier()

                outputs = self.model.forward(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    past_key_values=None,
                    inputs_embeds=words_embeddings,
                    image_grid_thw=image_grid_thw,
                    use_cache=False,
                    image_mask=image_mask,
                    audio_mask=None,
                    output_hidden_states=True,
                )
                hidden_states = outputs.hidden_states[-1]
        else:
            hidden_states = llm_hidden_states

        directvlm_hidden_states = None
        if self.use_vlm_directvlm_condition:
            # use hidden states
            use_input_mask = torch.lt(labels, 0).int().to(attention_mask.dtype) * attention_mask
            assert use_input_mask.ndim == 2
            directvlm_max_valid_ind = use_input_mask.cumsum(-1).argmax(-1).max().item() + 1
            #directvlm_max_valid_ind = min(directvlm_max_valid_ind, self.max_vlm_directvlm_length)
            use_input_mask = use_input_mask[:, :directvlm_max_valid_ind]

            if self.selected_hidden_states_layers is not None:
                directvlm_hidden_states = torch.cat([
                    outputs.hidden_states[layer_i].to(labels.device)[:, :directvlm_max_valid_ind, :] * use_input_mask.unsqueeze(-1)
                    for layer_i in self.selected_hidden_states_layers
                ], dim=-1)
            else:
                directvlm_hidden_states = outputs.hidden_states[-1].to(labels.device)[:, :directvlm_max_valid_ind, :] * use_input_mask.unsqueeze(-1)
            
            directvlm_hidden_states = directvlm_hidden_states.detach()
            directvlm_hidden_states = self.proj_directvlm(directvlm_hidden_states)

        scale_embeds = None
        if self.use_learnable_token_condition:
            with torch.cuda.amp.autocast(dtype=torch.bfloat16):
                gen_mask = gen_mask.unsqueeze(-1).expand(gen_mask.shape[0], gen_mask.shape[1], hidden_states.shape[-1]).to(hidden_states.device).bool()
                hidden_states_gen = torch.masked_select(hidden_states, gen_mask).view(hidden_states.shape[0], -1, hidden_states.shape[-1])
                # split hidden_states into per-scale representations
                scale_start_idxes = [0] + self.scale_indices[:-1]
                scale_end_idxes = self.scale_indices
                assert scale_end_idxes[-1] == hidden_states_gen.shape[1]
                
                scale, scale_start_idx, scale_end_idx = [
                    i for i in zip(self.img_gen_scales, scale_start_idxes, scale_end_idxes)
                ][-1]
                
                scale_hidden = hidden_states_gen[:, scale_start_idx : scale_end_idx, :]
                scale_embeds = self.proj_in(scale_hidden)
                seq_shape = scale_embeds.shape
                with torch.cuda.amp.autocast(dtype=torch.bfloat16):
                    scale_embeds = self.connector(
                        inputs_embeds=scale_embeds, 
                        attention_mask=torch.ones(seq_shape[0],1,seq_shape[1],seq_shape[1]).to(scale_embeds.device), 
                        output_hidden_states=True
                    ).hidden_states[-1]
                    
                scale_embeds = self.proj_out(scale_embeds)
                # normalize
                if self.connector_norm:
                    scale_embeds = torch.nn.functional.normalize(scale_embeds, dim=-1)

        return scale_embeds, directvlm_hidden_states
