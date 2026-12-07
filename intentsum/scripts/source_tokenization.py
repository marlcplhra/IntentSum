"""One source encoding policy shared by training, validation, and generation."""
from ablation_modes import ABLATION_MODES, context_module, cache_builder
from transformers import AddedToken

from action_delta_v2_context import PREFIX


def configure_tokenizer(tokenizer, context_mode='legacy'):
    if context_mode in {'action_delta_v3', 'action_delta_v4', 'action_delta_v4_grid2_final', 'action_delta_v3_grid2_type', *ABLATION_MODES, 'action_delta_v5'}:
        tokenizer.add_tokens([AddedToken('\n', normalized=False, lstrip=False,
                                         rstrip=False, special=False)])
        # Keep this policy flag for compatibility with saved v3 tokenizers.
        tokenizer.action_delta_v3 = True
        instruction_prefix = PREFIX
        if context_mode in ABLATION_MODES:
            instruction_prefix = context_module(context_mode).PREFIX
        elif context_mode == 'action_delta_v3_grid2_type':
            from action_delta_v3_grid2_type_context import PREFIX as instruction_prefix
        elif context_mode == 'action_delta_v4_grid2_final':
            from action_delta_v4_grid2_final_context import PREFIX as instruction_prefix
        tokenizer.source_instruction_prefix = instruction_prefix
        tokenizer.protected_prefix_ids = tokenizer.encode(
            instruction_prefix + '\n\n', add_special_tokens=False, verbose=False)
    tokenizer.truncation_side = 'left'
    return tokenizer


def validate_source_limit(tokenizer, max_source_length):
    if getattr(tokenizer, 'action_delta_v3', False):
        minimum = len(tokenizer.protected_prefix_ids) + 2  # At least one body token and EOS.
        if max_source_length is None or max_source_length < minimum:
            raise ValueError(f'action_delta_v3/v4 max_source_length must be at least {minimum}: '
                             'the complete instruction prefix, separators, one body token, and EOS')


def tokenize_sources(tokenizer, texts, max_source_length, *, padding=False,
                     return_tensors=None, return_attention_mask=True, allow_source_truncation=True):
    if not getattr(tokenizer, 'action_delta_v3', False):
        return tokenizer(
            texts, padding=padding, truncation=allow_source_truncation,
            return_tensors=return_tensors, return_attention_mask=return_attention_mask,
            **({'max_length': max_source_length} if allow_source_truncation else {}))
    if isinstance(texts, str):
        texts = [texts]
    if allow_source_truncation:
        validate_source_limit(tokenizer, max_source_length)
    prefix = tokenizer.protected_prefix_ids
    for text in texts:
        if not text.startswith(getattr(tokenizer, 'source_instruction_prefix', PREFIX) + '\n\n'):
            raise ValueError('action_delta_v3/v4 source must begin with the complete instruction prefix')
    sources = tokenizer(texts, padding=False, truncation=False,
                        return_attention_mask=False, verbose=False)['input_ids']
    for index, ids in enumerate(sources):
        if ids[:len(prefix)] != prefix:
            raise ValueError('action_delta_v3/v4 instruction prefix token boundary differs')
        if allow_source_truncation and len(ids) > max_source_length:
            # The suffix includes EOS. The prefix includes the separating blank line.
            sources[index] = prefix + ids[-(max_source_length - len(prefix)):]
    return tokenizer.pad(dict(input_ids=sources), padding=padding,
                         return_attention_mask=return_attention_mask, return_tensors=return_tensors)


def decode_source(tokenizer, ids):
    """Preserve added newline tokens without inserting display-only spaces."""
    return tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False,
                            spaces_between_special_tokens=False)
