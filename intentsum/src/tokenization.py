"""One source encoding policy shared by training, validation, and generation."""
from context_modes import context_module
from transformers import AddedToken

from page_diff import PREFIX


def configure_tokenizer(tokenizer, context_mode='intentsum'):
    tokenizer.add_tokens([AddedToken('\n', normalized=False, lstrip=False,
                                     rstrip=False, special=False)])
    tokenizer.source_instruction_prefix = context_module(context_mode).PREFIX
    tokenizer.protected_prefix_ids = tokenizer.encode(
        tokenizer.source_instruction_prefix + '\n\n', add_special_tokens=False, verbose=False)
    tokenizer.truncation_side = 'left'
    return tokenizer


def validate_source_limit(tokenizer, max_source_length):
    minimum = len(tokenizer.protected_prefix_ids) + 2
    if max_source_length is None or max_source_length < minimum:
        raise ValueError(f'max_source_length must be at least {minimum}: '
                         'the complete instruction, one body token, and EOS')


def tokenize_sources(tokenizer, texts, max_source_length, *, padding=False,
                     return_tensors=None, return_attention_mask=True, allow_source_truncation=True):
    if isinstance(texts, str):
        texts = [texts]
    if allow_source_truncation:
        validate_source_limit(tokenizer, max_source_length)
    prefix = tokenizer.protected_prefix_ids
    for text in texts:
        if not text.startswith(getattr(tokenizer, 'source_instruction_prefix', PREFIX) + '\n\n'):
            raise ValueError('IntentSum source must begin with the complete instruction prefix')
    sources = tokenizer(texts, padding=False, truncation=False,
                        return_attention_mask=False, verbose=False)['input_ids']
    for index, ids in enumerate(sources):
        if ids[:len(prefix)] != prefix:
            raise ValueError('IntentSum instruction prefix token boundary differs')
        if allow_source_truncation and len(ids) > max_source_length:
            # The suffix includes EOS. The prefix includes the separating blank line.
            sources[index] = prefix + ids[-(max_source_length - len(prefix)):]
    return tokenizer.pad(dict(input_ids=sources), padding=padding,
                         return_attention_mask=return_attention_mask, return_tensors=return_tensors)


def decode_source(tokenizer, ids):
    """Preserve added newline tokens without inserting display-only spaces."""
    return tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False,
                            spaces_between_special_tokens=False)
