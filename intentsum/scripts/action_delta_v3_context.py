"""v2 screen updates with a protected instruction prefix and encoded newlines."""
import hashlib
from copy import deepcopy
from pathlib import Path

from action_delta_v2_context import PREFIX, Settings, configuration as v2_configuration
from action_delta_v2_context import compress_trajectory as render_v2
from action_delta_v3_font import FontSettings, filter_rows
from dataclasses import asdict


VERSION = 'action_delta_v3'
TRUNCATION_POLICY = 'preserve_prefix_keep_tail'


def configuration():
    result = v2_configuration()
    digest = hashlib.sha256(result['implementation_sha256'].encode())
    for name in ('action_delta_v3_context.py', 'action_delta_v3_cache.py', 'action_delta_v3_font.py', 'source_tokenization.py'):
        digest.update(name.encode())
        digest.update((Path(__file__).parent / name).read_bytes())
    result.update(version=VERSION, implementation_sha256=digest.hexdigest(),
                  truncation_policy=TRUNCATION_POLICY, protected_prefix=PREFIX,
                  newline_encoding='added_token', newline_token='\n',
                  newline_embedding_initialization='copy_sentencepiece_space',
                  font_filter=asdict(FontSettings.from_env()), font_filter_unit='whole_row_after_screen_diff')
    return result


def compress_trajectory(observations, actions, token_count, settings=None, font_settings=None, token_budget=None):
    settings = settings or Settings.from_env()
    result = render_v2(observations, actions, token_count, settings)
    result['version'] = VERSION
    # Cache remains untruncated. Font selection precedes source token truncation.
    candidate = filter_rows(deepcopy(result), observations, token_count, settings,
                            font_settings or FontSettings.from_env(), token_budget)
    if candidate['stats']['font_filtered_lines'] and candidate['stats']['input_tokens'] >= result['stats']['input_tokens']:
        # Omission markers can cost more tokens than an isolated tiny word.
        # Do not delete information when there is no net compression benefit.
        for row in candidate['font_filter']['rows']:
            if row['decision'] == 'drop':
                row.update(decision='keep', reason='no_net_token_saving')
        result['font_filter'] = dict(candidate['font_filter'], reverted_no_token_saving=True)
        result['stats'].update(input_tokens_before_font_filter=result['stats']['input_tokens'],
                               font_filtered_lines=0, font_filter_enabled=candidate['stats']['font_filter_enabled'],
                               font_filter_token_budget=token_budget)
        return result
    return candidate
