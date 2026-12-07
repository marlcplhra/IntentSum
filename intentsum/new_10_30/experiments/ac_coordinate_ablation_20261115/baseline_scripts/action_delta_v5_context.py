"""v4 clean observations with reproducible, train-only OCR augmentation."""
import hashlib
from dataclasses import asdict
from pathlib import Path

from action_delta_v4_context import configuration as v4_configuration

VERSION = 'action_delta_v5'


def configuration():
    from ocr_augmentation_v5 import Settings
    result = v4_configuration()
    digest = hashlib.sha256(result['implementation_sha256'].encode())
    for name in ('action_delta_v5_context.py', 'action_delta_v5_cache.py',
                 'ocr_augmentation_v5.py', 'ocr_v5_monitor.py', 'source_tokenization.py',
                 't5_training.py', 'distributed_training.py', 'train_text_t5_only_ocr.py'):
        digest.update(name.encode())
        digest.update((Path(__file__).parent / name).read_bytes())
    result.update(version=VERSION, revision='train_only_additive_ocr_epoch_quota_v3',
                  clean_context='action_delta_v4_nearby_first_no_final_screen_no_font',
                  augmentation=asdict(Settings.from_env()),
                  augmentation_stage='after_clean_grounding_and_page_deltas; training_only',
                  implementation_sha256=digest.hexdigest())
    return result
