"""Merge a platform line's overrides (config.yaml) onto perception/config.yaml.

Deep merge of mappings; anything else in the override replaces the default.
Run at image build time by perception/Dockerfile.driveos and Dockerfile.jp71.
"""

import sys
from pathlib import Path

import yaml


def merge(defaults, overrides):
    result = dict(defaults)
    for key, value in overrides.items():
        if isinstance(result.get(key), dict) and isinstance(value, dict):
            result[key] = merge(result[key], value)
        else:
            result[key] = value
    return result


if __name__ == "__main__":
    base, overrides, output = map(Path, sys.argv[1:])
    config = merge(yaml.safe_load(base.read_text()), yaml.safe_load(overrides.read_text()))
    output.write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False))
