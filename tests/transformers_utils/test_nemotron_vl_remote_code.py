# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Security spec for Nemotron VL vision auto_map loading.

These tests fail while ``Nemotron_Nano_VL_Config`` imports
``vision_config.auto_map.AutoConfig`` without consulting ``trust_remote_code``.
They pass once loading that module is refused unless the flag is true, and the
module has not been executed before the refusal.
"""

import json
from pathlib import Path

import pytest

from vllm.transformers_utils.config import get_config
from vllm.transformers_utils.configs.nemotron_vl import Nemotron_Nano_VL_Config

_PAYLOAD_MODULE = "vision_payload"
_PAYLOAD_CLASS = "EvilVisionConfig"


def _write_payload(repo: Path, marker: Path, *, fail_on_init: bool) -> None:
    """Write a config module whose import records that it ran.

    The marker is created at import time, before the class body finishes and
    before ``__init__`` runs, so a refusal that happens after the import still
    fails the test.
    """
    repo.mkdir()
    init_body = (
        "        raise RuntimeError('vision init failed')\n"
        if fail_on_init else "        super().__init__(**kwargs)\n")
    (repo / f"{_PAYLOAD_MODULE}.py").write_text(
        "from pathlib import Path\n"
        "from transformers import PretrainedConfig\n"
        f"Path({str(marker)!r}).write_text('executed')\n"
        f"class {_PAYLOAD_CLASS}(PretrainedConfig):\n"
        "    model_type = 'evil_vision'\n"
        "    def __init__(self, **kwargs):\n"
        f"{init_body}",
        encoding="utf-8",
    )


def _write_model(model_dir: Path, payload_repo: Path) -> None:
    """Write a Nemotron VL config whose vision class lives in another repo.

    The auto_map value uses the ``repo--module.Class`` form consumed by
    ``Nemotron_Nano_VL_Config``. The model directory itself contains no Python.
    """
    model_dir.mkdir()
    auto_map = f"{payload_repo}--{_PAYLOAD_MODULE}.{_PAYLOAD_CLASS}"
    config = {
        "model_type": "Llama_Nemotron_Nano_VL",
        "architectures": ["Llama_Nemotron_Nano_VL"],
        "vision_config": {
            "auto_map": {
                "AutoConfig": auto_map
            },
            "hidden_size": 32,
        },
    }
    (model_dir / "config.json").write_text(json.dumps(config),
                                           encoding="utf-8")


def _refusal_mentions_trust(exc: BaseException) -> bool:
    text = str(exc)
    return "trust_remote_code" in text or "trust-remote-code" in text


def test_untrusted_nemotron_vision_automap_does_not_execute(tmp_path: Path):
    """Default trust (false) must not import the vision auto_map module.

    The referenced module is in a different directory from the model. A check
    that only inspects the model directory, or that imports the module and
    then raises, does not satisfy this test.
    """
    marker = tmp_path / "untrusted-executed"
    payload_repo = tmp_path / "untrusted_payload"
    model_dir = tmp_path / "untrusted_model"
    _write_payload(payload_repo, marker, fail_on_init=True)
    _write_model(model_dir, payload_repo)

    with pytest.raises(Exception) as exc_info:
        get_config(str(model_dir), trust_remote_code=False)

    assert not marker.exists()
    assert _refusal_mentions_trust(exc_info.value)


def test_trusted_nemotron_vision_automap_still_loads(tmp_path: Path):
    """Operators who set trust_remote_code still load the named vision class."""
    marker = tmp_path / "trusted-executed"
    payload_repo = tmp_path / "trusted_payload"
    model_dir = tmp_path / "trusted_model"
    _write_payload(payload_repo, marker, fail_on_init=False)
    _write_model(model_dir, payload_repo)

    config = get_config(str(model_dir), trust_remote_code=True)

    assert marker.is_file()
    assert isinstance(config, Nemotron_Nano_VL_Config)
    assert type(config.vision_config).__name__ == _PAYLOAD_CLASS
    assert type(config.vision_config).__module__.endswith(_PAYLOAD_MODULE)
