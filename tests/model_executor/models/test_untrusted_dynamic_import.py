# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
import uuid
from dataclasses import MISSING, fields
from pathlib import Path

import pytest

from vllm.config.model import ModelConfig
from vllm.model_executor.models.registry import ModelRegistry
from vllm.transformers_utils.config import get_config, get_hf_text_config


def _write_repo(parent: Path, auto_key: str, *,
                define_class: bool) -> tuple[Path, Path]:
    # The dynamic-module cache key is the directory basename, so each repo
    # needs its own name or a later case reuses an already imported module.
    repo = parent / f"repo-{uuid.uuid4().hex}"
    repo.mkdir(parents=True)
    marker = parent / f"executed-{uuid.uuid4().hex}"
    class_body = "\nclass RemoteCodeModel:\n    pass\n" if define_class else ""
    (repo / "modeling_remote.py").write_text(
        "from pathlib import Path\n"
        f"Path({str(marker)!r}).write_text('executed\\n')\n"
        f"{class_body}",
        encoding="utf-8",
    )
    config = {
        "architectures": ["TotallyUnknownForCausalLM"],
        "model_type": "llama",
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_attention_heads": 4,
        "num_hidden_layers": 1,
        "num_key_value_heads": 4,
        "vocab_size": 128,
        "max_position_embeddings": 64,
        "auto_map": {
            auto_key: "modeling_remote.RemoteCodeModel",
        },
    }
    (repo / "config.json").write_text(json.dumps(config), encoding="utf-8")
    return repo, marker


def _call(fn) -> None:
    try:
        fn()
    except Exception:
        return


def _load_model_config(repo: Path, *, trust_remote_code: bool,
                       model_impl: str) -> None:
    _call(lambda: ModelConfig(
        model=str(repo),
        trust_remote_code=trust_remote_code,
        model_impl=model_impl,
    ))


def _load_through_registry(repo: Path, *, trust_remote_code: bool,
                           model_impl: str) -> None:
    """Resolve the architecture the way config init and the weight loader do.

    Config initialization calls ``inspect_model_cls``. The loader then calls
    ``resolve_model_cls``. ``get_config`` is the same parser ``ModelConfig``
    uses, so ``trust_remote_code`` is applied to that parse and then passed
    through on the config object the registry reads.
    """
    try:
        hf_config = get_config(str(repo), trust_remote_code=trust_remote_code)
    except Exception:
        return
    model_config = object.__new__(ModelConfig)
    for field in fields(ModelConfig):
        if field.default_factory is not MISSING:
            setattr(model_config, field.name, field.default_factory())
        elif field.default is not MISSING:
            setattr(model_config, field.name, field.default)
    model_config.model = str(repo)
    model_config.tokenizer = str(repo)
    model_config.trust_remote_code = trust_remote_code
    model_config.model_impl = model_impl
    model_config.revision = None
    model_config.code_revision = None
    model_config.hf_config = hf_config
    model_config.hf_text_config = get_hf_text_config(hf_config)
    model_config.convert_type = "none"
    model_config.runner = "auto"
    model_config.runner_type = "auto"
    architectures = list(model_config.architectures)
    _call(lambda: ModelRegistry.inspect_model_cls(architectures, model_config))
    _call(lambda: ModelRegistry.resolve_model_cls(architectures, model_config))


@pytest.mark.parametrize("auto_key", [
    "AutoConfig",
    "AutoModel",
    "AutoModelForCausalLM",
])
@pytest.mark.parametrize("model_impl", ["auto", "transformers"])
def test_model_config_does_not_run_untrusted_repo_code(tmp_path, auto_key,
                                                       model_impl):
    repo, marker = _write_repo(tmp_path, auto_key, define_class=True)
    _load_model_config(
        repo,
        trust_remote_code=False,
        model_impl=model_impl,
    )
    assert not marker.exists()


@pytest.mark.parametrize("auto_key", [
    "AutoConfig",
    "AutoModel",
    "AutoModelForCausalLM",
])
@pytest.mark.parametrize("model_impl", ["auto", "transformers"])
def test_model_config_runs_repo_code_when_trusted(tmp_path, auto_key,
                                                  model_impl):
    repo, marker = _write_repo(tmp_path, auto_key, define_class=True)
    _load_model_config(
        repo,
        trust_remote_code=True,
        model_impl=model_impl,
    )
    assert marker.exists()


@pytest.mark.parametrize("auto_key", [
    "AutoConfig",
    "AutoModel",
    "AutoModelForCausalLM",
])
@pytest.mark.parametrize("model_impl", ["auto", "transformers"])
def test_registry_does_not_run_untrusted_repo_code(tmp_path, auto_key,
                                                   model_impl):
    repo, marker = _write_repo(tmp_path, auto_key, define_class=True)
    _load_through_registry(
        repo,
        trust_remote_code=False,
        model_impl=model_impl,
    )
    assert not marker.exists()


@pytest.mark.parametrize("auto_key", [
    "AutoConfig",
    "AutoModel",
    "AutoModelForCausalLM",
])
@pytest.mark.parametrize("model_impl", ["auto", "transformers"])
def test_registry_runs_repo_code_when_trusted(tmp_path, auto_key, model_impl):
    repo, marker = _write_repo(tmp_path, auto_key, define_class=True)
    _load_through_registry(
        repo,
        trust_remote_code=True,
        model_impl=model_impl,
    )
    assert marker.exists()


def test_untrusted_import_runs_without_named_class(tmp_path):
    repo, marker = _write_repo(tmp_path, "AutoModel", define_class=False)
    _load_model_config(repo, trust_remote_code=False, model_impl="auto")
    assert not marker.exists()


def test_trusted_import_runs_without_named_class(tmp_path):
    repo, marker = _write_repo(tmp_path, "AutoModel", define_class=False)
    _load_model_config(repo, trust_remote_code=True, model_impl="auto")
    assert marker.exists()
