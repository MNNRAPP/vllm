# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

# yapf: disable
# ruff: noqa: E501
# Adapted from
# https://huggingface.co/nvidia/Llama-3.1-Nemotron-Nano-VL-8B-V1/blob/main/configuration.py
# --------------------------------------------------------
# Adapted from https://huggingface.co/OpenGVLab/InternVL2-Llama3-76B under MIT License
#     LICENSE is in incl_licenses directory.
# --------------------------------------------------------

from contextvars import ContextVar

from transformers import LlamaConfig
from transformers.configuration_utils import PretrainedConfig
from transformers.dynamic_module_utils import get_class_from_dynamic_module

# Set only by `from_pretrained` from the caller's argument. It is deliberately
# not an `__init__` parameter, because `__init__` also receives every key of
# the (untrusted) config.json.
_TRUST_REMOTE_CODE: ContextVar[bool] = ContextVar(
    "nemotron_vl_trust_remote_code", default=False)


class Nemotron_Nano_VL_Config(PretrainedConfig):
    model_type = 'Llama_Nemotron_Nano_VL'
    is_composition = True

    @classmethod
    def from_pretrained(cls, *args, trust_remote_code: bool = False, **kwargs):
        token = _TRUST_REMOTE_CODE.set(trust_remote_code is True)
        try:
            return super().from_pretrained(*args, **kwargs)
        finally:
            _TRUST_REMOTE_CODE.reset(token)

    def __init__(
        self,
        vision_config=None,
        llm_config=None,
        force_image_size=None,
        downsample_ratio=0.5,
        template=None,
        ps_version='v1',
        image_tag_type="internvl",
        projector_hidden_size=4096,
        vit_hidden_size=1280,
        **kwargs
    ):
        super().__init__(**kwargs)

        if vision_config is not None:
            assert "auto_map" in vision_config and "AutoConfig" in vision_config["auto_map"]
            if not _TRUST_REMOTE_CODE.get():
                raise ValueError(
                    "The vision config of this model must be loaded from "
                    f"custom code ({vision_config['auto_map']['AutoConfig']!r}). "
                    "Only enable this for repositories you trust, by setting "
                    "`trust_remote_code=True` (`--trust-remote-code`).")
            vision_auto_config = get_class_from_dynamic_module(*vision_config["auto_map"]["AutoConfig"].split("--")[::-1])
            self.vision_config = vision_auto_config(**vision_config)
        else:
            self.vision_config = PretrainedConfig()

        if llm_config is None:
            self.text_config = LlamaConfig()
        else:
            self.text_config = LlamaConfig(**llm_config)

        # Assign configuration values
        self.force_image_size = force_image_size
        self.downsample_ratio = downsample_ratio
        self.template = template  # TODO move out of here and into the tokenizer
        self.ps_version = ps_version  # Pixel shuffle version
        self.image_tag_type = image_tag_type # TODO: into the tokenizer too?
        self.projector_hidden_size = projector_hidden_size
        self.vit_hidden_size = vit_hidden_size
