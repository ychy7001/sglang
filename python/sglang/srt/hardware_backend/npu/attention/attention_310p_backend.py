"""P2a backend registration target; P2b owns the 310P attention operators."""

from sglang.srt.configs.hybrid_arch import mambaish_config
from sglang.srt.configs.model_config import AttentionArch, is_deepseek_dsa
from sglang.srt.layers.attention.base_attn_backend import AttentionBackend


class NPU310PAttentionBackend(AttentionBackend):
    def __init__(self, model_runner):
        model_config = model_runner.model_config
        if (
            model_config.attention_arch != AttentionArch.MHA
            or model_runner.is_hybrid_swa
            or is_deepseek_dsa(model_config.hf_config)
            or mambaish_config(model_config) is not None
        ):
            raise ValueError(
                "The P2a 310P backend supports only non-hybrid causal MHA/GQA models."
            )
        self.model_runner = model_runner

    @staticmethod
    def _not_implemented(operation: str):
        raise NotImplementedError(
            f"310P {operation} is deferred to P2b; P2a only provides KV storage."
        )

    def init_forward_metadata(self, forward_batch):
        self._not_implemented("forward metadata")

    def init_forward_metadata_out_graph(self, forward_batch, in_capture=False):
        self._not_implemented("forward metadata")

    def init_forward_metadata_in_graph(self, forward_batch):
        self._not_implemented("forward metadata")

    def forward(self, *args, **kwargs):
        self._not_implemented("attention forward")

    def forward_decode(self, *args, **kwargs):
        self._not_implemented("decode attention")

    def forward_extend(self, *args, **kwargs):
        self._not_implemented("extend attention")

    def forward_mixed(self, *args, **kwargs):
        self._not_implemented("mixed attention")
