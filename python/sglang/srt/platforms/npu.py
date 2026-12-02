"""NPU device operations for the SRT platform layer."""

from typing import Optional

import torch

from sglang.srt.platforms.device_mixin import (
    DeviceCapability,
    DeviceMixin,
    PlatformEnum,
)
from sglang.srt.platforms.interface import PlatformCapabilities, SRTPlatform


class NPUDeviceMixin(DeviceMixin):
    """NPU implementation of the shared device operations."""

    _enum: PlatformEnum = PlatformEnum.NPU
    device_name: str = "npu"
    device_type: str = "npu"

    def get_device_total_memory(self, device_id: int = 0) -> int:
        return int(torch.npu.get_device_properties(device_id).total_memory)

    def get_current_memory_usage(
        self, device: Optional["torch.device"] = None
    ) -> float:
        return float(torch.npu.max_memory_allocated(device))

    def get_device(self, local_rank: int) -> "torch.device":
        return torch.device("npu", local_rank)

    def set_device(self, device: "torch.device") -> None:
        torch.npu.set_device(device)

    def get_device_name(self, device_id: int = 0) -> str:
        return str(torch.npu.get_device_name(device_id))

    def get_device_uuid(self, device_id: int = 0) -> str:
        return str(torch.npu.get_device_properties(device_id).uuid)

    def get_device_capability(self, device_id: int = 0) -> DeviceCapability:
        # The return value of torch_npu.npu.get_device_capability() is configured
        # via the environment variable TORCH_NPU_DEVICE_CAPABILITY, which is only
        # used for compatibility with native PyTorch and does not represent the
        # actual capabilities of the NPU hardware
        return DeviceCapability(0, 0)

    def empty_cache(self) -> None:
        torch.npu.empty_cache()

    def synchronize(self) -> None:
        torch.npu.synchronize()

    def get_available_memory(self, device_id: int = 0) -> tuple[int, int]:
        return torch.npu.mem_get_info(device_id)

    def is_pin_memory_available(self, device=None) -> bool:
        if device is not None and str(device) == "cpu":
            return False
        return True

    @classmethod
    def seed_everything(cls, seed: int | None = None) -> None:
        if seed is not None:
            super().seed_everything(seed)
            if hasattr(torch, "npu"):
                torch.npu.manual_seed_all(seed)


class NPUSRTPlatform(NPUDeviceMixin, SRTPlatform):
    """Default in-tree NPU SRT platform."""

    capabilities = PlatformCapabilities(
        supports_triton=True,
        graph_capture=True,
    )

    def get_default_attention_backend(self) -> str:
        return "ascend"

    def get_dispatch_key_name(self) -> str:
        return "npu"

    def on_destroy_model_parallel(self) -> None:
        from sglang.srt.hardware_backend.npu.moe.mega_moe import (
            destroy_mega_moe_buffers,
        )

        destroy_mega_moe_buffers()


class NPU310PSRTPlatform(NPUSRTPlatform):
    """NPU platform defaults for the 310P FRACTAL_NZ pool path."""

    capabilities = PlatformCapabilities(
        supports_triton=False,
        graph_capture=False,
    )

    def get_default_attention_backend(self) -> str:
        return "npu_310p"

    def get_kv_pool_cls(self, *, kind):
        if kind != "mha":
            return None
        from sglang.srt.hardware_backend.npu.memory_pool_310p import (
            NPU310PTokenToKVPool,
        )

        return NPU310PTokenToKVPool

    def apply_server_args_defaults(self, server_args) -> None:
        from sglang.srt.arg_groups.model_override_base import resolving_view
        from sglang.srt.model_executor.cuda_graph_config import (
            Backend,
            Phase,
            default_cuda_graph_config,
            with_phase,
        )

        cfg = resolving_view(server_args)
        unsupported = (
            ("--disaggregation-mode", cfg.disaggregation_mode != "null"),
            ("--enable-hierarchical-cache", cfg.enable_hierarchical_cache),
            ("--enable-lmcache", cfg.enable_lmcache),
            ("--enable-flexkv", cfg.enable_flexkv),
            (
                "--disaggregation-decode-enable-offload-kvcache",
                cfg.disaggregation_decode_enable_offload_kvcache,
            ),
            (
                "--disaggregation-decode-enable-radix-cache",
                cfg.disaggregation_decode_enable_radix_cache,
            ),
            (
                "--disaggregation-decode-retraction-backup",
                cfg.disaggregation_decode_retraction_backup is not None,
            ),
            ("--enable-pd-role-switch", cfg.enable_pd_role_switch),
            ("--speculative-algorithm", cfg.speculative_algorithm is not None),
            (
                "--speculative-draft-model",
                cfg.speculative_draft_model_path is not None,
            ),
            ("--enable-unified-memory", cfg.enable_unified_memory),
            ("--enable-page-major-kv-layout", cfg.enable_page_major_kv_layout),
            ("--enable-kv-cache-sharding", cfg.enable_kv_cache_sharding),
            ("--enable-dsa-cache-layer-split", cfg.enable_dsa_cache_layer_split),
            ("--enable-hisparse", cfg.enable_hisparse),
            ("--prefill-only-disable-kv-cache", cfg.prefill_only_disable_kv_cache),
            ("--tensor-parallel-size", cfg.tp_size != 1),
            ("--pipeline-parallel-size", cfg.pp_size != 1),
            ("--data-parallel-size", cfg.dp_size != 1),
            ("--attention-data-parallel-size", cfg.attn_dp_size != 1),
            ("--attention-context-parallel-size", cfg.attn_cp_size != 1),
            ("--decode-context-parallel-size", cfg.dcp_size != 1),
            ("--prefill-context-parallel", cfg.enable_prefill_cp),
            (
                "--enable-unified-cache-external-linker",
                getattr(cfg, "enable_unified_cache_external_linker", False),
            ),
            (
                "--enable-linker-mla-dedup",
                getattr(cfg, "enable_linker_mla_dedup", False),
            ),
            (
                "--hicache-storage-backend",
                getattr(cfg, "hicache_storage_backend", None) is not None,
            ),
            (
                "--unified-cache-external-linker-config",
                getattr(cfg, "unified_cache_external_linker_config", None)
                is not None,
            ),
        )
        for name, enabled in unsupported:
            if enabled:
                raise ValueError(f"310P KV pool does not support {name}.")

        locked = getattr(server_args, "_cuda_graph_config_locked", set())
        for name, enabled in (
            ("--cuda-graph-backend-decode", cfg.cuda_graph_backend_decode),
            ("--cuda-graph-backend-prefill", cfg.cuda_graph_backend_prefill),
        ):
            if enabled not in (None, Backend.DISABLED):
                raise ValueError(f"310P KV pool does not support {name}.")

        graph_config = cfg.cuda_graph_config
        if isinstance(graph_config, dict):
            for phase, phase_config in graph_config.items():
                backend = phase_config.get("backend")
                if backend not in (None, Backend.DISABLED, "disabled"):
                    raise ValueError(
                        f"310P KV pool does not support CUDA graph capture; "
                        f"{phase} backend is {backend!r}."
                    )
        elif graph_config is not None:
            for phase in Phase.ALL:
                if (phase, "backend") not in locked:
                    continue
                backend = getattr(graph_config, phase).backend
                if backend != Backend.DISABLED:
                    raise ValueError(
                        f"310P KV pool does not support CUDA graph capture; "
                        f"{phase} backend is {backend!r}."
                    )

        if cfg.page_size is not None and cfg.page_size not in (64, 128):
            raise ValueError(
                f"310P KV pool requires page_size 64 or 128, got {cfg.page_size}."
            )

        if graph_config is None or isinstance(graph_config, dict):
            graph_config = default_cuda_graph_config()
        graph_config = with_phase(
            graph_config, Phase.DECODE, backend=Backend.DISABLED
        )
        graph_config = with_phase(
            graph_config, Phase.PREFILL, backend=Backend.DISABLED
        )

        server_args.attention_backend = "npu_310p"
        server_args.prefill_attention_backend = "npu_310p"
        server_args.decode_attention_backend = "npu_310p"
        server_args.page_size = cfg.page_size or 128
        server_args.disable_cuda_graph = True
        server_args.cuda_graph_config = graph_config
