"""Ascend 310P FRACTAL_NZ KV storage and writes."""

import torch

from sglang.srt.environ import envs
from sglang.srt.hardware_backend.npu.kv_pool_310p_utils import pool_geometry
from sglang.srt.mem_cache.memory_pool import (
    GPU_MEMORY_TYPE_KV_CACHE,
    MHATokenToKVPool,
    unwrap_write_loc,
)


class NPU310PTokenToKVPool(MHATokenToKVPool):
    """MHA pool backed by one FRACTAL_NZ K and V tensor per layer."""

    def __init__(
        self,
        size: int,
        page_size: int,
        dtype: torch.dtype,
        head_num: int,
        head_dim: int,
        layer_num: int,
        device: str,
        enable_memory_saver: bool,
        v_head_dim: int | None = None,
        swa_head_num: int | None = None,
        swa_head_dim: int | None = None,
        swa_v_head_dim: int | None = None,
        start_layer: int | None = None,
        end_layer: int | None = None,
        enable_alt_stream: bool = True,
        enable_kv_cache_copy: bool = False,
        kv_cache_layout: str | None = None,
        quant_method=None,
        post_capture_active: bool = False,
        allocation_label: str | None = None,
    ):
        num_blocks, folded_head_width = pool_geometry(
            size, page_size, head_num, head_dim
        )
        if dtype != torch.float16:
            raise ValueError(f"310P KV cache requires float16, got {dtype}.")
        if (v_head_dim if v_head_dim is not None else head_dim) != head_dim:
            raise ValueError("310P KV cache requires equal K and V head dimensions.")
        if any(
            value is not None
            for value in (swa_head_num, swa_head_dim, swa_v_head_dim)
        ):
            raise ValueError("310P KV cache does not support SWA pool geometry.")
        if enable_kv_cache_copy:
            raise ValueError("310P KV cache does not support KV copy/move.")
        if post_capture_active:
            raise ValueError("310P KV cache does not support post-capture backing.")
        if quant_method is not None:
            raise ValueError("310P KV cache supports unquantized FP16 only.")
        if kv_cache_layout not in (None, "npu_310p_nz"):
            raise ValueError(
                f"310P KV cache requires npu_310p_nz layout, got {kv_cache_layout!r}."
            )
        if envs.SGLANG_USE_HND_KVCACHE.get():
            raise ValueError("310P KV cache does not support HND KV layout.")

        self.num_blocks = num_blocks
        self.folded_head_width = folded_head_width
        super().__init__(
            size=size,
            page_size=page_size,
            dtype=dtype,
            head_num=head_num,
            head_dim=head_dim,
            layer_num=layer_num,
            device=device,
            enable_memory_saver=enable_memory_saver,
            v_head_dim=v_head_dim,
            swa_head_num=swa_head_num,
            swa_head_dim=swa_head_dim,
            swa_v_head_dim=swa_v_head_dim,
            start_layer=start_layer,
            end_layer=end_layer,
            enable_alt_stream=enable_alt_stream,
            enable_kv_cache_copy=enable_kv_cache_copy,
            kv_cache_layout="npu_310p_nz",
            quant_method=quant_method,
            post_capture_active=post_capture_active,
            allocation_label=allocation_label,
        )

    def _create_buffers(self):
        import torch_npu

        shape = (
            self.num_blocks,
            self.folded_head_width,
            self.page_size,
            16,
        )
        with self.memory_saver_adapter.region(GPU_MEMORY_TYPE_KV_CACHE):
            self.k_buffer = [
                torch_npu.empty_with_format(
                    size=shape,
                    dtype=torch.float16,
                    device=self.device,
                    acl_format=29,
                )
                for _ in range(self.layer_num)
            ]
            self.v_buffer = [
                torch_npu.empty_with_format(
                    size=shape,
                    dtype=torch.float16,
                    device=self.device,
                    acl_format=29,
                )
                for _ in range(self.layer_num)
            ]

        self.store_dtype = torch.float16
        self.k_scale_buffer = None
        self.v_scale_buffer = None
        self.native_k_scale_buffer = None
        self.native_v_scale_buffer = None
        self.dq_k_buffer = None
        self.dq_v_buffer = None
        self._kv_buffer_descs = self._build_kv_buffer_descs()
        self._init_data_ptrs_and_strides()

    def _kv_tokens_per_row(self) -> int:
        """The leading dimension is physical pages, not token slots."""
        return self.page_size

    def set_kv_buffer(
        self,
        layer,
        loc_info,
        cache_k: torch.Tensor,
        cache_v: torch.Tensor,
        k_scale=None,
        v_scale=None,
        layer_id_override: int | None = None,
        dcp_kv_mask: torch.Tensor | None = None,
    ):
        import torch_npu

        if k_scale is not None or v_scale is not None or dcp_kv_mask is not None:
            raise NotImplementedError(
                "310P KV writes do not support scaling or DCP masking."
            )
        if cache_k.dtype != torch.float16 or cache_v.dtype != torch.float16:
            raise ValueError("310P KV writes require float16 K and V tensors.")
        if cache_k.ndim != 3 or cache_v.ndim != 3:
            raise ValueError(
                "310P KV writes require K and V with shape [tokens, heads, dim]."
            )
        if cache_k.shape != cache_v.shape:
            raise ValueError(
                f"310P KV writes require matching K/V shapes, got "
                f"{tuple(cache_k.shape)} and {tuple(cache_v.shape)}."
            )
        if cache_k.shape[1:] != (self.head_num, self.head_dim):
            raise ValueError(
                f"310P KV writes require trailing shape "
                f"({self.head_num}, {self.head_dim}), got "
                f"{tuple(cache_k.shape[1:])}."
            )

        loc, _, _ = unwrap_write_loc(loc_info)
        if loc.dtype not in (torch.int32, torch.int64):
            raise TypeError(f"310P KV slot indices must be int32/int64, got {loc.dtype}.")
        if loc.numel() != cache_k.shape[0]:
            raise ValueError(
                f"310P KV slot count {loc.numel()} does not match token rows "
                f"{cache_k.shape[0]}."
            )
        if loc.numel():
            min_slot = int(loc.min().item())
            max_slot = int(loc.max().item())
            physical_slot_count = self.num_blocks * self.page_size
            if min_slot < 0 or max_slot >= physical_slot_count:
                raise ValueError(
                    f"310P KV slots must be in [0, {physical_slot_count}), got "
                    f"[{min_slot}, {max_slot}]."
                )
            if max_slot > 2**31 - 1:
                raise ValueError(
                    f"310P KV slot {max_slot} exceeds the int32 upper bound."
                )

        if layer_id_override is None:
            if layer is None:
                raise ValueError("310P KV writes require a layer or layer_id_override.")
            layer_id = layer.layer_id
        else:
            layer_id = layer_id_override
        local_layer = layer_id - self.start_layer
        key_cache = self.k_buffer[local_layer]
        value_cache = self.v_buffer[local_layer]
        slots = loc.to(device=cache_k.device, dtype=torch.int32).contiguous()

        torch_npu._npu_reshape_and_cache(
            key=cache_k.contiguous(),
            value=cache_v.contiguous(),
            key_cache=key_cache,
            value_cache=value_cache,
            slot_indices=slots,
        )

    def get_device_pool_infos(self):
        raise NotImplementedError("310P NZ KV buffers do not support HiCache.")

    def get_hicache_transfer_buffers(self):
        raise NotImplementedError("310P NZ KV buffers do not support HiCache.")

    def get_contiguous_buf_infos(self):
        raise NotImplementedError("310P NZ KV buffers do not support PD transfer.")

    def get_cpu_copy(self, indices, mamba_indices=None, req_pool_index=None):
        raise NotImplementedError("310P NZ KV buffers do not support KV offload.")

    def load_cpu_copy(
        self, kv_cache_cpu, indices, mamba_indices=None, req_pool_index=None
    ):
        raise NotImplementedError("310P NZ KV buffers do not support KV restore.")

    def move_kv_cache(self, tgt_loc: torch.Tensor, src_loc: torch.Tensor):
        raise NotImplementedError("310P NZ KV buffers do not support KV move.")
