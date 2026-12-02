"""Ascend 310P eager paged attention over FRACTAL_NZ KV storage."""

import msgspec
import torch

from sglang.srt.configs.hybrid_arch import mambaish_config
from sglang.srt.configs.model_config import AttentionArch, is_deepseek_dsa
from sglang.srt.layers.attention.base_attn_backend import AttentionBackend
from sglang.srt.model_executor.forward_mode import ForwardMode


class _ForwardMetadata(msgspec.Struct, frozen=True):
    req_pool_indices: torch.Tensor
    seq_lens: torch.Tensor
    block_table: torch.Tensor
    num_query_tokens: int
    extend_seq_lens_cpu: torch.Tensor | None
    mask: torch.Tensor | None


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
                "The 310P backend supports only non-hybrid causal MHA/GQA models."
            )
        self.req_to_token_pool = model_runner.req_to_token_pool
        self.token_to_kv_pool = model_runner.token_to_kv_pool
        self.device = model_runner.device
        self.page_size = model_runner.page_size
        self.forward_metadata = None

    def init_forward_metadata(self, forward_batch):
        self.forward_metadata = None
        mode = forward_batch.forward_mode
        if mode.is_idle():
            return
        if mode not in (ForwardMode.DECODE, ForwardMode.EXTEND, ForwardMode.MIXED):
            raise NotImplementedError(
                f"310P attention does not support {mode.name} forward metadata."
            )

        batch_size = forward_batch.batch_size
        req_pool_indices = forward_batch.req_pool_indices
        seq_lens_cpu = forward_batch.seq_lens_cpu
        if seq_lens_cpu is None or seq_lens_cpu.device.type != "cpu":
            raise ValueError("310P eager attention requires the CPU seq_lens mirror.")
        if any(
            tensor.shape != (batch_size,)
            for tensor in (req_pool_indices, seq_lens_cpu, forward_batch.seq_lens)
        ):
            raise ValueError("310P metadata must contain one value per real request.")

        context_lens = seq_lens_cpu.tolist()
        max_context_len = max(context_lens)
        seq_lens = forward_batch.seq_lens.to(
            device=self.device, dtype=torch.int32
        ).contiguous()
        block_table = self._build_block_table(
            req_pool_indices=req_pool_indices,
            seq_lens=seq_lens,
            max_context_len=max_context_len,
        )

        num_query_tokens = batch_size
        extend_seq_lens_cpu = None
        mask = None
        if mode in (ForwardMode.EXTEND, ForwardMode.MIXED):
            query_lens = forward_batch.extend_seq_lens_cpu
            if query_lens is None or len(query_lens) != batch_size:
                raise ValueError(
                    "310P extend metadata requires one CPU qLen per request."
                )
            if any(query_len <= 0 for query_len in query_lens):
                raise ValueError("310P eager extend does not accept padded qLens.")
            num_query_tokens = sum(query_lens)
            if num_query_tokens != forward_batch.extend_num_tokens:
                raise ValueError("310P qLens must cover every real query row.")
            # ScheduleBatch appends the running requests with qLen=1 each.
            if mode == ForwardMode.MIXED and query_lens[-1] != 1:
                raise ValueError("310P mixed batches require a one-token decode tail.")
            extend_seq_lens_cpu = torch.tensor(
                query_lens, dtype=torch.int32, device="cpu"
            )
            mask = self._build_splitfuse_mask(
                context_lens=context_lens,
                query_lens=query_lens,
                max_context_len=max_context_len,
            )

        self.forward_metadata = _ForwardMetadata(
            req_pool_indices=req_pool_indices,
            seq_lens=seq_lens,
            block_table=block_table,
            num_query_tokens=num_query_tokens,
            extend_seq_lens_cpu=extend_seq_lens_cpu,
            mask=mask,
        )

    def _build_block_table(self, *, req_pool_indices, seq_lens, max_context_len):
        req_to_token = self.req_to_token_pool.req_to_token
        if max_context_len > req_to_token.shape[1]:
            raise ValueError(
                f"310P context length {max_context_len} exceeds request table width "
                f"{req_to_token.shape[1]}."
            )

        page_slots = req_to_token[req_pool_indices, : max_context_len : self.page_size]
        block_table = page_slots // self.page_size
        page_starts = torch.arange(
            0,
            max_context_len,
            self.page_size,
            device=seq_lens.device,
            dtype=torch.int32,
        )
        # Unused entries can still hold slots from the previous row owner.
        block_table.masked_fill_(page_starts[None, :] >= seq_lens[:, None], 0)
        return block_table.to(dtype=torch.int32).contiguous()

    def _build_splitfuse_mask(self, *, context_lens, query_lens, max_context_len):
        import torch_npu

        context_tiles = (max_context_len + 15) // 16
        padded_context_len = context_tiles * 16
        visible_ends = []
        for context_len, query_len in zip(context_lens, query_lens, strict=True):
            prefix_len = context_len - query_len
            if prefix_len < 0:
                raise ValueError("310P qLen cannot exceed its context length.")
            visible_ends.extend(range(prefix_len, context_len))
        padded_query_len = (len(visible_ends) + 15) // 16 * 16
        num_padding_rows = padded_query_len - len(visible_ends)
        visible_ends.extend([padded_context_len - 1] * num_padding_rows)
        row_ends = torch.tensor(visible_ends, dtype=torch.int32, device="cpu").to(
            self.device
        )
        columns = torch.arange(
            padded_context_len, dtype=torch.int32, device=self.device
        )
        dense_mask = torch.zeros(
            (padded_query_len, padded_context_len),
            dtype=torch.float16,
            device=self.device,
        )
        dense_mask.masked_fill_(columns[None, :] > row_ends[:, None], -torch.inf)
        blocked_mask = (
            dense_mask.reshape(1, padded_query_len, context_tiles, 16)
            .permute(0, 2, 1, 3)
            .contiguous()
        )
        del dense_mask
        return torch_npu.npu_format_cast(blocked_mask, 29)

    def init_forward_metadata_out_graph(self, forward_batch, in_capture=False):
        raise NotImplementedError("310P attention does not support graph metadata.")

    def init_forward_metadata_in_graph(self, forward_batch):
        raise NotImplementedError("310P attention does not support graph metadata.")

    def _forward_paged_attention(
        self, q, k, v, layer, forward_batch, *, save_kv_cache
    ):
        metadata = self.forward_metadata
        if metadata is None:
            raise RuntimeError("310P attention metadata has not been initialized.")
        if not save_kv_cache:
            raise NotImplementedError(
                "310P attention requires an eager KV write before every read."
            )
        if k is None or v is None:
            raise ValueError(
                "310P attention requires new K and V rows for the cache write."
            )

        expected_rows = metadata.num_query_tokens
        slots = forward_batch.out_cache_loc
        row_counts = (q.shape[0], k.shape[0], v.shape[0], slots.numel())
        if any(row_count != expected_rows for row_count in row_counts):
            raise ValueError(
                f"310P Q/K/V/slot rows must equal {expected_rows}, got {row_counts}."
            )

        query = q.reshape(
            expected_rows, layer.tp_q_head_num, layer.qk_head_dim
        ).contiguous()
        key = k.reshape(expected_rows, layer.tp_k_head_num, layer.qk_head_dim)
        value = v.reshape(expected_rows, layer.tp_v_head_num, layer.v_head_dim)
        self.token_to_kv_pool.set_kv_buffer(layer, slots, key, value)

        import torch_npu

        output = torch.empty(
            (expected_rows, layer.tp_q_head_num, layer.v_head_dim),
            dtype=query.dtype,
            device=query.device,
        )
        key_cache, value_cache = self.token_to_kv_pool.get_kv_buffer(layer.layer_id)
        if metadata.extend_seq_lens_cpu is not None:
            torch_npu._npu_paged_attention_splitfuse(
                query=query,
                key_cache=key_cache,
                value_cache=value_cache,
                block_table=metadata.block_table,
                seq_len=metadata.extend_seq_lens_cpu,
                context_lens=metadata.seq_lens,
                mask=metadata.mask,
                num_heads=layer.tp_q_head_num,
                num_kv_heads=layer.tp_k_head_num,
                scale_value=layer.scaling,
                out=output,
            )
        else:
            torch_npu._npu_paged_attention(
                query=query,
                key_cache=key_cache,
                value_cache=value_cache,
                num_heads=layer.tp_q_head_num,
                num_kv_heads=layer.tp_k_head_num,
                scale_value=layer.scaling,
                block_table=metadata.block_table,
                context_lens=metadata.seq_lens,
                out=output,
            )
        return output.flatten(1)

    def forward_decode(
        self, q, k, v, layer, forward_batch, save_kv_cache=True, **kwargs
    ):
        return self._forward_paged_attention(
            q, k, v, layer, forward_batch, save_kv_cache=save_kv_cache
        )

    def forward_extend(
        self, q, k, v, layer, forward_batch, save_kv_cache=True, **kwargs
    ):
        return self._forward_paged_attention(
            q, k, v, layer, forward_batch, save_kv_cache=save_kv_cache
        )

    def forward_mixed(
        self, q, k, v, layer, forward_batch, save_kv_cache=True, **kwargs
    ):
        return self.forward_extend(
            q, k, v, layer, forward_batch, save_kv_cache=save_kv_cache, **kwargs
        )
