"""CPU-only checks for the Ascend 310P KV pool setup."""

import json
import sys
import tempfile
import types
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import Mock, patch

import torch

from sglang.srt import platforms
from sglang.srt.arg_groups import platform_hook
from sglang.srt.arg_groups.choices import ATTENTION_BACKEND_CHOICES
from sglang.srt.arg_groups.model_override_base import model_config_of
from sglang.srt.arg_groups.overrides import resolution_result
from sglang.srt.configs.model_config import AttentionArch
from sglang.srt.hardware_backend.npu.attention.attention_310p_backend import (
    NPU310PAttentionBackend,
)
from sglang.srt.hardware_backend.npu.kv_pool_310p_utils import pool_geometry
from sglang.srt.hardware_backend.npu.memory_pool_310p import NPU310PTokenToKVPool
from sglang.srt.layers.attention.attention_registry import ATTENTION_BACKENDS
from sglang.srt.mem_cache.memory_pool import KVWriteLoc
from sglang.srt.model_executor.cuda_graph_config import Backend
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.platforms import _resolve_platform
from sglang.srt.platforms.npu import NPU310PSRTPlatform, NPUSRTPlatform
from sglang.srt.runtime_context import create_context, use_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestNPU310PServerArgs(CustomTestCase):
    def setUp(self):
        self.platform = NPU310PSRTPlatform()
        self.model_path = self.enterContext(tempfile.TemporaryDirectory())
        (Path(self.model_path) / "config.json").write_text(
            json.dumps(
                {
                    "architectures": ["Qwen3ForCausalLM"],
                    "model_type": "qwen3",
                    "hidden_size": 128,
                    "intermediate_size": 256,
                    "num_attention_heads": 2,
                    "num_key_value_heads": 2,
                    "num_hidden_layers": 2,
                    "head_dim": 64,
                    "vocab_size": 128,
                    "max_position_embeddings": 2048,
                }
            ),
            encoding="utf-8",
        )

    def resolve(self, **overrides):
        args = ServerArgs(
            model_path=self.model_path, device="npu", dtype="float16", **overrides
        )
        with (
            patch.object(platforms, "_current_platform", self.platform),
            patch(
                "sglang.srt.hardware_backend.npu.utils.get_npu_memory_capacity",
                return_value=24000,
            ),
            patch(
                "sglang.srt.utils.device.get_npu_memory_capacity", return_value=24000
            ),
        ):
            args.resolve_once()
        return args

    @contextmanager
    def allow_storage_test(self):
        # Only bypass the serving gate; keep the defaults and validation pipeline.
        with patch.object(platform_hook, "_reject_npu_310p_attention"):
            yield

    def test_platform_defaults_resolve_all_attention_phases(self):
        with self.allow_storage_test():
            args = self.resolve()
        for field in (
            "attention_backend",
            "prefill_attention_backend",
            "decode_attention_backend",
        ):
            self.assertEqual(resolution_result(args, field), "npu_310p")
        self.assertEqual(resolution_result(args, "page_size"), 128)
        self.assertTrue(resolution_result(args, "disable_cuda_graph"))
        graph = resolution_result(args, "cuda_graph_config")
        self.assertEqual(graph.decode.backend, Backend.DISABLED)
        self.assertEqual(graph.prefill.backend, Backend.DISABLED)

    def test_page_sizes_through_server_args(self):
        with self.allow_storage_test():
            for page_size in (64, 128):
                with self.subTest(page_size=page_size):
                    args = self.resolve(page_size=page_size)
                    self.assertEqual(resolution_result(args, "page_size"), page_size)
        for page_size in (1, 32, 256):
            with self.subTest(page_size=page_size):
                with self.assertRaisesRegex(ValueError, "page_size 64 or 128"):
                    self.resolve(page_size=page_size)

    def test_core_constructs_mha_pool_from_platform_hook(self):
        from sglang.srt.mem_cache import kv_cache_configurator as kcc

        with self.allow_storage_test():
            args = self.resolve(page_size=64)
        context = create_context(args, role="test")
        configurator = kcc.KVCacheConfigurator.__new__(kcc.KVCacheConfigurator)
        configurator.model_config = model_config_of(args)
        configurator.use_mla_backend = False
        configurator.is_draft_worker = False
        configurator.is_hybrid_swa = False
        configurator.mambaish_config = None
        configurator.kv_cache_dtype = torch.float16
        configurator.kv_cache_dtype_str = "auto"
        configurator.kv_shard_rank = None
        configurator.device = "cpu"
        configurator.post_capture_kv_active = False
        configurator.layer_info = types.SimpleNamespace(
            num_effective_layers=2, start_layer=0, end_layer=2
        )
        fake_torch_npu = types.ModuleType("torch_npu")
        fake_torch_npu.empty_with_format = lambda *, size, dtype, device, acl_format: (
            torch.empty(size, dtype=dtype, device=device)
        )
        with (
            use_context(context),
            patch.object(kcc, "current_platform", self.platform),
            patch.object(
                self.platform, "get_kv_pool_cls", wraps=self.platform.get_kv_pool_cls
            ) as get_pool_class,
            patch.dict(sys.modules, {"torch_npu": fake_torch_npu}),
        ):
            pool = configurator._build_token_to_kv_pool(
                sizes=types.SimpleNamespace(max_total_num_tokens=128),
                is_dsa_model=False,
                is_compressed_kv_model=False,
                req_to_token_pool=None,
            )
        get_pool_class.assert_any_call(kind="mha")
        self.assertIs(type(pool), NPU310PTokenToKVPool)
        self.assertEqual(pool.page_size, 64)

    def test_310p_rejects_default_and_explicit_attention(self):
        for overrides in ({}, {"attention_backend": "npu_310p"}):
            with self.subTest(overrides=overrides):
                with self.assertRaisesRegex(
                    ValueError, r"cannot start serving on Ascend 310P.*KV storage.*P2b"
                ):
                    self.resolve(**overrides)

    def test_non_310p_rejects_explicit_attention_before_npu_defaults(self):
        self.platform = NPUSRTPlatform()
        for field in (
            "attention_backend",
            "prefill_attention_backend",
            "decode_attention_backend",
            "speculative_draft_attention_backend",
        ):
            with self.subTest(field=field):
                with self.assertRaisesRegex(
                    ValueError, r"requires an Ascend 310P device.*KV storage.*P2b"
                ):
                    self.resolve(**{field: "npu_310p"})

    def test_rejects_memory_saver(self):
        with self.assertRaisesRegex(ValueError, "--enable-memory-saver"):
            self.resolve(enable_memory_saver=True)

    def test_rejects_explicit_cuda_graph_config(self):
        with self.assertRaisesRegex(ValueError, "does not support CUDA graph capture"):
            self.resolve(cuda_graph_config={"decode": {"backend": "full"}})

    def test_rejects_hicache_pd_speculation_and_parallel_configs(self):
        rejected = (
            ("enable_hierarchical_cache", True),
            ("enable_lmcache", True),
            ("disaggregation_mode", "prefill"),
            ("disaggregation_decode_enable_offload_kvcache", True),
            ("speculative_algorithm", "EAGLE"),
            ("enable_unified_memory", True),
            ("enable_kv_cache_sharding", True),
            ("attn_cp_size", 2),
            ("dcp_size", 2),
            ("attn_dp_size", 2),
            ("tp_size", 2),
            ("cuda_graph_backend_decode", "full"),
        )
        with self.allow_storage_test():
            for field, value in rejected:
                with self.subTest(field=field):
                    with self.assertRaises(ValueError):
                        self.resolve(**{field: value})


class TestNPU310PKVSetup(CustomTestCase):
    def test_platform_discovery_uses_device_product_name(self):
        platform_module = sys.modules["sglang.srt.platforms"]
        get_device_name = Mock()
        fake_torch = types.SimpleNamespace(
            npu=types.SimpleNamespace(get_device_name=get_device_name)
        )
        with (
            patch.object(platform_module, "torch", fake_torch),
            patch.object(platform_module, "load_plugins_by_group", return_value={}),
            patch.object(platform_module, "_is_cpu_available", return_value=False),
            patch.object(platform_module, "is_sail_available", return_value=False),
            patch.object(platform_module, "_is_cuda_available", return_value=False),
            patch.object(platform_module, "_is_npu_available", return_value=True),
            patch.object(
                platform_module.envs.SGLANG_PLATFORM, "get", return_value=None
            ),
        ):
            for name, expected in (
                ("Ascend310P3", NPU310PSRTPlatform),
                ("Ascend310P", NPU310PSRTPlatform),
                ("Ascend910B", NPUSRTPlatform),
                ("Ascend910B4", NPUSRTPlatform),
                ("Ascend910C", NPUSRTPlatform),
            ):
                with self.subTest(name=name):
                    get_device_name.reset_mock()
                    get_device_name.return_value = name
                    self.assertIs(type(_resolve_platform()), expected)
                    get_device_name.assert_called_once_with(0)

    def test_backend_name_is_registered_and_allowed(self):
        self.assertIn("npu_310p", ATTENTION_BACKENDS)
        self.assertIn("npu_310p", ATTENTION_BACKEND_CHOICES)

    def test_geometry_rejects_unsupported_page_size(self):
        with self.assertRaisesRegex(ValueError, "page_size 64 or 128"):
            pool_geometry(1024, 1, 8, 128)

    def test_rejects_unaligned_nz_head_width(self):
        with self.assertRaisesRegex(ValueError, "divisible by 16"):
            pool_geometry(1024, 128, 1, 15)

    def test_pool_page_count(self):
        self.assertEqual(pool_geometry(1025, 128, 8, 128), (9, 64))

    def test_allocates_one_nz_buffer_per_layer_and_routes_write_to_kernel(self):
        allocations = []
        writes = []

        def empty_with_format(*, size, dtype, device, acl_format):
            tensor = torch.empty(size, dtype=dtype, device="cpu")
            allocations.append((tuple(size), dtype, device, acl_format, tensor))
            return tensor

        def reshape_and_cache(**kwargs):
            writes.append(kwargs)

        fake_torch_npu = types.ModuleType("torch_npu")
        fake_torch_npu.empty_with_format = empty_with_format
        fake_torch_npu._npu_reshape_and_cache = reshape_and_cache
        with patch.dict(sys.modules, {"torch_npu": fake_torch_npu}):
            pool = NPU310PTokenToKVPool(
                size=256,
                page_size=128,
                dtype=torch.float16,
                head_num=2,
                head_dim=64,
                layer_num=2,
                device="cpu",
                enable_memory_saver=False,
            )
            self.assertEqual(len(pool.k_buffer), 2)
            self.assertEqual(len(pool.v_buffer), 2)
            self.assertEqual(len(allocations), 4)
            self.assertTrue(
                all(
                    row[:4] == ((3, 8, 128, 16), torch.float16, "cpu", 29)
                    for row in allocations
                )
            )

            key = torch.arange(2 * 2 * 64, dtype=torch.float16).reshape(2, 2, 64)
            value = key + 1
            slots = torch.tensor([128, 129], dtype=torch.int64)
            with patch.object(torch.Tensor, "item", side_effect=AssertionError):
                for loc_info in (slots, KVWriteLoc(slots)):
                    pool.set_kv_buffer(
                        types.SimpleNamespace(layer_id=1), loc_info, key, value
                    )

        self.assertEqual(len(writes), 2)
        for write in writes:
            torch.testing.assert_close(write["slot_indices"], slots.to(torch.int32))
            self.assertTrue(write["key"].is_contiguous())
            self.assertTrue(write["value"].is_contiguous())
            self.assertIs(write["key_cache"], pool.k_buffer[1])
            self.assertIs(write["value_cache"], pool.v_buffer[1])

    def test_rejects_transfer_and_move_interfaces(self):
        def empty_with_format(*, size, dtype, device, acl_format):
            return torch.empty(size, dtype=dtype, device="cpu")

        fake_torch_npu = types.ModuleType("torch_npu")
        fake_torch_npu.empty_with_format = empty_with_format
        fake_torch_npu._npu_reshape_and_cache = lambda **kwargs: None
        with patch.dict(sys.modules, {"torch_npu": fake_torch_npu}):
            pool = NPU310PTokenToKVPool(
                size=256,
                page_size=128,
                dtype=torch.float16,
                head_num=2,
                head_dim=64,
                layer_num=1,
                device="cpu",
                enable_memory_saver=False,
            )

        for method, args in (
            (pool.get_device_pool_infos, ()),
            (pool.get_hicache_transfer_buffers, ()),
            (pool.get_contiguous_buf_infos, ()),
            (pool.get_cpu_copy, (torch.tensor([1]),)),
            (pool.load_cpu_copy, (None, torch.tensor([1]))),
            (pool.move_kv_cache, (torch.tensor([1]), torch.tensor([0]))),
        ):
            with self.subTest(method=method.__name__):
                with self.assertRaises(NotImplementedError):
                    method(*args)

    def test_rejects_invalid_capacity_before_allocating(self):
        for size, message in ((-1, "nonnegative capacity"), (2**31, "int32 slot")):
            with self.subTest(size=size):
                with self.assertRaisesRegex(ValueError, message):
                    NPU310PTokenToKVPool(
                        size=size,
                        page_size=128,
                        dtype=torch.float16,
                        head_num=2,
                        head_dim=64,
                        layer_num=1,
                        device="cpu",
                        enable_memory_saver=False,
                    )


class TestNPU310PAttention(CustomTestCase):
    def setUp(self):
        self.events = []
        self.cast_inputs = []
        self.operator_calls = []

        def reshape_and_cache(**kwargs):
            self.events.append("write")
            self.operator_calls.append(("write", kwargs))

        def paged_attention(**kwargs):
            self.events.append("decode")
            self.operator_calls.append(("decode", kwargs))
            kwargs["out"].fill_(1)

        def paged_attention_splitfuse(**kwargs):
            self.events.append("extend")
            self.operator_calls.append(("extend", kwargs))
            kwargs["out"].fill_(1)

        def format_cast(tensor, acl_format):
            self.events.append("cast")
            self.cast_inputs.append((tensor, acl_format))
            return tensor

        fake_torch_npu = types.ModuleType("torch_npu")
        fake_torch_npu.empty_with_format = lambda *, size, dtype, device, acl_format: (
            torch.empty(size, dtype=dtype, device="cpu")
        )
        fake_torch_npu._npu_reshape_and_cache = reshape_and_cache
        fake_torch_npu._npu_paged_attention = paged_attention
        fake_torch_npu._npu_paged_attention_splitfuse = paged_attention_splitfuse
        fake_torch_npu.npu_format_cast = format_cast
        self.enterContext(patch.dict(sys.modules, {"torch_npu": fake_torch_npu}))

        self.req_to_token = torch.zeros((4, 130), dtype=torch.int32)
        self.req_to_token[1] = torch.arange(128, 258, dtype=torch.int32)
        self.req_to_token[2] = torch.arange(320, 450, dtype=torch.int32)
        self.req_to_token[3] = torch.arange(64, 194, dtype=torch.int32)
        self.req_pool = types.SimpleNamespace(req_to_token=self.req_to_token)
        self.kv_pool = NPU310PTokenToKVPool(
            size=512,
            page_size=64,
            dtype=torch.float16,
            head_num=1,
            head_dim=16,
            layer_num=2,
            device="cpu",
            enable_memory_saver=False,
        )
        model_config = types.SimpleNamespace(
            attention_arch=AttentionArch.MHA, hf_config=types.SimpleNamespace()
        )
        model_runner = types.SimpleNamespace(
            model_config=model_config,
            is_hybrid_swa=False,
            req_to_token_pool=self.req_pool,
            token_to_kv_pool=self.kv_pool,
            device="cpu",
            page_size=64,
        )
        with (
            patch(
                "sglang.srt.hardware_backend.npu.attention.attention_310p_backend."
                "is_deepseek_dsa",
                return_value=False,
            ),
            patch(
                "sglang.srt.hardware_backend.npu.attention.attention_310p_backend."
                "mambaish_config",
                return_value=None,
            ),
        ):
            self.backend = NPU310PAttentionBackend(model_runner)
        self.build_mask = self.enterContext(
            patch.object(
                self.backend,
                "_build_splitfuse_mask",
                wraps=self.backend._build_splitfuse_mask,
            )
        )

    def make_batch(self, mode, contexts, query_lens=None):
        batch_size = len(contexts)
        query_tokens = sum(query_lens) if query_lens is not None else batch_size
        return types.SimpleNamespace(
            forward_mode=mode,
            batch_size=batch_size,
            req_pool_indices=torch.arange(1, batch_size + 1, dtype=torch.int64),
            seq_lens=torch.tensor(contexts, dtype=torch.int64),
            seq_lens_cpu=torch.tensor(contexts, dtype=torch.int64),
            extend_seq_lens_cpu=query_lens,
            extend_num_tokens=(query_tokens if query_lens is not None else None),
            out_cache_loc=torch.arange(64, 64 + query_tokens, dtype=torch.int64),
        )

    @staticmethod
    def make_layer(layer_id=0):
        return types.SimpleNamespace(
            layer_id=layer_id,
            tp_q_head_num=2,
            tp_k_head_num=1,
            tp_v_head_num=1,
            qk_head_dim=16,
            v_head_dim=16,
            scaling=0.25,
        )

    @staticmethod
    def make_qkv(rows):
        return (
            torch.zeros((rows, 2, 16), dtype=torch.float16),
            torch.zeros((rows, 1, 16), dtype=torch.float16),
            torch.zeros((rows, 1, 16), dtype=torch.float16),
        )

    def test_metadata_keeps_contexts_and_non_cumulative_mixed_qlens(self):
        batch = self.make_batch(ForwardMode.MIXED, [65, 32], [2, 1])
        self.backend.init_forward_metadata(batch)

        metadata = self.backend.forward_metadata
        self.assertTrue(torch.equal(metadata.req_pool_indices, batch.req_pool_indices))
        self.assertEqual(metadata.seq_lens.dtype, torch.int32)
        self.assertEqual(metadata.seq_lens.device.type, "cpu")
        self.assertEqual(metadata.seq_lens.tolist(), [65, 32])
        self.assertEqual(metadata.extend_seq_lens_cpu.dtype, torch.int32)
        self.assertEqual(metadata.extend_seq_lens_cpu.device.type, "cpu")
        self.assertEqual(metadata.extend_seq_lens_cpu.tolist(), [2, 1])

    def test_block_table_converts_page_slots_and_zeroes_short_rows(self):
        batch = self.make_batch(ForwardMode.DECODE, [65, 64, 32])
        batch.req_pool_indices = torch.tensor([2, 1, 3])
        self.backend.init_forward_metadata(batch)

        table = self.backend.forward_metadata.block_table
        expected = torch.tensor([[5, 6], [2, 0], [1, 0]], dtype=torch.int32)
        torch.testing.assert_close(table, expected)
        self.assertTrue(table.is_contiguous())

    def test_extend_mask_is_causal_cast_once_and_shared_across_layers(self):
        batch = self.make_batch(ForwardMode.EXTEND, [18, 3], [2, 1])
        self.backend.init_forward_metadata(batch)
        first_mask = self.backend.forward_metadata.mask

        self.assertEqual(len(self.cast_inputs), 1)
        cast_input, acl_format = self.cast_inputs[0]
        self.assertEqual(acl_format, 29)
        self.assertEqual(tuple(cast_input.shape), (1, 2, 16, 16))
        self.assertTrue(cast_input.is_contiguous())
        self.assertEqual(cast_input.dtype, torch.float16)
        dense = cast_input[0].transpose(0, 1).reshape(16, 32)
        for row_index, visible in enumerate((17, 18, 3)):
            self.assertTrue(dense[row_index, :visible].eq(0).all())
            self.assertTrue(dense[row_index, visible:].isneginf().all())
        self.assertTrue(dense[3:].eq(0).all())

        for layer_id in (0, 1):
            self.backend.forward(
                *self.make_qkv(3), self.make_layer(layer_id), batch
            )
        split_calls = [
            kwargs for kind, kwargs in self.operator_calls if kind == "extend"
        ]
        self.assertEqual(len(split_calls), 2)
        self.assertIs(split_calls[0]["mask"], first_mask)
        self.assertIs(split_calls[1]["mask"], first_mask)
        self.build_mask.assert_called_once()
        self.assertEqual(len(self.cast_inputs), 1)
        self.assertEqual(self.events, ["cast", "write", "extend", "write", "extend"])

        self.backend.init_forward_metadata(
            self.make_batch(ForwardMode.EXTEND, [19, 3], [2, 1])
        )
        self.assertEqual(self.build_mask.call_count, 2)
        self.assertEqual(len(self.cast_inputs), 2)
        self.assertIsNot(self.backend.forward_metadata.mask, first_mask)

    def test_decode_uses_paged_attention_without_building_a_mask(self):
        batch = self.make_batch(ForwardMode.DECODE, [65, 32])
        self.backend.init_forward_metadata(batch)
        self.events.clear()

        q, k, v = self.make_qkv(2)
        output = self.backend.forward(q.flatten(1), k, v, self.make_layer(1), batch)

        self.assertEqual(tuple(output.shape), (2, 32))
        self.assertEqual(self.events, ["write", "decode"])
        self.build_mask.assert_not_called()
        self.assertEqual(self.cast_inputs, [])
        write_call, read_call = (kwargs for _, kwargs in self.operator_calls)
        self.assertEqual(write_call["slot_indices"].tolist(), [64, 65])
        self.assertIs(write_call["key_cache"], self.kv_pool.k_buffer[1])
        self.assertIs(write_call["value_cache"], self.kv_pool.v_buffer[1])
        self.assertIs(read_call["key_cache"], write_call["key_cache"])
        self.assertIs(read_call["value_cache"], write_call["value_cache"])
        self.assertEqual(read_call["query"].shape, (2, 2, 16))

    def test_mixed_dispatch_uses_splitfuse_with_one_token_decode_tail(self):
        batch = self.make_batch(ForwardMode.MIXED, [65, 32, 64], [2, 1, 1])
        with patch(
            "sglang.srt.layers.attention.base_attn_backend.is_npu", return_value=True
        ):
            self.backend.init_forward_metadata(batch)
            for layer_id in (0, 1):
                self.backend.forward(
                    *self.make_qkv(4), self.make_layer(layer_id), batch
                )
        self.build_mask.assert_called_once()

        self.assertEqual(self.events, ["cast", "write", "extend", "write", "extend"])
        for split_call in (self.operator_calls[1][1], self.operator_calls[3][1]):
            self.assertEqual(split_call["seq_len"].tolist(), [2, 1, 1])
            self.assertIs(split_call["mask"], self.cast_inputs[0][0])
            self.assertEqual(tuple(split_call["query"].shape), (4, 2, 16))
            self.assertEqual(tuple(split_call["out"].shape), (4, 2, 16))

    def test_query_kv_and_slot_rows_must_match_before_any_write(self):
        batch = self.make_batch(ForwardMode.EXTEND, [5], [2])
        self.backend.init_forward_metadata(batch)
        self.events.clear()
        q, k, v = self.make_qkv(1)

        with self.assertRaisesRegex(ValueError, "Q/K/V/slot rows must equal 2"):
            self.backend.forward(q, k, v, self.make_layer(), batch)
        self.assertEqual(self.events, [])

    def test_attention_rejects_skipping_the_cache_write(self):
        batch = self.make_batch(ForwardMode.DECODE, [5])
        self.backend.init_forward_metadata(batch)
        self.events.clear()

        with self.assertRaisesRegex(NotImplementedError, "requires an eager KV write"):
            self.backend.forward(
                *self.make_qkv(1), self.make_layer(), batch, save_kv_cache=False
            )
        self.assertEqual(self.events, [])

    def test_qwen3_310p_selects_unfused_qkv_preparation(self):
        from sglang.srt.models import qwen3

        expected = (torch.tensor(1), torch.tensor(2), torch.tensor(3))
        native_prepare = Mock(return_value=expected)
        fused_prepare = Mock()
        attention = types.SimpleNamespace(forward_prepare_native=native_prepare)
        with (
            patch.object(qwen3, "_is_npu_310p", return_value=True),
            patch.object(qwen3, "split_qkv_rmsnorm_rope", fused_prepare),
        ):
            result = qwen3.Qwen3Attention.forward_prepare_npu(
                attention, torch.tensor([0]), torch.tensor([1]), object()
            )

        self.assertIs(result, expected)
        native_prepare.assert_called_once()
        fused_prepare.assert_not_called()

    def test_qwen3_other_npu_keeps_fused_qkv_preparation(self):
        from sglang.srt.models import qwen3

        qkv = torch.zeros((1, 4), dtype=torch.float16)
        expected = (torch.tensor(1), torch.tensor(2), torch.tensor(3))
        fused_prepare = Mock(return_value=expected)
        rotary_emb = types.SimpleNamespace(
            get_cos_sin_with_position=Mock(),
            position_sin=torch.tensor([0]),
            position_cos=torch.tensor([1]),
        )
        q_norm = types.SimpleNamespace(
            variance_epsilon=1e-6, weight=torch.tensor([2.0])
        )
        k_norm = types.SimpleNamespace(weight=torch.tensor([3.0]))
        attention = types.SimpleNamespace(
            qkv_proj=Mock(return_value=(qkv, None)),
            start_layer=0,
            attn=types.SimpleNamespace(layer_id=0),
            rotary_emb=rotary_emb,
            q_size=2,
            kv_size=1,
            head_dim=2,
            q_norm=q_norm,
            k_norm=k_norm,
        )
        with (
            patch.object(qwen3, "_is_npu_310p", return_value=False),
            patch.object(qwen3, "split_qkv_rmsnorm_rope", fused_prepare),
        ):
            result = qwen3.Qwen3Attention.forward_prepare_npu(
                attention, torch.tensor([0]), torch.tensor([1]), object()
            )

        self.assertIs(result, expected)
        fused_prepare.assert_called_once_with(
            qkv,
            rotary_emb.position_sin,
            rotary_emb.position_cos,
            2,
            1,
            2,
            eps=q_norm.variance_epsilon,
            q_weight=q_norm.weight,
            k_weight=k_norm.weight,
            q_bias=None,
            k_bias=None,
        )

if __name__ == "__main__":
    import unittest

    unittest.main()
