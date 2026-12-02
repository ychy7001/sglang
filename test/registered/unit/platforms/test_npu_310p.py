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
from sglang.srt.hardware_backend.npu.kv_pool_310p_utils import pool_geometry
from sglang.srt.hardware_backend.npu.memory_pool_310p import NPU310PTokenToKVPool
from sglang.srt.layers.attention.attention_registry import ATTENTION_BACKENDS
from sglang.srt.mem_cache.memory_pool import KVWriteLoc
from sglang.srt.model_executor.cuda_graph_config import Backend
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


if __name__ == "__main__":
    import unittest

    unittest.main()
