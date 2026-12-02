"""CPU-only checks for the Ascend 310P KV pool setup."""

import sys
import types
from unittest.mock import Mock, patch

import torch

from sglang.srt.arg_groups.choices import ATTENTION_BACKEND_CHOICES
from sglang.srt.hardware_backend.npu.kv_pool_310p_utils import (
    pool_geometry,
    slot_to_page_offset,
)
from sglang.srt.hardware_backend.npu.memory_pool_310p import NPU310PTokenToKVPool
from sglang.srt.layers.attention.attention_registry import ATTENTION_BACKENDS
from sglang.srt.platforms import _resolve_platform
from sglang.srt.platforms.npu import NPU310PSRTPlatform, NPUSRTPlatform
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def make_platform_args(**overrides):
    values = {
        "attention_backend": None,
        "prefill_attention_backend": None,
        "decode_attention_backend": None,
        "page_size": 128,
        "disaggregation_mode": "null",
        "enable_hierarchical_cache": False,
        "enable_lmcache": False,
        "enable_flexkv": False,
        "disaggregation_decode_enable_offload_kvcache": False,
        "disaggregation_decode_enable_radix_cache": False,
        "disaggregation_decode_retraction_backup": None,
        "enable_pd_role_switch": False,
        "speculative_algorithm": None,
        "speculative_draft_model_path": None,
        "enable_unified_memory": False,
        "enable_page_major_kv_layout": False,
        "enable_kv_cache_sharding": False,
        "enable_dsa_cache_layer_split": False,
        "enable_hisparse": False,
        "prefill_only_disable_kv_cache": False,
        "tp_size": 1,
        "pp_size": 1,
        "dp_size": 1,
        "attn_dp_size": 1,
        "attn_cp_size": 1,
        "dcp_size": 1,
        "enable_prefill_cp": False,
        "cuda_graph_backend_decode": None,
        "cuda_graph_backend_prefill": None,
        "cuda_graph_config": None,
        "disable_cuda_graph": False,
    }
    values.update(overrides)
    return types.SimpleNamespace(**values)


class TestNPU310PKVSetup(CustomTestCase):
    def test_pool_class_is_only_selected_by_310p_platform(self):
        platform = NPU310PSRTPlatform()
        self.assertIs(
            platform.get_kv_pool_cls(kind="mha"), NPU310PTokenToKVPool
        )
        self.assertIsNone(NPUSRTPlatform().get_kv_pool_cls(kind="mha"))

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
            patch.object(platform_module.envs.SGLANG_PLATFORM, "get", return_value=None),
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

    def test_platform_defaults_resolve_all_attention_phases(self):
        args = make_platform_args()
        NPU310PSRTPlatform().apply_server_args_defaults(args)
        self.assertEqual(args.attention_backend, "npu_310p")
        self.assertEqual(args.prefill_attention_backend, "npu_310p")
        self.assertEqual(args.decode_attention_backend, "npu_310p")
        self.assertTrue(args.disable_cuda_graph)
        self.assertEqual(args.cuda_graph_config.decode.backend, "disabled")
        self.assertEqual(args.cuda_graph_config.prefill.backend, "disabled")

    def test_rejects_unsupported_page_sizes(self):
        for page_size in (1, 32, 256):
            with self.subTest(page_size=page_size):
                with self.assertRaisesRegex(ValueError, "page_size 64 or 128"):
                    NPU310PSRTPlatform().apply_server_args_defaults(
                        make_platform_args(page_size=page_size)
                    )
        with self.assertRaisesRegex(ValueError, "page_size 64 or 128"):
            pool_geometry(1024, 1, 8, 128)

    def test_rejects_unaligned_nz_head_width(self):
        with self.assertRaisesRegex(ValueError, "divisible by 16"):
            pool_geometry(1024, 128, 1, 15)

    def test_pool_page_count_and_slot_page_offset(self):
        self.assertEqual(pool_geometry(1025, 128, 8, 128), (9, 64))
        self.assertEqual(slot_to_page_offset(3 * 128 + 7, 128), (3, 7))
        self.assertEqual(slot_to_page_offset(128, 128), (1, 0))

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
            pool.set_kv_buffer(
                types.SimpleNamespace(layer_id=1), slots, key, value
            )

        self.assertEqual(len(writes), 1)
        self.assertEqual(writes[0]["slot_indices"].dtype, torch.int32)
        self.assertTrue(writes[0]["key"].is_contiguous())
        self.assertTrue(writes[0]["value"].is_contiguous())
        self.assertIs(writes[0]["key_cache"], pool.k_buffer[1])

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

    def test_rejects_slot_values_above_int32(self):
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

        pool.num_blocks = 2**31
        cache_k = torch.zeros((1, 2, 64), dtype=torch.float16)
        cache_v = torch.zeros_like(cache_k)
        with self.assertRaisesRegex(ValueError, "int32 upper bound"):
            pool.set_kv_buffer(
                types.SimpleNamespace(layer_id=0),
                torch.tensor([2**31], dtype=torch.int64),
                cache_k,
                cache_v,
            )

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
        for field, value in rejected:
            with self.subTest(field=field):
                args = make_platform_args(**{field: value})
                with self.assertRaises(ValueError):
                    NPU310PSRTPlatform().apply_server_args_defaults(args)


if __name__ == "__main__":
    import unittest

    unittest.main()
