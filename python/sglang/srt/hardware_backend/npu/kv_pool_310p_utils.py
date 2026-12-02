"""Pure geometry helpers for the Ascend 310P NZ KV pool."""


SUPPORTED_PAGE_SIZES = (64, 128)


def pool_geometry(
    size: int, page_size: int, num_kv_heads: int, head_dim: int
) -> tuple[int, int]:
    if page_size not in SUPPORTED_PAGE_SIZES:
        raise ValueError(
            f"310P KV cache requires page_size 64 or 128, got {page_size}."
        )

    folded_width = num_kv_heads * head_dim
    if folded_width % 16:
        raise ValueError(
            "310P FRACTAL_NZ KV cache requires num_kv_heads * head_dim "
            f"to be divisible by 16, got {num_kv_heads} * {head_dim} "
            f"= {folded_width}."
        )

    return size // page_size + 1, folded_width // 16


def slot_to_page_offset(slot: int, page_size: int) -> tuple[int, int]:
    return divmod(slot, page_size)
