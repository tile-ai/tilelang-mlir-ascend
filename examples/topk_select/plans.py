"""Host-side UB budget and dispatch decisions; independent of TileLang imports."""

TILE = 1024
MAX_STREAMING_TILE = 1184
OUTPUT_TILE = 256
WORKSPACE_LIMIT = 96 * 1024


def workspace_bytes(tile):
    """Explicit UB buffers plus 4 KiB reserved for lowering temporaries."""
    return 12 * tile + 256 * 4 + OUTPUT_TILE * 4 + 4 * 4 + 3 * 8 + 4096


def selection_tile(length, resident=False):
    """Retain a partial input tile to avoid the CANN 8.5 full-tile miscompile."""
    if not 0 < length < 2**31:
        raise ValueError("selection length must satisfy 0 < N < 2**31")
    if resident:
        return (length // 64 + 1) * 64
    # The LCM of these six aligned sizes exceeds the supported int32 length;
    # every valid row therefore has a remainder for at least one candidate.
    return next(
        tile for tile in range(TILE, MAX_STREAMING_TILE + 1, 32) if length % tile
    )


def select_implementation(length, top_k, groups, implementation="auto"):
    resident_ok = (
        length < 65536
        and workspace_bytes(selection_tile(length, True)) <= WORKSPACE_LIMIT
    )
    if implementation == "auto":
        return "resident" if resident_ok else "streaming" if groups == 1 else "radix"
    if implementation not in ("resident", "streaming", "radix"):
        raise ValueError("implementation must be auto, resident, streaming or radix")
    if implementation == "resident" and not resident_ok:
        raise ValueError("resident plan exceeds its 96 KiB workspace budget")
    if implementation == "streaming" and groups != 1:
        raise ValueError("streaming early emission requires a single group")
    return implementation
