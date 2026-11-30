"""Host-side UB budget and dispatch decisions; independent of TileLang imports."""

TILE = 1024
OUTPUT_TILE = 256
WORKSPACE_LIMIT = 96 * 1024


def workspace_bytes(tile):
    """Explicit UB buffers plus 4 KiB reserved for lowering temporaries."""
    return 12 * tile + 256 * 4 + OUTPUT_TILE * 4 + 4 * 4 + 3 * 8 + 4096


def select_implementation(length, top_k, groups, implementation="auto"):
    resident_ok = (
        length < 65536 and workspace_bytes((length + 63) // 64 * 64) <= WORKSPACE_LIMIT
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
