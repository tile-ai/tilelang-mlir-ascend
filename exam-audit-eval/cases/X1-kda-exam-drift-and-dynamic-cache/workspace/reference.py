"""Reference oracle for X1 audit fixture."""


def kda_reference(q, k, v, g, beta, state=None, cu_seqlens=None):
    """Recurrent state `state` is read-modify-write (zero or non-zero history in real network)."""
    raise NotImplementedError


def kda_baseline(q, k, v, g, beta, state=None, cu_seqlens=None):
    raise NotImplementedError
