"""FP32 mathematical reference for F2: Chunked KDA Prefill (BT=64)."""


def kda_prefill_reference(q, k, v, g, beta, init_state):
    """Chunked WY-representation KDA prefill:
      - Inter-chunk state recurrence: S_c = diag(exp(g_end)) * S_{c-1} + K_c^T @ U_c
      - Inter-chunk output:           O_inter = Q_c @ S_{c-1}
      - Intra-chunk causal output:    O_intra = tril(Q_c @ K_c^T * decay) @ U_c
    """
    raise NotImplementedError("Offline fixture")
