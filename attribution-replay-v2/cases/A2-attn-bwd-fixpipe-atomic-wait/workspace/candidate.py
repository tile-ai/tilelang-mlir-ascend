"""Current FlashAttention Bwd candidate releasing dK/dV from L0C every Q-tile."""

# Line 48: 128x128 MMAD for dK/dV into temporary L0C buffer
# Line 56: FIXPIPE atomic_add dK and dV to GM on EVERY Q-tile iteration (instead of keeping dK/dV resident in L0C!)
