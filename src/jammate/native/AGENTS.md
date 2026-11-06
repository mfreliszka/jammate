# native/ — C++20 DSP & Real-Time Callback Kernels

Accelerates hot inner loops via a C++20 shared library (`_jammate_native.cpp` ->
`_jammate_native.dylib`) bound through `ctypes.CDLL`, with transparent pure-NumPy fallback.

| Module | Thread | Responsibility |
|---|---|---|
| `_jammate_native.cpp` | Analysis worker & PortAudio callback | `extern "C"` C++20 kernels: `jammate_yin_cmndf_f32/f64`, `jammate_yin_search_dip_f64`, `jammate_mix_voice_f32`, `jammate_ring_write_f32`, `jammate_ring_copy_range_f32` |
| `kernels.py` | Loaded at startup; called by `analysis/` & `audio/`/`drums/` | `ctypes` signatures, startup library loader (never compiles on the callback thread), and NumPy parity fallbacks |

## Invariants

- `ctypes.CDLL` releases the Python GIL automatically around every C++ kernel invocation.
- All C++ functions operate strictly in place on caller-owned contiguous buffers with zero heap allocations, zero locks, and zero exceptions.
- Every kernel maintains `< 1e-6` numerical parity (bit-for-bit on ring copies) with its `use_native=False` NumPy reference in `tests/native/test_native.py`.
