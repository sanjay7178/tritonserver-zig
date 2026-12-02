# Minimal CPU backend fixture

The model-loading and inference tests use NVIDIA's minimal C++ backend.
It copies four INT32 values per sample from `IN0` to `OUT0`. To build the
plugin with the headers and libraries from `core/build/install`, run
`zig build demo-backend`. Use `-Dtriton-prefix=/path/to/triton` for another
installation.

Both files retain their upstream copyright and BSD license notices. Their
SHA-256 hashes match [Triton backend commit efad1152](https://github.com/triton-inference-server/backend/tree/efad1152ed836d336bb04cc4095ffe026e780bb7/examples/backends/minimal/src).

| File | SHA-256 |
| --- | --- |
| `minimal.cc` | `7d2169f0e4d71f77fd72c97e46803cc7044b733f756437060eca9badc0517116` |
| `libtriton_minimal.ldscript` | `470fbb783f0c2e9d44effc8f4c58da33ca7cfbbdf9ea6454f70b371486ef9de0` |
