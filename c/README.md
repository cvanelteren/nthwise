# nthwise C99 FFI (`nthwise-c`)

C99 bindings for the `nthwise` multivariate information theory library.

## Build and Test

```bash
cargo build -p nthwise-c --release
make -C c test
make -C c CC=clang test
```

## Header & ABI Conventions

- Header: [`include/nthwise.h`](include/nthwise.h)
- Libraries: `target/release/libnthwise_c.{so,dylib,dll}` and `target/release/libnthwise_c.a`
- All 2D/3D buffers use contiguous row-major (C-order) layout and 0-based `size_t` indices.
- Every fallible function returns `nthwise_status_t` (`NTHWISE_OK == 0` on success) and sets a thread-local error message retrievable with `nthwise_last_error()`.
- All opaque handles have matching `nthwise_*_free()` destructors.
