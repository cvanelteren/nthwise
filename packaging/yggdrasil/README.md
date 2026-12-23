# Yggdrasil & Julia General Registration Guide (`nthwise_c_jll` + `Nthwise.jl`)

Prebuilt native binaries for `Nthwise.jl` (`libnthwise_c`) are distributed via
[Yggdrasil](https://github.com/JuliaPackaging/Yggdrasil) / `nthwise_c_jll`
rather than an inline `julia/Artifacts.toml`, following Julia General Registry
guidelines.

## 1. Merge & Push the Upstream Bindings Commit

1. Ensure `Cargo.toml`, `c/Cargo.toml`, `Cargo.lock`, `julia/Project.toml`, and
   `packaging/yggdrasil/N/nthwise_c/build_tarballs.jl` share the same version
   and that `cargo check --locked --manifest-path c/Cargo.toml` passes cleanly.
2. Merge the bindings branch into `main` and push to
   `https://github.com/cvanelteren/nthwise` (and optionally tag the release).
3. Record the exact 40-character commit SHA on `main`:
   ```bash
   git rev-parse origin/main
   ```

## 2. Submit `N/nthwise_c/build_tarballs.jl` to Yggdrasil

1. Fork and clone `https://github.com/JuliaPackaging/Yggdrasil`.
2. Copy `packaging/yggdrasil/N/nthwise_c/build_tarballs.jl` into
   `N/nthwise_c/build_tarballs.jl` in your Yggdrasil checkout.
3. Replace `"REPLACE_WITH_PUSHED_MAIN_COMMIT_SHA"` in `GitSource(...)` with the
   pushed 40-character commit SHA from Step 1.
4. (Optional) Smoke-test locally with BinaryBuilder:
   ```bash
   julia N/nthwise_c/build_tarballs.jl --verbose --debug x86_64-linux-gnu
   ```
5. Open a PR to `JuliaPackaging/Yggdrasil` titled:
   `[nthwise_c] New package v0.5.0`
   Include the upstream URL, commit SHA, Apache-2.0 license, and note that the
   recipe follows Yggdrasil's Rust `cdylib` guidelines (`--locked`,
   `--crate-type cdylib`, `supported_platforms()`, musl
   `-C target-feature=-crt-static`, and Windows `.def` + `.dll.a`).
6. Wait for Yggdrasil CI to pass across all platforms and for the PR to be
   merged. Once merged, Yggdrasil automatically creates
   `JuliaBinaryWrappers/nthwise_c_jll.jl` and registers `nthwise_c_jll` in
   `JuliaRegistries/General`.

## 3. Wire `nthwise_c_jll` into `Nthwise.jl`

Once `nthwise_c_jll` is merged into `JuliaRegistries/General`:

1. Copy the registered UUID of `nthwise_c_jll` from
   `JuliaBinaryWrappers/nthwise_c_jll.jl/Project.toml`.
2. In [`julia/Project.toml`](../../julia/Project.toml):
   - Uncomment `nthwise_c_jll = "<uuid>"` under `[deps]`.
   - Uncomment `nthwise_c_jll = "0.5"` under `[compat]` (matching the JLL minor
     version).
3. In [`julia/src/Nthwise.jl`](../../julia/src/Nthwise.jl):
   - Uncomment `using nthwise_c_jll`.
4. Verify in an isolated copy of `julia/` (with no `target/` directory and no
   `NTHWISE_LIB` set) that `Pkg.add`/`Pkg.test()` resolves `Nthwise.library_path()`
   to `~/.julia/artifacts/.../lib/libnthwise_c.*`:
   ```bash
   tmpdir=$(mktemp -d)
   cp -r julia/* "$tmpdir/"
   rm -f "$tmpdir/Manifest.toml"
   julia --project="$tmpdir" -e '
       using Pkg
       Pkg.resolve()
       Pkg.instantiate()
       using Nthwise
       @show Nthwise.library_path() Nthwise.version()
       Pkg.test()
   '
   rm -rf "$tmpdir"
   ```

## 4. Register `Nthwise.jl` in Julia General

1. Confirm all CI jobs are green on `main`, `julia/README.md` and
   `julia/LICENSE` are present, and no inline `julia/Artifacts.toml` exists.
2. Comment on the `main` commit on GitHub:
   ```text
   @JuliaRegistrator register subdir=julia
   ```
3. Wait for the Julia General AutoMerge checks and mandatory 3-day waiting
   period for new packages.
