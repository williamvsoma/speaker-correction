#!/bin/sh
# Installs the Rust that runtime/rust-toolchain.toml names, with clippy and
# rustfmt, for `npm run check`. Installs rustup into ~/.cargo first when the
# machine has none (a Sandcastle sandbox, a new machine). Safe to run again.
set -eu
cd "$(dirname "$0")"
PATH="$HOME/.cargo/bin:$PATH"
if ! command -v rustup >/dev/null 2>&1; then
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs |
    sh -s -- -y --quiet --profile minimal --default-toolchain none --no-modify-path
fi
# No self-update: in a sandbox the rustup may be the host's, in a read-only
# folder, and an update of itself fails the install.
rustup toolchain install --no-self-update
cargo --version
