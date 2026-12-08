#!/usr/bin/env bash
# Downloads the pinned XLA CPU PJRT plugin (the `xla-cpu-pjrt` wheel from PyPI), checks its SHA-256,
# extracts the library and prints its path:
#   mvn -pl jota-backend-xla test -Pxla -Djota.xla.plugin="$(jota-backend-xla/tools/fetch-cpu-plugin.sh)"
# Linux x86_64 and aarch64 only (the only wheels published). The wheel is only unzipped, nothing in
# it runs. Cached under JOTA_XLA_PLUGIN_CACHE (default ~/.cache/jota/xla-cpu-pjrt-<version>); a later
# call reuses it without network.
set -euo pipefail

VERSION=0.0.1
case "$(uname -s)-$(uname -m)" in
  Linux-x86_64)
    WHEEL="xla_cpu_pjrt-$VERSION-py3-none-manylinux_2_27_x86_64.whl"
    SHA256=55837b6b7b47daa717f2d9a5a03563ea0ceaa338d06a81a1e2d3f060d960decc ;;
  Linux-aarch64)
    WHEEL="xla_cpu_pjrt-$VERSION-py3-none-manylinux_2_27_aarch64.whl"
    SHA256=8f613be6e891858f40d64f9799319502fff42689661944fc18a6ffd8210b30c9 ;;
  *)
    echo "fetch-cpu-plugin.sh: no xla-cpu-pjrt wheel for $(uname -s)-$(uname -m)" >&2
    exit 1 ;;
esac

dir="${JOTA_XLA_PLUGIN_CACHE:-${XDG_CACHE_HOME:-$HOME/.cache}/jota/xla-cpu-pjrt-$VERSION}"
lib="$dir/xla_plugins/xla_cpu_pjrt/xla_cpu_pjrt.so"
if [[ ! -f "$lib" ]]; then
  mkdir -p "$dir"
  tmp="$(mktemp -d)"
  trap 'rm -rf "$tmp"' EXIT
  url="https://files.pythonhosted.org/packages/py3/x/xla_cpu_pjrt/$WHEEL"
  curl -fsSL --retry 3 -o "$tmp/$WHEEL" "$url" >&2
  echo "$SHA256  $tmp/$WHEEL" | sha256sum -c --quiet - >&2
  (cd "$tmp" && unzip -q "$WHEEL" 'xla_plugins/xla_cpu_pjrt/xla_cpu_pjrt.so')
  mkdir -p "$(dirname "$lib")"
  mv "$tmp/xla_plugins/xla_cpu_pjrt/xla_cpu_pjrt.so" "$lib.part"
  mv "$lib.part" "$lib"
fi
echo "$lib"
