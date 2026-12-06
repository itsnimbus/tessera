#!/bin/sh
# Builds a slim per-backend nextest archive for hwtest.
set -eu

backend="${1:-}"
archive="${2:-}"
if [ -z "$backend" ] || [ -z "$archive" ]; then
    echo "usage: hwtest-archive.sh <cuda|rocm|intel|metal> <archive.tar.zst>" >&2
    exit 2
fi

export CARGO_PROFILE_DEV_DEBUG=0
export CARGO_PROFILE_TEST_DEBUG=0

common_filter='package(tessera-gpukit) | binary_id(tessera-engine::sampling_test) | binary_id(tessera-rules::cases_test) | binary_id(tessera-linear::cases_test)'

set -- \
    -p tessera-gpukit \
    -p tessera-engine \
    -p tessera-rules \
    -p tessera-linear

case "$backend" in
    cuda)
        set -- "$@" -p tessera-cuda-kernels -p tessera-cuda-attention \
            --features tessera-engine/cuda
        filter="$common_filter | binary_id(tessera-cuda-kernels::cases_test) | binary_id(tessera-cuda-attention::cases_test)"
        ;;
    rocm)
        set -- "$@" -p tessera-cuda-kernels \
            --features tessera-engine/rocm
        filter="$common_filter | binary_id(tessera-cuda-kernels::cases_test)"
        ;;
    intel)
        set -- "$@" -p tessera-intel-linear \
            --features tessera-engine/intel
        filter="$common_filter | package(tessera-intel-linear)"
        ;;
    metal)
        set -- "$@" -p tessera-metal-kernels -p tessera-metal-attention -p tessera-metal-linear
        filter="$common_filter | binary_id(tessera-metal-kernels::cases_test) | binary_id(tessera-metal-attention::cases_test) | binary_id(tessera-metal-linear::cases_test)"
        ;;
    *)
        echo "hwtest-archive: unknown backend '$backend'" >&2
        exit 2
        ;;
esac

mkdir -p "$(dirname "$archive")"
cargo nextest archive --locked "$@" -E "$filter" --zstd-long --archive-file "$archive"
ls -lh "$archive"
