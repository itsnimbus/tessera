# engine/rules

<!-- crate table -->
<table>
<tr><th>Folder</th><th>Crate</th><th>Description</th></tr>
<tr><td><a href="attention">attention/</a></td><td>tessera-attention</td><td>Attention kernels for the CPU and the GPU, registered as lowering rules</td></tr>
<tr><td><a href="cpu">cpu/</a></td><td>tessera-cpu</td><td>CPU kernels for matmuls: short bodies over a dot primitive</td></tr>
<tr><td><a href="cuda-attention">cuda-attention/</a></td><td>tessera-cuda-attention</td><td>CUDA MLA, GQA, QSA, and indexer kernels, registered as lowering rules</td></tr>
<tr><td><a href="cuda-kernels">cuda-kernels/</a></td><td>tessera-cuda-kernels</td><td>CUDA kernel files and their lowering rules</td></tr>
<tr><td><a href="cuda-linear">cuda-linear/</a></td><td>tessera-cuda-linear</td><td>CUDA MXFP8 and linear lowering rules and kernels</td></tr>
<tr><td><a href="cuda-rocm-attention">cuda-rocm-attention/</a></td><td>tessera-cuda-rocm-attention</td><td>CUDA and ROCm attention kernels, registered as lowering rules</td></tr>
<tr><td><a href="cuda-rocm-trellis">cuda-rocm-trellis/</a></td><td>tessera-cuda-rocm-trellis</td><td>CUDA and ROCm trellis matmul kernels, registered as lowering rules</td></tr>
<tr><td><a href="device">device/</a></td><td>tessera-device</td><td>Device headers, import scanner, host proxy and launcher for recipe kernels</td></tr>
<tr><td><a href="device-grid">device-grid/</a></td><td>tessera-device-grid</td><td>Persistent-grid collectives and the resident whole-step decoder</td></tr>
<tr><td><a href="device-linear">device-linear/</a></td><td>tessera-device-linear</td><td>CUDA and ROCm dense, GEMV, stacked and grouped matmul rules</td></tr>
<tr><td><a href="guest">guest/</a></td><td>tessera-guest</td><td>The recipe module ABI: memory hand-off and the table format</td></tr>
<tr><td><a href="hca">hca/</a></td><td>tessera-hca</td><td>Hierarchical compressed attention kernels registered as lowering rules</td></tr>
<tr><td><a href="kernels">kernels/</a></td><td>tessera-kernels</td><td>Kernels and the lowering rules for each</td></tr>
<tr><td><a href="linear">linear/</a></td><td>tessera-linear</td><td>Generated matmul kernels, registered as lowering rules</td></tr>
<tr><td><a href="metal-attention">metal-attention/</a></td><td>tessera-metal-attention</td><td>Metal attention, indexer and DeltaNet kernels, registered as lowering rules</td></tr>
<tr><td><a href="metal-kernels">metal-kernels/</a></td><td>tessera-metal-kernels</td><td>Metal argmax, batched matmul, convolution and rope kernels, registered as lowering rules</td></tr>
<tr><td><a href="metal-linear">metal-linear/</a></td><td>tessera-metal-linear</td><td>Metal matmul, trellis and stacked kernels, registered as lowering rules</td></tr>
<tr><td><a href="rocm-kernels">rocm-kernels/</a></td><td>tessera-rocm-kernels</td><td>ROCm kernel files and their lowering rules</td></tr>
<tr><td><a href="rocm-linear">rocm-linear/</a></td><td>tessera-rocm-linear</td><td>ROCm linear matmul, trellis MMA, and MoE lowering rules</td></tr>
<tr><td><a href="rules">rules/</a></td><td>tessera-rules</td><td>Links every lowering rule crate</td></tr>
<tr><td><a href="wasm">wasm/</a></td><td>tessera-wasm</td><td>Lowering rules a sandboxed wasm module proposes, over JSON</td></tr>
</table>
