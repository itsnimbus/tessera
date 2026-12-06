# Changelog

## [0.6.2](https://github.com/kindlingai/tessera/compare/v0.6.1...v0.6.2) (2026-12-06)


### Features

* **moe:** add overlapping-window balanced EP mode (--moe ep+&lt;extra&gt;) ([#2158](https://github.com/kindlingai/tessera/issues/2158)) ([390075c](https://github.com/kindlingai/tessera/commit/390075c523e4b9c16f48e356cb390546a94da42a))
* **rules:** scope Metal and Intel knob tables to plan Rows ([#2217](https://github.com/kindlingai/tessera/issues/2217)) ([5e35e8b](https://github.com/kindlingai/tessera/commit/5e35e8b467d703331769d76c51af4f01b720a64d))
* **rules:** scope tessera-rules knob tables to plan Rows ([#2090](https://github.com/kindlingai/tessera/issues/2090)) ([af327f2](https://github.com/kindlingai/tessera/commit/af327f24fcf96b241a3bbc5d62a4ecc738fb9016))
* **trellis:** serve dense mul1-f16 trellis at K2 to K6 ([#2051](https://github.com/kindlingai/tessera/issues/2051)) ([98216b2](https://github.com/kindlingai/tessera/commit/98216b23406b333f7a460b2aab4536052d5b561f))


### Bug Fixes

* **device-grid:** count intel p2p waits in spins not ticks ([#1951](https://github.com/kindlingai/tessera/issues/1951)) ([1b381cb](https://github.com/kindlingai/tessera/commit/1b381cbc55e8671696439455e2ef040951f045eb))
* **hooks:** remove unused mtp_row_bucket re-export in spec_len ([#2215](https://github.com/kindlingai/tessera/issues/2215)) ([70ad3fd](https://github.com/kindlingai/tessera/commit/70ad3fd8b0e17df2cbc1b5493cd6165a609f1c38))
* **plan:** cost Mix as measured on GB10 large-batch MoE prefill ([#2048](https://github.com/kindlingai/tessera/issues/2048)) ([df787db](https://github.com/kindlingai/tessera/commit/df787db280eb027aebca87b13f8bdfb81334e8dd))
* **testkit:** make max_abs_diff refuse a NaN difference ([#2223](https://github.com/kindlingai/tessera/issues/2223)) ([b8d2c12](https://github.com/kindlingai/tessera/commit/b8d2c12c4452d72f70300615af8f68a4dc23cc1b))
* **tune:** support --help on task commands and fingerprint plans for threshold no-op skipping ([#2074](https://github.com/kindlingai/tessera/issues/2074)) ([a6d6b83](https://github.com/kindlingai/tessera/commit/a6d6b83dc2c53572cfb1c1f95cf2ddaae85fb885))


### Performance

* **cuda-rocm-attention:** split fast_delta decode/verify over value columns and vectorize state I/O ([#2207](https://github.com/kindlingai/tessera/issues/2207)) ([0fdd405](https://github.com/kindlingai/tessera/commit/0fdd405022c77a0d866f80a48de03278650848f6))
* **models:** split CUDA kernel check into nvcc -ptx and ptxas -O1 with PTX cache ([#2220](https://github.com/kindlingai/tessera/issues/2220)) ([2bfd726](https://github.com/kindlingai/tessera/commit/2bfd726cb7be87faf13484411094b71f72690e44))
* **rocm-linear:** add FP16 WMMA chunkwise WY prefill for Gated DeltaNet ([#2201](https://github.com/kindlingai/tessera/issues/2201)) ([192be42](https://github.com/kindlingai/tessera/commit/192be428c346947e87d6e9a63b321223b39b04b0))
* **trellis:** opt-in single prep slot for fused MoE prefill ([#1866](https://github.com/kindlingai/tessera/issues/1866)) ([83a4e5d](https://github.com/kindlingai/tessera/commit/83a4e5d1bc621a61b1a99bd030b01f0312b96e26))

## [0.6.1](https://github.com/kindlingai/tessera/compare/v0.6.0...v0.6.1) (2026-12-06)


### Features

* **command,gpukit:** emit device_arch and driver in tesserax machine ([#2189](https://github.com/kindlingai/tessera/issues/2189)) ([14e3d7e](https://github.com/kindlingai/tessera/commit/14e3d7e5c47af2fcb74d092b35692ed845266864))
* **device:** add Volta sm_70 MMA, software ldmatrix, Sm70Acc, and cp16_bf16 ([#2114](https://github.com/kindlingai/tessera/issues/2114)) ([48629aa](https://github.com/kindlingai/tessera/commit/48629aa307e7bd96bf885df853881c35a77b25ab))
* **docker:** add Intel Level Zero and ocloc image variant ([#1955](https://github.com/kindlingai/tessera/issues/1955)) ([9dbabb6](https://github.com/kindlingai/tessera/commit/9dbabb63266bd0f4debb83ce4b3ce5f8ee68c5e8))
* **rule-cases,metal:** Metal mock limits, JSONL report, and 36 Metal JSON rule cases ([#2190](https://github.com/kindlingai/tessera/issues/2190)) ([9be2724](https://github.com/kindlingai/tessera/commit/9be27243beb5b1ca6037c70371c94a37a31a82c6))
* **rules:** exact BF16 head argmax behind an INT4 screen ([#2009](https://github.com/kindlingai/tessera/issues/2009)) ([0eb6a4d](https://github.com/kindlingai/tessera/commit/0eb6a4d32890104126c07df2f70f4407846c0911))
* **speculate:** fast-forward guided spans and support guided BatchMtp ([#2136](https://github.com/kindlingai/tessera/issues/2136)) ([5c4f207](https://github.com/kindlingai/tessera/commit/5c4f207305cf291a2c9d078811eb3cd496575806))


### Bug Fixes

* **deps:** build without a C compiler ([#2183](https://github.com/kindlingai/tessera/issues/2183)) ([574005b](https://github.com/kindlingai/tessera/commit/574005ba81b80544413dddb7009d9a865dd9662d))


### Performance

* **checkpoint,bundle,serve:** add page-aligned mmap, progress readers, parallel streaming, and lazy serving ([#2191](https://github.com/kindlingai/tessera/issues/2191)) ([46b90ad](https://github.com/kindlingai/tessera/commit/46b90adb80ba0f6abcab089d242fb07cedc133a5))
* **cuda-linear:** support non-1024 K in MXFP8 decode and narrow/multi GEMV ([#2185](https://github.com/kindlingai/tessera/issues/2185)) ([8789bea](https://github.com/kindlingai/tessera/commit/8789bea98915d948dc076f88a8b4684e4c2b0d0b))
* **graph:** shard rank-2 per-expert scale tables under EP and 2D grid ([#2152](https://github.com/kindlingai/tessera/issues/2152)) ([568651c](https://github.com/kindlingai/tessera/commit/568651c40ff80ba3b1fc1330355e70e64be944a1))
* **lower:** L2-resident row-strip lowering for CUDA prefill ([#2122](https://github.com/kindlingai/tessera/issues/2122)) ([a8dc158](https://github.com/kindlingai/tessera/commit/a8dc158224fee82b0f4f469818760bbcfe2200db))
* **metal-linear:** add a few-row matmul on F32 simdgroup matrices ([#2154](https://github.com/kindlingai/tessera/issues/2154)) ([c803e6e](https://github.com/kindlingai/tessera/commit/c803e6e888c25c63d123544f75c6fb4c2e96103b))
* **rocm-linear:** add 128x256 BF16 prefill tile and opt-in nontemporal stores ([#2194](https://github.com/kindlingai/tessera/issues/2194)) ([a3b76b7](https://github.com/kindlingai/tessera/commit/a3b76b7218c5c7bee6b80372f642cd1baa9d7203))

## [0.6.0](https://github.com/kindlingai/tessera/compare/v0.5.12...v0.6.0) (2026-12-06)


### Features

* **attention:** scope knob tables by plan Rows and chip ([#2078](https://github.com/kindlingai/tessera/issues/2078)) ([aba35a2](https://github.com/kindlingai/tessera/commit/aba35a2db52a7d539a6d92931629ee7e49668341))
* **chat,serve:** add native Kimi-K3.1-Pro XTML rendering and response parsing ([#2176](https://github.com/kindlingai/tessera/issues/2176)) ([9bc7647](https://github.com/kindlingai/tessera/commit/9bc764743bf3f4cd14e8c875c79b5d598582f17e))
* **command:** add --guard, --probe-rules, dynamic knob re-ranking, and WASM payload stripping to tesserax tune ([#2040](https://github.com/kindlingai/tessera/issues/2040)) ([d47b925](https://github.com/kindlingai/tessera/commit/d47b9259c1ce0d748434b0948b872fed10589e5f))
* **command:** dispatch all CLI commands through Task registry and MCP ([#2056](https://github.com/kindlingai/tessera/issues/2056)) ([d03d3bf](https://github.com/kindlingai/tessera/commit/d03d3bfccf97c3fe219b228bafcc9056eed7aae3))
* **command:** improve tesserax tune profiling, cache busting, parity, and row-scoped sweeping ([#2036](https://github.com/kindlingai/tessera/issues/2036)) ([c209a4f](https://github.com/kindlingai/tessera/commit/c209a4f1d780d999bb9bff012c425543a5e01114))
* **comm:** auto-select physical collective transport and link speeds ([#1977](https://github.com/kindlingai/tessera/issues/1977)) ([da5fe21](https://github.com/kindlingai/tessera/commit/da5fe218a3fd5b9e75f000b7303082c64e597089))
* **cuda-attention:** add launch-bounds knobs and plan-Rows scoping ([#2065](https://github.com/kindlingai/tessera/issues/2065)) ([71047db](https://github.com/kindlingai/tessera/commit/71047db0014689b7ec6d88acaae7ab47e026a9ae))
* **cuda-rocm-trellis:** deterministic L2-ordered prefill MoE down projection ([#2098](https://github.com/kindlingai/tessera/issues/2098)) ([9adc9e7](https://github.com/kindlingai/tessera/commit/9adc9e7a2c08f91f3f9cad838bef87dfa8523348))
* **device-grid,rocm-linear:** scope local collective and picked-trellis knobs ([#2088](https://github.com/kindlingai/tessera/issues/2088)) ([5afa1f3](https://github.com/kindlingai/tessera/commit/5afa1f3f6a1122d579d73aaf0a69e3a65374c4c1))
* **device-grid:** implement native BF16 activation I/O for P2P collectives ([#1973](https://github.com/kindlingai/tessera/issues/1973)) ([3afc68a](https://github.com/kindlingai/tessera/commit/3afc68a171c660d719ee97116cb7ba79f3715526))
* **dflash:** support speculators v0.9 DSpark config and Kimi-K3.1 taps ([#2150](https://github.com/kindlingai/tessera/issues/2150)) ([46c0642](https://github.com/kindlingai/tessera/commit/46c06429dfca7933fa1e288077d8b2732c043269))
* **kernels,lower:** scope kernel knobs by plan Rows and chip ([#2086](https://github.com/kindlingai/tessera/issues/2086)) ([c41f6b8](https://github.com/kindlingai/tessera/commit/c41f6b8b638d560c45e7b945a2eb0c4c9c818077))
* **linear,device-linear:** scope knob tables by plan Rows and chip ([#2085](https://github.com/kindlingai/tessera/issues/2085)) ([2fb4d19](https://github.com/kindlingai/tessera/commit/2fb4d1949d6ca756e446a0c5ebeaac306ea4d59f))
* **lower,serve:** move rank row env vars to knobs and promote staging/reads flags ([#2063](https://github.com/kindlingai/tessera/issues/2063)) ([5c1a687](https://github.com/kindlingai/tessera/commit/5c1a687cf07519ff8dffe764c419cd73729dbfe2))
* **overlay:** add generic weight overlay system for float and quantized models ([#1934](https://github.com/kindlingai/tessera/issues/1934)) ([c19ec93](https://github.com/kindlingai/tessera/commit/c19ec93f1517b65fe0d5b59e16a2f08b719080de))
* **platform:** add Platform::fp16_tile, sim fp8 fallback, and CUDA build args ([#2109](https://github.com/kindlingai/tessera/issues/2109)) ([0481b1a](https://github.com/kindlingai/tessera/commit/0481b1a7d9d875d8ded66f03c8076da6cedaeec9))
* **rules:** expose hc_mix and mm_bf16_narrow knobs and plan-Rows scoping ([#2003](https://github.com/kindlingai/tessera/issues/2003)) ([35abae2](https://github.com/kindlingai/tessera/commit/35abae205a258439df1659959ea75512e188527c))
* **rules:** expose mxfp8_k32 knobs, plan-Rows scoping, and shared test helpers ([#2062](https://github.com/kindlingai/tessera/issues/2062)) ([4de4a57](https://github.com/kindlingai/tessera/commit/4de4a574ed6064f1ead9a77a6d31142b11b753df))
* **serve:** report each step's chip-model estimate in /tune/explain ([#2025](https://github.com/kindlingai/tessera/issues/2025)) ([950e897](https://github.com/kindlingai/tessera/commit/950e8977fd6e5f61bc3acbdea38acda20110b4d6))
* **serve:** report speculative acceptance in usage and metrics ([#2160](https://github.com/kindlingai/tessera/issues/2160)) ([8ea2334](https://github.com/kindlingai/tessera/commit/8ea233430150d2f1ba0d398fd30fad241ae623c8))
* **serve:** return generated token_ids from /tune/measure ([#2035](https://github.com/kindlingai/tessera/issues/2035)) ([a007df7](https://github.com/kindlingai/tessera/commit/a007df790f5397c8986ef90565198df7c5a400fc))
* **trellis:** add the E4M3 pmul1x codebook ([#2037](https://github.com/kindlingai/tessera/issues/2037)) ([57bd702](https://github.com/kindlingai/tessera/commit/57bd7020b3f91a0220ed2c0b79502aa375d9dc02))
* **trellis:** scope trellis and shared_relu2 knobs by plan Rows and chip ([#2067](https://github.com/kindlingai/tessera/issues/2067)) ([272e700](https://github.com/kindlingai/tessera/commit/272e700ca82a5db91ce78251358b89af29447efa))


### Bug Fixes

* **bundle:** apply recipe overrides to generation and tokenizer configs ([#2055](https://github.com/kindlingai/tessera/issues/2055)) ([442c150](https://github.com/kindlingai/tessera/commit/442c150998d36b2268d804c3e1d6b41ca0ee1ce8))
* **bundle:** check repack alignment against each weight's sharded axis ([#2142](https://github.com/kindlingai/tessera/issues/2142)) ([7b84996](https://github.com/kindlingai/tessera/commit/7b84996d48e46797d147ecae0911707627ab864e))
* **bundle:** confirmed bugs from the bundle audit ([#2028](https://github.com/kindlingai/tessera/issues/2028)) ([9307523](https://github.com/kindlingai/tessera/commit/9307523a5796bf67b11fe73e3a962197876fd080))
* **bundle:** detect Hy4 DFly with the same rule the config reader uses ([#2050](https://github.com/kindlingai/tessera/issues/2050)) ([20088c7](https://github.com/kindlingai/tessera/commit/20088c737dadb41d6416781218533fb0f5beecf9))
* **bundle:** read the kfly-meld sidecar header through tessera_checkpoint ([#2053](https://github.com/kindlingai/tessera/issues/2053)) ([e2e7ac1](https://github.com/kindlingai/tessera/commit/e2e7ac1e1912b1daacd8279596dc34b3880ee672))
* **chat:** read tokenizer_config chat settings in one place ([#2052](https://github.com/kindlingai/tessera/issues/2052)) ([01f648b](https://github.com/kindlingai/tessera/commit/01f648b0b979f78c8a4597a2e80a172ef8f91ab6))
* **checkpoint:** route vocab manifest overrides to model-nonexperts in plain layouts ([#2180](https://github.com/kindlingai/tessera/issues/2180)) ([255e869](https://github.com/kindlingai/tessera/commit/255e86993c5971cb629cd85459161b2a5fc572f2))
* **ci:** drop moved mla_int4_test from the engine test filter ([#2159](https://github.com/kindlingai/tessera/issues/2159)) ([04cccf6](https://github.com/kindlingai/tessera/commit/04cccf601c85ccb3d0300c8b307883e6bcde7061))
* **ci:** keep the gate green before CI finishes ([48a03a4](https://github.com/kindlingai/tessera/commit/48a03a4f9fb22a8e329ee01f2083459e7efd836f))
* **ci:** point engine_lowering_report filter at target_test ([#2169](https://github.com/kindlingai/tessera/issues/2169)) ([dc5e284](https://github.com/kindlingai/tessera/commit/dc5e284aa235a3626a0c75e05ab48b738fce7d3d))
* **codegen:** eliminate 32B local-memory spill in CUDA cos/sin ([#2172](https://github.com/kindlingai/tessera/issues/2172)) ([5baf7f4](https://github.com/kindlingai/tessera/commit/5baf7f48f73066523502a8675b22c3fab0255359))
* **codegen:** rename kernel names that C-family dialects reserve ([#2132](https://github.com/kindlingai/tessera/issues/2132)) ([b5437cd](https://github.com/kindlingai/tessera/commit/b5437cd7661725117cf0569f173499e55b285a4b))
* **command:** enable --tune switch for local tesserax tune ([#2029](https://github.com/kindlingai/tessera/issues/2029)) ([6471074](https://github.com/kindlingai/tessera/commit/6471074e3d839749322c2a2d74fee6434fbd0a10))
* **cuda-attention:** keep fast_qsa_tc preferred at &gt;=512K context ([#2113](https://github.com/kindlingai/tessera/issues/2113)) ([47a4742](https://github.com/kindlingai/tessera/commit/47a474260b83d6ab67328b0a9ed46b18f704c352))
* **cuda-linear:** fail GPU tests when the required CUDA is missing ([#2083](https://github.com/kindlingai/tessera/issues/2083)) ([ae6a9c4](https://github.com/kindlingai/tessera/commit/ae6a9c437db045253fde35241a3612b21298bab4))
* **cuda-linear:** make narrow parity plan the narrow kernel on GB10 ([#2121](https://github.com/kindlingai/tessera/issues/2121)) ([c72f64e](https://github.com/kindlingai/tessera/commit/c72f64ea6f88ed51a7e6f8f27f34bbe92c080988))
* **cuda-linear:** restore CMX_RED_THREADS and CMX_RED_MIN_BLK defaults in mxfp8_prefill.cu ([#2140](https://github.com/kindlingai/tessera/issues/2140)) ([5b0718e](https://github.com/kindlingai/tessera/commit/5b0718edcb0fd6221e95032705a4f4ae57e549b0))
* **cuda-rocm-trellis:** drop unused DtrTune::of ([#2082](https://github.com/kindlingai/tessera/issues/2082)) ([52efa73](https://github.com/kindlingai/tessera/commit/52efa73bc966e803c77b09862cf71be282ac2bbd))
* **cuda-rocm-trellis:** keep row order inside MoE pick groups ([#2038](https://github.com/kindlingai/tessera/issues/2038)) ([e12a6b8](https://github.com/kindlingai/tessera/commit/e12a6b8da4538762efac8cdbd2ec69cfe4066963))
* **cuda-rocm-trellis:** sum decode MoE picks in a fixed order ([#2013](https://github.com/kindlingai/tessera/issues/2013)) ([18c5518](https://github.com/kindlingai/tessera/commit/18c5518fbc3dd58b9fb26a3806b8ef05f509e5bc))
* **device-linear:** cost every mx8 epilogue operand, reject bad RMS eps ([#2079](https://github.com/kindlingai/tessera/issues/2079)) ([f6ec90a](https://github.com/kindlingai/tessera/commit/f6ec90a9eb48b9d751e0ddbb51483b0216cc6424))
* **device-linear:** cost grouped picked_bf16 loads and MXFP8 decode work ([#2092](https://github.com/kindlingai/tessera/issues/2092)) ([3e4d470](https://github.com/kindlingai/tessera/commit/3e4d470918e125444be91daf3735cd7619a1d598))
* **device-linear:** fail GPU tests when the required CUDA is missing ([#2118](https://github.com/kindlingai/tessera/issues/2118)) ([8a418b9](https://github.com/kindlingai/tessera/commit/8a418b9add008f21e875cc8f27dfeb37dc766388))
* **device-linear:** use BF16 W8A16 tensor cores for small-batch MXFP8 on GB10 ([#2111](https://github.com/kindlingai/tessera/issues/2111)) ([2c7b423](https://github.com/kindlingai/tessera/commit/2c7b4234923e2e9206cdc81cf9c7d77c6e360f32))
* **engine:** re-admit waiting followers on context-limit retire and speed up inflight coalesce tests ([#2167](https://github.com/kindlingai/tessera/issues/2167)) ([83a95c3](https://github.com/kindlingai/tessera/commit/83a95c3bddb3f0e8ec27d77a0e581a4ddc5e0bf2))
* **gpukit:** gate cuda/rocm-only helpers so intel publish-lint passes ([#1966](https://github.com/kindlingai/tessera/issues/1966)) ([af7ca9d](https://github.com/kindlingai/tessera/commit/af7ca9d19eb68fce7fbfcb18bbe7e3f735e30588))
* **graph:** shard coupled row matmuls that share column-split feeders ([#2161](https://github.com/kindlingai/tessera/issues/2161)) ([159f28c](https://github.com/kindlingai/tessera/commit/159f28c394b25ceb3e87309bfe692d11b545ff3d))
* **hooks:** bound host landmarks of long prompt ends ([#2022](https://github.com/kindlingai/tessera/issues/2022)) ([9ac5ab8](https://github.com/kindlingai/tessera/commit/9ac5ab8196ffc21192ff26dc4d8b7c04a49e365a))
* **hooks:** free host landmarks that no kept tail reads ([#2061](https://github.com/kindlingai/tessera/issues/2061)) ([88d326e](https://github.com/kindlingai/tessera/commit/88d326e7bae8a98f9d1da5c9def477c555fee083))
* **hooks:** remove unused Weights::of ([#2181](https://github.com/kindlingai/tessera/issues/2181)) ([231265d](https://github.com/kindlingai/tessera/commit/231265d9e5ee340628e500ad314ef3ec4aa4b56a))
* **hooks:** skip pre-commit checks on empty commits ([d9a334d](https://github.com/kindlingai/tessera/commit/d9a334dadb2da853050ba953e9ef8977b84aa923))
* **hy4:** read the Engram table keys once through Keys ([#2033](https://github.com/kindlingai/tessera/issues/2033)) ([bfc993a](https://github.com/kindlingai/tessera/commit/bfc993aac63afdf7f4aa02ba74c8c86fc9da8a9f))
* **hy4:** refuse engram_fp8_embedding=false ([#2039](https://github.com/kindlingai/tessera/issues/2039)) ([775722c](https://github.com/kindlingai/tessera/commit/775722cfce18989b0bb13ad6237298efc904b59a))
* **lower:** accept the same sum wire names as --sum-wire ([#2042](https://github.com/kindlingai/tessera/issues/2042)) ([4d094da](https://github.com/kindlingai/tessera/commit/4d094daa00406c393345e6cd8e6226ae394338ce))
* **lower:** size an expert-split mixed set from its own experts ([#2134](https://github.com/kindlingai/tessera/issues/2134)) ([2e1745d](https://github.com/kindlingai/tessera/commit/2e1745db8da3e0bd24cc1566b529ccef5faac948))
* **lower:** size widened mixed-width weight slots by their own form ([#2123](https://github.com/kindlingai/tessera/issues/2123)) ([a3952ef](https://github.com/kindlingai/tessera/commit/a3952eff09a76c34f18d39855a1fba560f8eb0f5))
* **ranks:** read --backend with the TESSERA_BACKEND names ([#2046](https://github.com/kindlingai/tessera/issues/2046)) ([1bf1001](https://github.com/kindlingai/tessera/commit/1bf1001c07bc50d0f7b74d9685aeb5f7e5dd7bb4))
* **recipe:** ask for a newer tesserax instead of picking a smaller recipe ([#2170](https://github.com/kindlingai/tessera/issues/2170)) ([30db171](https://github.com/kindlingai/tessera/commit/30db171c6c1de83bee83b06a9bdcf4761b6344e0))
* **recipe:** check safetensors header lengths in dense shard plans ([#2047](https://github.com/kindlingai/tessera/issues/2047)) ([e1db783](https://github.com/kindlingai/tessera/commit/e1db78322206690d1f620b38632025dc81d8d33e))
* **recipe:** plan exlr8 downloads with the loader's manifest reader ([#2070](https://github.com/kindlingai/tessera/issues/2070)) ([4a285a1](https://github.com/kindlingai/tessera/commit/4a285a1411e2a87c663c394fb1476c2d16467d32))
* **tune:** log throughput on parity rejections and guard non-deterministic baselines ([#2075](https://github.com/kindlingai/tessera/issues/2075)) ([a41095a](https://github.com/kindlingai/tessera/commit/a41095a28dea3fbf38613334ca0337894758ad0e))
* **vision:** read image_token_id once, on each vision config ([#2058](https://github.com/kindlingai/tessera/issues/2058)) ([4a0787d](https://github.com/kindlingai/tessera/commit/4a0787d62da47abf8b6d5482e362569a58a09ec5))


### Performance

* **attention:** optimize gfx12 verify WMMA, FP8 KV, single-pass D=256 decode, and flash staging ([#1914](https://github.com/kindlingai/tessera/issues/1914)) ([bccf572](https://github.com/kindlingai/tessera/commit/bccf5722cd8bdb9ad47a4c09f32a50928ccf8f10))
* **checkpoint,bundle:** evict read byte range and slice/parallelize stacked expert loads ([#1827](https://github.com/kindlingai/tessera/issues/1827)) ([a873ff1](https://github.com/kindlingai/tessera/commit/a873ff13753196e9d02685429738840dcd5cec3a))
* **cuda-attention:** 12-bit shared-histogram radix compaction for QSA top-k ([#2105](https://github.com/kindlingai/tessera/issues/2105)) ([0fa6f99](https://github.com/kindlingai/tessera/commit/0fa6f9916798cba7ff513f5ec341c7b83aea3734))
* **cuda-attention:** compacted float2 decode kernel for ragged delta ([#1667](https://github.com/kindlingai/tessera/issues/1667)) ([743f982](https://github.com/kindlingai/tessera/commit/743f982135b636e14c1f1ed25bad16dc2f985ff1))
* **cuda-kernels:** decode one GDN row without shared staging ([#2064](https://github.com/kindlingai/tessera/issues/2064)) ([0b41ae8](https://github.com/kindlingai/tessera/commit/0b41ae88ecd7188780c774152bdf2f6b1ba011d8))
* **cuda-kernels:** fuse HyperConn inject projection into hc_post_norm ([#1658](https://github.com/kindlingai/tessera/issues/1658)) ([6293dc2](https://github.com/kindlingai/tessera/commit/6293dc2793cd2c5a69ae986e07a6cfa6801ee707))
* **cuda-linear:** fuse sibling MXFP8 prefill projections into cuda_mm_mxfp8_128_multi ([#2060](https://github.com/kindlingai/tessera/issues/2060)) ([e1992a0](https://github.com/kindlingai/tessera/commit/e1992a09c02029a3831fb78cecedeb52a8a0d374))
* **cuda-linear:** fuse SiLU and Sigmoid epilogues into cuda_gemv_mxfp8_narrow ([#2032](https://github.com/kindlingai/tessera/issues/2032)) ([871c01d](https://github.com/kindlingai/tessera/commit/871c01d9f54d9a5ef44950cd8154c86f1b506ab6))
* **cuda-linear:** register-pipelined WW=0 k3_mul1 path for r2_pf16 prefill ([#2144](https://github.com/kindlingai/tessera/issues/2144)) ([d3097bb](https://github.com/kindlingai/tessera/commit/d3097bb73a4870e90af03eb08071f4e071034076))
* **cuda-linear:** route GB10 M=1 wide MXFP8 decode to fast_gemv_mxfp8 ([#2120](https://github.com/kindlingai/tessera/issues/2120)) ([f614cca](https://github.com/kindlingai/tessera/commit/f614ccae6fbf6c02afc5bae9ee4fc5f61792d801))
* **cuda-rocm-attention:** add ROCm WMMA listed GQA and dense QSA prefill attention ([#2177](https://github.com/kindlingai/tessera/issues/2177)) ([a4ce848](https://github.com/kindlingai/tessera/commit/a4ce8485e06a1ee3bfeb3fe455c8dea56bde3df6))
* **cuda-rocm-attention:** fuse multi-row decode conv with SiLU and RMS ([#1993](https://github.com/kindlingai/tessera/issues/1993)) ([d99df69](https://github.com/kindlingai/tessera/commit/d99df696f4c1dc891d1fc05a8e74eea891dfe0e9))
* **cuda-rocm-trellis:** group 2-3 row decode on sm_121 and fast-path small ptr_group ([#2129](https://github.com/kindlingai/tessera/issues/2129)) ([111ad4f](https://github.com/kindlingai/tessera/commit/111ad4f763e54bdf2a359c34ffbed28f116f8e49))
* **cuda-rocm-trellis:** specialize uniform f16 MoE prefill to eliminate 256B lmem spills and split active tiles ([#2171](https://github.com/kindlingai/tessera/issues/2171)) ([c76ee6e](https://github.com/kindlingai/tessera/commit/c76ee6e3f1869de3af94d85b30892c545a524b2e))
* **engine,run-device,serve:** keep warmed plans resident and warm speculative segments ([#2069](https://github.com/kindlingai/tessera/issues/2069)) ([81dbc99](https://github.com/kindlingai/tessera/commit/81dbc998972aa7205818112b65a6b17d1a3a2522))
* **engine:** coalesce identical in-flight prefixes and live-fork state ([#2117](https://github.com/kindlingai/tessera/issues/2117)) ([7594bda](https://github.com/kindlingai/tessera/commit/7594bda2d6d08d0d5767e1229c40d4e06650d59f))
* **engine:** fold small pure-prefill tail chunks into the prior chunk ([#2102](https://github.com/kindlingai/tessera/issues/2102)) ([1a68879](https://github.com/kindlingai/tessera/commit/1a68879d6cf4c29bd1d0f175f4cf82a67a5f9a05))
* **engine:** reuse kept target plan across headless MTP rounds ([#2107](https://github.com/kindlingai/tessera/issues/2107)) ([eb1021e](https://github.com/kindlingai/tessera/commit/eb1021e4d6d966a0df09e6c721cbbbf54c97d9b8))
* **metal-linear:** run lanes_metal up to 16 rows under Exact ([#2106](https://github.com/kindlingai/tessera/issues/2106)) ([edc6695](https://github.com/kindlingai/tessera/commit/edc6695fb547f254a676a23474778c7e9c5f8967))
* **metal:** run picked trellis prefill on M5 tensor ops ([#1823](https://github.com/kindlingai/tessera/issues/1823)) ([3981e28](https://github.com/kindlingai/tessera/commit/3981e28277447040a14f4cef2a2de85c596045ae))
* **rocm-kernels:** add native ROCm QSA keys, exact FP32 scorer, and radix top-k expand ([#2182](https://github.com/kindlingai/tessera/issues/2182)) ([9421376](https://github.com/kindlingai/tessera/commit/9421376255550742dcd5b1aa70f04c7216ab5a97))
* **rocm-linear,device-linear:** cooperative BF16 GEMV/MV, double-buffered WMMA, and narrow-N matmul ([#2165](https://github.com/kindlingai/tessera/issues/2165)) ([c26447f](https://github.com/kindlingai/tessera/commit/c26447feb943fe23d45ecf420dc5074e74c948d0))
* **rocm-linear:** prefetch prefill activations and curb decode over-splitting in K4 trellis MoE ([#2163](https://github.com/kindlingai/tessera/issues/2163)) ([699a152](https://github.com/kindlingai/tessera/commit/699a15254a7987159e3b7a9b10462a5c92c65d1c))
* **rocm:** add gfx12 BK=64 int4/mxfp8 WMMA and folded-scale W4A8 iu8 prefill ([#2178](https://github.com/kindlingai/tessera/issues/2178)) ([ef98f1f](https://github.com/kindlingai/tessera/commit/ef98f1f018f2007d7d9a068b15c5eec0c6f0b03f))
* **rocm:** add vectorized shape-specialized gfx12 int4, q4_0, and mxfp8 GEMV ([#1913](https://github.com/kindlingai/tessera/issues/1913)) ([fd0af9b](https://github.com/kindlingai/tessera/commit/fd0af9b4b8b86103e6b3a848f2ffb404382bf842))
* **rules:** register-pipelined 512-elem MXFP8 picked decode ([#2094](https://github.com/kindlingai/tessera/issues/2094)) ([c084bbb](https://github.com/kindlingai/tessera/commit/c084bbbd3bb1d8cc601e2f6313477cee285a4ffb))
* **shard:** K-shard replicated matmuls added into an existing AllReduce ([#2164](https://github.com/kindlingai/tessera/issues/2164)) ([136f5a7](https://github.com/kindlingai/tessera/commit/136f5a7635b57b35e163046301c26179709fe1d7))
* **speculate:** add adaptive suffix-match hybrid drafting for MTP ([#2110](https://github.com/kindlingai/tessera/issues/2110)) ([e239492](https://github.com/kindlingai/tessera/commit/e2394923b30385272cff8ee472de0a17f415aa24))
* **speculate:** download host logits only for sampled rows in batched verify ([#2015](https://github.com/kindlingai/tessera/issues/2015)) ([f2f7412](https://github.com/kindlingai/tessera/commit/f2f7412302bd22f9d1113ba048b73823df9f346e))
* **speculate:** draw sampled verify rows on the device ([#2021](https://github.com/kindlingai/tessera/issues/2021)) ([9307231](https://github.com/kindlingai/tessera/commit/930723198ae6c7e708ffa32bf4d25dd2b672f551))
* **speculate:** pick batched MTP draft depth per round from measured round times ([#2020](https://github.com/kindlingai/tessera/issues/2020)) ([6602334](https://github.com/kindlingai/tessera/commit/660233425faa7f736663a69eff63dfe30b2d7ebf))
* **trellis:** drop redundant per-thread fence in decode FC1 ([#2100](https://github.com/kindlingai/tessera/issues/2100)) ([507d2b8](https://github.com/kindlingai/tessera/commit/507d2b89559a63c702c99b2ab515022460f74f63))
* **vae,linear:** pack VAE conv weights in BF16 and add BF16 Tensor Core 3x3 conv ([#1939](https://github.com/kindlingai/tessera/issues/1939)) ([3679392](https://github.com/kindlingai/tessera/commit/3679392a54d4b6173974e6144184ff870925e873))


### Miscellaneous

* release 0.6.0 ([b751c8f](https://github.com/kindlingai/tessera/commit/b751c8f0ad77cc4b26e2f1e08fdd466d5ce50964))

## [0.5.12](https://github.com/kindlingai/tessera/compare/v0.5.11...v0.5.12) (2026-12-05)


### Features

* **hy4:** add Tencent Hy4 (hy_v4 / hy_v4_vl) 774B support ([#2017](https://github.com/kindlingai/tessera/issues/2017)) ([c543474](https://github.com/kindlingai/tessera/commit/c5434749c30a1e567d89d9613b23c16664a80831))

## [0.5.11](https://github.com/kindlingai/tessera/compare/v0.5.10...v0.5.11) (2026-12-05)


### Features

* **attention:** add int4_512 NoPE KV format and Mla64NoPe rule ([#1682](https://github.com/kindlingai/tessera/issues/1682)) ([6a831ab](https://github.com/kindlingai/tessera/commit/6a831ab68dc4d168f93ddce309cac7fc6dd9eb8f))
* **models,bundle,recipes,parity:** add GLM-5.3-Flash model family and pro6000 recipe ([#1688](https://github.com/kindlingai/tessera/issues/1688)) ([0fddd78](https://github.com/kindlingai/tessera/commit/0fddd78899fdb6588de0889713d90414d8a8b77a))
* **qwen4,dflash:** add KFly target-tap melding and BF16 KflyTapAdapter ([#2012](https://github.com/kindlingai/tessera/issues/2012)) ([0d047b0](https://github.com/kindlingai/tessera/commit/0d047b0ff94256bce6b233b2f61629f0d43a00a7))


### Bug Fixes

* **speculate:** end BatchMtp exact tails at the last delivered token ([#2006](https://github.com/kindlingai/tessera/issues/2006)) ([751f844](https://github.com/kindlingai/tessera/commit/751f8445670240c1d8fb957fc420e62640d14d8b))


### Performance

* **run-device:** copy landmark state snapshots in one transfer ([#1992](https://github.com/kindlingai/tessera/issues/1992)) ([fd60478](https://github.com/kindlingai/tessera/commit/fd6047846ed72856ba9b8caabc1f7a8852178b01))

## [0.5.10](https://github.com/kindlingai/tessera/compare/v0.5.9...v0.5.10) (2026-12-05)


### Features

* **command:** add scriptable tesserax tune command for knob tuning and profiling ([#1996](https://github.com/kindlingai/tessera/issues/1996)) ([5f8307e](https://github.com/kindlingai/tessera/commit/5f8307e1ced54cd4783b59f6c9d9bb51f27e208b))
* **rules:** expose attention decode/sunk knobs and plan-Rows scoping ([#2000](https://github.com/kindlingai/tessera/issues/2000)) ([b066a04](https://github.com/kindlingai/tessera/commit/b066a04bd3b1ec6e912fb6eed8ad1e6f220ea211))
* **rules:** expose BF16, norm_mxfp8, and relu2 tuning knobs ([#1998](https://github.com/kindlingai/tessera/issues/1998)) ([9c64a40](https://github.com/kindlingai/tessera/commit/9c64a40267def82ee997f2aa7c5eea62fa268158))
* **rules:** expose delta, fast_delta, qsa, and hc_post tuning knobs ([#1985](https://github.com/kindlingai/tessera/issues/1985)) ([a6ac4b7](https://github.com/kindlingai/tessera/commit/a6ac4b76faa3245d5e2f4517a012f597a8a529ea))
* **serve:** add --sampling-defaults to take generation_config.json values ([#1968](https://github.com/kindlingai/tessera/issues/1968)) ([b916cc4](https://github.com/kindlingai/tessera/commit/b916cc41ae91fea722b3d168af652638a69291b6))
* **speculate:** reuse stateful prefixes in BatchMtp ([#1991](https://github.com/kindlingai/tessera/issues/1991)) ([3caffd6](https://github.com/kindlingai/tessera/commit/3caffd616a4ce371c639410c8a46d0ff7e61fc2a))


### Bug Fixes

* **chat:** close gaps in Qwen4 data marks ([#1997](https://github.com/kindlingai/tessera/issues/1997)) ([e8091b0](https://github.com/kindlingai/tessera/commit/e8091b07b8047aac7c19c1bba0b7d5f0c62d63fe))
* **lower:** key chip-model estimates by every field their load reads ([#1933](https://github.com/kindlingai/tessera/issues/1933)) ([997a404](https://github.com/kindlingai/tessera/commit/997a404490bdda9482dd910f361a2cd763f1e124))


### Performance

* **hooks:** plan 65-256 launch rows in steps of 32 ([#1988](https://github.com/kindlingai/tessera/issues/1988)) ([ac19976](https://github.com/kindlingai/tessera/commit/ac19976fef32e82f49774d57b75f371faaedb844))
* **hy4:** restore fused cuda_moe_route and fuse KFly target-tap melding ([#2001](https://github.com/kindlingai/tessera/issues/2001)) ([468f5c0](https://github.com/kindlingai/tessera/commit/468f5c0649162fcef36fabbd91cedcb8a772c863))
* **metal-attention:** fused QSA block scores and top-k selection ([#2002](https://github.com/kindlingai/tessera/issues/2002)) ([29e9e77](https://github.com/kindlingai/tessera/commit/29e9e7727b0e952db4f02075377392b915bab156))

## [0.5.9](https://github.com/kindlingai/tessera/compare/v0.5.8...v0.5.9) (2026-12-04)


### Features

* **command:** run remote commands with teleport --host and path staging ([#1984](https://github.com/kindlingai/tessera/issues/1984)) ([929355d](https://github.com/kindlingai/tessera/commit/929355d881679929d2c97750eb418b4ef45876e0))
* **cuda-linear:** expose decode, prefill, and relu2 tuning knobs ([#1979](https://github.com/kindlingai/tessera/issues/1979)) ([2018962](https://github.com/kindlingai/tessera/commit/2018962d48e0203376859a6c47bd863bad3eff8c))
* **lower:** add cost-selected native activation dtype ([#1965](https://github.com/kindlingai/tessera/issues/1965)) ([9fa0f28](https://github.com/kindlingai/tessera/commit/9fa0f2812c7250d7c166a688cec3d90b336e9dc2))
* **mla,exlr8:** support shared tap gauge in MLA and strip vocab_prefix in dense_place ([#1962](https://github.com/kindlingai/tessera/issues/1962)) ([3c386ad](https://github.com/kindlingai/tessera/commit/3c386ade0d76dac95e90fb5a981be05419955e9f))
* **recipe:** add named profiles, hardware filters, and effective config inspection ([#1961](https://github.com/kindlingai/tessera/issues/1961)) ([7e2e554](https://github.com/kindlingai/tessera/commit/7e2e554d3470ed6f7cedcc1e4b6466f4b13732be))
* **rules:** expose arx_sum threshold and mm mxfp8 evict tuning knobs ([#1941](https://github.com/kindlingai/tessera/issues/1941)) ([577b8bf](https://github.com/kindlingai/tessera/commit/577b8bf69e8f01c316135ff08b2de8560780640e))
* **trellis:** make decode block counts and chunk runtime knobs ([#1938](https://github.com/kindlingai/tessera/issues/1938)) ([1c30dad](https://github.com/kindlingai/tessera/commit/1c30dadffaecae649673fe3dc34387e03dee3698))


### Bug Fixes

* **chat:** read reasoning_effort max as the top level a template has ([#1967](https://github.com/kindlingai/tessera/issues/1967)) ([2d63aa8](https://github.com/kindlingai/tessera/commit/2d63aa8de6ae1567064b661a8cc22234561da514))
* **chat:** tokenize Qwen4 message data without control tokens ([#1971](https://github.com/kindlingai/tessera/issues/1971)) ([42d17c3](https://github.com/kindlingai/tessera/commit/42d17c37c6626170ee6376fae9de3d525ed51feb))
* **hooks:** saturate top_k at u32 in the rank broadcast ([#1978](https://github.com/kindlingai/tessera/issues/1978)) ([27fc413](https://github.com/kindlingai/tessera/commit/27fc4131b8ba93ae8e27eba3f4bb8507b7c3bcc0))
* **hooks:** scale native activation prefill probe by MoE sparsity ([#1976](https://github.com/kindlingai/tessera/issues/1976)) ([2e0a45f](https://github.com/kindlingai/tessera/commit/2e0a45f2af17bc3e497df145c130ca73e64831df))


### Performance

* **bundle:** keep Inkling-2 KV rows in BF16 by default ([#1910](https://github.com/kindlingai/tessera/issues/1910)) ([9f07a86](https://github.com/kindlingai/tessera/commit/9f07a86c94ecb44898439253adf118504f707b68))
* **cuda-linear:** add SM-scaled split-K candidates for narrow-N BF16 prefill ([#1943](https://github.com/kindlingai/tessera/issues/1943)) ([922e05f](https://github.com/kindlingai/tessera/commit/922e05f19982f73172b63bb4931730850012f7e8))
* **cuda-linear:** enable cuda_hc_up_mix_mxfp8 for K % 256 == 0 with 4-lane K&lt;=256 decode ([#1899](https://github.com/kindlingai/tessera/issues/1899)) ([7925799](https://github.com/kindlingai/tessera/commit/792579905095dfae4195e31a252a135a2b4b1069))
* **device-linear:** prefer 64x128 BF16 matmul over 64x64 for F32 activations ([#1942](https://github.com/kindlingai/tessera/issues/1942)) ([2610e98](https://github.com/kindlingai/tessera/commit/2610e9880a851ed7a74ec4a5947d98dc777422db))
* **device-linear:** warp-coalesced 256-K MXFP8 slab loader for grouped BF16 MoE ([#1963](https://github.com/kindlingai/tessera/issues/1963)) ([a12817f](https://github.com/kindlingai/tessera/commit/a12817f45117673e6e4f49ac1d3f737440920497))
* **models-dense:** add digest cache and thread cap to kernels_test ([#1964](https://github.com/kindlingai/tessera/issues/1964)) ([6eb6020](https://github.com/kindlingai/tessera/commit/6eb602033681670bb3b57c54547955ef3845c24b))
* **publish:** parallelize lint emit once per package and preserve mtimes ([#1960](https://github.com/kindlingai/tessera/issues/1960)) ([55d1bf2](https://github.com/kindlingai/tessera/commit/55d1bf28588556f66f1b0bb2452a93217cdb6cb3))
* **qsa:** add incremental block-key cache with 3D M-RoPE and BF16 TC ([#1908](https://github.com/kindlingai/tessera/issues/1908)) ([b00c7b9](https://github.com/kindlingai/tessera/commit/b00c7b9e69cc281e2730270982717501848ced4f))
* **rules:** fuse small-batch CUDA BF16 SwiGLU gate+up projections ([#1918](https://github.com/kindlingai/tessera/issues/1918)) ([af39c75](https://github.com/kindlingai/tessera/commit/af39c756593da190a775a2192838950eb74e90c3))

## [0.5.8](https://github.com/kindlingai/tessera/compare/v0.5.7...v0.5.8) (2026-12-04)


### Features

* **bundle:** load the Inkling-2 vision tower ([#1928](https://github.com/kindlingai/tessera/issues/1928)) ([1bcc24c](https://github.com/kindlingai/tessera/commit/1bcc24c413375b5b1d1ad77f37885db7c5793e47))
* **bundle:** register non-looped Inkling-2 architecture spots ([#1598](https://github.com/kindlingai/tessera/issues/1598)) ([8c85d81](https://github.com/kindlingai/tessera/commit/8c85d8148265f94d05bc8ba3adc932dea81c5b58))
* **command:** drive built-in model routing and chat from embedded route.js ([#1922](https://github.com/kindlingai/tessera/issues/1922)) ([93d8b8d](https://github.com/kindlingai/tessera/commit/93d8b8d462c69a3062850af8d5e7fd04a9ed5cb1))
* **engine:** add batch:decode_steps for answer-only steps after prompt rows ([#1886](https://github.com/kindlingai/tessera/issues/1886)) ([ffed275](https://github.com/kindlingai/tessera/commit/ffed2757dd4d79470fcb5471e1327df43e2a9297))
* **flux2:** add LoRA adapter loading, weight merging, and --lora CLI support ([#1909](https://github.com/kindlingai/tessera/issues/1909)) ([739e267](https://github.com/kindlingai/tessera/commit/739e2670f8c0dfb399b1555ec0fbbaf9d3ec0138))
* **flux2:** support sharded transformers, dynamic offload, and CFG for FLUX.2-klein-9B ([#1904](https://github.com/kindlingai/tessera/issues/1904)) ([b30e106](https://github.com/kindlingai/tessera/commit/b30e106ca54fd62d3e740f5f5a1e340253c33a4c))
* **models:** add Inkling-2 vision tower graph ([#1912](https://github.com/kindlingai/tessera/issues/1912)) ([073d4e2](https://github.com/kindlingai/tessera/commit/073d4e2e67ae8de18a337c7503a56d21b34d53c2))
* **models:** splice visual embeddings into Inkling-2 ([#1915](https://github.com/kindlingai/tessera/issues/1915)) ([7a965c8](https://github.com/kindlingai/tessera/commit/7a965c8f9c5e2d0c2e505860d55f8728479e3d65))
* **recipe:** add flux2-klein-9b built-in recipe and catalog entry ([#1903](https://github.com/kindlingai/tessera/issues/1903)) ([11a3d18](https://github.com/kindlingai/tessera/commit/11a3d18ab5039d11e26e66c71ab58de4acd8a60f))
* **rules:** expose trellis_relu2, resid_gate, and picked_bf16 tuning knobs ([#1935](https://github.com/kindlingai/tessera/issues/1935)) ([6d94b3b](https://github.com/kindlingai/tessera/commit/6d94b3ba5770003e9ccff9c1f0766fb9b2b7ea36))
* **script:** support TypeScript (.ts/.mts) via tessera-quickjs-wasm 0.1.1590002 ([#1930](https://github.com/kindlingai/tessera/issues/1930)) ([7f5ad81](https://github.com/kindlingai/tessera/commit/7f5ad81f49f845cd4c1776a2ef4783b471d3b2ef))
* **tasks:** encode images for the Inkling-2 vision tower ([#1917](https://github.com/kindlingai/tessera/issues/1917)) ([8ca1162](https://github.com/kindlingai/tessera/commit/8ca11623c5a580ce9d27b33e709dda02416a2752))
* **tesserax:** add guarded host memory compaction ([#1750](https://github.com/kindlingai/tessera/issues/1750)) ([3da1693](https://github.com/kindlingai/tessera/commit/3da169398865022f0c9cfd2ec0c3495941f1b313))


### Bug Fixes

* **ci:** show failing job and compiler errors clearly in success check run ([#1709](https://github.com/kindlingai/tessera/issues/1709)) ([59b9f54](https://github.com/kindlingai/tessera/commit/59b9f545520866ff0a2038455d34575570f7c822))
* **codegen:** preserve u64 types in kernel locals and kept-row offsets ([#1902](https://github.com/kindlingai/tessera/issues/1902)) ([8137f61](https://github.com/kindlingai/tessera/commit/8137f61607f349c8d72b0f79f8a79046f1a1f8fb))
* **command:** sync models::table intro with README.md ([#1921](https://github.com/kindlingai/tessera/issues/1921)) ([f1e0ccf](https://github.com/kindlingai/tessera/commit/f1e0ccf3e1811fc429149595d58bc65c9e646b7e))
* **cuda-rocm-trellis:** expose ptr_cast_bf16 on pre-Blackwell CUDA arches ([#1927](https://github.com/kindlingai/tessera/issues/1927)) ([0ed9487](https://github.com/kindlingai/tessera/commit/0ed94870c4099b57b8cc6ea899a55ce7884aef27))
* **hooks:** give a seed the same tokens on host and device ([#1925](https://github.com/kindlingai/tessera/issues/1925)) ([0dcfd32](https://github.com/kindlingai/tessera/commit/0dcfd32f3d857f9f06b8872b921b2fc1bc84de24))


### Performance

* **cuda-attention:** prevent K/V loop unrolling spill in tessera_gqa256_f32_fp8 ([#1923](https://github.com/kindlingai/tessera/issues/1923)) ([5c4fe5c](https://github.com/kindlingai/tessera/commit/5c4fe5c19e6a53de0be675939e74687e1c0c5154))
* **cuda-linear:** scale relu2 prefill bm128 threshold by global experts ([#1897](https://github.com/kindlingai/tessera/issues/1897)) ([d308768](https://github.com/kindlingai/tessera/commit/d30876819c53982af96b83a42da21971182596d4))
* **cuda-linear:** use cp.async zero-fill in r2p_cp_btab ([#1895](https://github.com/kindlingai/tessera/issues/1895)) ([6521191](https://github.com/kindlingai/tessera/commit/6521191cfebe3fe67b2e5998052b3494307987e5))
* **cuda-rocm-trellis:** enable FP16 fused MoE prefill and mul1 kernels on pre-Blackwell GPUs ([#1929](https://github.com/kindlingai/tessera/issues/1929)) ([0aea643](https://github.com/kindlingai/tessera/commit/0aea643ed713f92ded9e5da8cde8a45c7b35636c))
* **cuda-rocm-trellis:** specialize k3_mul1 and k4_mul1 fused MoE decode kernels ([#1932](https://github.com/kindlingai/tessera/issues/1932)) ([aea82d4](https://github.com/kindlingai/tessera/commit/aea82d4c99d03f6fb6b90a9d3dd34aa4c25a9b1f))
* **device:** shift sequentially in decode_k2_mul1_half ([#1896](https://github.com/kindlingai/tessera/issues/1896)) ([14c5f7b](https://github.com/kindlingai/tessera/commit/14c5f7b7a08a54dca147426a3819046233231597))
* **device:** transpose MXFP8 tile scales into sb4 words for Blackwell QMMA.SF ([#1862](https://github.com/kindlingai/tessera/issues/1862)) ([2e70903](https://github.com/kindlingai/tessera/commit/2e7090386662b12dc222016fbf60c4219de33d4f))
* **engine:** use Linux WILLNEED for small PLE batches and skip warm thread on cached decode ([#1920](https://github.com/kindlingai/tessera/issues/1920)) ([f78bdc5](https://github.com/kindlingai/tessera/commit/f78bdc5625886ae16a6bd54f61f5e13b7b3a897e))
* **rules:** add MXFP8 weight support to cuda_gdn_ab ([#1898](https://github.com/kindlingai/tessera/issues/1898)) ([3a98975](https://github.com/kindlingai/tessera/commit/3a9897586d2f32e4797d3cd43910bf67ea415f39))
* **rules:** enable L2 caching and rn=2 in CUDA picked MXFP8 decode ([#1911](https://github.com/kindlingai/tessera/issues/1911)) ([595496e](https://github.com/kindlingai/tessera/commit/595496e7fa38a605f63af911e96df797cd6d4616))

## [0.5.7](https://github.com/kindlingai/tessera/compare/v0.5.6...v0.5.7) (2026-12-04)


### Bug Fixes

* **build:** rebuild crates when include_dir folders gain or lose files ([#1893](https://github.com/kindlingai/tessera/issues/1893)) ([dadece1](https://github.com/kindlingai/tessera/commit/dadece132507afbbf0894c7855b7c4ae0675f6d7))
* **checkpoint:** wrap standalone exlr8-mtp.safetensors through Quant to split fused 3D experts ([#1892](https://github.com/kindlingai/tessera/issues/1892)) ([373ffd5](https://github.com/kindlingai/tessera/commit/373ffd5a5412206ff0a03acb3e247495215f70d6))
* **engine:** pick on device only with one token and logits output ([#1874](https://github.com/kindlingai/tessera/issues/1874)) ([22c1e0a](https://github.com/kindlingai/tessera/commit/22c1e0a3bb4c4172e5cd9702335b134e7c88d3a7))
* **kernels:** keep the argmax peaks_chunk grid within u32 thread ids ([#1877](https://github.com/kindlingai/tessera/issues/1877)) ([4238eff](https://github.com/kindlingai/tessera/commit/4238eff505a0268765be67e1c682d6c741bbf65d))
* **lower:** refuse partial launch masks on entries past 32 outputs ([#1878](https://github.com/kindlingai/tessera/issues/1878)) ([814991a](https://github.com/kindlingai/tessera/commit/814991ab3d10438bb42f0390788bf8ad5864b48c))


### Performance

* **cuda-rocm-attention:** run inner slot passes of flash blocks in parallel ([#1833](https://github.com/kindlingai/tessera/issues/1833)) ([3bd2a9d](https://github.com/kindlingai/tessera/commit/3bd2a9d9069c26b1816e9ff269f2351d13830506))
* **cuda-trellis:** fuse Exact picked MoE prefill with f16 operands ([#1884](https://github.com/kindlingai/tessera/issues/1884)) ([ac9755c](https://github.com/kindlingai/tessera/commit/ac9755cfb9133bb073f26487cab30366eadb5780))
* **device-linear:** double-buffer raw MXFP8 weights and dequant directly into MMA registers ([#1894](https://github.com/kindlingai/tessera/issues/1894)) ([ca4c89f](https://github.com/kindlingai/tessera/commit/ca4c89f6b5d832b7fe7d2f34f96ae62681988aac))
* **rules:** cap cuda_picked_bf16 max_rows to yield batched MoE to grouped TC ([#1885](https://github.com/kindlingai/tessera/issues/1885)) ([bafb561](https://github.com/kindlingai/tessera/commit/bafb561671edec42c42d1e3d418de28769911b50))

## [0.5.6](https://github.com/kindlingai/tessera/compare/v0.5.5...v0.5.6) (2026-12-04)


### Features

* **bundle:** repack 3D MoE expert weights under --weight-dtype mxfp8 ([#1871](https://github.com/kindlingai/tessera/issues/1871)) ([c834e68](https://github.com/kindlingai/tessera/commit/c834e68b89f79d3994cf5d6356d128ab3beb1d4b))
* **bundle:** wire native Qwen4 MTP loader ([#1858](https://github.com/kindlingai/tessera/issues/1858)) ([812e050](https://github.com/kindlingai/tessera/commit/812e050e7c0c3655fc9b1467c544a32ee9368244))
* **models,parity:** add Qwen4-35B-A3B preset, shard and parity tests ([#1844](https://github.com/kindlingai/tessera/issues/1844)) ([dd43e67](https://github.com/kindlingai/tessera/commit/dd43e671f7e8135726cbcc10eca9a3baba2d2465))
* **models,speculate:** add native Qwen4 MTP stepper and dual-width chaining ([#1846](https://github.com/kindlingai/tessera/issues/1846)) ([3892192](https://github.com/kindlingai/tessera/commit/3892192fadc7baf39d4e9abedcb26a538100bd73))
* **serve:** accept chat_template_kwargs.preserve_thinking ([#1843](https://github.com/kindlingai/tessera/issues/1843)) ([2d417cb](https://github.com/kindlingai/tessera/commit/2d417cbeec748b6934222ad0bc872f7ee1683431))
* **serve:** bound Inkling thinking with a budget instead of a ban ([#1825](https://github.com/kindlingai/tessera/issues/1825)) ([d296433](https://github.com/kindlingai/tessera/commit/d2964331941c4266bbd66a3fa2f1bc426133dcd6))


### Bug Fixes

* **cuda-attention:** define missing delta_tile_32x32 helper in fast_delta.cu ([#1826](https://github.com/kindlingai/tessera/issues/1826)) ([47c8bcd](https://github.com/kindlingai/tessera/commit/47c8bcdb51d0630a2c9f8062bd3df639ff811b26))
* **cuda-attention:** support 3D M-RoPE in fast_qsa_keys ([#1842](https://github.com/kindlingai/tessera/issues/1842)) ([6d59fe1](https://github.com/kindlingai/tessera/commit/6d59fe1918843f94adc3cfd4df54cd55cc799a7a))
* **frontend:** support qwen4 exlr8 manifest, 2D quant slicing, and shared experts ([#1845](https://github.com/kindlingai/tessera/issues/1845)) ([de1f5b8](https://github.com/kindlingai/tessera/commit/de1f5b83d204c8188b48bc9a6b6bf58ce2a23ba6))
* **speculate:** disable partial prefix reuse in BatchMtp for stateful targets ([#1852](https://github.com/kindlingai/tessera/issues/1852)) ([f143679](https://github.com/kindlingai/tessera/commit/f14367928cd2725ac7d1cd7809c7055112912b9e))


### Performance

* **arx:** pipeline row-major all_gather across 16 pieces ([#1882](https://github.com/kindlingai/tessera/issues/1882)) ([95242de](https://github.com/kindlingai/tessera/commit/95242de2f63eefe6b441c7541a76cccf0c4bfb10))
* **cuda-attention:** add BF16 Tensor-Core fast_qsa_batch scorer under Compute::Bf16 ([#1853](https://github.com/kindlingai/tessera/issues/1853)) ([9a89eef](https://github.com/kindlingai/tessera/commit/9a89eefe2a85e1a623156ad94e3dced22d9ffc78))
* **cuda-linear:** 1D TMA tiled X/xs loads for Blackwell MXFP8 prefill ([#1848](https://github.com/kindlingai/tessera/issues/1848)) ([67747c7](https://github.com/kindlingai/tessera/commit/67747c76bad4cdf5cca238966f9bdb8f6d0aa918))
* **cuda-linear:** add split-K MXFP8 prefill for trellis_shared_relu2 ([#1850](https://github.com/kindlingai/tessera/issues/1850)) ([973479f](https://github.com/kindlingai/tessera/commit/973479f14aa224bc2ebaccb0dfc22281721bb6ba))
* **cuda-linear:** enable 2-way split-K for small-tile trellis_shared_relu2 down prefill ([#1863](https://github.com/kindlingai/tessera/issues/1863)) ([f1de428](https://github.com/kindlingai/tessera/commit/f1de428c6d0801f6729d5916b15f49110b9fdb5e))
* **cuda-linear:** specialize NT=16 partial-tile MMA for the ReLU^2 prefill down projection ([#1849](https://github.com/kindlingai/tessera/issues/1849)) ([7d315ff](https://github.com/kindlingai/tessera/commit/7d315fffcefbb1cc0ffc6be4141f644688575004))
* **cuda-linear:** specialize shared-memory histogram path in r2_pf_group ([#1859](https://github.com/kindlingai/tessera/issues/1859)) ([1443767](https://github.com/kindlingai/tessera/commit/14437673a8cd8cb7233cada8e4a4b67972c64d6b))
* **cuda-rocm-attention:** fuse three sibling row1 conv+silu+rms ops on CUDA ([#1868](https://github.com/kindlingai/tessera/issues/1868)) ([70667e4](https://github.com/kindlingai/tessera/commit/70667e4f8af3393664bfdefe255e3cf5029bb7a4))
* **cuda-rocm-attention:** support picked QSA key lists in decode_sunk ([#1856](https://github.com/kindlingai/tessera/issues/1856)) ([195338d](https://github.com/kindlingai/tessera/commit/195338d53404a591c5a941c7b709c87fb4d57afa))
* **device-linear:** accept F32 activations in grouped BF16 MoE GEMM ([#1851](https://github.com/kindlingai/tessera/issues/1851)) ([e6ec8da](https://github.com/kindlingai/tessera/commit/e6ec8da254f81f290350e3c5ac30c8167eaeefde))
* **device-linear:** async 128-bit MXFP8 loads in grouped MoE GEMM ([#1881](https://github.com/kindlingai/tessera/issues/1881)) ([5ccf358](https://github.com/kindlingai/tessera/commit/5ccf358ba7c54af152f32c50927079984af411fe))
* **device-linear:** emit native BF16 outputs from multi-output MXFP8 matmuls ([#1883](https://github.com/kindlingai/tessera/issues/1883)) ([c0faeb2](https://github.com/kindlingai/tessera/commit/c0faeb2422aceb1d0854badb84a991f45564af56))
* **device-linear:** support MXFP8 weights in grouped MoE Tensor-Core GEMM ([#1869](https://github.com/kindlingai/tessera/issues/1869)) ([39fa564](https://github.com/kindlingai/tessera/commit/39fa564ecb8dfdece47078d83e164e3f3638ee17))
* **device:** use PRMT byte-extract for k2 mul1 MXFP8 prefill decode ([#1860](https://github.com/kindlingai/tessera/issues/1860)) ([472a8c0](https://github.com/kindlingai/tessera/commit/472a8c0168a4aefaba5a10334169cc0b16bc7cbc))
* **engine:** overlap PLE cache warming with MTP drafting and lowering ([#1864](https://github.com/kindlingai/tessera/issues/1864)) ([770b1f8](https://github.com/kindlingai/tessera/commit/770b1f8ba8932adde74dec8bbcf41cba0a2e7d6f))
* **rules:** add CUDA multi-output BF16 decode GEMV ([#1855](https://github.com/kindlingai/tessera/issues/1855)) ([c334e11](https://github.com/kindlingai/tessera/commit/c334e1127712df6e580dc0c7f473eac86bc41e0d))
* **rules:** add CUDA warp-cooperative BF16 picked MoE decode kernels ([#1854](https://github.com/kindlingai/tessera/issues/1854)) ([6068d7c](https://github.com/kindlingai/tessera/commit/6068d7c6b4a72dde8712a7511f1f92b8e9c5324b))
* **rules:** compact trellis_relu2 decode btab layout by active tile rows ([#1875](https://github.com/kindlingai/tessera/issues/1875)) ([3145b28](https://github.com/kindlingai/tessera/commit/3145b28bba434da0a8fc5773b37b53426fd7a4cb))
* **rules:** double-buffer dual-output k2 mul1 decode in trellis_relu2 ([#1861](https://github.com/kindlingai/tessera/issues/1861)) ([2fcf6b6](https://github.com/kindlingai/tessera/commit/2fcf6b60c3ab876c60d7948e61ec02c004b312f2))
* **rules:** extend CUDA BF16 multi-output GEMV to small batches (rows 2..=8) ([#1876](https://github.com/kindlingai/tessera/issues/1876)) ([4687ab4](https://github.com/kindlingai/tessera/commit/4687ab458a148c373c7a8d9301bb1982aafc1108))
* **rules:** extend CUDA GDN decay/rate GEMV to small batches (rows 2..=8) ([#1879](https://github.com/kindlingai/tessera/issues/1879)) ([3edd91c](https://github.com/kindlingai/tessera/commit/3edd91cd6910fc3776a6939a6e2c50cb31f6db33))
* **rules:** extend grouped 3-way split-K in trellis_relu2 decode to medium batches ([#1880](https://github.com/kindlingai/tessera/issues/1880)) ([d0441db](https://github.com/kindlingai/tessera/commit/d0441dbed5a9495ff51922633eda4e238b977c0f))
* **rules:** fuse BF16 picked down_proj and weighted mix on CUDA ([#1857](https://github.com/kindlingai/tessera/issues/1857)) ([c716776](https://github.com/kindlingai/tessera/commit/c7167769b96650d0bb7a7daf7a04de89d0c82747))
* **rules:** fuse GDN decay and rate BF16 decode GEMVs on CUDA ([#1865](https://github.com/kindlingai/tessera/issues/1865)) ([9bd04a5](https://github.com/kindlingai/tessera/commit/9bd04a568d07d9fa03cb9b547c2aa59a07fd159e))
* **rules:** fuse QSA indexer Q norm+RoPE and K scatter into kv_norm_scatter ([#1873](https://github.com/kindlingai/tessera/issues/1873)) ([fc28e5c](https://github.com/kindlingai/tessera/commit/fc28e5c895936535aadf831294321874a92ba586))
* **rules:** stream 128-bit MXFP8 weight loads in CUDA picked MoE decode ([#1872](https://github.com/kindlingai/tessera/issues/1872)) ([9fe5dc8](https://github.com/kindlingai/tessera/commit/9fe5dc8e836e7da48eb3a6c7339b89fbb5adb35d))
* **rules:** support 256-dim zero-centered partial RoPE/M-RoPE in kv_norm_scatter ([#1867](https://github.com/kindlingai/tessera/issues/1867)) ([155ced3](https://github.com/kindlingai/tessera/commit/155ced3907847344adb59a546304fe592aec966b))
* **rules:** support MXFP8 weights in CUDA picked MoE decode kernels ([#1870](https://github.com/kindlingai/tessera/issues/1870)) ([51f67e1](https://github.com/kindlingai/tessera/commit/51f67e10207e79caa5adae9dd8dd8f619d1a1cf3))
* **run-device:** draw sampled tokens on CUDA devices ([#1811](https://github.com/kindlingai/tessera/issues/1811)) ([4abddd3](https://github.com/kindlingai/tessera/commit/4abddd309964a5f2d3f58303b810dce373e7b3fe))
* **trellis:** fuse clamped SwiGLU post-ops in picked trellis decode and MoE prefill ([#1555](https://github.com/kindlingai/tessera/issues/1555)) ([2673b4b](https://github.com/kindlingai/tessera/commit/2673b4b921e972210eab265c8997984c2455d494))

## [0.5.5](https://github.com/kindlingai/tessera/compare/v0.5.4...v0.5.5) (2026-12-04)


### Features

* **bundle:** load sharded Qwen4 PLE embedding tables ([#1818](https://github.com/kindlingai/tessera/issues/1818)) ([f5f9d81](https://github.com/kindlingai/tessera/commit/f5f9d81ff6c0448882d88cef81a51b7f43b4df51))
* **chat,bundle,recipe:** fall back to tokenizer-compat/chat_template.jinja ([#1835](https://github.com/kindlingai/tessera/issues/1835)) ([6235080](https://github.com/kindlingai/tessera/commit/62350809714ba4b384180dc71b472b61bf04fb0c))
* **chat:** support compact think tags and off/xhigh reasoning effort ([#1812](https://github.com/kindlingai/tessera/issues/1812)) ([e93c57c](https://github.com/kindlingai/tessera/commit/e93c57ced6056f4b93ccc0e9f279bea342069519))
* **engine:** restore shared prompt prefixes of stateful models on any slot ([#1721](https://github.com/kindlingai/tessera/issues/1721)) ([507f177](https://github.com/kindlingai/tessera/commit/507f1774e148a6668ec1803fe9d023347ec4cf8b))
* **models,bundle:** add Qwen4 MoE and multi-layer PLE support ([#1803](https://github.com/kindlingai/tessera/issues/1803)) ([dd5b85f](https://github.com/kindlingai/tessera/commit/dd5b85fde586cc9c6296c8b121b1e36c57197bbf))
* **models,bundle:** add Qwen4 vision and 3D M-RoPE multimodal support ([#1807](https://github.com/kindlingai/tessera/issues/1807)) ([cdb67c3](https://github.com/kindlingai/tessera/commit/cdb67c3a88455654bb31e83ded3c457632d17aee))
* **platform:** add hardware-accurate offline Platform presets ([#1830](https://github.com/kindlingai/tessera/issues/1830)) ([7cbeadd](https://github.com/kindlingai/tessera/commit/7cbeaddeb538c6744d9ae6070a836b401df218df))
* **script:** run QuickJS scripts in wasm via bundled tessera-quickjs-wasm ([#1712](https://github.com/kindlingai/tessera/issues/1712)) ([e37df31](https://github.com/kindlingai/tessera/commit/e37df31b18e5cea71af8793a09454f111fce5ff2))
* **tokenize,recipe:** fall back to tokenizer-compat/tokenizer.json ([#1808](https://github.com/kindlingai/tessera/issues/1808)) ([eabeaa0](https://github.com/kindlingai/tessera/commit/eabeaa0b52cf871897ece5b5ab8830f0ea20620b))


### Bug Fixes

* **chat:** parse an Inkling-2 call that opens inside a text block ([#1821](https://github.com/kindlingai/tessera/issues/1821)) ([1f4f149](https://github.com/kindlingai/tessera/commit/1f4f14926eaf186d4e9636ac3ad4e1cbe9665334))
* **chat:** print tojson floats as Python json.dumps does ([#1779](https://github.com/kindlingai/tessera/issues/1779)) ([a84c514](https://github.com/kindlingai/tessera/commit/a84c5147dce9f8898eeab6d1907426625199b233))
* **gpukit:** read exact gcnArchName on ROCm via hipGetDevicePropertiesR0600 ([#1829](https://github.com/kindlingai/tessera/issues/1829)) ([babe375](https://github.com/kindlingai/tessera/commit/babe37561ca2048520252018e8409509ae166739))
* **platform,kv:** match macOS sysctlbyname extern signature ([#1817](https://github.com/kindlingai/tessera/issues/1817)) ([fc9405c](https://github.com/kindlingai/tessera/commit/fc9405c725bb286a26b5a1dd38fce535b427da58))


### Performance

* **attention:** let listed_split read bf16 keys and values ([#1804](https://github.com/kindlingai/tessera/issues/1804)) ([13321b9](https://github.com/kindlingai/tessera/commit/13321b96ca86ca5c73708f1e8b381cf4e14eb1b2))
* **comm,device-grid:** 2-hop in-network 4-rank ARX ring reduce-scatter ([#1837](https://github.com/kindlingai/tessera/issues/1837)) ([2ab9a22](https://github.com/kindlingai/tessera/commit/2ab9a22d9cc969ff33c7533e9da6c08d54539638))
* **cuda-linear:** add fused prefill ReLU^2 rotated trellis MoE kernels and rule ([#1820](https://github.com/kindlingai/tessera/issues/1820)) ([ff326a9](https://github.com/kindlingai/tessera/commit/ff326a9fad5d166660c556140baf816663228e4d))
* **cuda-linear:** eliminate Blackwell register spills in mxfp8_prefill and shared_relu2 ([#1813](https://github.com/kindlingai/tessera/issues/1813)) ([5fd81d1](https://github.com/kindlingai/tessera/commit/5fd81d16f35c20bb0944c857f7f839c2ac062b9c))
* **cuda-linear:** specialize NT=16 partial-tile MMA for the ReLU^2 prefill up projection ([#1834](https://github.com/kindlingai/tessera/issues/1834)) ([28201f2](https://github.com/kindlingai/tessera/commit/28201f24e656381680008ca347b73727396c5fee))
* **cuda-rocm-attention:** zero-spill FP8 flash_sunk and register-resident Q for D=128 ([#1810](https://github.com/kindlingai/tessera/issues/1810)) ([71ea2cb](https://github.com/kindlingai/tessera/commit/71ea2cb4e0aac84e24953139490cfcccdad298e7))
* **engine:** pick banned greedy rows from device ids without a mask port ([#1822](https://github.com/kindlingai/tessera/issues/1822)) ([2a07818](https://github.com/kindlingai/tessera/commit/2a078188ab688cce22b958a48e74e4158078f774))
* **graph,rules:** shard EP post-down expert norms on axis 0 and skip unowned slots in rms_gather_mix ([#1814](https://github.com/kindlingai/tessera/issues/1814)) ([3891aca](https://github.com/kindlingai/tessera/commit/3891acaa797c520b2aa48d24a6b87ccbc082fed9))
* **metal-attention:** pick Metal decode attention and its splits by cost ([#1787](https://github.com/kindlingai/tessera/issues/1787)) ([25be432](https://github.com/kindlingai/tessera/commit/25be432eaaabf2f1e75c4c693eca08418469d9e1))
* **rules:** add fused CUDA ReLU^2 rotated trellis MoE decode kernels ([#1824](https://github.com/kindlingai/tessera/issues/1824)) ([5350bfa](https://github.com/kindlingai/tessera/commit/5350bfa035bace86a647891f610e85332992729e))
* **rules:** add vectorized CUDA resid_gate_norm prefill kernel ([#1815](https://github.com/kindlingai/tessera/issues/1815)) ([e91f85c](https://github.com/kindlingai/tessera/commit/e91f85ceff6bb70415ee7de259bcb2971856ba36))
* **rules:** fuse gather and skip unowned EP slots in decode rms_scale_mix ([#1816](https://github.com/kindlingai/tessera/issues/1816)) ([4f75aaf](https://github.com/kindlingai/tessera/commit/4f75aaf0d0a7b17691a9e72f1f5e6b2793c0a410))
* **rules:** tune ReLU^2 trellis MoE decode split-K and prefill bm128 launch policy ([#1832](https://github.com/kindlingai/tessera/issues/1832)) ([044cb58](https://github.com/kindlingai/tessera/commit/044cb58509bb939f550231506bc1a5a5102da7fa))

## [0.5.4](https://github.com/kindlingai/tessera/compare/v0.5.3...v0.5.4) (2026-12-03)


### Features

* **ir,attention:** support 3D M-RoPE in QSA block indexer ([#1798](https://github.com/kindlingai/tessera/issues/1798)) ([2e3f6c2](https://github.com/kindlingai/tessera/commit/2e3f6c2d3621ffd7966a000ce6bd28cf9d04ca46))


### Bug Fixes

* **lower:** canonicalize crossing-op schedule order across ranks ([#1799](https://github.com/kindlingai/tessera/issues/1799)) ([f131ce9](https://github.com/kindlingai/tessera/commit/f131ce9349cdf3a9e985627cd2657910fd8a5ce2))
* **recipe:** fetch the vision and audio tower sidecars of exlr8 releases ([#1795](https://github.com/kindlingai/tessera/issues/1795)) ([ff470f9](https://github.com/kindlingai/tessera/commit/ff470f9dc9d078da99f05bcb64019c0df5e8929c))


### Performance

* **cuda-linear:** add warp-cooperative direct and grouped CUDA picked_mxfp4 kernels ([#1791](https://github.com/kindlingai/tessera/issues/1791)) ([cb2df6e](https://github.com/kindlingai/tessera/commit/cb2df6efbfe6ecf5ca5d2336709245ea6b3f34c4))
* **graph:** coalesce paired MoE AllReduce sums into one collective ([#1805](https://github.com/kindlingai/tessera/issues/1805)) ([8031089](https://github.com/kindlingai/tessera/commit/8031089d1b1d56dbd09225a65a0b3348097d8a38))
* **rules:** add single-CTA CUDA resid_gate_small decode kernel ([#1802](https://github.com/kindlingai/tessera/issues/1802)) ([cd2caa7](https://github.com/kindlingai/tessera/commit/cd2caa7a8191c0dc661f66f85e0d108d53fa1845))

## [0.5.3](https://github.com/kindlingai/tessera/compare/v0.5.2...v0.5.3) (2026-12-03)


### Features

* **rocm:** add RDNA4 (gfx1200/gfx1201) platform, WMMA, FP8, and DPP support ([#1724](https://github.com/kindlingai/tessera/issues/1724)) ([610641b](https://github.com/kindlingai/tessera/commit/610641b0213307dd9dfa74531044ed35f6756e81))


### Bug Fixes

* **publish:** leave crates with git dependencies off crates.io ([#1794](https://github.com/kindlingai/tessera/issues/1794)) ([97cfc9a](https://github.com/kindlingai/tessera/commit/97cfc9ade795b48c1ec3f7fcdde882b84c2eccfb))

## [0.5.2](https://github.com/kindlingai/tessera/compare/v0.5.1...v0.5.2) (2026-12-03)


### Features

* **command:** draw results as Tern views ([#1685](https://github.com/kindlingai/tessera/issues/1685)) ([5bda462](https://github.com/kindlingai/tessera/commit/5bda462f525da11378b3dd97c1c7a55f644f9c6a))
* **command:** draw tesserax output as Tern views ([#1680](https://github.com/kindlingai/tessera/issues/1680)) ([dc34de2](https://github.com/kindlingai/tessera/commit/dc34de22c521eca330af75e47cd9e5cabced41dc))
* **command:** log one stderr line for each served request ([#1693](https://github.com/kindlingai/tessera/issues/1693)) ([55127a6](https://github.com/kindlingai/tessera/commit/55127a650b07ae80f32925181b9e2ee16c560d2e))
* **recipe:** run kindlingai/recipes recipes with --recipe kindling:&lt;model&gt; ([#1775](https://github.com/kindlingai/tessera/issues/1775)) ([520253c](https://github.com/kindlingai/tessera/commit/520253c92628dfafadb232af9ed038bd13f52e03))
* **tern:** chat view for tesserax task chat ([#1690](https://github.com/kindlingai/tessera/issues/1690)) ([04718b3](https://github.com/kindlingai/tessera/commit/04718b3ac343909a4785daf65b43b26bc7c0440c))
* **tern:** serve page with a live request feed ([#1692](https://github.com/kindlingai/tessera/issues/1692)) ([a04385f](https://github.com/kindlingai/tessera/commit/a04385f5cccd809b5b068f2a2783d6b4689b08b0))
* **tern:** status reports, chat parts, safe model markdown, warnings in the step card ([#1706](https://github.com/kindlingai/tessera/issues/1706)) ([43f767f](https://github.com/kindlingai/tessera/commit/43f767fa25369725f78573f6af8ea9c1f7d888ba))


### Bug Fixes

* **serve:** keep Inkling thinking off when tools are offered ([#1778](https://github.com/kindlingai/tessera/issues/1778)) ([368cf60](https://github.com/kindlingai/tessera/commit/368cf608d5ca5c9926e25ba607ee06929b1f8091))
* **tasks:** size vision and audio towers in their worker threads ([#1781](https://github.com/kindlingai/tessera/issues/1781)) ([dceb92d](https://github.com/kindlingai/tessera/commit/dceb92d4c66da14e18f076949e4b802ca9b2c585))


### Performance

* **attention:** optimize CUDA conv span and single-row BF16 kernels ([#1674](https://github.com/kindlingai/tessera/issues/1674)) ([b42fd81](https://github.com/kindlingai/tessera/commit/b42fd81ac508e8bb3467edd2024d2bcd0d53b1ac))
* **cuda-kernels:** add BF16-native and mixed-dtype paths to norm_gate_cuda ([#1661](https://github.com/kindlingai/tessera/issues/1661)) ([c1082a1](https://github.com/kindlingai/tessera/commit/c1082a1942409dfaf01e1b0180db8ab73d3aa948))
* **cuda-linear:** add fused shared-expert ReLU^2 K4 trellis kernels ([#1786](https://github.com/kindlingai/tessera/issues/1786)) ([7da17b7](https://github.com/kindlingai/tessera/commit/7da17b78175e93d7cb862ce5108aed19cc38e03e))
* **cuda-rocm-attention:** keep one row per slot on CUDA decode past 4096 keys ([#1719](https://github.com/kindlingai/tessera/issues/1719)) ([56d50ea](https://github.com/kindlingai/tessera/commit/56d50ea01fdc3e198b313beaa136438ce4cfe203))
* **cuda-trellis:** optimize MoE prefill fc1/down MMA, L2 reuse, and swizzle ([#1653](https://github.com/kindlingai/tessera/issues/1653)) ([f1846e7](https://github.com/kindlingai/tessera/commit/f1846e7a942fbbd66aeb67e050be0ba3c2d8e847))
* **device-linear:** use byte-selector MMA and streaming prep for MXFP8 matmul ([#1785](https://github.com/kindlingai/tessera/issues/1785)) ([7e9a421](https://github.com/kindlingai/tessera/commit/7e9a421c887cef07c18598128d0eb4a27765f3f0))
* **device-linear:** use cp.async zero-fill and L2::128B prefetch in MX8 GEMM ([#1654](https://github.com/kindlingai/tessera/issues/1654)) ([49cb4f0](https://github.com/kindlingai/tessera/commit/49cb4f03ed8b45b22c8dd76835d99a9f59e15c7f))
* **intel:** add Xe2 XMX DPAS matmul, SIMD16 GEMV, DeltaNet, Conv1d, and FlashAttention-2 ([#1623](https://github.com/kindlingai/tessera/issues/1623)) ([f24b11f](https://github.com/kindlingai/tessera/commit/f24b11f8ca2b63ba01f5a5c427c95f54f5b5e8bf))
* **lower,engine:** overlap commit lanes and queue safe commit graphs ([#1659](https://github.com/kindlingai/tessera/issues/1659)) ([8a22c48](https://github.com/kindlingai/tessera/commit/8a22c485bac5e782f6acce8c0d941336128b55a1))

## [0.5.1](https://github.com/kindlingai/tessera/compare/v0.5.0...v0.5.1) (2026-12-03)


### Features

* **bundle,serve:** add --no-host-embed to keep token embeddings on device ([#1733](https://github.com/kindlingai/tessera/issues/1733)) ([d9829b9](https://github.com/kindlingai/tessera/commit/d9829b9bf4f67a82ca67a9eb851880411274d549))
* **dflash,bundle:** rename bridge drafter to KFly and auto-discover &lt;model&gt;/drafter ([#1751](https://github.com/kindlingai/tessera/issues/1751)) ([3afd50e](https://github.com/kindlingai/tessera/commit/3afd50e9504629f5d297f8de62fdb7e741450c06))
* **nemotron-parse:** support Nemotron-3.5-Parse vision encoder and NoPE decoder ([#1689](https://github.com/kindlingai/tessera/issues/1689)) ([0e3a999](https://github.com/kindlingai/tessera/commit/0e3a9991c7596f04d33a36630977f66e4ea1a3e7))
* **qwen3-asr:** support Qwen3-ASR audio encoder and /v1/audio/transcriptions ([#1677](https://github.com/kindlingai/tessera/issues/1677)) ([6edc2e8](https://github.com/kindlingai/tessera/commit/6edc2e8d8fa027b346517c437e25ce26e57612fc))
* **speculate:** add continuous-batching BatchDfly with batched DflyDrafter forward ([#1612](https://github.com/kindlingai/tessera/issues/1612)) ([22e8d1c](https://github.com/kindlingai/tessera/commit/22e8d1c9edb0446dfc3432f3dc9a537aa95e934b))


### Bug Fixes

* **chat:** keep built-in thinking_off when the model ships a response_template ([#1773](https://github.com/kindlingai/tessera/issues/1773)) ([952cd2d](https://github.com/kindlingai/tessera/commit/952cd2d68508c80d8d11cb8394fe6628ad59633e))
* **checkpoint:** report missing shared expert codes instead of silent fallback ([#1735](https://github.com/kindlingai/tessera/issues/1735)) ([744230c](https://github.com/kindlingai/tessera/commit/744230c118c8fc735e000488ff39456333d89563))
* **cuda-attention:** use bf16 MMA in tessera_gqa_attend_f32 to avoid fp16 overflow ([#1756](https://github.com/kindlingai/tessera/issues/1756)) ([ad0019b](https://github.com/kindlingai/tessera/commit/ad0019b34e6f58dc14164c18e151d330fc51c1fd))
* **dflash:** default sliding_attention causality and keep bf16 KV for DSpark ([#1755](https://github.com/kindlingai/tessera/issues/1755)) ([7c0379b](https://github.com/kindlingai/tessera/commit/7c0379b15cdef7fb09dc6b09a2615cc74f090284))
* **dspark:** guard BF16 draft KV against [@kept](https://github.com/kept)=fp8|int4 and add TP=4 parity tests ([#1764](https://github.com/kindlingai/tessera/issues/1764)) ([1a20258](https://github.com/kindlingai/tessera/commit/1a20258862ecd717c2b5cea6ec32798d8b6b31d4))
* **serve:** skip host-tier KV split on stateful graphs ([#1742](https://github.com/kindlingai/tessera/issues/1742)) ([09e434c](https://github.com/kindlingai/tessera/commit/09e434ce66b939571cf8facfc3d8c78197529d8b))


### Performance

* **attention:** add BF16 I/O variants for cuda_flash_sunk_128_fp8 ([#1762](https://github.com/kindlingai/tessera/issues/1762)) ([256c10b](https://github.com/kindlingai/tessera/commit/256c10b189c8b3ea1868610df3958b58114a1a94))
* **comm,device-grid:** pipeline 4-rank ring collectives and balance scatter links in arx ([#1739](https://github.com/kindlingai/tessera/issues/1739)) ([cb5db7a](https://github.com/kindlingai/tessera/commit/cb5db7a1d65c37ee725ebff97c5b4f9640b7a9f8))
* **comm,device-grid:** support 4-rank ring ReduceScatter in arx ([#1730](https://github.com/kindlingai/tessera/issues/1730)) ([744d9e9](https://github.com/kindlingai/tessera/commit/744d9e9088f4dc18ef01d1977f97f4d601a6dbf9))
* **cuda-attention:** raise global GQA decode splits up to 64 ([#1757](https://github.com/kindlingai/tessera/issues/1757)) ([d8ffc4f](https://github.com/kindlingai/tessera/commit/d8ffc4f6d0db58fdbe9b158cc33d7c536d4e36f5))
* **cuda-kernels:** vectorize 256-expert route_wave top-k ([#1767](https://github.com/kindlingai/tessera/issues/1767)) ([6096140](https://github.com/kindlingai/tessera/commit/6096140e461b09c4d6ee70a6ebc471895cb9ae02))
* **cuda-linear:** add 512-elem 8el/lane MXFP8 thin-decode and ReLU^2 GEMV kernels ([#1766](https://github.com/kindlingai/tessera/issues/1766)) ([f70689a](https://github.com/kindlingai/tessera/commit/f70689a9548c8182112e49dd3a032c2f03015a3c))
* **cuda-linear:** add Blackwell MXFP8 prefill matmul rules ([#1768](https://github.com/kindlingai/tessera/issues/1768)) ([6b4b00e](https://github.com/kindlingai/tessera/commit/6b4b00e03bd79cbf0081f9ae1df6407be1a3a63c))
* **cuda-linear:** add warp-split-K narrow MXFP8 decode GEMV ([#1737](https://github.com/kindlingai/tessera/issues/1737)) ([0717b01](https://github.com/kindlingai/tessera/commit/0717b0166624aac3236ac3d7c4b2033e9c4f52b4))
* **cuda-linear:** fuse sibling m=1 MXFP8 decode projections into one GEMV ([#1759](https://github.com/kindlingai/tessera/issues/1759)) ([67290db](https://github.com/kindlingai/tessera/commit/67290db5f28e16792b3147ef271dd3451df0d66a))
* **cuda-trellis:** add non-gated ReLU^2 and k2_mul1 decode MoE path ([#1754](https://github.com/kindlingai/tessera/issues/1754)) ([683a761](https://github.com/kindlingai/tessera/commit/683a761f8e513438c2f8fad2bc4add51c601de80))
* **cuda-trellis:** auto-select split-K for decode picked_trellis ([#1734](https://github.com/kindlingai/tessera/issues/1734)) ([d9038ff](https://github.com/kindlingai/tessera/commit/d9038ff778ad6a5282f7e3272475209b2a39c845))
* **cuda-trellis:** model picked_trellis prefetch bytes in flight ([#1744](https://github.com/kindlingai/tessera/issues/1744)) ([4265444](https://github.com/kindlingai/tessera/commit/426544443b23af39a31297704fe6d4cd326ab993))
* **cuda-trellis:** stream k2_mul1 MXFP8 prefill weights from L2 ([#1769](https://github.com/kindlingai/tessera/issues/1769)) ([97f959e](https://github.com/kindlingai/tessera/commit/97f959e3812fad59fa232ad35209f9ac4624484e))
* **device-grid:** compare P2P scatter crossover in wire bytes ([#1740](https://github.com/kindlingai/tessera/issues/1740)) ([94afeac](https://github.com/kindlingai/tessera/commit/94afeace974c4a1b6a3cd8ee14b3592b4466d2f1))
* **device-linear:** cap default fast_gemv_mxfp8 inner unroll at 4 ([#1753](https://github.com/kindlingai/tessera/issues/1753)) ([2209fbe](https://github.com/kindlingai/tessera/commit/2209fbe326903df4780613b5695f648c35283a03))
* **device-linear:** choose narrow BF16 GEMV on wide-SM GPUs ([#1738](https://github.com/kindlingai/tessera/issues/1738)) ([e5fa9be](https://github.com/kindlingai/tessera/commit/e5fa9be7ef89da3a9b1498b915fa26b8b06ca40a))
* **device-linear:** MXFP8 MM occupancy, BF16 max SIMD, and r64 prefill cost ([#1736](https://github.com/kindlingai/tessera/issues/1736)) ([0930c93](https://github.com/kindlingai/tessera/commit/0930c93023cb8706379ce37305ae85d2dde2af20))
* **group-index:** store compressed group cache in FP8/BF16 for compact KV ([#1743](https://github.com/kindlingai/tessera/issues/1743)) ([2e50c10](https://github.com/kindlingai/tessera/commit/2e50c10cc20b341a68447fff4b4da7846ad19dcb))
* **hooks:** keep row_bucket(9) compact for 8-token draft verification ([#1763](https://github.com/kindlingai/tessera/issues/1763)) ([257a4aa](https://github.com/kindlingai/tessera/commit/257a4aab56ba6373a8b734f77206c084255b0b45))
* **hy4-dfly:** bound DFly2 KV cache to a sliding window ring ([#1741](https://github.com/kindlingai/tessera/issues/1741)) ([bc2a6bb](https://github.com/kindlingai/tessera/commit/bc2a6bbc49134fccf212b513140c82c8682d8131))
* **linear,trellis:** fuse relu^2 epilogue into trellis_turned and linear matmuls ([#1749](https://github.com/kindlingai/tessera/issues/1749)) ([940e754](https://github.com/kindlingai/tessera/commit/940e75403865c63c677442c35e0dcb21f9b52fdd))
* **lower:** fuse self-multiply into MapStage::Square for relu^2 chains ([#1731](https://github.com/kindlingai/tessera/issues/1731)) ([d8ed4e5](https://github.com/kindlingai/tessera/commit/d8ed4e593aa1124149ea83eb4614a3fa8fcb6a64))
* **recipes:** enable bf16 compute, mxfp8 weights, and 3M/5M/11M INT4 KV on hy4-flash recipes ([#1694](https://github.com/kindlingai/tessera/issues/1694)) ([a3bbeeb](https://github.com/kindlingai/tessera/commit/a3bbeebd988e7890d106cd37e9a40e9684524509))
* **rules:** fuse Q norm/rope and V scatter into kv_norm_scatter ([#1765](https://github.com/kindlingai/tessera/issues/1765)) ([2bb0a73](https://github.com/kindlingai/tessera/commit/2bb0a734c4130954c59a514e2860aef51155f8b9))
* **rules:** fuse rms norm and add-norm into resid_gate ([#1746](https://github.com/kindlingai/tessera/issues/1746)) ([d680153](https://github.com/kindlingai/tessera/commit/d68015337cbe40ef6a0c57f8980f050abac0e661))
* **rules:** fuse weighted rms_norm and rope into kv_norm_scatter ([#1758](https://github.com/kindlingai/tessera/issues/1758)) ([eb7f599](https://github.com/kindlingai/tessera/commit/eb7f599ac002380e87c9bdb2418742d4f01a04b6))
* **trellis:** fuse relu^2 epilogue into picked_trellis ([#1747](https://github.com/kindlingai/tessera/issues/1747)) ([d3107ae](https://github.com/kindlingai/tessera/commit/d3107ae716cb3d95d004320e5a15ebfcc047200f))

## [0.5.0](https://github.com/kindlingai/tessera/compare/v0.4.21...v0.5.0) (2026-12-03)


### Features

* **graph:** support TP MoE sharding with post-down expert norm ([#1716](https://github.com/kindlingai/tessera/issues/1716)) ([c4ec2af](https://github.com/kindlingai/tessera/commit/c4ec2afcc49f76cb7cfc28d76869d66952f52963))
* **serve:** add --default-reasoning-effort and Inkling thinking off ([#1696](https://github.com/kindlingai/tessera/issues/1696)) ([0daecc3](https://github.com/kindlingai/tessera/commit/0daecc30d4588938f07e7047ed58a9c52add89ba))


### Bug Fixes

* **device-grid:** chunk arx reduce_scatter across send buffer ([#1725](https://github.com/kindlingai/tessera/issues/1725)) ([f0f47ce](https://github.com/kindlingai/tessera/commit/f0f47ce638684d7b8c4ef825f2e0cdd20997cb10))
* **device-linear:** accumulate CUDA fast_gemv_mxfp8 in f32 ([#1714](https://github.com/kindlingai/tessera/issues/1714)) ([e54c4c4](https://github.com/kindlingai/tessera/commit/e54c4c4e04abd3683ecfdb72beae1823fcbac510))
* **serve:** accept reasoning and reasoning_content together ([#1707](https://github.com/kindlingai/tessera/issues/1707)) ([2766e8b](https://github.com/kindlingai/tessera/commit/2766e8b460960afdb9f5855e824edaca070c60c0))


### Performance

* **cuda-trellis:** specialize BOOK_MUL1 decode and grouped kernels ([#1715](https://github.com/kindlingai/tessera/issues/1715)) ([6537e74](https://github.com/kindlingai/tessera/commit/6537e74e649d898c36d2390fbb3b271e4e578d66))
* **cuda-trellis:** specialize BOOK_MUL1 picked prefill kernels ([#1727](https://github.com/kindlingai/tessera/issues/1727)) ([a121d25](https://github.com/kindlingai/tessera/commit/a121d2541035a61d12b64d6c1a89629bb88096cc))
* **device-linear:** fix fast_gemv_mxfp8 shared op cost ([#1717](https://github.com/kindlingai/tessera/issues/1717)) ([e7ad2f6](https://github.com/kindlingai/tessera/commit/e7ad2f6ac284a67532abbce27ad71af5d282fbbc))
* **ergo:** stream untied token embeddings from host PleStore ([#1728](https://github.com/kindlingai/tessera/issues/1728)) ([5bc366c](https://github.com/kindlingai/tessera/commit/5bc366c8991cb2fc83c29ed866f6a706b709cce3))
* **metal-kernels:** add fused norm-rope Metal kernel ([#1672](https://github.com/kindlingai/tessera/issues/1672)) ([9e7b48f](https://github.com/kindlingai/tessera/commit/9e7b48febaceb654209566335f744447a8b0f534))
* **rocm-linear:** decode small-M trellis weights directly via warp shuffle ([#1713](https://github.com/kindlingai/tessera/issues/1713)) ([1e6e34b](https://github.com/kindlingai/tessera/commit/1e6e34bc092fbf1aaa00b665a095e25b6ffbc3c7))
* **rocm-linear:** fuse split-K reduction into small-M trellis MMA ([#1700](https://github.com/kindlingai/tessera/issues/1700)) ([8565f90](https://github.com/kindlingai/tessera/commit/8565f90be4c19323bc710010883ab2c4ed1b2d0e))
* **rules:** fuse Ergo residual gate into one vectorized kernel ([#1723](https://github.com/kindlingai/tessera/issues/1723)) ([89041d7](https://github.com/kindlingai/tessera/commit/89041d7c0d51095fb257563a801df478fbd923cc))
* **rules:** fuse post-down RMS norm, gather multiply, and mix ([#1729](https://github.com/kindlingai/tessera/issues/1729)) ([407904d](https://github.com/kindlingai/tessera/commit/407904d1f33de3df36ae2e05c59fe4eff5a38606))


### Miscellaneous

* release 0.5.0 ([e30a381](https://github.com/kindlingai/tessera/commit/e30a3815ac3a93149a9fe6d1612443283755d8f7))

## [0.4.21](https://github.com/kindlingai/tessera/compare/v0.4.20...v0.4.21) (2026-12-02)


### Features

* **checkpoint:** support qwen3_asr and nemotron_parse exlr8-v2 layouts ([#1655](https://github.com/kindlingai/tessera/issues/1655)) ([2f09d5e](https://github.com/kindlingai/tessera/commit/2f09d5e105117f69c4d1ae246765eb369f74d99a))
* **cuda-kernels:** add fused 4-stream mHC Sinkhorn and mix rules ([#1640](https://github.com/kindlingai/tessera/issues/1640)) ([d2c0496](https://github.com/kindlingai/tessera/commit/d2c04966e4d9deaf4cf64e4d4e303aafaf0115d0))
* **device-linear:** expose stacked_fused knobs and target-aware stacked lookups ([#1505](https://github.com/kindlingai/tessera/issues/1505)) ([b87811a](https://github.com/kindlingai/tessera/commit/b87811af913b1b56c32c5b42c52026d340fba101))
* **ergo:** add EXLR8 2-projection non-gated expert support ([#1660](https://github.com/kindlingai/tessera/issues/1660)) ([54903b1](https://github.com/kindlingai/tessera/commit/54903b1c0eacf36f5fc73eba87c001edfde4eef7))
* **graph:** allow zero-preserving norms on routed rows and post-norm sharding ([#1597](https://github.com/kindlingai/tessera/issues/1597)) ([d934645](https://github.com/kindlingai/tessera/commit/d93464511ba4f264c6a5927af07abf77c6692f6d))
* **intel:** add OpenCL P2P collectives over Level Zero IPC ([#1624](https://github.com/kindlingai/tessera/issues/1624)) ([d81bdb1](https://github.com/kindlingai/tessera/commit/d81bdb1a0d9c820891aff44b3799af2689c30cde))
* **kernels:** tune fused gate row threshold and tile profile ([#1497](https://github.com/kindlingai/tessera/issues/1497)) ([e5a9eb6](https://github.com/kindlingai/tessera/commit/e5a9eb64916f8f7263bfaf1cf873a5ee95f1aa21))
* **kv:** scope disk KV prefix keys by active recipe fingerprint ([#1591](https://github.com/kindlingai/tessera/issues/1591)) ([2f7eedd](https://github.com/kindlingai/tessera/commit/2f7eedd4d0eca973d226d75ac53021161871fa83))
* **metal-attention:** support FP8 and paged KV in flash_sunk_metal and sunk_dec_metal ([#1537](https://github.com/kindlingai/tessera/issues/1537)) ([d59bdd6](https://github.com/kindlingai/tessera/commit/d59bdd64e3ea6acf472860212d8d0bdc68befa49))
* **models,bundle:** add ERNIE 5.5 Flash (ernie5_5_moe) bring-up ([#1616](https://github.com/kindlingai/tessera/issues/1616)) ([3beb96a](https://github.com/kindlingai/tessera/commit/3beb96a6cc91c7afa72e7196df0e7efa780242f2))
* **models:** add Amazon Ergo support ([#1619](https://github.com/kindlingai/tessera/issues/1619)) ([3392a54](https://github.com/kindlingai/tessera/commit/3392a5499c2c6dd26574c61ce59ab34f40eedadc))
* **speculate:** add DSpark Markov and confidence head support for Ergo-dspark ([#1628](https://github.com/kindlingai/tessera/issues/1628)) ([2e25fea](https://github.com/kindlingai/tessera/commit/2e25feacb2a1af09a9ddc57988e627977c89adc3))
* **tune:** relower single-rank recipes in place without reloading weights ([#1590](https://github.com/kindlingai/tessera/issues/1590)) ([5a7fb95](https://github.com/kindlingai/tessera/commit/5a7fb9552c16bc1cdbc7945e270287045c4f3216))


### Bug Fixes

* **attention:** fix gi_norm_rope_group recursion and skip norm when eps &lt; 0 ([#1639](https://github.com/kindlingai/tessera/issues/1639)) ([5908d31](https://github.com/kindlingai/tessera/commit/5908d311edd2877293244badd3b611f689531de0))
* **attention:** yield single-row F32 silu(conv) from conv_rows_cuda to conv_silu_rms_cuda ([#1605](https://github.com/kindlingai/tessera/issues/1605)) ([86cd5e1](https://github.com/kindlingai/tessera/commit/86cd5e18667cbef4c871021d7c335e0e9fa38f12))
* **bundle:** give --head-dtype precedence over --weight-dtype ([#1603](https://github.com/kindlingai/tessera/issues/1603)) ([b253998](https://github.com/kindlingai/tessera/commit/b25399865ed76b621d732277c060180cdfbb0a2b))
* **ci:** resolve open fork PRs by head owner and branch in ci-gate ([#1697](https://github.com/kindlingai/tessera/issues/1697)) ([62be7a0](https://github.com/kindlingai/tessera/commit/62be7a049e8e36fcbf67e1f434a1bacf4ff06cd7))
* **ci:** restore native success job while keeping ci-gate for forks and PR checks ([#1702](https://github.com/kindlingai/tessera/issues/1702)) ([7b3a85b](https://github.com/kindlingai/tessera/commit/7b3a85b29109d951e8d1794d2685316bfc0ed226))
* **command:** keep the progress line on one row ([#1666](https://github.com/kindlingai/tessera/issues/1666)) ([d307614](https://github.com/kindlingai/tessera/commit/d307614fe839807e0f605d4d727608b8210cffa5))
* **comm:** restore isolated CPU affinity when arx proxy drops ([#1557](https://github.com/kindlingai/tessera/issues/1557)) ([9709b0c](https://github.com/kindlingai/tessera/commit/9709b0cafc065558d4c6b41adbda7b495628aedc))
* **cuda-attention:** generalize GroupIndex tensor-core scorer to heads % 16 == 0 ([#1686](https://github.com/kindlingai/tessera/issues/1686)) ([c6c00d0](https://github.com/kindlingai/tessera/commit/c6c00d0fa8c32ba26298dc625a3b754e64d9415f))
* **exlr8:** keep plain .scale tensors in dense shards ([#1708](https://github.com/kindlingai/tessera/issues/1708)) ([2e23ae1](https://github.com/kindlingai/tessera/commit/2e23ae1189e03fb5712fa773ae8ff6cc978a3474))
* **lower:** keep f32 form on integer-cast round-trip chains ([#1637](https://github.com/kindlingai/tessera/issues/1637)) ([0f74737](https://github.com/kindlingai/tessera/commit/0f74737bbe8bceb99573f12f87a4eb44b0c5e9ef))
* **serve:** mount --tune routes when serving with --mtp ([#1513](https://github.com/kindlingai/tessera/issues/1513)) ([189dede](https://github.com/kindlingai/tessera/commit/189dede98857c3377a5e1b5f9e5d02b1f943528f))
* **serve:** preserve recipe.pins.mixed across /tune/apply ([#1634](https://github.com/kindlingai/tessera/issues/1634)) ([071bef6](https://github.com/kindlingai/tessera/commit/071bef6ff41d8a727cc111479d0bc3597d189463))
* **serve:** support hy4 template, effort normalization, and logprobs ([#1613](https://github.com/kindlingai/tessera/issues/1613)) ([c16b093](https://github.com/kindlingai/tessera/commit/c16b09310e135cae92181e5e9c62c1e9eb311518))
* **shard:** handle zero-centered norms and rotated input scales ([#1633](https://github.com/kindlingai/tessera/issues/1633)) ([6cdc1b2](https://github.com/kindlingai/tessera/commit/6cdc1b2f52ea9ec031dab753aa60f0d7641dc560))
* **speculate,hooks,tasks:** emit speculative Event::Logprob and allow unguided logprobs ([#1684](https://github.com/kindlingai/tessera/issues/1684)) ([94e0c67](https://github.com/kindlingai/tessera/commit/94e0c672eb3e919f54cd42b947ea451a613773ce))


### Performance

* **attention:** fuse split Q RoPE directly in MLA kernels (skip join) ([#1607](https://github.com/kindlingai/tessera/issues/1607)) ([f79014a](https://github.com/kindlingai/tessera/commit/f79014aa3655a025efd4bc037364ab6110037ca7))
* **checkpoint,linear:** add fp8_g128 block form and CUDA/ROCm decode kernels ([#1698](https://github.com/kindlingai/tessera/issues/1698)) ([34d2a44](https://github.com/kindlingai/tessera/commit/34d2a44e9eb1ba887af7d0df0e551e748adcbb24))
* **checkpoint:** honor configured reads mode and evict buffered page cache ([#1615](https://github.com/kindlingai/tessera/issues/1615)) ([88e4475](https://github.com/kindlingai/tessera/commit/88e4475d8dd821123f33ebe7d8f57131dc221c56))
* **cuda-attention:** add exact-FP32 GQA-256 listed attention kernel ([#1635](https://github.com/kindlingai/tessera/issues/1635)) ([d92e8c6](https://github.com/kindlingai/tessera/commit/d92e8c6ae0d09750b5af1219d5fe186eb76adc5a))
* **cuda-attention:** add register-tiled fast_delta_rows rule for vector-decay KDA ([#1687](https://github.com/kindlingai/tessera/issues/1687)) ([4954dec](https://github.com/kindlingai/tessera/commit/4954dec3321bb900c0f2c893ba6b584df5cd98e4))
* **cuda-attention:** optimize FP8 GQA-256 with cp.async K, XOR-swizzled SMEM, and BF16 QK/PV MMA ([#1662](https://github.com/kindlingai/tessera/issues/1662)) ([381aea5](https://github.com/kindlingai/tessera/commit/381aea5a02a6909973ce323594bf0ef644b41e19))
* **cuda-attention:** pack multi-row GQA-128 tiles with native BF16 cp.async ([#1602](https://github.com/kindlingai/tessera/issues/1602)) ([058835e](https://github.com/kindlingai/tessera/commit/058835e2e07afb486e7be6c39d02398cb7fd088d))
* **cuda-attn:** add CUDA QSA block-key, score, and top-k kernels ([#1559](https://github.com/kindlingai/tessera/issues/1559)) ([2022f24](https://github.com/kindlingai/tessera/commit/2022f244d29fb8e9805233185aa0220c2fa36a35))
* **cuda-kernels:** add multi-row narrow BF16 matmul rule ([#1599](https://github.com/kindlingai/tessera/issues/1599)) ([c7c6d25](https://github.com/kindlingai/tessera/commit/c7c6d25e4a6dbb62da3dfb06cdc266e49c506f60))
* **cuda-kernels:** add zero-spill CUDA Gated DeltaNet decode and WY prefill ([#1523](https://github.com/kindlingai/tessera/issues/1523)) ([9d5996b](https://github.com/kindlingai/tessera/commit/9d5996b7b8be37c5cc12a6f28a13560ad998eb66))
* **cuda-kernels:** extend cuda_hc_up_mix to decode rows 1..31 ([#1645](https://github.com/kindlingai/tessera/issues/1645)) ([e86b2c9](https://github.com/kindlingai/tessera/commit/e86b2c979ab78c2a249e6dca8cb7cc1082744e83))
* **cuda-kernels:** fuse GDN norm*gate and single-row SharedMlp SwiGLU/down ([#1587](https://github.com/kindlingai/tessera/issues/1587)) ([5695c09](https://github.com/kindlingai/tessera/commit/5695c09dc67433b1d3c01134f3a6f1eef07d815e))
* **cuda-kernels:** fuse HyperConn post-update and grouped RMSNorm ([#1569](https://github.com/kindlingai/tessera/issues/1569)) ([977b151](https://github.com/kindlingai/tessera/commit/977b151fb15916b7e990dae1ac4b80f878502712))
* **cuda-linear,bundle:** add MXFP8 K%32 hc_up_mix and linear rules ([#1648](https://github.com/kindlingai/tessera/issues/1648)) ([a64d7e3](https://github.com/kindlingai/tessera/commit/a64d7e377e38f7fc7d374905291caf8cecc0b51c))
* **cuda-rocm-attention:** add dense causal D=256 FlashAttention for QSA ctx &lt;= picks ([#1643](https://github.com/kindlingai/tessera/issues/1643)) ([023cd22](https://github.com/kindlingai/tessera/commit/023cd22f94ffeb11ba336ed8caff309f1360e10e))
* **cuda-rocm-attention:** fuse single-row CUDA causal conv with SiLU and per-head RMS ([#1582](https://github.com/kindlingai/tessera/issues/1582)) ([1afb263](https://github.com/kindlingai/tessera/commit/1afb263da2b36ff588a4997e77111bff737fd65f))
* **cuda-trellis:** add fused decode rotated trellis MoE rule ([#1631](https://github.com/kindlingai/tessera/issues/1631)) ([e09c3ce](https://github.com/kindlingai/tessera/commit/e09c3ce53c478bac0de90623a604e21d96cc5add))
* **cuda-trellis:** direct-store MX8 prep and ld_nc_v4 prefill K-loop ([#1606](https://github.com/kindlingai/tessera/issues/1606)) ([d1c4ee1](https://github.com/kindlingai/tessera/commit/d1c4ee199dc05161dff5d6a48fd8b823d944dd9f))
* **cuda-trellis:** split-K fc1, hoisted SwiGLU prep, and double-buffered dec_down ([#1679](https://github.com/kindlingai/tessera/issues/1679)) ([f75b452](https://github.com/kindlingai/tessera/commit/f75b452f2f9bcd1bbf25142941cfd7273ae2e014))
* **cuda-trellis:** support BF16 Mix output/weights and optimize prefill tiles ([#1574](https://github.com/kindlingai/tessera/issues/1574)) ([62e9dbe](https://github.com/kindlingai/tessera/commit/62e9dbe94053c64b71e3794bee82e833ba0a7bc5))
* **cuda:** add BF16 I/O and SiLU fusion to conv_span_cuda and wide gather ([#1585](https://github.com/kindlingai/tessera/issues/1585)) ([87a6167](https://github.com/kindlingai/tessera/commit/87a6167f59427987fe2429c4e092ac1f5ff78608))
* **cuda:** add tensor-core listed GQA-256 attention kernel ([#1558](https://github.com/kindlingai/tessera/issues/1558)) ([205090e](https://github.com/kindlingai/tessera/commit/205090e6ff876a4c7e9a1ebbae9e07f12d8cd481))
* **cuda:** enable Turing sm_75 fp16_tile for trellis, int4, and packed attention ([#1669](https://github.com/kindlingai/tessera/issues/1669)) ([930a893](https://github.com/kindlingai/tessera/commit/930a89339ee19559f9c60a78fe0db5044d79ef65))
* **cuda:** optimize 128x128 BF16 matmul swizzle, K-loop, and BF16 store ([#1620](https://github.com/kindlingai/tessera/issues/1620)) ([b6361b4](https://github.com/kindlingai/tessera/commit/b6361b4ab220ec93dc24a674bf8fd5863c6dc806))
* **cuda:** pipeline 32-key FP8 listed GQA-256 attention ([#1642](https://github.com/kindlingai/tessera/issues/1642)) ([bc2137b](https://github.com/kindlingai/tessera/commit/bc2137bf2587204faeae91020ee70b215cc813c9))
* **cuda:** Q-tiled Tensor-Core GroupIndex and parallel GroupPool ([#1551](https://github.com/kindlingai/tessera/issues/1551)) ([7ae76cd](https://github.com/kindlingai/tessera/commit/7ae76cde0acf693b07f2d178fccc4b3db5f04c2d))
* **device-linear:** fuse BF16 row-scaled residual add into matmul epilogue ([#1652](https://github.com/kindlingai/tessera/issues/1652)) ([f84f561](https://github.com/kindlingai/tessera/commit/f84f56151145c4b6a10d86b6d4e171e3e7fea876))
* **device-linear:** vectorize 1D-flat MXFP8 activation prep kernel ([#1644](https://github.com/kindlingai/tessera/issues/1644)) ([266c590](https://github.com/kindlingai/tessera/commit/266c5903885b737a32c0180123b82ef515e6b31e))
* **engine:** reuse persistent worker pool for concurrent ple table reads ([#1610](https://github.com/kindlingai/tessera/issues/1610)) ([f258e80](https://github.com/kindlingai/tessera/commit/f258e80bd781156b51e3ec9608c0d8cc114ed200))
* **engine:** warm deep context buckets during startup ([#1611](https://github.com/kindlingai/tessera/issues/1611)) ([6cce035](https://github.com/kindlingai/tessera/commit/6cce035586c21f98dac9a2a2c5280cb0fd75b6b9))
* **graph:** allow Op::Mix over Owned rows when collapsing non-owned axis ([#1560](https://github.com/kindlingai/tessera/issues/1560)) ([e99fa70](https://github.com/kindlingai/tessera/commit/e99fa7028a73978ceb48bbddb8b06bf1761bd894))
* **grid:** fuse plain add_norm into arx all_reduce ([#1609](https://github.com/kindlingai/tessera/issues/1609)) ([ffe2132](https://github.com/kindlingai/tessera/commit/ffe2132374f3b21862a1ea574bd8a299a547ebd6))
* **hooks:** add host-backed landmark checkpoints and non-destructive fork ([#1683](https://github.com/kindlingai/tessera/issues/1683)) ([fa119f6](https://github.com/kindlingai/tessera/commit/fa119f69f0b6c2dc08032cc63e98ef42b2cc6bf8))
* **hooks:** support multi-depth stateful prefix snapshots ([#1596](https://github.com/kindlingai/tessera/issues/1596)) ([bed9b6f](https://github.com/kindlingai/tessera/commit/bed9b6f450c45d165a0cba426a15e250d7868b6b))
* **intel:** add Level Zero timestamps, graph replay, IPC, and OpenCL codegen fixes ([#1622](https://github.com/kindlingai/tessera/issues/1622)) ([2325f07](https://github.com/kindlingai/tessera/commit/2325f07124173743d8343aed66e337063b007df6))
* **kernels:** fuse hyper-connection pre-mix and post-inject ([#1562](https://github.com/kindlingai/tessera/issues/1562)) ([b3536bd](https://github.com/kindlingai/tessera/commit/b3536bdd9ebcc880849658d4fde9bf909457ac6e))
* **linear:** fuse trailing rms norm into f32 narrow gemv and mm ([#1608](https://github.com/kindlingai/tessera/issues/1608)) ([c06e5c1](https://github.com/kindlingai/tessera/commit/c06e5c1b722df3bb908ca1858b2a4f656c21a0ee))
* **linear:** use 64x64 tiled prefill for wide rows on apple9 ([#1588](https://github.com/kindlingai/tessera/issues/1588)) ([ad4c310](https://github.com/kindlingai/tessera/commit/ad4c3101960ef9ed007fd325daf067d0d9d2035c))
* **metal-linear:** coalesced Q4_0 decode and 64-col M=3..8 FP32 MMA for block_metal ([#1540](https://github.com/kindlingai/tessera/issues/1540)) ([c168fa1](https://github.com/kindlingai/tessera/commit/c168fa10faa10df02a9fa07727b636e8a8d0f592))
* **route:** add 4-warp parallel single-row top-k for width &lt;= 512 ([#1561](https://github.com/kindlingai/tessera/issues/1561)) ([838a804](https://github.com/kindlingai/tessera/commit/838a8043ed6b8c609f12ac63c29e744fd3392a7a))
* **shard:** shard post-norm residual blocks and merge linear AllReduce branches ([#1554](https://github.com/kindlingai/tessera/issues/1554)) ([f8dde50](https://github.com/kindlingai/tessera/commit/f8dde5035a3ab225eb259d9bc1ab00b9d6e95216))

## [0.4.20](https://github.com/kindlingai/tessera/compare/v0.4.19...v0.4.20) (2026-12-02)


### Features

* **bundle:** support DF2P packed DFlash drafters and auto-discovery ([#1255](https://github.com/kindlingai/tessera/issues/1255)) ([7a48a13](https://github.com/kindlingai/tessera/commit/7a48a1394300e5b4623658f5dbb48eda62994b81))
* **glm53-moe:** expose decode/prefill/router knobs and fix FINISH_BOUNDS ([#1518](https://github.com/kindlingai/tessera/issues/1518)) ([6754033](https://github.com/kindlingai/tessera/commit/6754033cf83e574a204bc19e35947082f815c016))
* **shard:** support ragged tensor-parallel splits for non-divisible rank counts ([#1573](https://github.com/kindlingai/tessera/issues/1573)) ([f6dbaf3](https://github.com/kindlingai/tessera/commit/f6dbaf38c7a5c64650735717b4a88f3b93c1e34d))
* **tune:** all-rank prepare/commit/rollback for TP /tune/apply ([#1490](https://github.com/kindlingai/tessera/issues/1490)) ([2f44b60](https://github.com/kindlingai/tessera/commit/2f44b60cfdbb063729c615239b9951feccd5cf1c))


### Bug Fixes

* **recipe:** fetch ple and drafter files for exlr8 hub snapshots ([#1583](https://github.com/kindlingai/tessera/issues/1583)) ([a7ac879](https://github.com/kindlingai/tessera/commit/a7ac879945d730721add5d23f812d797e5df6143))
* **speculate:** consume device taps before headless MTP unembed replans target ([#1577](https://github.com/kindlingai/tessera/issues/1577)) ([70479a5](https://github.com/kindlingai/tessera/commit/70479a57f8f7bf594ede9f4d6fccc77b6cceae80))


### Performance

* **bundle:** forward mixed_widths through Inkling2Offer ([#1536](https://github.com/kindlingai/tessera/issues/1536)) ([dffc23c](https://github.com/kindlingai/tessera/commit/dffc23cecd9e69b53fcb2d75a48015cf3eb3dd41))
* **cuda-rocm-attention:** optimize cuda_flash_sunk_256_fp8 with BK=64, Q-in-regs, and BF16 I/O ([#1451](https://github.com/kindlingai/tessera/issues/1451)) ([7cf76a5](https://github.com/kindlingai/tessera/commit/7cf76a5781eb4fe4f673d8718d8b3b80722ea41a))
* **cuda-rocm-trellis:** add split_k, evict, and pf_min_blocks knobs to picked_trellis ([#1549](https://github.com/kindlingai/tessera/issues/1549)) ([7120f29](https://github.com/kindlingai/tessera/commit/7120f29e5dafe047d732d45ff3a57abd358f4125))
* **device-linear:** support k % 256 in fast_gemv_int4_g32 and Repack::int4_g32 ([#1575](https://github.com/kindlingai/tessera/issues/1575)) ([2036de1](https://github.com/kindlingai/tessera/commit/2036de11c6b05255d3b5555e1a001a2874372517))
* **engine:** reuse persistent PLE reader pool and advise random I/O ([#1578](https://github.com/kindlingai/tessera/issues/1578)) ([2d163a7](https://github.com/kindlingai/tessera/commit/2d163a7cdf51a6087a809bb0e6e8190b856aae18))
* **rocm:** eliminate flash_sunk_rocm VGPR spills and fuse K/V staging ([#1218](https://github.com/kindlingai/tessera/issues/1218)) ([65be0b7](https://github.com/kindlingai/tessera/commit/65be0b72057271f5105275f84159e46c01248df6))

## [0.4.19](https://github.com/kindlingai/tessera/compare/v0.4.18...v0.4.19) (2026-12-01)


### Features

* **attention:** complete MLA, GQA, and indexer tunable knobs ([#1480](https://github.com/kindlingai/tessera/issues/1480)) ([0f8362b](https://github.com/kindlingai/tessera/commit/0f8362b1826185015dec8ae2181a7b71a2f207fc))
* **attention:** run int4 MLA kept KV scatter on 64-lane devices ([#1543](https://github.com/kindlingai/tessera/issues/1543)) ([bcb94a6](https://github.com/kindlingai/tessera/commit/bcb94a605d244c6ec98f506d196c3ff6098d458d))
* **attention:** tune scatter vectors and attention dispatch caps ([#1499](https://github.com/kindlingai/tessera/issues/1499)) ([7e5ceba](https://github.com/kindlingai/tessera/commit/7e5ceba31e9b8d037243b1a2eaefb1ca3d263cf7))
* **bundle,checkpoint:** add Kimi-K3.1-Pro loader and EXLR8 half-width/shared-FFN support ([#1526](https://github.com/kindlingai/tessera/issues/1526)) ([6f8150e](https://github.com/kindlingai/tessera/commit/6f8150e45ee74abf53d3cfbda41feb4d8c6af92a))
* **bundle:** support melded DFlash2 drafter, embed_norm, and q4_0 head repack ([#1538](https://github.com/kindlingai/tessera/issues/1538)) ([9d38b60](https://github.com/kindlingai/tessera/commit/9d38b6001b384ec2875f9c1a2380a1be2d4bc4c1))
* **checkpoint:** read GGUF Q4_0 and Q8_0 blocks split into code and scale tensors ([#1100](https://github.com/kindlingai/tessera/issues/1100)) ([db82879](https://github.com/kindlingai/tessera/commit/db82879bd46aa497730baf7d4b14325ea78c5845))
* **checkpoint:** support exlr8-v4-manifest safetensors qheal overlays ([#1470](https://github.com/kindlingai/tessera/issues/1470)) ([e65e9f7](https://github.com/kindlingai/tessera/commit/e65e9f77bb6ca1b44a0d7763450f0174e8ecfc01))
* **codegen:** 64-lane HIP tile layout for generated kernels ([#1524](https://github.com/kindlingai/tessera/issues/1524)) ([81b03e2](https://github.com/kindlingai/tessera/commit/81b03e27a86a525a9f16030e5821a9f667374464))
* **codegen:** build generated kernels for the device's lane count ([#1466](https://github.com/kindlingai/tessera/issues/1466)) ([7ebd198](https://github.com/kindlingai/tessera/commit/7ebd198ce614b0445e788145195dcf7a7b6f958d))
* **cuda-rocm-trellis:** add half-width K2 and pmul1x-f16 CUDA kernels ([#1465](https://github.com/kindlingai/tessera/issues/1465)) ([3afd612](https://github.com/kindlingai/tessera/commit/3afd612edb9a5caf77ad55071ed1ce3382fdc027))
* **device-linear:** expose grouped MoE expert-density, BM, and occupancy knobs ([#1478](https://github.com/kindlingai/tessera/issues/1478)) ([2c683c5](https://github.com/kindlingai/tessera/commit/2c683c504ad52ab85dc8b286d8dfd32e1bdcc061))
* **device:** add pmul1x-f16 and half-width K2 trellis decode primitives ([#1450](https://github.com/kindlingai/tessera/issues/1450)) ([fa75fe7](https://github.com/kindlingai/tessera/commit/fa75fe7bb65c604670908da58b0cc909a8f6d71a))
* **gpukit:** support Kindling OS dispramd in attic carveout borrow ([#1516](https://github.com/kindlingai/tessera/issues/1516)) ([6f1e28c](https://github.com/kindlingai/tessera/commit/6f1e28c377e239afdd6a3ac7185c448c44e8574a))
* **kernels:** expose gate_down tile, split-K, and occupancy knobs ([#1545](https://github.com/kindlingai/tessera/issues/1545)) ([a4e057c](https://github.com/kindlingai/tessera/commit/a4e057c4dc397f680b149e135a8ab02e9d4b550d))
* **kernels:** expose gather scheduling knobs ([#1506](https://github.com/kindlingai/tessera/issues/1506)) ([9b311fd](https://github.com/kindlingai/tessera/commit/9b311fd123fded55a5fcab738d6b452f020895ba))
* **kernels:** expose view scheduling knobs ([#1507](https://github.com/kindlingai/tessera/issues/1507)) ([51a3481](https://github.com/kindlingai/tessera/commit/51a3481b1f865c0c33d5d0e82529797bd6e66796))
* **kernels:** tune lane clip width threshold ([#1498](https://github.com/kindlingai/tessera/issues/1498)) ([bf9a61c](https://github.com/kindlingai/tessera/commit/bf9a61c9009b5dcf20d89651a0290cfe86814c35))
* **linear:** split rows in lanes and thin so matmul lowers at 64 lanes ([#1473](https://github.com/kindlingai/tessera/issues/1473)) ([5a8e912](https://github.com/kindlingai/tessera/commit/5a8e9123ad371dba2371ad363d090c15666e21ad))
* **lower,serve:** add plain knob defaults, single-source reads, and explain tracing ([#1544](https://github.com/kindlingai/tessera/issues/1544)) ([347da5a](https://github.com/kindlingai/tessera/commit/347da5a02b2572cc2cd1b62e9f1d31984a58c479))
* **lower:** add declarative knob_table! macro and typed kernel_base! Tune getters ([#1550](https://github.com/kindlingai/tessera/issues/1550)) ([d015999](https://github.com/kindlingai/tessera/commit/d0159995bc5af1f082e09ad33684f6227ee5f803))
* **metal-linear:** register tunable knobs for lanes_metal ([#1483](https://github.com/kindlingai/tessera/issues/1483)) ([dfcdcc2](https://github.com/kindlingai/tessera/commit/dfcdcc202f2caf461ce9e4534e640a83835d60f1))
* **mla:** add host-backed embeddings and headless MLA MTP ([#1446](https://github.com/kindlingai/tessera/issues/1446)) ([4aa8cf8](https://github.com/kindlingai/tessera/commit/4aa8cf8f2cec8590ee3cc627ebf130a4fe1ce5ec))
* **models:** add Kimi-K3.1-Pro model recipe and parity suite ([#1475](https://github.com/kindlingai/tessera/issues/1475)) ([f40981a](https://github.com/kindlingai/tessera/commit/f40981a6f71f9887c91a54c8a13c142f7d921e88))
* **serve:** add --tune HTTP routes to explain, apply and measure recipes ([#1457](https://github.com/kindlingai/tessera/issues/1457)) ([3019367](https://github.com/kindlingai/tessera/commit/301936709554f289d3e888e900fbabfcde1e2492))
* **tune:** speculative batch knobs ([#1494](https://github.com/kindlingai/tessera/issues/1494)) ([1bdf2de](https://github.com/kindlingai/tessera/commit/1bdf2de078963dd35782069acaf78fadf38683a3))


### Bug Fixes

* **attention,engine,speculate:** enable Hy4 DFly2 speculation with GroupIndex peek/commit and sliding rings ([#1514](https://github.com/kindlingai/tessera/issues/1514)) ([2238ea5](https://github.com/kindlingai/tessera/commit/2238ea52679b5efab4f4c314c839e2ab1e8a3e50))
* **cuda-attention:** make GroupIndex top-k candidate order deterministic across TP ranks ([#1517](https://github.com/kindlingai/tessera/issues/1517)) ([0542597](https://github.com/kindlingai/tessera/commit/05425973d6386d8afc406307fb392ab1b57dd580))
* **gpukit:** stop the ROCm open when a device probe fails ([#1458](https://github.com/kindlingai/tessera/issues/1458)) ([ccf36ed](https://github.com/kindlingai/tessera/commit/ccf36ed9fad431dcec77b05750bd8803d36b0294))
* **hooks:** treat dense top_k == experts as non-MoE in StepCost ([#1521](https://github.com/kindlingai/tessera/issues/1521)) ([8aa7f65](https://github.com/kindlingai/tessera/commit/8aa7f65254004d34aa20e3fa720eef9452d90e02))
* **lower:** return error for non-2D rotated weights ([#1533](https://github.com/kindlingai/tessera/issues/1533)) ([934d625](https://github.com/kindlingai/tessera/commit/934d6257351b9dbdeacd45ef989ac3a4f0d131b8))
* **metal:** store plain MTLB slices and verify disk cache loadability ([#1546](https://github.com/kindlingai/tessera/issues/1546)) ([62e827b](https://github.com/kindlingai/tessera/commit/62e827bbf265d5cac9af05b060d9d64edece2672))


### Performance

* **attention:** expose tunable knobs for CUDA ragged conv kernels ([#1484](https://github.com/kindlingai/tessera/issues/1484)) ([2f95458](https://github.com/kindlingai/tessera/commit/2f9545893782c962ae79cfd432071e6a4fc76d6d))
* **cuda-kernels:** add register-resident 512-wide MoE route_wave512 kernel and BF16 I/O ([#1471](https://github.com/kindlingai/tessera/issues/1471)) ([f9caed0](https://github.com/kindlingai/tessera/commit/f9caed08b05856e553a6446ad93f982d3d925bdf))
* **cuda-kernels:** fuse dual-RMS concat and MXFP8 Gate::down ([#1463](https://github.com/kindlingai/tessera/issues/1463)) ([5c371b7](https://github.com/kindlingai/tessera/commit/5c371b72bb6389238d067a300e7a0a897bf0c667))
* **cuda:** trellis decode speedups for RTX 3090 ([#1528](https://github.com/kindlingai/tessera/issues/1528)) ([792229c](https://github.com/kindlingai/tessera/commit/792229cd4a9b65a82c482bef8b9628f291866e3b))
* **device-linear:** add k%256 r64_mx8 path, wide sm_120 split-K, and single-use multi fusion ([#1468](https://github.com/kindlingai/tessera/issues/1468)) ([b968ac3](https://github.com/kindlingai/tessera/commit/b968ac3e8f1103092a85a82b88304a453e04e970))
* **device-linear:** expose tunable decode knobs for fast_gemv_mxfp8 and fast_gemv_int4_g32 ([#1496](https://github.com/kindlingai/tessera/issues/1496)) ([2d82188](https://github.com/kindlingai/tessera/commit/2d821888e906d3a7e8f8c9ea6a0d528d0c5fb7c9))
* **engine:** parallelize PleStore 64-thread gather and async next-chunk prefetch ([#1467](https://github.com/kindlingai/tessera/issues/1467)) ([3d0e788](https://github.com/kindlingai/tessera/commit/3d0e78831d9561f18172678c67d09f7551734f90))
* **glm53-moe:** reuse-aware cp.async weights and 4-CTA fc2_pf ([#1452](https://github.com/kindlingai/tessera/issues/1452)) ([857118d](https://github.com/kindlingai/tessera/commit/857118dd47e8c28c8cdcc1dfec55166b58632218))
* **linear:** batch loads and group columns in lanes_split ([#1541](https://github.com/kindlingai/tessera/issues/1541)) ([46d669f](https://github.com/kindlingai/tessera/commit/46d669f268758ae1d4604c6d62b3fd767b8b8912))
* **lower,checkpoint,bundle:** size TrellisMix weight slots from exact manifest bytes ([#1515](https://github.com/kindlingai/tessera/issues/1515)) ([e66db83](https://github.com/kindlingai/tessera/commit/e66db839189597658097997a3e0965abc335d91e))
* **metal-attention:** register attn_metal and mla_metal split knobs ([#1503](https://github.com/kindlingai/tessera/issues/1503)) ([cb0d676](https://github.com/kindlingai/tessera/commit/cb0d676d47088ef4c15a46cb1abac858ec6b6197))
* **metal-attention:** register indexer_metal tile_keys knobs ([#1512](https://github.com/kindlingai/tessera/issues/1512)) ([6e29e5f](https://github.com/kindlingai/tessera/commit/6e29e5f7bd3129cdec0414dd27b76ef727ee5d26))
* **metal-attention:** register sunk_dec_metal schedule knobs ([#1500](https://github.com/kindlingai/tessera/issues/1500)) ([401b427](https://github.com/kindlingai/tessera/commit/401b42756b55e6fc0857c6c72c3568baf789e821))
* **metal-attention:** vectorize bf16 KV staging with 128-bit loads in sunk_dec_metal ([#1462](https://github.com/kindlingai/tessera/issues/1462)) ([c46e93a](https://github.com/kindlingai/tessera/commit/c46e93a48877c47f45baea28301048841e78172d))
* **metal-linear:** add dedicated m=1 entry with 128-bit weight loads in gate2_small ([#1469](https://github.com/kindlingai/tessera/issues/1469)) ([a4e724d](https://github.com/kindlingai/tessera/commit/a4e724dbba17a28baeeb23f86dbba4fb086e0162))
* **metal-linear:** enable fast FP16 MMA trellis kernels for uniform PMCGX experts ([#1539](https://github.com/kindlingai/tessera/issues/1539)) ([d1eb322](https://github.com/kindlingai/tessera/commit/d1eb322b2c1af8bccdd2972311137a79f26907d6))
* **metal-linear:** register block_metal split and small_n knobs ([#1511](https://github.com/kindlingai/tessera/issues/1511)) ([d83d0d2](https://github.com/kindlingai/tessera/commit/d83d0d2457a6f917b2f7dcad7fc571be59d7214d))
* **metal-linear:** register trellis_metal and picked_trellis_metal knobs ([#1501](https://github.com/kindlingai/tessera/issues/1501)) ([0f4a3eb](https://github.com/kindlingai/tessera/commit/0f4a3eb2d582768f16a7cfb6082348902a38eca3))
* **metal:** register per-runner metal_replay chunking knobs ([#1520](https://github.com/kindlingai/tessera/issues/1520)) ([88ff2c6](https://github.com/kindlingai/tessera/commit/88ff2c6ce605b07197fa957d326babd8d86090b7))
* **recipe:** fetch only a manifest's dense tensors ([#1464](https://github.com/kindlingai/tessera/issues/1464)) ([6396216](https://github.com/kindlingai/tessera/commit/6396216db4d68036c1f44b08378fd9a450282411))
* **rocm:** trellis decode speedups for Strix Halo ([#1529](https://github.com/kindlingai/tessera/issues/1529)) ([8022595](https://github.com/kindlingai/tessera/commit/80225954ec061576c37e882f2d07aef90a4a2784))
* **run:** build warm kernels at once and scan kernel files on change ([#1474](https://github.com/kindlingai/tessera/issues/1474)) ([a5e290d](https://github.com/kindlingai/tessera/commit/a5e290df617df9996e82c22414834487dd93bb50))
* **serve:** enable adaptive spec length by default for multi-slot MoE ([#1522](https://github.com/kindlingai/tessera/issues/1522)) ([b0b916f](https://github.com/kindlingai/tessera/commit/b0b916f5a5c9c60def72fb8b26810588ced75acb))
* **trellis:** build each prefill gen kernel on its own ([#1535](https://github.com/kindlingai/tessera/issues/1535)) ([e3b7b7d](https://github.com/kindlingai/tessera/commit/e3b7b7d7bc137d0892fcb1c49f93841815394905))

## [0.4.18](https://github.com/kindlingai/tessera/compare/v0.4.17...v0.4.18) (2026-12-01)


### Features

* add Ampere sm_86 support ([#1416](https://github.com/kindlingai/tessera/issues/1416)) ([935eaee](https://github.com/kindlingai/tessera/commit/935eaee05f28fcf32d8655e869fc01649ebf3878))
* **bundle:** repack model weights as int4_g32 ([#1418](https://github.com/kindlingai/tessera/issues/1418)) ([1d764a0](https://github.com/kindlingai/tessera/commit/1d764a097021259f4059e4a39b4e2f13ef9def0f))
* **gpukit:** add Intel Level Zero runtime ([#1411](https://github.com/kindlingai/tessera/issues/1411)) ([5570e06](https://github.com/kindlingai/tessera/commit/5570e0615ee4c27af2108b0eda8b7f0b293e3729))
* **graph:** add per-channel vector decay to Op::Delta ([#1433](https://github.com/kindlingai/tessera/issues/1433)) ([54f2892](https://github.com/kindlingai/tessera/commit/54f28925b65fe5c89feab3fa9aa5ff17b4ae742d))
* **install:** install the newest release, prerelease included, with TESSERA_VERSION=next ([#1405](https://github.com/kindlingai/tessera/issues/1405)) ([d364f0e](https://github.com/kindlingai/tessera/commit/d364f0ee55e4af85d42ef84a1563ffd89f90f7c9))
* **intel:** lower dense decoder prefill without matrix tiles ([#1412](https://github.com/kindlingai/tessera/issues/1412)) ([6633878](https://github.com/kindlingai/tessera/commit/6633878dd5ed453cfb96920f6e3173a4aa6efd44))
* **mem:** add K1.5 and K2.5 half-integer trellis forms ([#1440](https://github.com/kindlingai/tessera/issues/1440)) ([3a8c00e](https://github.com/kindlingai/tessera/commit/3a8c00e544cc7ae8e9a04c6fd71efbb06b890bbd))
* **mem:** add pmul1x-f16 trellis codebook and forms ([#1426](https://github.com/kindlingai/tessera/issues/1426)) ([1298af2](https://github.com/kindlingai/tessera/commit/1298af219d3baa6e4603192f4d62ddcda23d9a05))
* **models:** add Qwen4 dense and QSA sparse attention support ([#1422](https://github.com/kindlingai/tessera/issues/1422)) ([3466f4d](https://github.com/kindlingai/tessera/commit/3466f4d6212f047654403d1b2d7d4f6e37c921de))
* **rules:** add attn_res knobs for warps, register cache and launch bounds ([#1414](https://github.com/kindlingai/tessera/issues/1414)) ([d445116](https://github.com/kindlingai/tessera/commit/d445116190b271f6d3801feef39f81e721750db4))
* stop when a GPU is present but its backend is not built ([#1444](https://github.com/kindlingai/tessera/issues/1444)) ([7bd2c9e](https://github.com/kindlingai/tessera/commit/7bd2c9efcd04c42c1602cf6f4acb0f8604ae3193))


### Bug Fixes

* **bundle:** name the config file a draft load could not read ([#1445](https://github.com/kindlingai/tessera/issues/1445)) ([aa6a86c](https://github.com/kindlingai/tessera/commit/aa6a86c70bf4453519b17d2241f4a588ff6997d8))
* **device:** fall back to plain cp16 in cp16_evict on sm_90+ ([#1438](https://github.com/kindlingai/tessera/issues/1438)) ([c01055e](https://github.com/kindlingai/tessera/commit/c01055edf2b0a7f8ecd0c0bb7ef3628328b7019a))
* **rocm:** read lanes from HIP and name the refused rule ([#1455](https://github.com/kindlingai/tessera/issues/1455)) ([98b53db](https://github.com/kindlingai/tessera/commit/98b53db2297664df63fad6895e8b599d48131c9c))


### Performance

* **attend:** add SM120 MXFP8 INT4 MLA v512 kernels ([#1441](https://github.com/kindlingai/tessera/issues/1441)) ([a0c9695](https://github.com/kindlingai/tessera/commit/a0c96957287ff989a28cc3e1876dcc2c36c1e845))
* **attention:** add analytical load model for ConvRows so conv_span_cuda wins prefill ([#1439](https://github.com/kindlingai/tessera/issues/1439)) ([7c6f91c](https://github.com/kindlingai/tessera/commit/7c6f91c2339aaa40055ad69080ad7584c111d700))
* **attention:** parallelize conv_rows_cuda scan, 4-row loads, and split cc_commit32 ([#1370](https://github.com/kindlingai/tessera/issues/1370)) ([b2b64d6](https://github.com/kindlingai/tessera/commit/b2b64d6a4908cb7492fe062fb2a8ba5df39aca4a))
* **cuda-rocm-attention:** add D=256 CUDA flash_sunk_cuda prefill kernels ([#1404](https://github.com/kindlingai/tessera/issues/1404)) ([6dce6aa](https://github.com/kindlingai/tessera/commit/6dce6aa5ef6b24cc1e3b1185d2ec2d8321f222ba))
* **cuda-rocm-trellis:** add 32-row pre-staged trellis tile and skip split-K at base&gt;=32 ([#1402](https://github.com/kindlingai/tessera/issues/1402)) ([8564df2](https://github.com/kindlingai/tessera/commit/8564df2f799bd745079cf08ec455bba4d885d999))
* **cuda-rocm-trellis:** parallelize ptr_group for all bucket counts and lower group_min_rows to 32 ([#1388](https://github.com/kindlingai/tessera/issues/1388)) ([0eb8281](https://github.com/kindlingai/tessera/commit/0eb82810c9596af7e8ab80f6d7f5af3562eeae30))
* **device-linear:** double-buffer sw5 and evict streaming MXFP8 weights from L2 ([#1410](https://github.com/kindlingai/tessera/issues/1410)) ([9dcdb0a](https://github.com/kindlingai/tessera/commit/9dcdb0a89b7a548dab0da3543fc0cc2bb247c998))
* **device-linear:** double-buffered 256-col cp.async.ca loop for fg_mxfp8_r64 ([#1442](https://github.com/kindlingai/tessera/issues/1442)) ([f0665af](https://github.com/kindlingai/tessera/commit/f0665af208b2251b597e8a488c5c3935e29ca1d4))
* **device-linear:** use 64-row tiled fast_stacked_wide from M=17 ([#1403](https://github.com/kindlingai/tessera/issues/1403)) ([51ef30d](https://github.com/kindlingai/tessera/commit/51ef30d6f9cdcc54e2186d13ee77d7d59316eb30))
* **glm53-moe:** skip empty rows in fc1_stream and pf_store_bfrag ([#1413](https://github.com/kindlingai/tessera/issues/1413)) ([19eb2a4](https://github.com/kindlingai/tessera/commit/19eb2a409de64dc918309e45878a3634eee98f9b))
* **kernels:** add load_key to remaining chip-modeled kernels ([#1383](https://github.com/kindlingai/tessera/issues/1383)) ([92a4404](https://github.com/kindlingai/tessera/commit/92a44048ce04a7dd2ccc021087429246b0fef00f))
* **metal-attention:** specialize taps=4 dilation=1 path in cm_conv_t4 ([#1449](https://github.com/kindlingai/tessera/issues/1449)) ([b044517](https://github.com/kindlingai/tessera/commit/b0445173ee69ccc9288d184d4f963e386972c845))
* **metal-attention:** vectorize bf16 KV staging with 128-bit loads in flash_sunk_metal ([#1431](https://github.com/kindlingai/tessera/issues/1431)) ([a4b1487](https://github.com/kindlingai/tessera/commit/a4b1487c75d33e38fe0cbe7bf2af5b91c0a4ebd8))
* **metal-kernels:** compute attn_res softmax in-place in threadgroup memory ([#1456](https://github.com/kindlingai/tessera/issues/1456)) ([c1a4d5a](https://github.com/kindlingai/tessera/commit/c1a4d5a43c4590e7446e8fee7c2e8ef2012452ee))
* **sim:** Ampere-aware cost model ([#1421](https://github.com/kindlingai/tessera/issues/1421)) ([74ff99d](https://github.com/kindlingai/tessera/commit/74ff99d54d31a54948b0f2f78b28820993790841))
* **speculate:** keep EKF updates in mixed dual batches and price batch dual-drafter cost ([#1423](https://github.com/kindlingai/tessera/issues/1423)) ([e858fb9](https://github.com/kindlingai/tessera/commit/e858fb9b10b89ac43aba466ec4ddd5c0ca027c64))
* **speculate:** keep solo multi-slot dual mode on adaptive batched path ([#1407](https://github.com/kindlingai/tessera/issues/1407)) ([c3dad93](https://github.com/kindlingai/tessera/commit/c3dad937a24430c43bf9dfa798827be1e5b0121d))
* **speculate:** trim MTP drafter lm_head rows to span endpoints ([#1415](https://github.com/kindlingai/tessera/issues/1415)) ([120bb16](https://github.com/kindlingai/tessera/commit/120bb16b7b1d7c3a1ea633d43fafbaaf7155d061))

## [0.4.17](https://github.com/kindlingai/tessera/compare/v0.4.16...v0.4.17) (2026-11-30)


### Features

* **hy4:** ship HF-pinned v3 best-default recipes with DFly2 mtp=5 ([#1391](https://github.com/kindlingai/tessera/issues/1391)) ([c259489](https://github.com/kindlingai/tessera/commit/c259489888a1a166b437f5f18d943708907e31a6))
* **kv:** support INT4 MLA KV latent (--kv-dtype int4) ([#1381](https://github.com/kindlingai/tessera/issues/1381)) ([cc71c68](https://github.com/kindlingai/tessera/commit/cc71c68cc17555516a57675c0608a2df4f3c19e7))
* **lower:** write the cover search to TESSERA_LOWER_REPORT ([#1400](https://github.com/kindlingai/tessera/issues/1400)) ([539a39a](https://github.com/kindlingai/tessera/commit/539a39a70e8d787c9a010380a8c12a0c08e38013))
* **serve:** add OpenAI /v1/responses endpoint with pluggable store ([#1392](https://github.com/kindlingai/tessera/issues/1392)) ([c5752a3](https://github.com/kindlingai/tessera/commit/c5752a3e5124dd29cd3be1071013ff4e791de824))


### Bug Fixes

* **gpukit:** find HIP in ROCm core folders and name each GPU load error ([#1399](https://github.com/kindlingai/tessera/issues/1399)) ([28c35eb](https://github.com/kindlingai/tessera/commit/28c35eb4e1a079d21b1006eaf5fe7c214f941bdd))
* **npm:** refuse a platform package of another version ([#1385](https://github.com/kindlingai/tessera/issues/1385)) ([a59483b](https://github.com/kindlingai/tessera/commit/a59483b9556b893e5532362241b80cc4cc18e0c7))


### Performance

* **cuda-rocm-kernels:** 8-row double-buffered coalesced cuda_gate_mm_norm ([#1360](https://github.com/kindlingai/tessera/issues/1360)) ([9c86520](https://github.com/kindlingai/tessera/commit/9c86520da0699fb4a99eb37da500e7902385484f))
* **cuda:** evict streaming bf16 and trellis weights and guard NT=8 tiles ([#1390](https://github.com/kindlingai/tessera/issues/1390)) ([55fb938](https://github.com/kindlingai/tessera/commit/55fb938ecd324efe34f4e23c512cd9e87031c920))
* **device-linear:** add pre-quantized 64x64 s512 MXFP8 kernels for M=2..64 ([#1382](https://github.com/kindlingai/tessera/issues/1382)) ([261df09](https://github.com/kindlingai/tessera/commit/261df095140b83f7048ed22184d39e3b2a9c5bab))
* **device-linear:** avoid O(N^2) reader scans in find_multi_group ([#1395](https://github.com/kindlingai/tessera/issues/1395)) ([d20f4df](https://github.com/kindlingai/tessera/commit/d20f4df348bb6e88327acbe61b54f97dfbcea095))
* **device-linear:** evict streaming int4_r64 weights from L2 ([#1398](https://github.com/kindlingai/tessera/issues/1398)) ([b1b1e66](https://github.com/kindlingai/tessera/commit/b1b1e665450e3b6506ab9d61b9b30c6ccc7e43cd))
* **glm53-moe:** use TC router from M=7 and skip empty row tiles ([#1394](https://github.com/kindlingai/tessera/issues/1394)) ([674cb78](https://github.com/kindlingai/tessera/commit/674cb78cbaac7f8b96eaa9e7c90da0d739a47d71))
* **linear:** cache loop-trip ops and speed up propose and load_key ([#1401](https://github.com/kindlingai/tessera/issues/1401)) ([d224f10](https://github.com/kindlingai/tessera/commit/d224f104d1ae478083df7353c9f094823a2ea78d))
* **lower:** cut allocations and redundant lookups in select ([#1384](https://github.com/kindlingai/tessera/issues/1384)) ([802b925](https://github.com/kindlingai/tessera/commit/802b925fa47ee66f3d46fb85481aa09af71e864a))
* **speculate:** maximize harmonic mean throughput in batch adaptive allocator ([#1393](https://github.com/kindlingai/tessera/issues/1393)) ([ed1c043](https://github.com/kindlingai/tessera/commit/ed1c04306812766c3ed62366fc889cf96d1ccfec))

## [0.4.16](https://github.com/kindlingai/tessera/compare/v0.4.15...v0.4.16) (2026-11-30)


### Features

* **models,bundle,tasks:** add native Qwen3.5 vision support ([#1377](https://github.com/kindlingai/tessera/issues/1377)) ([7a989a7](https://github.com/kindlingai/tessera/commit/7a989a7d87b159d9df0066b5136c9011e2e5302e))


### Performance

* **cuda-rocm-attention:** add CUDA tensor-core split-K FP8 verify attention ([#1352](https://github.com/kindlingai/tessera/issues/1352)) ([bd58168](https://github.com/kindlingai/tessera/commit/bd58168b7185bb311940adb6829d3b5a45d04098))
* **device-linear:** vectorize mx8 epilogue and stop unrolling store loop ([#1356](https://github.com/kindlingai/tessera/issues/1356)) ([4c6c4f3](https://github.com/kindlingai/tessera/commit/4c6c4f32d79ccaff75ebc963ca4c2b9213b97bbd))
* **glm53-moe:** parallelize route top-8 pick, tile router to 64x32, and use ks1=2 at M=24..32 ([#1375](https://github.com/kindlingai/tessera/issues/1375)) ([afb6317](https://github.com/kindlingai/tessera/commit/afb63173a84ff48048a3ca4838f3108cb16f6ba7))
* **sim:** scale nvidia compute time by active SM share ([#1357](https://github.com/kindlingai/tessera/issues/1357)) ([34f208b](https://github.com/kindlingai/tessera/commit/34f208b79b62f231ec1d7457f58afa1df908c999))

## [0.4.15](https://github.com/kindlingai/tessera/compare/v0.4.14...v0.4.15) (2026-11-30)


### Performance

* **device-linear:** add multi-output r64 MXFP8 kernels with fused split-K for M=17..64 ([#1365](https://github.com/kindlingai/tessera/issues/1365)) ([e35e8d8](https://github.com/kindlingai/tessera/commit/e35e8d81a4d9b32310f938c1bbb58f42dae7cb9d))
* **glm53-moe:** eliminate 56B register spill in glm53_fc1_pf ([#1363](https://github.com/kindlingai/tessera/issues/1363)) ([4205c72](https://github.com/kindlingai/tessera/commit/4205c723779948c3ec1a9e3ce1f72b2a052620e9))
* **glm53-moe:** use L2 evict-first on weights, overlap fc1_pf loads, and raise prefill crossover to 32 ([#1374](https://github.com/kindlingai/tessera/issues/1374)) ([06fa620](https://github.com/kindlingai/tessera/commit/06fa620cc1b0f8075b04e966a616f4f69b6ca79a))
* **glm53-moe:** use slot_cap=8 at M=32 ([#1372](https://github.com/kindlingai/tessera/issues/1372)) ([8601eba](https://github.com/kindlingai/tessera/commit/8601eba121970d52fc5c2ddd06e9a9d50cc7b37c))
* **speculate:** add per-slot MTP fallback and overlap tap reads in batched dual mode ([#1373](https://github.com/kindlingai/tessera/issues/1373)) ([539c672](https://github.com/kindlingai/tessera/commit/539c6729ae642160a55c16c26ae8ea97313d9e32))

## [0.4.14](https://github.com/kindlingai/tessera/compare/v0.4.13...v0.4.14) (2026-11-30)


### Features

* **bundle,serve:** add --head-dtype flag to repack lm_head on load ([#1310](https://github.com/kindlingai/tessera/issues/1310)) ([a8b54c6](https://github.com/kindlingai/tessera/commit/a8b54c669d30a3192a6346b79f04427d49f149db))
* **engine,models,bundle:** serve untied Qwen3.5 embed_tokens from host PleStore ([#1313](https://github.com/kindlingai/tessera/issues/1313)) ([26b9dad](https://github.com/kindlingai/tessera/commit/26b9dad5aeec48a7c392f33f5fac1607cbe19254))
* **models,engine,speculate,bundle:** add headless Qwen3.5 MTP with adaptive DraftVocab ([#1341](https://github.com/kindlingai/tessera/issues/1341)) ([5b2e5c0](https://github.com/kindlingai/tessera/commit/5b2e5c01c74b7435dc92235c7183688d68fc7a92))
* wire VisionTower and --vision-path into speculative serving ([#1279](https://github.com/kindlingai/tessera/issues/1279)) ([dd2397a](https://github.com/kindlingai/tessera/commit/dd2397a2574f354f6c92c86e81a6a6d7b938cea9))


### Bug Fixes

* **attention:** write keep spare during Peeks in conv_rows_cuda ([#1327](https://github.com/kindlingai/tessera/issues/1327)) ([7bced43](https://github.com/kindlingai/tessera/commit/7bced43ce8732caf92623911cc50a0cd7a4872b0))
* **cli:** print the tessera command in the generated model tables ([64ae235](https://github.com/kindlingai/tessera/commit/64ae235a604d0ae0dc8fdd6014de9164743f8af7))
* **cli:** use Metal working set for macOS available memory sizing ([#1316](https://github.com/kindlingai/tessera/issues/1316)) ([850854b](https://github.com/kindlingai/tessera/commit/850854bd3c333366bb505fcf18f52cf4837b903c))
* **engine,serve:** scale host-tier index cap to RAM budget and sync pool open ([#1312](https://github.com/kindlingai/tessera/issues/1312)) ([c7c3507](https://github.com/kindlingai/tessera/commit/c7c35071f1f9caf0b25c9154de25aa55283439e3))
* **hooks:** keep 2048 as context bucket floor when cap is 2048 ([#1296](https://github.com/kindlingai/tessera/issues/1296)) ([91fe7b5](https://github.com/kindlingai/tessera/commit/91fe7b5cfd426a2b7e4225fdb5455d855e8dc5bc))
* **run-device:** fit expert pager after reuse_weights grows plan buffers ([#1311](https://github.com/kindlingai/tessera/issues/1311)) ([dc06111](https://github.com/kindlingai/tessera/commit/dc061113569fc11f6355b28f98774c2383d86d02))
* **run,run-device:** step-round large scratch and free before OOM retry ([#1319](https://github.com/kindlingai/tessera/issues/1319)) ([5bea450](https://github.com/kindlingai/tessera/commit/5bea45067475d38adb0942c5e2ae3c8eea1a6776))
* **speculate:** commit accepted stateful recurrent rows in BatchMtp ([#1317](https://github.com/kindlingai/tessera/issues/1317)) ([56ab3f6](https://github.com/kindlingai/tessera/commit/56ab3f6c778677aebcb6d36cab14de33abb01dcf))


### Performance

* **arx:** raise TWO_SHOT_BYTES to 512 KiB so M&lt;=48 stays on one_norm ([#1321](https://github.com/kindlingai/tessera/issues/1321)) ([253e611](https://github.com/kindlingai/tessera/commit/253e611b8158ca1c1d1b05b0c4e5fe2f436b0fc1))
* **attention:** fast-path contiguous conv_span_cuda and single-warp conv_rows_cuda ([#1335](https://github.com/kindlingai/tessera/issues/1335)) ([43d8bdf](https://github.com/kindlingai/tessera/commit/43d8bdf63d9cfec350556a7a9555abf43effc7f2))
* **cuda-rocm-kernels:** fuse BF16 gate projections, tanh blend, and RMSNorm on CUDA ([#1334](https://github.com/kindlingai/tessera/issues/1334)) ([0205124](https://github.com/kindlingai/tessera/commit/020512469aae296f96dae1db61b10988c4f24659))
* **cuda-rocm-trellis:** add MXFP8 tensor-core prefill kernels for picked trellis MoE ([#1349](https://github.com/kindlingai/tessera/issues/1349)) ([2bbd2d7](https://github.com/kindlingai/tessera/commit/2bbd2d75a71dc25022a9ab76d52980930aa74457))
* **cuda-rocm-trellis:** parallelize ptr_group prefix scan for buckets &lt;= 256 ([#1323](https://github.com/kindlingai/tessera/issues/1323)) ([f619b1c](https://github.com/kindlingai/tessera/commit/f619b1c09f67fc528ed9c66a0a86432d2ca4c105))
* **cuda-rocm-trellis:** remove small-M split-K bypass and target 192 CTAs ([#1354](https://github.com/kindlingai/tessera/issues/1354)) ([8ae109f](https://github.com/kindlingai/tessera/commit/8ae109f0643d90c3d834420ca07c628d7c75bbc2))
* **cuda:** add N=8 coalesced-16 BF16 GEMM kernel for narrow outputs ([#1302](https://github.com/kindlingai/tessera/issues/1302)) ([ac0d0ce](https://github.com/kindlingai/tessera/commit/ac0d0ce97925670ec31a6aa02d892834963d377c))
* **cuda:** eliminate attn_res local-memory spill and cache small joined pass ([#1299](https://github.com/kindlingai/tessera/issues/1299)) ([40916ef](https://github.com/kindlingai/tessera/commit/40916ef70a35fb09dd18984fd42564e88fe74afb))
* **cuda:** lift FP8 flash_sunk_cuda to 3 CTAs/SM and fuse softmax scale ([#1303](https://github.com/kindlingai/tessera/issues/1303)) ([dbb187e](https://github.com/kindlingai/tessera/commit/dbb187e5ad08084c670b21c6e2a170da3b46017f))
* **cuda:** stage 16 FP8 KV tokens in decode verify attention ([#1301](https://github.com/kindlingai/tessera/issues/1301)) ([d0dc489](https://github.com/kindlingai/tessera/commit/d0dc489954199986e4272a0409f0423eeafb4dc5))
* **device-grid:** use gpu-scope release/acquire for ARX ST_GO ([#1343](https://github.com/kindlingai/tessera/issues/1343)) ([52e766b](https://github.com/kindlingai/tessera/commit/52e766b64e8a508dbb0cd17caeade2135472a190))
* **device-linear:** add competing wide-SM MXFP8 split-K rule ([#1318](https://github.com/kindlingai/tessera/issues/1318)) ([9e0ee6b](https://github.com/kindlingai/tessera/commit/9e0ee6b3696d71fdc40d21aa872281a6bc5a32a1))
* **device-linear:** add K_STEP=512 coalesced MXFP8 matmul path ([#1348](https://github.com/kindlingai/tessera/issues/1348)) ([4e55350](https://github.com/kindlingai/tessera/commit/4e55350bf948e415712d6ad9dd7bc3746ef232dc))
* **device-linear:** add K_STEP=512 coalesced path to mxfp8 r64 matmul ([#1355](https://github.com/kindlingai/tessera/issues/1355)) ([b2e4873](https://github.com/kindlingai/tessera/commit/b2e48738e98672e08698f6e61b424e0815fd48d3))
* **device-linear:** add MXFP8 r32 and multi-output r32 kernels for M=17..32 ([#1331](https://github.com/kindlingai/tessera/issues/1331)) ([ccbd7c5](https://github.com/kindlingai/tessera/commit/ccbd7c56d99dd34276f7745b8138c34405f709b8))
* **device-linear:** align multi split-K threshold and route large-N bf16 to Bf16Tall ([#1298](https://github.com/kindlingai/tessera/issues/1298)) ([e175a04](https://github.com/kindlingai/tessera/commit/e175a0423c12444f841a42afd34aa1a84d750563))
* **device-linear:** double-buffer MXFP8 r8/r16 ld_nc4 loads and use 6 CTAs/SM for r8 ([#1297](https://github.com/kindlingai/tessera/issues/1297)) ([43ac7ce](https://github.com/kindlingai/tessera/commit/43ac7ced0c0b9198fdfdb879e8d81da6fd5991f2))
* **device-linear:** propose r64/r64_sk for M=17..32 and r16_sk for narrow-N M=17..64 ([#1347](https://github.com/kindlingai/tessera/issues/1347)) ([87f3f1d](https://github.com/kindlingai/tessera/commit/87f3f1d3f57c6f54866062bf6e9e17cc2e6c5af4))
* **device-linear:** use BK=64 coalesced loads in bf16 tensor-core matmul ([#1353](https://github.com/kindlingai/tessera/issues/1353)) ([9b6d958](https://github.com/kindlingai/tessera/commit/9b6d958492f967fe2dc1c3edb84a21e0a540113e))
* **engine,serve:** warm Role::Logits decode plans and walk own_rows buckets ([#1300](https://github.com/kindlingai/tessera/issues/1300)) ([2df274b](https://github.com/kindlingai/tessera/commit/2df274b3ac472b5da4a9fe29203c0c8946e70536))
* **engine,speculate,serve:** warm stateful verify, short prefill, and drafter plans ([#1326](https://github.com/kindlingai/tessera/issues/1326)) ([30be480](https://github.com/kindlingai/tessera/commit/30be480afbe0cb9805b7ca47cfb26913c4b46716))
* **glm53-moe:** add 32x32 BF16 TC router and 3-CTA 32-row fc1_pf slots ([#1337](https://github.com/kindlingai/tessera/issues/1337)) ([e722ba8](https://github.com/kindlingai/tessera/commit/e722ba871befad8005c5df71865e51013eb3538f))
* **glm53-moe:** double-buffer weight tiles and use fc2_pf for decode ([#1351](https://github.com/kindlingai/tessera/issues/1351)) ([40c20cd](https://github.com/kindlingai/tessera/commit/40c20cd302685d7e1f273149e87dd67cf56ff753))
* **glm53-moe:** inline MX8 activation turn in fc1_pf and lower prefill threshold to 16 ([#1325](https://github.com/kindlingai/tessera/issues/1325)) ([6b2e995](https://github.com/kindlingai/tessera/commit/6b2e995cb3cd857473350bf7a186fdcf948c0a17))
* **glm53-moe:** use MX8 MMA and lower split factors in fc1/fc2 ([#1344](https://github.com/kindlingai/tessera/issues/1344)) ([778a49d](https://github.com/kindlingai/tessera/commit/778a49dc50dea936be93cd812d71b234be743f51))
* **glm53-moe:** use slot_cap=8 (4 CTAs/SM) for M=33..64 prefill MoE ([#1358](https://github.com/kindlingai/tessera/issues/1358)) ([aa268e4](https://github.com/kindlingai/tessera/commit/aa268e46ac2c66749c9450b42c707560e919b9e1))
* **metal-attention,lower:** skip spare kept-state allocation for no-spare peeking kernels ([#1308](https://github.com/kindlingai/tessera/issues/1308)) ([a02e172](https://github.com/kindlingai/tessera/commit/a02e17251a64d6c3c9463ac9bcf9e468fb3c6af1))
* **metal-linear,gpukit:** use add-sub E4M3 rounding with safe_math in trellis_metal ([#1340](https://github.com/kindlingai/tessera/issues/1340)) ([9b33f03](https://github.com/kindlingai/tessera/commit/9b33f0334f54657bc0383e4a1d879cbb9a6a0e4b))
* **rocm-linear:** BF16 WMMA K=128 tiles and BM=8 fdot2 grouped MoE decode ([#1106](https://github.com/kindlingai/tessera/issues/1106)) ([17d836d](https://github.com/kindlingai/tessera/commit/17d836db5047ee5d21092923afbdaece18a348f5))
* **rocm:** DeltaNet and conv1d kernels, head 256 attention, Q4_0 GEMV/GEMM, E4M3 cache budget and BF16 split-K ([#1254](https://github.com/kindlingai/tessera/issues/1254)) ([8f519bd](https://github.com/kindlingai/tessera/commit/8f519bddfe7d7db511b05d7da3533af01dc20c2f))
* **rocm:** F32 GEMV/GEMM, on-GPU sampling, FP8 flash_sunk, fused lm_head argmax and PLE prefix reuse ([#1247](https://github.com/kindlingai/tessera/issues/1247)) ([a244322](https://github.com/kindlingai/tessera/commit/a244322c53d6c3aa8c19e870a5b5fbc56d5360cb))
* **rocm:** replan dedupe, E4M3 pf64/pf128, rocm argmax, INT4 WMMA and fused MoE gate/up/SwiGLU ([#1217](https://github.com/kindlingai/tessera/issues/1217)) ([eaae355](https://github.com/kindlingai/tessera/commit/eaae3553be8a21eb941d8dca675aa950605ed70e))
* **rocm:** WMMA grouped verify, prompt-boundary snapshot, E4M3 prefill cache and BF16 BK=64 GEMM ([#1330](https://github.com/kindlingai/tessera/issues/1330)) ([c8bfcb0](https://github.com/kindlingai/tessera/commit/c8bfcb0e69f9df466ba6d9131fc64e923a8b7423))
* **speculate,hooks,serve:** batch DFlash in dual mode and coalesce tap reads ([#1324](https://github.com/kindlingai/tessera/issues/1324)) ([37b5930](https://github.com/kindlingai/tessera/commit/37b593083992a0d86ebf4705880cb14dae0161c7))
* **speculate,serve:** warm MTP decode and catchup plans at startup ([#1350](https://github.com/kindlingai/tessera/issues/1350)) ([37e1d0f](https://github.com/kindlingai/tessera/commit/37e1d0fa30da2194d49f6148197753e585821483))
* **speculate:** avoid strided over-reads and overlap DFlash launch with tap reads ([#1362](https://github.com/kindlingai/tessera/issues/1362)) ([0de682a](https://github.com/kindlingai/tessera/commit/0de682a147ffa5bbe34aaf24726cf0630e85b8b5))
* **speculate:** defer unused MTP catchup flushes during batched DFlash ([#1359](https://github.com/kindlingai/tessera/issues/1359)) ([b7bbd99](https://github.com/kindlingai/tessera/commit/b7bbd999fb0c197685f37a7e9a6cdb8ff2d36e2f))
* **speculate:** forward Sum::sum_add_norm in SharedSum ([#1304](https://github.com/kindlingai/tessera/issues/1304)) ([7b06176](https://github.com/kindlingai/tessera/commit/7b061762c2b0db35fd8e2afb60d35c7c8a61c921))
* **speculate:** shorten prose DFlash dwell and extend probe backoff ([#1361](https://github.com/kindlingai/tessera/issues/1361)) ([8704934](https://github.com/kindlingai/tessera/commit/870493445132816ccc2a1d6cdbbcc101f11ee3ad))

## [0.4.13](https://github.com/kindlingai/tessera/compare/v0.4.12...v0.4.13) (2026-11-30)


### Features

* **bundle,serve:** load Hy4 DFly2 sidecar weights and wire --mtp serving with vision ([#1237](https://github.com/kindlingai/tessera/issues/1237)) ([f32cf3e](https://github.com/kindlingai/tessera/commit/f32cf3e185f3342efce3c6cad51802bb6c0d58b4))
* **platform:** warn at load on memory pressure or a shared GPU ([#1278](https://github.com/kindlingai/tessera/issues/1278)) ([541cd82](https://github.com/kindlingai/tessera/commit/541cd825e377b901a48f5559f88e3b0e87fbb18c))


### Bug Fixes

* **release:** check usage through --help ([#1286](https://github.com/kindlingai/tessera/issues/1286)) ([22b2b62](https://github.com/kindlingai/tessera/commit/22b2b62e789372956d1e5b8dabe2db376e784b63))
* **serve:** pass the load to open_target in the DFly2 path ([f312222](https://github.com/kindlingai/tessera/commit/f312222edbfe003c88e1e5114aa7cac052925953))


### Performance

* **attention:** add single-launch vectorized conv_rows_cuda for short and multi-slot verify batches ([#1289](https://github.com/kindlingai/tessera/issues/1289)) ([fdb355d](https://github.com/kindlingai/tessera/commit/fdb355d67e1d043f1c2de50df46f9e5b27659685))
* **device-linear:** native MXFP8 MMA and double-buffered staging in r64 on sm_120+ ([#1282](https://github.com/kindlingai/tessera/issues/1282)) ([cc80aeb](https://github.com/kindlingai/tessera/commit/cc80aeb457cdc66005c1ad9220d13e2ff2572c24))
* **device-rules:** guard CUDA M&lt;=64 decode-verify routing to keys&lt;=4096 ([#1280](https://github.com/kindlingai/tessera/issues/1280)) ([437e1bf](https://github.com/kindlingai/tessera/commit/437e1bf484f4bcbb553a643bcda8fbfb3aae4ff6))
* **lower:** peel shared Expand/Reshape views in Coded picked matmuls ([#1283](https://github.com/kindlingai/tessera/issues/1283)) ([4a442e3](https://github.com/kindlingai/tessera/commit/4a442e3c78fff62465578fc4470a63a35ddd17d3))
* **metal-attention:** support bf16 KV cache in flash_sunk_metal ([#1284](https://github.com/kindlingai/tessera/issues/1284)) ([17991a1](https://github.com/kindlingai/tessera/commit/17991a17f2bb35c7f181bf044a8324948d80e587))

## [0.4.12](https://github.com/kindlingai/tessera/compare/v0.4.11...v0.4.12) (2026-11-30)


### Features

* **cli:** print HELP.md when run with no arguments ([#1266](https://github.com/kindlingai/tessera/issues/1266)) ([6dc29b7](https://github.com/kindlingai/tessera/commit/6dc29b75a42ff9dcb70fbabc71fd3df21d7ddecb))
* **models,hooks,speculate:** add Hy4 DFly2 drafter model, tap hooks, and runtime ([#1236](https://github.com/kindlingai/tessera/issues/1236)) ([2efee25](https://github.com/kindlingai/tessera/commit/2efee253a1952fe2613370f28229b8c30a78943f))
* **models:** wire Inkling-2 virtual taps and DFlash2 after_correction/valid_vocab ([#1099](https://github.com/kindlingai/tessera/issues/1099)) ([6b5f6b7](https://github.com/kindlingai/tessera/commit/6b5f6b77dc6306ecea4cdaf96d98c01d44e90fb8))
* **speculate,engine:** support multi-slot stateful BatchDFlash ([#1265](https://github.com/kindlingai/tessera/issues/1265)) ([b0991f6](https://github.com/kindlingai/tessera/commit/b0991f673f1d1f24a71e10d63c9db068c06ac7ad))


### Bug Fixes

* **chat,serve:** keep GLM-5.3 vision replies out of thinking blocks ([#1275](https://github.com/kindlingai/tessera/issues/1275)) ([745c22f](https://github.com/kindlingai/tessera/commit/745c22f238a4d650bfa918d36348088235602cc5))
* **progress:** show nested compile counter under picking a command... ([#1271](https://github.com/kindlingai/tessera/issues/1271)) ([35c970b](https://github.com/kindlingai/tessera/commit/35c970b172dd36975b72fa11724cee7619af892f))
* **serve:** apply --weight-dtype weight repack on speculative draft/MTP paths ([#1268](https://github.com/kindlingai/tessera/issues/1268)) ([b34062e](https://github.com/kindlingai/tessera/commit/b34062ee3a653a685cb59bdfe0043538f02382fb))


### Performance

* **attention:** parallelize conv_span_cuda state scan and skip output on commit ([#1264](https://github.com/kindlingai/tessera/issues/1264)) ([07196f2](https://github.com/kindlingai/tessera/commit/07196f2da0649c8d271fa7e0ce7d151fd3f05224))
* **device-linear:** add bm=8 grouped decode/verify and shared PickGroup in CUDA picked_trellis ([#1267](https://github.com/kindlingai/tessera/issues/1267)) ([1b6c17b](https://github.com/kindlingai/tessera/commit/1b6c17b98d8581f45b8fe8b78c9b86476af728d3))
* **device-linear:** fuse activation epilogue in MXFP8/INT4 GEMV and skip small F32 matmuls ([#1235](https://github.com/kindlingai/tessera/issues/1235)) ([78f01f8](https://github.com/kindlingai/tessera/commit/78f01f88704eb626b6576019d12ef3161684e961))
* **device-linear:** pipeline CUDA BF16 MMA prefill GEMM with ldmatrix and 64x128 tile ([#1269](https://github.com/kindlingai/tessera/issues/1269)) ([4b4e0dd](https://github.com/kindlingai/tessera/commit/4b4e0dd02244c5ab82741cf6a9f7274b3082ec5a))
* **device-rules:** native FP8 E4M3 MMA and 16B async staging in cuda_sunk ([#1276](https://github.com/kindlingai/tessera/issues/1276)) ([35be3e7](https://github.com/kindlingai/tessera/commit/35be3e78468364866c2238f1e62dffbb8198cc96))
* **device-rules:** optimize CUDA flash_sunk_cuda prefill tiling and async staging ([#1261](https://github.com/kindlingai/tessera/issues/1261)) ([822f345](https://github.com/kindlingai/tessera/commit/822f34532f1acdbab0131b76abb549f8a3d53132))
* **device-rules:** route CUDA multi-slot verify attention (M&lt;=64) to split-K decode kernel ([#1272](https://github.com/kindlingai/tessera/issues/1272)) ([ede2240](https://github.com/kindlingai/tessera/commit/ede224096674ea523006c762e36e3a734e4e881c))
* **engine:** compile a plan's kernels in parallel ([#1238](https://github.com/kindlingai/tessera/issues/1238)) ([049ec78](https://github.com/kindlingai/tessera/commit/049ec781ae8f6310d9ad55dc2aee2b8964ca8feb))
* **metal:** cache compiled kernels on disk ([#1270](https://github.com/kindlingai/tessera/issues/1270)) ([1f8ac95](https://github.com/kindlingai/tessera/commit/1f8ac9595ebf917e64d0a3aefcff29a659a78d40))
* **settings:** raise default own_rows threshold from 16 to 64 ([#1273](https://github.com/kindlingai/tessera/issues/1273)) ([7799edf](https://github.com/kindlingai/tessera/commit/7799edf46e7f7d50945fa1a04ab50025f97c9440))
* **speculate,serve:** warm M=5,7,12 decode plans, grow BatchDFlash KV, and allow k=0 with cond ([#1260](https://github.com/kindlingai/tessera/issues/1260)) ([f24ff73](https://github.com/kindlingai/tessera/commit/f24ff738524d2708d7e495980768f951b0394d4a))

## [0.4.11](https://github.com/kindlingai/tessera/compare/v0.4.10...v0.4.11) (2026-11-30)


### Features

* **bundle,serve:** add --weight-dtype mxfp8 load-time repacking ([#1199](https://github.com/kindlingai/tessera/issues/1199)) ([0826a9c](https://github.com/kindlingai/tessera/commit/0826a9ca9e6350c855d77a15e2872a238a3a17f5))
* **bundle:** discover and load GLM-5.3 vision sidecar checkpoints ([#1242](https://github.com/kindlingai/tessera/issues/1242)) ([c23dab0](https://github.com/kindlingai/tessera/commit/c23dab02e4f92860d118c03ce327256d19a881a1))
* **chat:** add multimodal image sentinel fallback ([#1233](https://github.com/kindlingai/tessera/issues/1233)) ([6c5136e](https://github.com/kindlingai/tessera/commit/6c5136e22807a2146e4ad23e3a64f832ab951088))
* **engine:** broadcast slot visual prompts across TP ranks ([#1226](https://github.com/kindlingai/tessera/issues/1226)) ([ba76e84](https://github.com/kindlingai/tessera/commit/ba76e84851d8ffd0190a9a092de067fabd278a43))
* **engine:** count only compiled kernels in build progress ([#1214](https://github.com/kindlingai/tessera/issues/1214)) ([a5f202d](https://github.com/kindlingai/tessera/commit/a5f202d7d823b239353cdec13a7deec76e7a846c))
* **install:** add a tessera command beside tesserax ([#1210](https://github.com/kindlingai/tessera/issues/1210)) ([0214159](https://github.com/kindlingai/tessera/commit/0214159e415d837d9b902031a107dd6a587b2520))
* **models:** add GLM-5.3 vision tower graph ([#1231](https://github.com/kindlingai/tessera/issues/1231)) ([18754a0](https://github.com/kindlingai/tessera/commit/18754a05b63e3017a26cb1f55314de1b37058f73))
* **models:** add multimodal visual splice ports to MLA ([#1229](https://github.com/kindlingai/tessera/issues/1229)) ([635eadc](https://github.com/kindlingai/tessera/commit/635eadc94f86a48220bf190ba655eb53e19079c7))
* **serve:** support image blocks on Anthropic /v1/messages ([#1243](https://github.com/kindlingai/tessera/issues/1243)) ([53f6f2e](https://github.com/kindlingai/tessera/commit/53f6f2eaa9ee99636c380ef2ac77e0abbb6b65d7))
* **serve:** wire GLM-5.3 VisionTower, sentinel rendering, and /v1/models metadata ([#1256](https://github.com/kindlingai/tessera/issues/1256)) ([5988f1e](https://github.com/kindlingai/tessera/commit/5988f1e01234ba59a05fde0fbdb64d7f6f8a5b85))
* **tasks:** add GLM-5.3 image processor and patch packer ([#1239](https://github.com/kindlingai/tessera/issues/1239)) ([75e0e77](https://github.com/kindlingai/tessera/commit/75e0e772bdf5e3976ddabc3e8f908d37c5b8c1e2))


### Bug Fixes

* **attention,device-rules:** cost portable group index by its traffic ([#1196](https://github.com/kindlingai/tessera/issues/1196)) ([c37e262](https://github.com/kindlingai/tessera/commit/c37e262fff59b4afc94eb2c80c1a64f6565f4935))
* **engine:** isolate KV prefix cache for visual prompts ([#1224](https://github.com/kindlingai/tessera/issues/1224)) ([45ec20b](https://github.com/kindlingai/tessera/commit/45ec20b4fee29828997624576804fab4de168272))
* **lower:** keep ranked plans single-zone and price peer GPU zones consistently ([#1189](https://github.com/kindlingai/tessera/issues/1189)) ([b590692](https://github.com/kindlingai/tessera/commit/b590692c6190ba24fc308e981d41a1a6ec98b557))
* **lower:** solve cover bottom-up to remove stack overflow on deep graphs ([#1088](https://github.com/kindlingai/tessera/issues/1088)) ([1877973](https://github.com/kindlingai/tessera/commit/1877973a9ba3dda5a8e48294588b8793252f4443))


### Performance

* **arx,run:** fuse AllReduce with adjacent AddRmsNorm into one_norm ([#1202](https://github.com/kindlingai/tessera/issues/1202)) ([da3718b](https://github.com/kindlingai/tessera/commit/da3718b579cced934c7c6aa422d9c03e6917bc86))
* **arx:** use single-lane inline tail for small all_gather and gather_rows ([#1225](https://github.com/kindlingai/tessera/issues/1225)) ([1b65845](https://github.com/kindlingai/tessera/commit/1b65845910b02b487958bceeb84992c6fa34ef02))
* **attention:** add vectorized CUDA conv_span_cuda kernel ([#1259](https://github.com/kindlingai/tessera/issues/1259)) ([be5a64a](https://github.com/kindlingai/tessera/commit/be5a64aec3d2dff3f6380b42d01093352e26d54a))
* **bundle:** quantize eligible MTP and DFlash draft lm_head weights to int4_g32 ([#1195](https://github.com/kindlingai/tessera/issues/1195)) ([1ba0bb9](https://github.com/kindlingai/tessera/commit/1ba0bb9d89b9fd648350c0ea8ec127a09d6bd9d9))
* **codegen:** add fast native HIP intrinsics for f16, e4m3, e2m1, and exp ([#1073](https://github.com/kindlingai/tessera/issues/1073)) ([dacdb1d](https://github.com/kindlingai/tessera/commit/dacdb1d8da22ef7cf956d9208425a6bec02f04d4))
* **comm,arx:** isolate proxy core, inline RDMA tail, and skip non-leader flag polls ([#1192](https://github.com/kindlingai/tessera/issues/1192)) ([6f52fd7](https://github.com/kindlingai/tessera/commit/6f52fd7b57daff54c954599372afd171645e0aef))
* **cuda,bundle:** support K%256 MXFP8 GEMV, MM, and MX8 ([#1257](https://github.com/kindlingai/tessera/issues/1257)) ([d0d9da2](https://github.com/kindlingai/tessera/commit/d0d9da27f2a5f39bd3054862b454efe46155c1bc))
* **cuda:** add TrellisMix picked trellis and Inkling-2 fusions ([#1206](https://github.com/kindlingai/tessera/issues/1206)) ([1a490c9](https://github.com/kindlingai/tessera/commit/1a490c961549ecc9e6604463ffd1df101cd39ce3))
* **device-linear:** add CUDA grouped Tensor-Core MoE prefill ([#1193](https://github.com/kindlingai/tessera/issues/1193)) ([664fa72](https://github.com/kindlingai/tessera/commit/664fa727b25ffa5e93e172bd5d9c1baaafb31598))
* **device-linear:** add fused split-K to fast_mm_mxfp8_multi ([#1245](https://github.com/kindlingai/tessera/issues/1245)) ([daa46be](https://github.com/kindlingai/tessera/commit/daa46be2a6ef38d6dcaead152acf72020bc74302))
* **device-linear:** fuse sibling MXFP8 projections sharing one activation ([#1222](https://github.com/kindlingai/tessera/issues/1222)) ([d236c45](https://github.com/kindlingai/tessera/commit/d236c45d7f1f21c3c884c7c225e8eabc76539575))
* **device-linear:** fuse softcap and softcapped SwiGLU in CUDA picked_trellis ([#1253](https://github.com/kindlingai/tessera/issues/1253)) ([f7c485e](https://github.com/kindlingai/tessera/commit/f7c485ec0ee9f6a4357deee0aa5daa7cbec0d3e5))
* **device-linear:** fuse split-K MXFP8 reduction and drop L2 evict on unaligned chunks ([#1186](https://github.com/kindlingai/tessera/issues/1186)) ([cef97dd](https://github.com/kindlingai/tessera/commit/cef97dda8c0d19cda46c90a96a155be231f08ea4))
* **device-linear:** stream int4_g32 GEMM with fg_ld_nc4 512-K chunks and r8 split ([#1200](https://github.com/kindlingai/tessera/issues/1200)) ([2cffbcb](https://github.com/kindlingai/tessera/commit/2cffbcbe888804ebcfebf3d53e85fdfa986cc941))
* **device-linear:** support K multiples of 512 in fast_gemv_mxfp8 ([#1198](https://github.com/kindlingai/tessera/issues/1198)) ([a678ad5](https://github.com/kindlingai/tessera/commit/a678ad50c06784888a4437a231c0b69d0ccb9e7b))
* **device-rules:** add CUDA BF16 MMA flash_sunk_cuda ragged prefill ([#1246](https://github.com/kindlingai/tessera/issues/1246)) ([4484f2c](https://github.com/kindlingai/tessera/commit/4484f2c3c66e533b28ab0ee8ddf2799033d08098))
* **device-rules:** add fp8 kv and shared-kv verify to decode attention ([#1258](https://github.com/kindlingai/tessera/issues/1258)) ([72d3c66](https://github.com/kindlingai/tessera/commit/72d3c66c763a08e6bd72235bbe6ce481da481500))
* **device-rules:** add fused wave32 ROCm dual-RMS concat and cross-pass gate kernels ([#1074](https://github.com/kindlingai/tessera/issues/1074)) ([04ba79d](https://github.com/kindlingai/tessera/commit/04ba79dce92055f92e07bccf4615a7d6539798a0))
* **graph,models:** shard GDN (DeltaNet) across TP ranks ([#1197](https://github.com/kindlingai/tessera/issues/1197)) ([5eb6dca](https://github.com/kindlingai/tessera/commit/5eb6dca8c66556e9b081f1921c1674ca96585d9f))
* **metal-linear:** fuse small-M K-concat RMS-norm matmul in tiled_metal ([#1216](https://github.com/kindlingai/tessera/issues/1216)) ([40724cc](https://github.com/kindlingai/tessera/commit/40724cc2d92d1ee8f7d93f0aad9af6eda800ade1))
* **rocm-linear:** add expert-grouped multi-row picked trellis decode kernel ([#1089](https://github.com/kindlingai/tessera/issues/1089)) ([1d9636b](https://github.com/kindlingai/tessera/commit/1d9636b64a7908eac3f7d3b0dcb8fdc323feed4a))
* **rocm-linear:** fuse softcap and softcapped SwiGLU join into picked trellis MoE ([#1072](https://github.com/kindlingai/tessera/issues/1072)) ([b211662](https://github.com/kindlingai/tessera/commit/b211662fa80d50f42280a57164978d10cc24f750))
* **rocm-linear:** pre-rotate picked trellis prefill inputs and ping-pong wtiles ([#1075](https://github.com/kindlingai/tessera/issues/1075)) ([ec738ea](https://github.com/kindlingai/tessera/commit/ec738ea86dbdc578ebf20418cedcd72cb0e6f7f9))
* **rocm-linear:** split-K decode, BM=128 prefill, GEMV occupancy and sunk spill fixes ([#1240](https://github.com/kindlingai/tessera/issues/1240)) ([7668803](https://github.com/kindlingai/tessera/commit/7668803986a30c9e059035251b39962a22178dc6))
* **speculate:** enable DFlash confidence priors and calibrate dual selector ([#1230](https://github.com/kindlingai/tessera/issues/1230)) ([1d94866](https://github.com/kindlingai/tessera/commit/1d94866ad71bda4ebaf1dd5147a123af65bcf8a2))
* **speculate:** keep live dual taps on GPU for DFlash and MTP chaining ([#1241](https://github.com/kindlingai/tessera/issues/1241)) ([beb847b](https://github.com/kindlingai/tessera/commit/beb847bcc38e1cb4bde25533f40f54afff417ac9))

## [0.4.10](https://github.com/kindlingai/tessera/compare/v0.4.9...v0.4.10) (2026-11-29)


### Features

* **engine:** show kernel compile progress while building plans ([#1176](https://github.com/kindlingai/tessera/issues/1176)) ([26d3865](https://github.com/kindlingai/tessera/commit/26d38653e10a89b4d8c8987aa114378d2b237fb1))
* **models:** shard rotated DFlash/DFlash2 linear weights across TP ranks ([#1180](https://github.com/kindlingai/tessera/issues/1180)) ([bd997e8](https://github.com/kindlingai/tessera/commit/bd997e866f7fcf0ae9bbed975029092b7d9f8f06))
* **qwen4_exp:** shard GatedDeltaNet projections and conv1d across TP ranks ([#1181](https://github.com/kindlingai/tessera/issues/1181)) ([aa9353e](https://github.com/kindlingai/tessera/commit/aa9353e6e3ea590523331b353f692d9198c94900))


### Bug Fixes

* **cli:** keep progress lines separate and show the router step ([#1177](https://github.com/kindlingai/tessera/issues/1177)) ([db80f8a](https://github.com/kindlingai/tessera/commit/db80f8adb1b4e0c711ce93c37644e77e498a42d3))
* **gpukit:** search CUDA_HOME and toolkit target folders for NVRTC ([#1173](https://github.com/kindlingai/tessera/issues/1173)) ([81c906e](https://github.com/kindlingai/tessera/commit/81c906e421fbd73e065f9baf0719b1318ffdc1f5))


### Performance

* **cli:** skip plan warming for one-shot model loads ([#1175](https://github.com/kindlingai/tessera/issues/1175)) ([f0aa145](https://github.com/kindlingai/tessera/commit/f0aa1457a89a7d660dda3dacf4e174d326b8e27c))
* **comm,arx:** keep decode proxy awake and drop unused sys fences ([#1183](https://github.com/kindlingai/tessera/issues/1183)) ([56945a3](https://github.com/kindlingai/tessera/commit/56945a38c66d947d37f4031813f0360c7ca8f2e8))
* **device-linear:** fuse split-K trellis reduction into dtr kernels ([#1184](https://github.com/kindlingai/tessera/issues/1184)) ([8f5876c](https://github.com/kindlingai/tessera/commit/8f5876c17a824ee3a601676d060a8c8617358bde))
* **device-linear:** raise MXFP8 r8 launch bounds from 4 to 5 CTAs/SM ([#1165](https://github.com/kindlingai/tessera/issues/1165)) ([a05b074](https://github.com/kindlingai/tessera/commit/a05b0747e003cbece0dcb7e88ad14f1731291097))
* **glm53-moe:** prefetch router weights with L2 eviction and redux top-k ([#1182](https://github.com/kindlingai/tessera/issues/1182)) ([de01215](https://github.com/kindlingai/tessera/commit/de01215d9201273c463105472f6ca9c0f218c62b))
* **graph:** allow Op::Mean over non-owned axes under own_rows ([#1171](https://github.com/kindlingai/tessera/issues/1171)) ([f14fc39](https://github.com/kindlingai/tessera/commit/f14fc39568ba9863315eddac08c32e1005248e5e))
* **kernels:** tile unaligned contiguous strided views across 4x32 lanes ([#1185](https://github.com/kindlingai/tessera/issues/1185)) ([d06f944](https://github.com/kindlingai/tessera/commit/d06f94474d89fb2457e443268f82a11377ab4c92))
* **metal-linear:** fuse small-M dual-projection residual gate in tiled_metal ([#1179](https://github.com/kindlingai/tessera/issues/1179)) ([6fdbe9f](https://github.com/kindlingai/tessera/commit/6fdbe9f497436a835003b4d0f5aafc1bdd8d70c4))
* **rocm-linear:** fuse sigmoid-mul and sigmoid/tanh epilogues in rocm_gemv and rocm_mm ([#1168](https://github.com/kindlingai/tessera/issues/1168)) ([1b6fdd3](https://github.com/kindlingai/tessera/commit/1b6fdd3021eb8974bc346428bab2d4d9f335f497))
* **rocm-linear:** use native wmma_bf16 and double-buffered swizzled LDS in rocm_mm_bf16 ([#1068](https://github.com/kindlingai/tessera/issues/1068)) ([ac92728](https://github.com/kindlingai/tessera/commit/ac92728023dd2986a62a93ff12c7864cf4555839))
* **sim:** add calibrated Radeon 8060S gfx1151 chip profile and ROCm generic fit ([#1070](https://github.com/kindlingai/tessera/issues/1070)) ([2d7d11f](https://github.com/kindlingai/tessera/commit/2d7d11fa22695af1e7c6ba7190f4e1e0e9480f2a))

## [0.4.9](https://github.com/kindlingai/tessera/compare/v0.4.8...v0.4.9) (2026-11-29)


### Features

* **cli:** route model requests through the model catalog ([#1158](https://github.com/kindlingai/tessera/issues/1158)) ([b8d0133](https://github.com/kindlingai/tessera/commit/b8d013361cf67a3e38fb80e2bcde28e2713db33f))


### Bug Fixes

* **checkpoint:** harden pickle, zip, GGUF layout, and chat template loading ([#1161](https://github.com/kindlingai/tessera/issues/1161)) ([b43d3de](https://github.com/kindlingai/tessera/commit/b43d3dee3365a60241fb56b93e8298d9a79af374))
* **cli:** refuse a picked command without a terminal unless --yes ([#1156](https://github.com/kindlingai/tessera/issues/1156)) ([897d5d3](https://github.com/kindlingai/tessera/commit/897d5d38c7061293a2c9815240e4398dea522687))


### Performance

* **attention:** fuse DFlash2 grouped causal convolution into one kernel ([#1153](https://github.com/kindlingai/tessera/issues/1153)) ([f4f4004](https://github.com/kindlingai/tessera/commit/f4f4004a13517cb7bc5b4b3de892d57cb8001a0d))
* **device-rules:** add ROCm WMMA flash_sunk_rocm prefill attention with fused rel_proj ([#1063](https://github.com/kindlingai/tessera/issues/1063)) ([406c441](https://github.com/kindlingai/tessera/commit/406c441ba22e68940f5686f1dc3d884ed657c459))
* **engine:** adopt exact-tail slots in place for stateful prefix reuse ([#1164](https://github.com/kindlingai/tessera/issues/1164)) ([f2d2137](https://github.com/kindlingai/tessera/commit/f2d2137a84d76d9e297dbf66a9b92101128822aa))
* **metal-linear:** add Split-K to block_metal MMA decode ([#1162](https://github.com/kindlingai/tessera/issues/1162)) ([3d0b5de](https://github.com/kindlingai/tessera/commit/3d0b5deaeeb0d4908864e2ac3a90c66f8c4eba25))
* **rocm-linear:** add grouped-expert ROCm WMMA prefill for picked trellis MoE ([#1062](https://github.com/kindlingai/tessera/issues/1062)) ([39e0689](https://github.com/kindlingai/tessera/commit/39e0689cea2b1b7b8d682fa55fa4f5f44396fa2c))

## [0.4.8](https://github.com/kindlingai/tessera/compare/v0.4.7...v0.4.8) (2026-11-29)


### Features

* **cli:** add a machine command that the default model can call ([#1115](https://github.com/kindlingai/tessera/issues/1115)) ([d273f1d](https://github.com/kindlingai/tessera/commit/d273f1de03f5adda68a85f6e4c7ddc04260ddaf9))
* **cli:** let the default mode set knobs such as TESSERA_PROFILE ([#1112](https://github.com/kindlingai/tessera/issues/1112)) ([5baa312](https://github.com/kindlingai/tessera/commit/5baa312e050b79094c668494cc59ec44060cb7f0))
* **hy4:** native vision tower, 3D adjacent M-RoPE, and OpenAI image_url support ([#1105](https://github.com/kindlingai/tessera/issues/1105)) ([6025af3](https://github.com/kindlingai/tessera/commit/6025af3a07799edbef40f57df02604b69796d247))
* **moe:** support static 2D TP x EP sharding via --moe tp&lt;n&gt; ([#1126](https://github.com/kindlingai/tessera/issues/1126)) ([cdb49cf](https://github.com/kindlingai/tessera/commit/cdb49cf50b358709d0c04ed99969570cc4a6e96c))


### Bug Fixes

* **graph:** shard attention and shared MLP cleanly across TP ranks ([#1125](https://github.com/kindlingai/tessera/issues/1125)) ([295d1c8](https://github.com/kindlingai/tessera/commit/295d1c83c3848e686ba07bd9b18c0b3ac15cd980))
* **metal-attention:** store peeked state in Metal delta and conv kernels ([#1118](https://github.com/kindlingai/tessera/issues/1118)) ([fea85da](https://github.com/kindlingai/tessera/commit/fea85da7bdc834cf2c34fd2ba513743887cd77b9))
* **speculate:** stream dflash and mtp taps per prefill chunk in solo dual mode ([#1135](https://github.com/kindlingai/tessera/issues/1135)) ([554637f](https://github.com/kindlingai/tessera/commit/554637f9829e947e1474ed71ca780050cbe2dac9))


### Performance

* **arx:** single-lane and single-CTA fast path for small decode sums ([#1127](https://github.com/kindlingai/tessera/issues/1127)) ([47e715b](https://github.com/kindlingai/tessera/commit/47e715b83a47e2944152eab95e9335451629493f))
* **device-linear:** add multi-row ROCm BF16 GEMV and narrow-N split-K ([#1054](https://github.com/kindlingai/tessera/issues/1054)) ([37f775e](https://github.com/kindlingai/tessera/commit/37f775e51b6d1811daca076f3c97992aecf9904f))
* **device-linear:** avoid redundant split-K on wide decode mxfp8 matmuls ([#1130](https://github.com/kindlingai/tessera/issues/1130)) ([828c9b5](https://github.com/kindlingai/tessera/commit/828c9b5864c43f6c5ca65b8d06a1ff786875817c))
* **device-linear:** coalesce 512B/row BF16 small-batch matmul with L2 evict_first ([#1137](https://github.com/kindlingai/tessera/issues/1137)) ([0296125](https://github.com/kindlingai/tessera/commit/0296125c1aa631628d545b54430f6d79f3185de8))
* **device-linear:** coalesce BF16 stacked lanes and use evict_first in stacked wide ([#1142](https://github.com/kindlingai/tessera/issues/1142)) ([77dd632](https://github.com/kindlingai/tessera/commit/77dd6325bcc2709a1ff13e4f9a241d2de17e05ae))
* **device-linear:** keep split-K on deep-K decode trellis matmuls ([#1144](https://github.com/kindlingai/tessera/issues/1144)) ([7cf45df](https://github.com/kindlingai/tessera/commit/7cf45dffcf8eb64f7ab48b0fa726012b911f8a7c))
* **device-linear:** skip redundant split-K on wide decode trellis matmuls ([#1141](https://github.com/kindlingai/tessera/issues/1141)) ([cd2b55e](https://github.com/kindlingai/tessera/commit/cd2b55e2556d90230d57e8c5ca37c5f8c6492c73))
* **device-linear:** spread MXFP8 chunk-tail loads across all four warps ([#1139](https://github.com/kindlingai/tessera/issues/1139)) ([4f03d96](https://github.com/kindlingai/tessera/commit/4f03d96b2cac0d20bbf5c9edfc8343c2bd59dac5))
* **device-linear:** unlock fast_mm_bf16 for arbitrary N &gt;= 1 ([#1122](https://github.com/kindlingai/tessera/issues/1122)) ([04f8b29](https://github.com/kindlingai/tessera/commit/04f8b2909337575b1dae2273889b49db6952570a))
* **device-rules:** add fused ROCm attn_res depth-attention kernel ([#1060](https://github.com/kindlingai/tessera/issues/1060)) ([5db28b7](https://github.com/kindlingai/tessera/commit/5db28b7f12a165012201711da9c88b05e79281bd))
* **device-rules:** add split-K GQA-shared ROCm decode attention with fused rel_proj ([#1059](https://github.com/kindlingai/tessera/issues/1059)) ([eea9a4f](https://github.com/kindlingai/tessera/commit/eea9a4f754f73dd425775cc891b5c589c5bffc9c))
* **dflash:** online EKF step-cost and batch adaptive draft allocation ([#1102](https://github.com/kindlingai/tessera/issues/1102)) ([ce12d19](https://github.com/kindlingai/tessera/commit/ce12d1989d1149ba732eb926818f1b159cad6d7b))
* **engine,serve:** raise context_bucket floor to 2048 and warm adaptive decode widths ([#1151](https://github.com/kindlingai/tessera/issues/1151)) ([ecfda97](https://github.com/kindlingai/tessera/commit/ecfda97ae81a34f63776d9d63c9d150e7f07b079))
* **engine:** cache prefill head preference and share tapped plans ([#1109](https://github.com/kindlingai/tessera/issues/1109)) ([616539f](https://github.com/kindlingai/tessera/commit/616539faa4e7d1fa79e803d396571461adce1e5a))
* **engine:** parallelize PleStore miss reads and profile engine: ple ([#1124](https://github.com/kindlingai/tessera/issues/1124)) ([70e73bb](https://github.com/kindlingai/tessera/commit/70e73bb74cbf13bbdff56acde7e0900baa7b8030))
* **glm53-moe:** cap TP ns2 at 16/12 to avoid L2 gpart pressure at M=5..8 ([#1132](https://github.com/kindlingai/tessera/issues/1132)) ([705dc07](https://github.com/kindlingai/tessera/commit/705dc0766fa48082cbbd8f2fd3d22a7e24d31a48))
* **glm53-moe:** eliminate register spill in 8-row decode router ([#1143](https://github.com/kindlingai/tessera/issues/1143)) ([de14209](https://github.com/kindlingai/tessera/commit/de142090dedf7183be52f61f9c9a2e5426bdd596))
* **glm53-moe:** extend route_gemv to 8 rows and scale fc1/fc2 splits for TP ([#1129](https://github.com/kindlingai/tessera/issues/1129)) ([f2fafee](https://github.com/kindlingai/tessera/commit/f2fafeee7be8a0a6ecc30c7785ff8f3097e9ffbe))
* **gpukit,serve:** cache native CUDA CUBINs on disk and add --kernel-cache flag ([#1148](https://github.com/kindlingai/tessera/issues/1148)) ([f05ac5a](https://github.com/kindlingai/tessera/commit/f05ac5a1614be16d5d6b1d8e5fb738c4771f4ad7))
* **kernels:** coalesced warp-per-chunk peaks_chunk for wide argmax and top-k ([#1136](https://github.com/kindlingai/tessera/issues/1136)) ([4e7df28](https://github.com/kindlingai/tessera/commit/4e7df2813add85821fd8e8bdaf4e4fa263ff6362))
* **kernels:** enable lane_softmax and block_softmax on CUDA ([#1121](https://github.com/kindlingai/tessera/issues/1121)) ([b61bf3d](https://github.com/kindlingai/tessera/commit/b61bf3dfb630763e552be0134cfb435d33aafcc6))
* **lower,linear:** fuse EP-sharded rotated trellis MoE ([#1123](https://github.com/kindlingai/tessera/issues/1123)) ([d6222a4](https://github.com/kindlingai/tessera/commit/d6222a40b785496cd805026eb0e0eeff375cbb3b))
* **metal-linear:** add 16x32 small-M MMA tile in mm_metal ([#1149](https://github.com/kindlingai/tessera/issues/1149)) ([edca969](https://github.com/kindlingai/tessera/commit/edca96918251e1d05e6429ed40d58f9faa0e19cd))
* **metal-linear:** add 8x64x64 small-M BF16 MMA tile in tiled_metal ([#1147](https://github.com/kindlingai/tessera/issues/1147)) ([7b7071d](https://github.com/kindlingai/tessera/commit/7b7071d175994ab42d06e1bee3875ebf9a692656))
* **metal-linear:** add expert-grouped multi-row picked trellis decode ([#1138](https://github.com/kindlingai/tessera/issues/1138)) ([8fd4b5d](https://github.com/kindlingai/tessera/commit/8fd4b5d8c65e8465f22655467a22b41ec8cf1c57))
* **metal-linear:** extend lanes_metal to multi-row decode (m=2..8) ([#1145](https://github.com/kindlingai/tessera/issues/1145)) ([5833b51](https://github.com/kindlingai/tessera/commit/5833b5101d84127a9bd00465d6ec652fa5acc27d))
* **metal-linear:** pipeline and transpose picked trellis Metal prefill MMA ([#1108](https://github.com/kindlingai/tessera/issues/1108)) ([59a9f93](https://github.com/kindlingai/tessera/commit/59a9f9344a039f000ec58879fbb362679f2863c8))
* **run-device:** O(1) cached-plan switch when held buffer generation matches ([#1133](https://github.com/kindlingai/tessera/issues/1133)) ([30429b7](https://github.com/kindlingai/tessera/commit/30429b792ad3d74b77b90edfd885fe5b87444c7b))
* **trellis:** use L2::evict_first for streaming decode weight loads ([#1140](https://github.com/kindlingai/tessera/issues/1140)) ([ca0fb06](https://github.com/kindlingai/tessera/commit/ca0fb06841225c89f4226c32f64dc2c366221afa))

## [0.4.7](https://github.com/kindlingai/tessera/compare/v0.4.6...v0.4.7) (2026-11-29)


### Features

* **attention,kv,run:** enable TIER_HOST for non-sparse GQA and codegen attention ([#1079](https://github.com/kindlingai/tessera/issues/1079)) ([acdf19b](https://github.com/kindlingai/tessera/commit/acdf19bf0e1e296566b961ae4e9262488dafe75d))
* **cli,settings:** export env vars in tesserax --cli-json ([#1056](https://github.com/kindlingai/tessera/issues/1056)) ([13b5227](https://github.com/kindlingai/tessera/commit/13b52273fe494eee210ca4a3dc9258f1efd01dd7))
* **cli:** list supported models and tested weights ([#1043](https://github.com/kindlingai/tessera/issues/1043)) ([87423bd](https://github.com/kindlingai/tessera/commit/87423bd36ac2ac9a2f13bebc7b7b5a6d8104865f))
* **engine,bundle,hy4:** multi-table per-row-scaled PLE/Engram store and runnable Hy4-flash ([#1067](https://github.com/kindlingai/tessera/issues/1067)) ([94c3f02](https://github.com/kindlingai/tessera/commit/94c3f02218736eb40ac9228764d0f5e07ce5f072))
* **engine,serve:** add Metal MTP cost model and confidence-seeded adaptive SpecLen ([#992](https://github.com/kindlingai/tessera/issues/992)) ([a672c86](https://github.com/kindlingai/tessera/commit/a672c86158204cd2d5ffd4fe1674e50ca591feb3))
* **hy4:** add 4-token compressed group DSA sparse indexer ([#1094](https://github.com/kindlingai/tessera/issues/1094)) ([f921fe4](https://github.com/kindlingai/tessera/commit/f921fe4862118926ec3dd557ebf34c7e95572b45))


### Bug Fixes

* **bundle:** support inkling2 chat template tojson kwargs and tool-call parsing ([#1047](https://github.com/kindlingai/tessera/issues/1047)) ([d0d30c2](https://github.com/kindlingai/tessera/commit/d0d30c24eb5d2cac7f018122f397cb6373f84547))
* **chat:** close open think block when enable_thinking is false ([#1098](https://github.com/kindlingai/tessera/issues/1098)) ([f776c47](https://github.com/kindlingai/tessera/commit/f776c47a1aab646d3396b764970ab70a8aa7c973))
* **lower:** load heavy weights as bf16 on the host ([#1087](https://github.com/kindlingai/tessera/issues/1087)) ([925903e](https://github.com/kindlingai/tessera/commit/925903ee8fedb37079d82f589a80696df1ababcd))
* **serve:** boot by default when lowering falls off the fast path ([#1103](https://github.com/kindlingai/tessera/issues/1103)) ([9188239](https://github.com/kindlingai/tessera/commit/918823992c62f280d0075334cc0d9b5ec95a0691))
* **serve:** name worker threads and fail fast with 500 on worker panic ([#1039](https://github.com/kindlingai/tessera/issues/1039)) ([1d2e2ee](https://github.com/kindlingai/tessera/commit/1d2e2ee5ccaa6e08a8e4bdcded410ec262f0f42e))
* **serve:** report boot sub-phases and log ready state ([#1038](https://github.com/kindlingai/tessera/issues/1038)) ([6ba03c8](https://github.com/kindlingai/tessera/commit/6ba03c883a961f0d257c326c9972b92c18c9e99d))


### Performance

* **arx:** overlap local-rank copy with RDMA wait in gather and allgather ([#1052](https://github.com/kindlingai/tessera/issues/1052)) ([26fda02](https://github.com/kindlingai/tessera/commit/26fda02cff0faa524fd93fcadae90ec185b912f9))
* **attend:** pipeline MXFP8 Lightning Indexer and remove BF16 spill ([#1097](https://github.com/kindlingai/tessera/issues/1097)) ([9efbbc6](https://github.com/kindlingai/tessera/commit/9efbbc6d9228361fc7ceb3969ae60eafd5ed7480))
* **bundle:** stream Thinc msgpack models zero-copy, eliminate weight clones, and use fastmod in spaCy ([#1020](https://github.com/kindlingai/tessera/issues/1020)) ([ebe747b](https://github.com/kindlingai/tessera/commit/ebe747bdb160060aeed0d67f71f43f440965af4e))
* **device-grid:** pipeline P2P gather_rows and reduce_scatter over shift ring ([#1057](https://github.com/kindlingai/tessera/issues/1057)) ([ff2cc76](https://github.com/kindlingai/tessera/commit/ff2cc7685de8792a4deea0feb2ae4e2d5474005e))
* **device-linear:** add native ROCm picked trellis MoE kernel for uniform and mixed pmcgx ([#1048](https://github.com/kindlingai/tessera/issues/1048)) ([ef4fba0](https://github.com/kindlingai/tessera/commit/ef4fba0ecf8e9b0b33b371b6bccbf55c15e64a17))
* **device-linear:** coalesce small-batch MXFP8 loads with evict-first and SM120 mma_mx8 ([#1045](https://github.com/kindlingai/tessera/issues/1045)) ([a02d426](https://github.com/kindlingai/tessera/commit/a02d426295671f660013d455a4ab3be84f723bc9))
* **dflash:** batch drafter.run_taps across active slots in BatchDFlash ([#1078](https://github.com/kindlingai/tessera/issues/1078)) ([7549d74](https://github.com/kindlingai/tessera/commit/7549d749f7b5712f8805825fcda4854a45942ec3))
* **engine:** skip MTP head and FFN on non-final prefill chunks ([#1071](https://github.com/kindlingai/tessera/issues/1071)) ([81b92d3](https://github.com/kindlingai/tessera/commit/81b92d391405681441de1d8e19a9f586de854cdb))
* **glm53-moe:** add low-smem glm53_route_gemv for 1..4 row decode ([#1050](https://github.com/kindlingai/tessera/issues/1050)) ([9ac767d](https://github.com/kindlingai/tessera/commit/9ac767d84e94bd1ad349e8e2e674052466901863))
* **metal-attention:** add FlashDecoding batched-query GQA=6 MMA decode ([#986](https://github.com/kindlingai/tessera/issues/986)) ([c89fe6a](https://github.com/kindlingai/tessera/commit/c89fe6a95ce7afed7e3608e607ccb13383e9b88b))
* **metal-linear:** fuse dual-projection residual gate in TiledMetalGate2 ([#1051](https://github.com/kindlingai/tessera/issues/1051)) ([965be10](https://github.com/kindlingai/tessera/commit/965be1076b82b7f7874b038f6a1f32025daf92fa))
* **metal-linear:** fuse K-concat and K-concat RMS matmul in TiledMetalCat ([#1065](https://github.com/kindlingai/tessera/issues/1065)) ([e24e3c9](https://github.com/kindlingai/tessera/commit/e24e3c997d5466258d8c1b7acd2ee3f008b6ed30))

## [0.4.6](https://github.com/kindlingai/tessera/compare/v0.4.5...v0.4.6) (2026-11-29)


### Features

* add Qwen3-VL-Embedding models, bundle and embedding requests ([#930](https://github.com/kindlingai/tessera/issues/930)) ([3702156](https://github.com/kindlingai/tessera/commit/3702156da5444b731e8e874ff26cd2fffe5fbf0c))
* **bundle:** register granite dense decoder architecture ([#846](https://github.com/kindlingai/tessera/issues/846)) ([b221b75](https://github.com/kindlingai/tessera/commit/b221b759208a3d10474785cf183dcef6581f869c))
* **checkpoint:** support BF16 tensors in GGUF reader ([#890](https://github.com/kindlingai/tessera/issues/890)) ([3a8d4c6](https://github.com/kindlingai/tessera/commit/3a8d4c61a87a481d23acd3a80fa2eb07684b5d19))
* **checkpoint:** support EXLR8 v4 group-quantized and split-manifest weights ([#878](https://github.com/kindlingai/tessera/issues/878)) ([dd1c920](https://github.com/kindlingai/tessera/commit/dd1c9208525fa1968f443da554ca33e2c0a879fe))
* **checkpoint:** support NVIDIA ModelOpt NVFP4 and mixed-precision weights ([#876](https://github.com/kindlingai/tessera/issues/876)) ([6e33b87](https://github.com/kindlingai/tessera/commit/6e33b8736ffe9e18fbaed5e5bf4e53003529718b))
* **cli:** add offline CUDA kernel verifier and pinpoint WASM offer errors ([#807](https://github.com/kindlingai/tessera/issues/807)) ([d13c1f8](https://github.com/kindlingai/tessera/commit/d13c1f82c3a34d49a737613a0c7b8c4d935fda1d))
* **cli:** export the command tree as cli.json ([#816](https://github.com/kindlingai/tessera/issues/816)) ([cb161c1](https://github.com/kindlingai/tessera/commit/cb161c104baecac6d5059220733e35668224b9f3))
* **device-linear,device,linear:** add native bf16 activation outputs and epilogue inputs ([#845](https://github.com/kindlingai/tessera/issues/845)) ([106141e](https://github.com/kindlingai/tessera/commit/106141e2693f42b1891b3615abdc3ae7cffea478))
* **device-linear:** add CUDA bf64/bf128, trellis prefill split-K, and ViT epilogues ([#971](https://github.com/kindlingai/tessera/issues/971)) ([4b578a4](https://github.com/kindlingai/tessera/commit/4b578a4231dcdc19fe7c473e199d6e401ab9911a))
* **device,kernels,linear:** add native bf16 edges to attention, indexer, and row kernels ([#858](https://github.com/kindlingai/tessera/issues/858)) ([ea1787d](https://github.com/kindlingai/tessera/commit/ea1787d57ce397c29bd2e526d4f1886ac804d4bb))
* **engine:** hand finished profiles to a sink ([#791](https://github.com/kindlingai/tessera/issues/791)) ([53ca014](https://github.com/kindlingai/tessera/commit/53ca014877772b9c7a9b37e80bb373fae32fefad))
* **engine:** lower an engine's graph under another recipe ([#790](https://github.com/kindlingai/tessera/issues/790)) ([afed45d](https://github.com/kindlingai/tessera/commit/afed45dfe0ec7a930c39ea74d721a115b504eebb))
* **gpukit,settings:** enable Metal pins, GPU addresses, and host registration ([#1026](https://github.com/kindlingai/tessera/issues/1026)) ([37249e5](https://github.com/kindlingai/tessera/commit/37249e5ee328f174b1b1701382d9c9bda6ce610a))
* **gpukit:** implement Device::pin, unpin, and unified on Metal ([#884](https://github.com/kindlingai/tessera/issues/884)) ([be864ba](https://github.com/kindlingai/tessera/commit/be864ba2fb1c82c2ed6f9b76631b2d4bb2b6abeb))
* **ir:** add exact GELU, packed attention, M-RoPE and their kernels ([#912](https://github.com/kindlingai/tessera/issues/912)) ([1a43a2a](https://github.com/kindlingai/tessera/commit/1a43a2ab8af6c1a2ec5f7780ac25b32aebbd89d8))
* **kv,lower,run,engine:** dynamically grow and shrink paged KV pools on Metal ([#989](https://github.com/kindlingai/tessera/issues/989)) ([9224656](https://github.com/kindlingai/tessera/commit/9224656bce7662fe2d436e01d5ba5a1f6f662d9e))
* **kv,run,engine:** reuse partial tail KV pages with copy-on-write ([#1013](https://github.com/kindlingai/tessera/issues/1013)) ([f5326e1](https://github.com/kindlingai/tessera/commit/f5326e1708dd508f83c24408d49ef603effcb7d3))
* **kv,run,engine:** share one host KV pool between a box's ranks ([#880](https://github.com/kindlingai/tessera/issues/880)) ([0a5bded](https://github.com/kindlingai/tessera/commit/0a5bded5c683a8f6d073774fabdb299513a13c7d))
* **lower,device-linear,device:** unify scoped dtype pins and add native bf16 activation inputs ([#839](https://github.com/kindlingai/tessera/issues/839)) ([464f401](https://github.com/kindlingai/tessera/commit/464f4010086c3756b05df4b3da7e153bea72d29d))
* **lower,device-linear:** add native mxfp8 activation edges ([#873](https://github.com/kindlingai/tessera/issues/873)) ([a5eb376](https://github.com/kindlingai/tessera/commit/a5eb37670c5b0fabd9441ffcbd771d19c59a2658))
* **lower:** add shape knobs across kernels and recipes ([#824](https://github.com/kindlingai/tessera/issues/824)) ([879662b](https://github.com/kindlingai/tessera/commit/879662b19cb4d0cfec0baab26ebc20ae071708bf))
* **lower:** pin forms and wire dtypes per graph region ([#802](https://github.com/kindlingai/tessera/issues/802)) ([d53d8d1](https://github.com/kindlingai/tessera/commit/d53d8d1007e81c8421c3a5a9c3d78d918d1c3be6))
* **lower:** report the rules and costed ways at each node ([#789](https://github.com/kindlingai/tessera/issues/789)) ([d3b7116](https://github.com/kindlingai/tessera/commit/d3b711680a19de2b3de09f3a740e7f59c402e1c7))
* **lower:** scope kernel choices to graph regions ([#788](https://github.com/kindlingai/tessera/issues/788)) ([c3a8611](https://github.com/kindlingai/tessera/commit/c3a8611c19301ce7602b15474a643c7714ace37d))
* **models,linear:** add Inkling-2-Mini mixed-width exlr8 support and Metal optimizations ([#832](https://github.com/kindlingai/tessera/issues/832)) ([a623572](https://github.com/kindlingai/tessera/commit/a623572a21018cc3cade7cbc1f471f9779262caa))
* **profile:** attribute entries and sites, auto-flush asks, and key memo on source ([#812](https://github.com/kindlingai/tessera/issues/812)) ([be6788c](https://github.com/kindlingai/tessera/commit/be6788c7e5733a3626199dfd8ba1462461df02f4))
* **publish:** add an install script for tesserax ([#1024](https://github.com/kindlingai/tessera/issues/1024)) ([365ab90](https://github.com/kindlingai/tessera/commit/365ab90021626c3c128a9f24d2c443504020c452))
* **publish:** fail CI on pub items that no workspace crate uses ([#823](https://github.com/kindlingai/tessera/issues/823)) ([5118cb5](https://github.com/kindlingai/tessera/commit/5118cb52fc12d5ac8e8e16732a2c8c523d4b0dcd))
* **run:** collect TS_MARK regions from normal kernels in TESSERA_PROFILE ([#1040](https://github.com/kindlingai/tessera/issues/1040)) ([11ad86a](https://github.com/kindlingai/tessera/commit/11ad86a65bb53aeed0ff5d49e67258b02ae0ff4f))
* **run:** let the plan schedule host copies beside compute ([#827](https://github.com/kindlingai/tessera/issues/827)) ([76d5c60](https://github.com/kindlingai/tessera/commit/76d5c6068b2aff4cf00fcb76e4feaeffd0b1a61b))
* **run:** stage cold experts for launches that read every expert ([#835](https://github.com/kindlingai/tessera/issues/835)) ([53c3ccd](https://github.com/kindlingai/tessera/commit/53c3ccde829fe7d062fca71d865146b53d71f835))
* **run:** time pager copy steps in profiles ([#844](https://github.com/kindlingai/tessera/issues/844)) ([b67f7c3](https://github.com/kindlingai/tessera/commit/b67f7c35d7dfd13e31629e029b5fd344ed4cb3ae))
* **serve:** stream tool call arguments incrementally over SSE ([#820](https://github.com/kindlingai/tessera/issues/820)) ([a01fa6e](https://github.com/kindlingai/tessera/commit/a01fa6e021004787a4ee726255a3736496c4884c))


### Bug Fixes

* **bundle,checkpoint:** add context and hints to missing weight diagnostics ([#1037](https://github.com/kindlingai/tessera/issues/1037)) ([35b0e60](https://github.com/kindlingai/tessera/commit/35b0e609f2f0d9663c9ce4df6a5a1d6088c8edca))
* **ci:** ignore skipped Protected files runs in the success gate ([#976](https://github.com/kindlingai/tessera/issues/976)) ([6a76041](https://github.com/kindlingai/tessera/commit/6a76041ea28b5301cb1b081b3c87773acc60fdda))
* **codegen:** decode packed fours before a part changes or the whole is used ([#801](https://github.com/kindlingai/tessera/issues/801)) ([3dd77b1](https://github.com/kindlingai/tessera/commit/3dd77b1ce2a67be1f4c5a556b1b0e0e327e5bf2b))
* **codegen:** zero-initialize F32x4::zero in CUDA and HIP output ([#960](https://github.com/kindlingai/tessera/issues/960)) ([bbeaa03](https://github.com/kindlingai/tessera/commit/bbeaa0302b1dc21af77041fe1fae3039033f50b9))
* **comm:** add rank, peer, and wait details to startup timeouts ([#1036](https://github.com/kindlingai/tessera/issues/1036)) ([4c9f7a0](https://github.com/kindlingai/tessera/commit/4c9f7a0191332984ce445b6859aaf80ce2bcdc95))
* **engine:** count the expert cache before staging whole weights ([#913](https://github.com/kindlingai/tessera/issues/913)) ([07681ff](https://github.com/kindlingai/tessera/commit/07681ff007c6b2acfe48321ea99bf08b91ba326b))
* **gpukit:** build attic with cuda on non-Linux hosts ([#842](https://github.com/kindlingai/tessera/issues/842)) ([29dfc00](https://github.com/kindlingai/tessera/commit/29dfc00d97b8185ff7e52ddc01ffac3cf3ea9363))
* **hooks:** warn and skip slow simcheck after one minute ([#881](https://github.com/kindlingai/tessera/issues/881)) ([15cd473](https://github.com/kindlingai/tessera/commit/15cd4737074f793f08c6a50b24568ea0c84eeb29))
* **kernels:** copy the first row into a float4 before adding rows ([#795](https://github.com/kindlingai/tessera/issues/795)) ([1fdb781](https://github.com/kindlingai/tessera/commit/1fdb78182e5c2547d94972fccd9b2becb407ee95))
* **kernels:** keep batched kernels in their own module folder ([#929](https://github.com/kindlingai/tessera/issues/929)) ([9177949](https://github.com/kindlingai/tessera/commit/9177949c9696d039e5cfd58dc3d7d2116b5e1157))
* **linear:** drop the unused Blocks re-export ([#968](https://github.com/kindlingai/tessera/issues/968)) ([0baa9b0](https://github.com/kindlingai/tessera/commit/0baa9b0d5a85a02bcfbf89f32caca2683e7d488c))
* **lower:** check zone fitness per rule way instead of across all ways ([#926](https://github.com/kindlingai/tessera/issues/926)) ([ed4d60f](https://github.com/kindlingai/tessera/commit/ed4d60f415a524bf1bd27ac64ca841636bd0bea3))
* **lower:** preserve stateful tail ops on partial Wants and skip prefill lm_head ([#813](https://github.com/kindlingai/tessera/issues/813)) ([9e3cf1d](https://github.com/kindlingai/tessera/commit/9e3cf1d3ceda917539925a2bdcdcd754bd523886))
* **run:** bound copy_from, upload_at, and mapped_slot by held span ([#1030](https://github.com/kindlingai/tessera/issues/1030)) ([b8e26fb](https://github.com/kindlingai/tessera/commit/b8e26fb9066aa1e4c2814b22db0896bea95bd415))
* **run:** end a lane-synced range on the compute lane ([#918](https://github.com/kindlingai/tessera/issues/918)) ([7f4d69d](https://github.com/kindlingai/tessera/commit/7f4d69dda6060ec27840d64300ac44f1fb80c05f))
* **run:** fix occupancy, GraphKey scoping, pause, cache and sizer ([#809](https://github.com/kindlingai/tessera/issues/809)) ([6b68208](https://github.com/kindlingai/tessera/commit/6b6820893c720f036096c4395959bdc0398afec2))
* **run:** harden offline kernel verifier stats, sessions, temp dirs, and keys ([#808](https://github.com/kindlingai/tessera/issues/808)) ([9d1b7cd](https://github.com/kindlingai/tessera/commit/9d1b7cd72ab3eb7a3a18ba9345f1d10c3b11d251))
* **run:** shrink the expert cache when a larger plan arrives ([#908](https://github.com/kindlingai/tessera/issues/908)) ([fa28162](https://github.com/kindlingai/tessera/commit/fa2816275b93c1f376cab6ae444ddad65d852178))
* **run:** stage a plan's experts once its launches read them ([#909](https://github.com/kindlingai/tessera/issues/909)) ([aa222a1](https://github.com/kindlingai/tessera/commit/aa222a18c819590a3c8bd76846f9cc4f4320d6d8))
* **serve:** recover truncated tool_calls JSON arguments ([#1005](https://github.com/kindlingai/tessera/issues/1005)) ([22b4888](https://github.com/kindlingai/tessera/commit/22b4888acfb19b73395a3627406c1f7c9d6c1aab))
* **serve:** support xml-inline tool_calls and speculative forced tool_choice ([#894](https://github.com/kindlingai/tessera/issues/894)) ([de8ea56](https://github.com/kindlingai/tessera/commit/de8ea56c74b971fafdf8cd876a0de451a5d1a052))
* **testkit:** normalize workspace root in scratch path ([#910](https://github.com/kindlingai/tessera/issues/910)) ([0e7cca1](https://github.com/kindlingai/tessera/commit/0e7cca140e6f127d476f82c425b933370c54f2cc))
* **tiers:** accept the board's own forms and trust its label setter ([#818](https://github.com/kindlingai/tessera/issues/818)) ([454ed9d](https://github.com/kindlingai/tessera/commit/454ed9d08905821eba242ae7bbd7b65cc7d3c1f7))
* **tiers:** match the app's callback path and serve on its domain ([#815](https://github.com/kindlingai/tessera/issues/815)) ([52756c5](https://github.com/kindlingai/tessera/commit/52756c5b1d951c1a33bb29a8b11dbbb8bdfda069))
* **tiers:** trim pasted secrets and show why GitHub refused a sign-in ([#817](https://github.com/kindlingai/tessera/issues/817)) ([de85067](https://github.com/kindlingai/tessera/commit/de85067b37821184411869632be272edaf3bd63d))


### Performance

* **arx,graph,run,engine:** pipeline arx gather_rows and trim MLA row gathers ([#830](https://github.com/kindlingai/tessera/issues/830)) ([0e41ccb](https://github.com/kindlingai/tessera/commit/0e41ccb3fba092e01769a8b3fd6a8e74a8f7196b))
* **arx:** remove FP8 shared-memory staging and add wired one-shot gather_rows ([#875](https://github.com/kindlingai/tessera/issues/875)) ([a702571](https://github.com/kindlingai/tessera/commit/a70257188323c0475e29d5147791aaff0d25a5e0))
* **attend:** add 64-head KV-sharing MLA kernel and keep 512-dim slice fused ([#1000](https://github.com/kindlingai/tessera/issues/1000)) ([24b32f2](https://github.com/kindlingai/tessera/commit/24b32f244b6c9db5311ebcc62e4380bb81163e26))
* **attend:** add SM120 FP8 MLA v512 and native MXFP8 Lightning Indexer ([#898](https://github.com/kindlingai/tessera/issues/898)) ([fffa821](https://github.com/kindlingai/tessera/commit/fffa82151bd7897426dac8c77cc49439b2966d20))
* **attend:** stage unique host KV rows into VRAM for sparse MLA prefill ([#1041](https://github.com/kindlingai/tessera/issues/1041)) ([c1da083](https://github.com/kindlingai/tessera/commit/c1da0832e319b9fe0dc60d59fdae055663f931a9))
* **attention:** add Metal bf16 flash_sunk, split-K decode, and per-row conv rules ([#887](https://github.com/kindlingai/tessera/issues/887)) ([f97cce5](https://github.com/kindlingai/tessera/commit/f97cce5bfbad535b902621b4aade0638763363bc))
* **attention:** add native Metal Gated DeltaNet and causal conv1d kernels ([#871](https://github.com/kindlingai/tessera/issues/871)) ([9f1bd22](https://github.com/kindlingai/tessera/commit/9f1bd2273bcda613c31338ba6cd2c69318eacd15))
* **attention:** add native Metal GQA split-K decode and FlashAttention-2 prefill ([#868](https://github.com/kindlingai/tessera/issues/868)) ([2f9200c](https://github.com/kindlingai/tessera/commit/2f9200c8f31756c4de0ab37d44da78f612a76714))
* **attention:** add native Metal grouped-Q split-K MLA attention kernels ([#903](https://github.com/kindlingai/tessera/issues/903)) ([5333557](https://github.com/kindlingai/tessera/commit/53335571cc3eb7d58d02fe9ba6cf6a6d58f8b664))
* **attention:** add native Metal simdgroup_matrix Lightning Indexer scoring kernel ([#907](https://github.com/kindlingai/tessera/issues/907)) ([b274bb6](https://github.com/kindlingai/tessera/commit/b274bb66c14ddd648ab554a6f8e30bb5bcbc8550))
* **attention:** register-cache pass-1 latent reads in mla_kv_scatter ([#921](https://github.com/kindlingai/tessera/issues/921)) ([38a1940](https://github.com/kindlingai/tessera/commit/38a19407624e8386b52fc6f9122a1b00c492c8f5))
* **attention:** vectorize rotary path and replace pow with exp in join_rope ([#944](https://github.com/kindlingai/tessera/issues/944)) ([3f65231](https://github.com/kindlingai/tessera/commit/3f65231532eed1d00c217238060c1ad9f2300a3c))
* **bundle:** eliminate per-token heap allocations and use fast hashing in spaCy Features::of ([#964](https://github.com/kindlingai/tessera/issues/964)) ([c952147](https://github.com/kindlingai/tessera/commit/c9521470eee12aa53357bf28dece4704d9f5098d))
* **bundle:** fuse direct MXFP8 block packing and fast F16 widening in repack ([#935](https://github.com/kindlingai/tessera/issues/935)) ([c58b786](https://github.com/kindlingai/tessera/commit/c58b786657e4ce1b7d5c5d6a57939e68245de521))
* **bundle:** index Overlay primary slices in a HashSet and short-circuit fallback checks ([#979](https://github.com/kindlingai/tessera/issues/979)) ([bee4841](https://github.com/kindlingai/tessera/commit/bee48415fde722fc2e8c391cc3aa45abffd496df))
* **bundle:** optimize chat template rendering, tojson ASCII escaping, and generation stripping ([#977](https://github.com/kindlingai/tessera/issues/977)) ([73cd090](https://github.com/kindlingai/tessera/commit/73cd090157027fd9ef44dc0b1bbc157581010911))
* **bundle:** stream safetensors and GGUF weights on load ([#896](https://github.com/kindlingai/tessera/issues/896)) ([f40b006](https://github.com/kindlingai/tessera/commit/f40b006763b1f13e2bd7d2b2e98bae7ef203e94a))
* **checkpoint:** accelerate FP8 weight decoding with LUT, block loops, and direct BF16 output ([#938](https://github.com/kindlingai/tessera/issues/938)) ([bf0b2f6](https://github.com/kindlingai/tessera/commit/bf0b2f672d706184b3e484e0a747594d604fc5e2))
* **checkpoint:** add contiguous direct-read fast paths to Torch loader ([#958](https://github.com/kindlingai/tessera/issues/958)) ([2932fd2](https://github.com/kindlingai/tessera/commit/2932fd24d76b647b8663ddf2b503dadbe3f600d8))
* **checkpoint:** borrow little-endian slices directly when writing safetensors ([#951](https://github.com/kindlingai/tessera/issues/951)) ([4e2b114](https://github.com/kindlingai/tessera/commit/4e2b1145308c5ca796d943af881bdb728e23fcfb))
* **checkpoint:** borrow strings, compact memo, and fuse tuple ops in pickle parser ([#954](https://github.com/kindlingai/tessera/issues/954)) ([848ab78](https://github.com/kindlingai/tessera/commit/848ab785ce2bb5995cf7490003077f0ef4c73415))
* **checkpoint:** cache Release::slices across repeated exlr8 scans ([#892](https://github.com/kindlingai/tessera/issues/892)) ([c2fc31f](https://github.com/kindlingai/tessera/commit/c2fc31f29bc7ce626c575cc33d00dd93d809d080))
* **checkpoint:** keep non-local macOS file reads single-stream sequential ([#869](https://github.com/kindlingai/tessera/issues/869)) ([b9c3a89](https://github.com/kindlingai/tessera/commit/b9c3a895ed6d5b9349060b0eccc37e06a0567325))
* **checkpoint:** parallelize BF16/F16 widening and read F32 directly in File::floats ([#933](https://github.com/kindlingai/tessera/issues/933)) ([98ca6e2](https://github.com/kindlingai/tessera/commit/98ca6e21fed210380b07b63d74b911dd123d0289))
* **checkpoint:** pre-size output buffer and eliminate temporary allocations in write_gguf ([#981](https://github.com/kindlingai/tessera/issues/981)) ([a537aae](https://github.com/kindlingai/tessera/commit/a537aae03daecadd164b09346e617e1a7a70faf3))
* **codegen:** accumulate Metal tile blocks directly in simdgroup_float8x8 ([#879](https://github.com/kindlingai/tessera/issues/879)) ([bd48331](https://github.com/kindlingai/tessera/commit/bd48331dd5546e296b0f931bc5cbf3fd2b04dc28))
* **codegen:** eliminate AST/string clones and per-load mutex locks in Body::trip ([#957](https://github.com/kindlingai/tessera/issues/957)) ([162165e](https://github.com/kindlingai/tessera/commit/162165e88ec3746692f95319bfd81197a798c2f1))
* **codegen:** rewrite AST in place in Inliner and kept::attach ([#956](https://github.com/kindlingai/tessera/issues/956)) ([57644e2](https://github.com/kindlingai/tessera/commit/57644e20dbf8991a765d31e054a25834b74008f2))
* **codegen:** use IEEE-754 bit operations in Precision::split/accumulate and avoid allocations in Terms::matmul ([#980](https://github.com/kindlingai/tessera/issues/980)) ([b830a06](https://github.com/kindlingai/tessera/commit/b830a06cdecabf7c1a4dd27e42d0ff20940df245))
* **codegen:** use native half and LUT intrinsics for narrow floats on Metal ([#853](https://github.com/kindlingai/tessera/issues/853)) ([1e94ab6](https://github.com/kindlingai/tessera/commit/1e94ab61975be60d9f829b4031dc54d6357a2689))
* **comm:** eliminate intermediate allocations and extra copies in Memory link ([#995](https://github.com/kindlingai/tessera/issues/995)) ([87c1e51](https://github.com/kindlingai/tessera/commit/87c1e51f04730cf65e292602c40376eab7f2fc88))
* **comm:** eliminate per-poll recv-buffer zeroing and redundant copies in SocketLink ([#985](https://github.com/kindlingai/tessera/issues/985)) ([4b50454](https://github.com/kindlingai/tessera/commit/4b50454d460ef67f2eeaf7397ebb7490afb2f7a6))
* **comm:** fuse rank-order summation in L1 tiles and eliminate per-rank Vec allocations in summed ([#1015](https://github.com/kindlingai/tessera/issues/1015)) ([29e92f4](https://github.com/kindlingai/tessera/commit/29e92f44b0f4f18bf61e9c92b131998937392320))
* **cpu:** compile dots_f16/dots_fp8 in JIT and enable cpu_tiled for f16/fp8 weights ([#955](https://github.com/kindlingai/tessera/issues/955)) ([43dd8a3](https://github.com/kindlingai/tessera/commit/43dd8a398e77beb4604981e88d77049e8d3e5c3e))
* **cpu:** vectorize cpu_rms_norm with SIMD mix/stage intrinsics and one thread per row ([#952](https://github.com/kindlingai/tessera/issues/952)) ([7db6edd](https://github.com/kindlingai/tessera/commit/7db6eddbb40369c5f79b8677fe84112d8072cefd))
* **device-grid:** support wire compression in P2P gather_rows ([#1008](https://github.com/kindlingai/tessera/issues/1008)) ([7dc2e4a](https://github.com/kindlingai/tessera/commit/7dc2e4a3b781fcdcf30207fa107b25ec6c978bbb))
* **device-linear:** add Tensor-Core int4_g32 matmul, tune mx8, and remove stacked spills ([#822](https://github.com/kindlingai/tessera/issues/822)) ([e1ca520](https://github.com/kindlingai/tessera/commit/e1ca52047e3d2d93764e22d0a77e4dcf4bdc13f3))
* **device-linear:** fuse norm+prep and trellis rot_out chains across CUDA and ROCm ([#990](https://github.com/kindlingai/tessera/issues/990)) ([32a4f95](https://github.com/kindlingai/tessera/commit/32a4f95fbc7fb9618af66c1010b50d2c4b928199))
* **device-linear:** stop fast_stacked from peeling MLA 576-to-512 slice ([#1012](https://github.com/kindlingai/tessera/issues/1012)) ([c179d5a](https://github.com/kindlingai/tessera/commit/c179d5a13b167bb2d16d8a9280fbbe2d0a488a70))
* **device-rules:** add split-width CUDA radix top-k for wide rows ([#1019](https://github.com/kindlingai/tessera/issues/1019)) ([0cf2f62](https://github.com/kindlingai/tessera/commit/0cf2f627441d6df5eb78ed3d9f2ea35443e0c88a))
* **device-rules:** add vectorized prefill top-k row kernel and remove mla64 fp8 spill ([#1035](https://github.com/kindlingai/tessera/issues/1035)) ([f383dd7](https://github.com/kindlingai/tessera/commit/f383dd7cda325b8966f9b00389dc55117f6637be))
* **device:** avoid per-line allocations and bulk-copy source tails in flatten ([#963](https://github.com/kindlingai/tessera/issues/963)) ([61b5012](https://github.com/kindlingai/tessera/commit/61b50127edf081f10e2eefb5d0c78c26213b7653))
* **device:** replace BTreeMap/BTreeSet tracking in Proxy with bitmask VecDeque ([#973](https://github.com/kindlingai/tessera/issues/973)) ([00d128a](https://github.com/kindlingai/tessera/commit/00d128ad892edfc3e7051aa9e9dbd9fd5d8cb947))
* **device:** replace HashMaps and per-step Vec allocations with flat pool arrays in proxy simulator ([#1018](https://github.com/kindlingai/tessera/issues/1018)) ([b687455](https://github.com/kindlingai/tessera/commit/b68745509228e4939c379a5035d84779e3844307))
* **device:** support uneven reduce_scatter in GPU P2P ([#825](https://github.com/kindlingai/tessera/issues/825)) ([8b38789](https://github.com/kindlingai/tessera/commit/8b387896ebd0a038e18ff4a7d93eeaf7203eec3e))
* **engine:** balance causal attention lengths across ranks with block-zigzag rows ([#850](https://github.com/kindlingai/tessera/issues/850)) ([0824981](https://github.com/kindlingai/tessera/commit/0824981a0ff8c649a8e6a5723d971b13a90ffd83))
* **engine:** pack multi-lane BatchDFlash prefill and interleave decode ([#785](https://github.com/kindlingai/tessera/issues/785)) ([d82dc41](https://github.com/kindlingai/tessera/commit/d82dc41b421ce6492b09db80eacbaa477ace1151))
* **eval:** replace full vocab sort in forward with O(V) block-filtered top-k selection ([#1004](https://github.com/kindlingai/tessera/issues/1004)) ([bd3d788](https://github.com/kindlingai/tessera/commit/bd3d78835edc423bb0d905b9744ad8da93a06c6e))
* **glm53-moe:** specialize fc1 and fc2 (K, BOOK) to eliminate decode spills ([#1014](https://github.com/kindlingai/tessera/issues/1014)) ([2a7b87d](https://github.com/kindlingai/tessera/commit/2a7b87d0c5f5f45fe410f7ecb615a4eb23515547))
* **gpukit,kernels:** Metal blit copy_d2d, binary-search Allocs, and fused +1 RMSNorm ([#991](https://github.com/kindlingai/tessera/issues/991)) ([7d510ca](https://github.com/kindlingai/tessera/commit/7d510caab75f35e6bf96d0c12fb224999b07ae81))
* **gpukit:** cache compiled Metal libraries and check pipeline cache first ([#942](https://github.com/kindlingai/tessera/issues/942)) ([03e998a](https://github.com/kindlingai/tessera/commit/03e998a4aa165e7dd4ec8e4e4c39d4dc56024bd7))
* **gpukit:** expand Metal includes in a single buffer using SIMD `#` scanning ([#994](https://github.com/kindlingai/tessera/issues/994)) ([d890ef2](https://github.com/kindlingai/tessera/commit/d890ef2a2e9eb363001b5a1b77be080a07ad7fa7))
* **gpukit:** record and replay Metal dispatch graphs ([#925](https://github.com/kindlingai/tessera/issues/925)) ([a5620c6](https://github.com/kindlingai/tessera/commit/a5620c6901b92b3f3903e290e8be604d57b156e0))
* **graph,lower,run,engine:** run replicated-cache attention on owned rows and compose with split_batch ([#836](https://github.com/kindlingai/tessera/issues/836)) ([b650804](https://github.com/kindlingai/tessera/commit/b650804891ccd1ad25b6eb5db4bc4e66224f11f0))
* **graph:** represent Poly with inline small monomials and sorted Vec instead of BTreeMap ([#961](https://github.com/kindlingai/tessera/issues/961)) ([a07c524](https://github.com/kindlingai/tessera/commit/a07c524b89a46b7ad2db9ffa73f482742494c45d))
* **graph:** slice replicated row input before owned Layer 0 attention ([#897](https://github.com/kindlingai/tessera/issues/897)) ([25be15e](https://github.com/kindlingai/tessera/commit/25be15e9c5e324b6a933f46f6d64e4b03d061896))
* **graph:** use bit-level arithmetic and const tables for narrow float conversions ([#939](https://github.com/kindlingai/tessera/issues/939)) ([f71712b](https://github.com/kindlingai/tessera/commit/f71712b19594f8c909c3a592501bba9229de511b))
* **graph:** verify kept slots in a single O(N + K) pass and fast-path equal shapes ([#970](https://github.com/kindlingai/tessera/issues/970)) ([825325e](https://github.com/kindlingai/tessera/commit/825325e81e4aad0eee1046989a7c25ad5f847fab))
* **graph:** verify region sealing and nesting in O(N + R log R) instead of O(R * N + R^2) ([#988](https://github.com/kindlingai/tessera/issues/988)) ([1aaf0f3](https://github.com/kindlingai/tessera/commit/1aaf0f395638e9238043c79db7885bd07edcfe82))
* **hessians:** borrow tensors zero-copy in driver, index sub_weights, and vectorize BF16 I/O ([#1021](https://github.com/kindlingai/tessera/issues/1021)) ([37beb8c](https://github.com/kindlingai/tessera/commit/37beb8c3536d50b800cb3b781ef8f04bc4522672))
* **hessians:** vectorize dense_err, triu_err, and input cosine with 8-wide f64 accumulators ([#1009](https://github.com/kindlingai/tessera/issues/1009)) ([12a33b9](https://github.com/kindlingai/tessera/commit/12a33b99bcc6f17fcc3634101fc64bb2a69fe81a))
* **host:** add ARM64 NEON packed panel GEMM microkernel ([#937](https://github.com/kindlingai/tessera/issues/937)) ([066335d](https://github.com/kindlingai/tessera/commit/066335d790445e43d205c4680aa68c4a4651b418))
* **host:** pool thread vectors, borrow names, and hoist form dispatch in exec ([#993](https://github.com/kindlingai/tessera/issues/993)) ([71bddea](https://github.com/kindlingai/tessera/commit/71bddea439629d7c90accbe8f6e8fa0d50a1e9d5))
* **host:** reuse scratch buffers and accelerate narrow-float widening in lockstep dots ([#946](https://github.com/kindlingai/tessera/issues/946)) ([ee3f3d2](https://github.com/kindlingai/tessera/commit/ee3f3d26ae731d3e6f8604dc02d462a658e2146a))
* **host:** tile four keys per pass and reuse scratch buffers in attend_f32 ([#934](https://github.com/kindlingai/tessera/issues/934)) ([a2fd916](https://github.com/kindlingai/tessera/commit/a2fd916c1b7ec9b04ff98c554ae935aff0267469))
* **jit:** add independent per-thread SSA lowering and inline narrow/vector I/O ([#945](https://github.com/kindlingai/tessera/issues/945)) ([4ea7049](https://github.com/kindlingai/tessera/commit/4ea704926fd574517074941c3e9ba8ab55ae0680))
* **kernels,device,glm53-moe:** widen wide norm, tile MLA to 32 keys, and pipeline MoE cp.async ([#786](https://github.com/kindlingai/tessera/issues/786)) ([fb022a4](https://github.com/kindlingai/tessera/commit/fb022a4b58071d98c038fecff006415f98d06155))
* **kernels,metal-kernels,lower:** add Metal attn_res fusion, mix_join/mix_expand, vec16 l2_clip, strided norm, and shift scatter ([#998](https://github.com/kindlingai/tessera/issues/998)) ([0c268bb](https://github.com/kindlingai/tessera/commit/0c268bbaf999736ed1435f74b042b2f80cd2d916))
* **kernels:** add native Metal coalesced argmax and small-k top-k kernels ([#914](https://github.com/kindlingai/tessera/issues/914)) ([1ba755a](https://github.com/kindlingai/tessera/commit/1ba755ae6a59acc825b2d224053efa54e93309c1))
* **kernels:** add native Metal decode and simdgroup_matrix prefill for batched matmuls ([#900](https://github.com/kindlingai/tessera/issues/900)) ([34a1048](https://github.com/kindlingai/tessera/commit/34a1048de9d44162dcacbdc19d6f5b9443068001))
* **kernels:** add native Metal simdgroup_matrix 3x3 neighbours convolution kernel ([#924](https://github.com/kindlingai/tessera/issues/924)) ([6131a3a](https://github.com/kindlingai/tessera/commit/6131a3a0a742131d29446e1e1819bb21fd7b89a0))
* **kernels:** add single-launch in-place Metal RoPE kernel ([#915](https://github.com/kindlingai/tessera/issues/915)) ([49f9521](https://github.com/kindlingai/tessera/commit/49f9521c5b643a87779e7f2c1fd6f3ffa2716cdf))
* **kernels:** add warp- and block-parallel softmax rule with register caching and narrow forms ([#941](https://github.com/kindlingai/tessera/issues/941)) ([3a3e48d](https://github.com/kindlingai/tessera/commit/3a3e48d7940e7d7019dd95772e429ef20b01e1f8))
* **kernels:** support narrow float forms directly in hadamard ([#919](https://github.com/kindlingai/tessera/issues/919)) ([a649e07](https://github.com/kindlingai/tessera/commit/a649e07b5bbc4b30bc65078bf81febbb33e5292f))
* **kernels:** support narrow float forms directly in take ([#982](https://github.com/kindlingai/tessera/issues/982)) ([09b632a](https://github.com/kindlingai/tessera/commit/09b632a9e253fe209d28461811a0760040c46eeb))
* **kernels:** vectorize allow mask, skip masked reads, and support narrow floats ([#927](https://github.com/kindlingai/tessera/issues/927)) ([4ab1b04](https://github.com/kindlingai/tessera/commit/4ab1b048958063b39438e11fb3897a67a0a0c504))
* **kernels:** vectorize cast and support narrow float outputs directly in cast_f32 ([#947](https://github.com/kindlingai/tessera/issues/947)) ([27358da](https://github.com/kindlingai/tessera/commit/27358da124954e013fbf8b81395a8d85e5d81e68))
* **kernels:** vectorize gather and kept_gather with load4/store4 ([#916](https://github.com/kindlingai/tessera/issues/916)) ([aad26d8](https://github.com/kindlingai/tessera/commit/aad26d853f391e06fd28d72ec0ba778b583ec768))
* **kernels:** vectorize kept_join with load4/store4 and branch-local kept lookups ([#943](https://github.com/kindlingai/tessera/issues/943)) ([3878a26](https://github.com/kindlingai/tessera/commit/3878a26f38cd7f5237eed9092f252ee5911a9f70))
* **kernels:** vectorize mask and causal, skip masked reads, and support narrow floats ([#1028](https://github.com/kindlingai/tessera/issues/1028)) ([4b43e42](https://github.com/kindlingai/tessera/commit/4b43e42e359ef00cfc2ece9a61c63cb712bb0a10))
* **kernels:** vectorize mean/mix and support narrow float forms directly ([#917](https://github.com/kindlingai/tessera/issues/917)) ([88c3ef2](https://github.com/kindlingai/tessera/commit/88c3ef288002d516e786d6126e26ad698f0206fe))
* **kv,run:** start KV tier demotes beside the step ([#870](https://github.com/kindlingai/tessera/issues/870)) ([14bc7fe](https://github.com/kindlingai/tessera/commit/14bc7fe9e51392ca66ff5ec759c470cb70e7d5a4))
* **kv:** optimize prefix trie with inline small edges, max_idx pruning, whole-edge memcmp, and lazy eviction ([#953](https://github.com/kindlingai/tessera/issues/953)) ([2fc9a8e](https://github.com/kindlingai/tessera/commit/2fc9a8e7ec1bc274189eec5285ae99995ab6cff7))
* **kv:** query available host memory on macOS to enable SpareCache ([#949](https://github.com/kindlingai/tessera/issues/949)) ([75c9b75](https://github.com/kindlingai/tessera/commit/75c9b758f554a7dc00e17877b292619599c631fe))
* **kv:** read pages directly into dst, interleave SipHash page_keys, and compact LruClock ([#950](https://github.com/kindlingai/tessera/issues/950)) ([6ad39b5](https://github.com/kindlingai/tessera/commit/6ad39b59bc734fa348dd67613de3d467d6864ed1))
* **linear:** add CUDA stacked_fused BF16 matmul with view peeling ([#905](https://github.com/kindlingai/tessera/issues/905)) ([98c3ca9](https://github.com/kindlingai/tessera/commit/98c3ca941ee747a9496579aa2f956c4b3abd9dfe))
* **linear:** add Metal GEMV, bf16 MMA prefill, and fused trellis MoE kernels ([#886](https://github.com/kindlingai/tessera/issues/886)) ([770a41b](https://github.com/kindlingai/tessera/commit/770a41bdb7822bd88591ccf5b2c44da962bf6730))
* **linear:** add native Metal block-quantized decode kernel ([#864](https://github.com/kindlingai/tessera/issues/864)) ([18f1505](https://github.com/kindlingai/tessera/commit/18f150513fe02c3866a957e19bd882cced2bd08c))
* **linear:** add native Metal coalesced kernel for picked MoE matmuls ([#883](https://github.com/kindlingai/tessera/issues/883)) ([8581edd](https://github.com/kindlingai/tessera/commit/8581edd0228905557bd5c19eb75e11248f64571b))
* **linear:** add native Metal decode and simdgroup_matrix prefill kernels for stacked matmuls ([#911](https://github.com/kindlingai/tessera/issues/911)) ([21104ab](https://github.com/kindlingai/tessera/commit/21104aba55cf50c9847e3c7caa2558b71d6839af))
* **linear:** add native Metal simdgroup_matrix prefill matmul for narrow and block-quantized weights ([#877](https://github.com/kindlingai/tessera/issues/877)) ([af08dd1](https://github.com/kindlingai/tessera/commit/af08dd140e50e2205ed8d888a354c7cc27c32acb))
* **load:** eliminate per-line and per-chunk allocations in SSE stream parsing and use O(N) percentile selection ([#1016](https://github.com/kindlingai/tessera/issues/1016)) ([20861e6](https://github.com/kindlingai/tessera/commit/20861e67f7291010edff6e1424422dacf47003bb))
* **lower,kernels,models:** vectorize join, add SIMD lane_l2_clip, and CSE Inkling-2 block states ([#888](https://github.com/kindlingai/tessera/issues/888)) ([a9ce6f2](https://github.com/kindlingai/tessera/commit/a9ce6f2454a6b468d24d26a7ffe1ba9a67b983b3))
* **lower:** eliminate per-op source hashing and cache unmeasured cost estimates ([#831](https://github.com/kindlingai/tessera/issues/831)) ([7e8544d](https://github.com/kindlingai/tessera/commit/7e8544dc8dd3456e6aefdd52fc75766172c97ae9))
* **lower:** replace O(N^2) linear scans with dense O(1) index map in cut/cut_region ([#966](https://github.com/kindlingai/tessera/issues/966)) ([ab81b0a](https://github.com/kindlingai/tessera/commit/ab81b0a258238e177eb51a8aea66f20db6f83ae0))
* **lower:** vectorize kept-row scatter with load4/store4 ([#948](https://github.com/kindlingai/tessera/issues/948)) ([ff95f64](https://github.com/kindlingai/tessera/commit/ff95f6423ab3d64110950c9931c2868a9bdea5f0))
* **mem:** eliminate allocations in Layout::is_contiguous, division in offsets, and per-element copies in View::packed ([#975](https://github.com/kindlingai/tessera/issues/975)) ([b007155](https://github.com/kindlingai/tessera/commit/b007155198b5014392a896679a6d50025387176a))
* **mem:** move Vec storage zero-copy in Tensor constructors, skip pre-zeroing in from_bytes, and vectorize cast ([#1022](https://github.com/kindlingai/tessera/issues/1022)) ([a63f699](https://github.com/kindlingai/tessera/commit/a63f6990f4106de79d673ffcaf43d4edb7ccfd69))
* **mem:** specialize full-block pack and dot loops by bit width and layout ([#940](https://github.com/kindlingai/tessera/issues/940)) ([f97fe4d](https://github.com/kindlingai/tessera/commit/f97fe4d9d9ac4c8d8002f89d7bb0e173d9b48ab9))
* **metal-attention,attention:** upgrade flash_sunk_metal to 8sg 2x4 Toeplitz MMA, fuse sconv residual, and add kv_norm_scatter ([#997](https://github.com/kindlingai/tessera/issues/997)) ([e9f93da](https://github.com/kindlingai/tessera/commit/e9f93da0b8548e962787fb932251f61a6bf9f5e4))
* **metal-linear:** add adaptive tile sizes and 128-thread layout to tiled_metal ([#1002](https://github.com/kindlingai/tessera/issues/1002)) ([4277062](https://github.com/kindlingai/tessera/commit/4277062997a802ac41224a8b648e8aaa5010ac7a))
* **metal-linear:** add ThinMetal tall-skinny matmul for small N ([#1034](https://github.com/kindlingai/tessera/issues/1034)) ([11396b8](https://github.com/kindlingai/tessera/commit/11396b8c7aac1e893c354663479fa61ffdd73e6d))
* **metal-linear:** fuse tanh, sigmoid, and gated multiply post-ops into tiled_metal ([#1027](https://github.com/kindlingai/tessera/issues/1027)) ([e3132eb](https://github.com/kindlingai/tessera/commit/e3132eb96f916a69c73be764d682cbfd77366e0c))
* **metal-linear:** optimize block_metal unpack, M=5..8 FP32 MMA, and small-N occupancy ([#984](https://github.com/kindlingai/tessera/issues/984)) ([83292f0](https://github.com/kindlingai/tessera/commit/83292f0bd71bb680673e568db4c0d29ae2f4af3f))
* **metal,lower,run:** enable concurrent Metal compute waves and wave-aware scratch reuse ([#885](https://github.com/kindlingai/tessera/issues/885)) ([6b9bdf1](https://github.com/kindlingai/tessera/commit/6b9bdf18c5af42793ec69d275879ddc69925bf95))
* **recipe:** reuse HTTP agent and stream JSON headers and manifests in hub ([#1023](https://github.com/kindlingai/tessera/issues/1023)) ([bf8906a](https://github.com/kindlingai/tessera/commit/bf8906aba696659df6145af602b393c72df7df17))
* **rules:** complete mm_load/knobs, O(1) Spool, add build hygiene scripts ([#811](https://github.com/kindlingai/tessera/issues/811)) ([7ff1e38](https://github.com/kindlingai/tessera/commit/7ff1e38d4de11acd20e6b9966fa3b250d14b1102))
* **run:** copy promoted experts beside the next step ([#865](https://github.com/kindlingai/tessera/issues/865)) ([e378c37](https://github.com/kindlingai/tessera/commit/e378c37af9435e3f13ecdeb43637b2f797fd2f36))
* **run:** lend idle scratch to the expert cache ([#932](https://github.com/kindlingai/tessera/issues/932)) ([196e288](https://github.com/kindlingai/tessera/commit/196e288e1d5cff25e5b85028f996a75b97c66f45))
* **run:** make staged copies take turns with cross-rank sums ([#920](https://github.com/kindlingai/tessera/issues/920)) ([9a5a30e](https://github.com/kindlingai/tessera/commit/9a5a30e6616a191eeb98f226af7c9cfb64eaedc4))
* **run:** take turns only when sums share the host bus ([#923](https://github.com/kindlingai/tessera/issues/923)) ([996479d](https://github.com/kindlingai/tessera/commit/996479d6337819c79fcc668da9a86ac0eab5a55b))
* **run:** use full unified working set on integrated GPUs ([#904](https://github.com/kindlingai/tessera/issues/904)) ([4723ed9](https://github.com/kindlingai/tessera/commit/4723ed9420c4687fd9b39100dc7b0e5e7c64273f))
* **serve:** accelerate Base64 encoding with ARM64 NEON vld3/vtbl4/vst4 and branchless byte chunks ([#1010](https://github.com/kindlingai/tessera/issues/1010)) ([616c3e8](https://github.com/kindlingai/tessera/commit/616c3e8464496d16cc8cb4641ca80d343162f87a))
* **serve:** size host-tier KV VRAM from actual graph row widths ([#1033](https://github.com/kindlingai/tessera/issues/1033)) ([4190874](https://github.com/kindlingai/tessera/commit/41908749c08fc9d33bb81093ff285b34031d6216))
* **sim:** add Apple M4 chip cost model and Metal generic scaling ([#848](https://github.com/kindlingai/tessera/issues/848)) ([08c6416](https://github.com/kindlingai/tessera/commit/08c6416741532f0e859bf683b5db4f651096bf2b))
* **tasks:** accelerate PNG encoding with single-buffer streaming, slicing-by-8/ARMv8 CRC-32, and deferred-modulo Adler-32 ([#999](https://github.com/kindlingai/tessera/issues/999)) ([9314a1a](https://github.com/kindlingai/tessera/commit/9314a1a524bce3fdb0df728c634281fbafcf6ca6))
* **tasks:** precompute VAE neighbour indices, split branchless interior loop, and pre-size RGBA conversion ([#1001](https://github.com/kindlingai/tessera/issues/1001)) ([a0c827a](https://github.com/kindlingai/tessera/commit/a0c827adaea333822da06f449cbc3705b0f9e0d0))
* **tasks:** replace Vec::drain with power-of-two ring in ToolGuide and eliminate clones in scopes ([#1017](https://github.com/kindlingai/tessera/issues/1017)) ([d0b77f1](https://github.com/kindlingai/tessera/commit/d0b77f18d03536e586acbdb1b96c550992e45a2b))
* **testkit:** vectorize cosine_f32 with 8-wide accumulators and block-filter argmax ([#1003](https://github.com/kindlingai/tessera/issues/1003)) ([555311b](https://github.com/kindlingai/tessera/commit/555311b70aea7538a3ab7486c4a2f730d60e33b5))

## [0.4.5](https://github.com/kindlingai/tessera/compare/v0.4.4...v0.4.5) (2026-11-27)


### Features

* **attend:** add optional per-head attention sinks ([#722](https://github.com/kindlingai/tessera/issues/722)) ([499017e](https://github.com/kindlingai/tessera/commit/499017ecf8bb63fea3331b97897bc85a0030139d))
* **calibrate:** add ragged MLA/GQA and Zipf MoE harnesses ([#778](https://github.com/kindlingai/tessera/issues/778)) ([5726f1d](https://github.com/kindlingai/tessera/commit/5726f1d65b2dbd3129773d753ba5c670e9859d0a))
* **calibrate:** sweep any subject's plan across one dimension ([#672](https://github.com/kindlingai/tessera/issues/672)) ([18bb06f](https://github.com/kindlingai/tessera/commit/18bb06faabfaaeb0b2f43c954e46b038b97f15b4))
* **cli:** add tesserax size ([#643](https://github.com/kindlingai/tessera/issues/643)) ([c3b10c7](https://github.com/kindlingai/tessera/commit/c3b10c7d60b24c846549cbf4728813ffd4b6b3ff))
* **cli:** allow --model to override a recipe's weights path ([#703](https://github.com/kindlingai/tessera/issues/703)) ([1ad8ed3](https://github.com/kindlingai/tessera/commit/1ad8ed35d30587e6aeed321ef170fd3b71af586a))
* **comm:** add dual-root arx RoCE ring all-reduce ([#660](https://github.com/kindlingai/tessera/issues/660)) ([33c17be](https://github.com/kindlingai/tessera/commit/33c17be04da1ac6774fb0dfdf062767edfbbb69e))
* **device:** let fast_mm and fast attention take any row count ([#680](https://github.com/kindlingai/tessera/issues/680)) ([e33fffd](https://github.com/kindlingai/tessera/commit/e33fffd5a9013d07aa6c1bc605676aaa3957c4b5))
* **engine,serve:** add continuous-batching DFlash speculative decoding ([#656](https://github.com/kindlingai/tessera/issues/656)) ([2fa3db0](https://github.com/kindlingai/tessera/commit/2fa3db04d77053796071f987c3234e4b04d1cff6))
* **engine,serve:** wire chunked prefill into speculative decoders ([#618](https://github.com/kindlingai/tessera/issues/618)) ([4fab0cf](https://github.com/kindlingai/tessera/commit/4fab0cf61f80736a07310c05a77022588b8bd0ab))
* **engine:** apply guide logit edits on the device head ([#630](https://github.com/kindlingai/tessera/issues/630)) ([9a90ac3](https://github.com/kindlingai/tessera/commit/9a90ac3539cdfbeb03573702c762a338d339d46e))
* **engine:** apply guides under solo speculative decoding ([#648](https://github.com/kindlingai/tessera/issues/648)) ([e530b97](https://github.com/kindlingai/tessera/commit/e530b97c03573fdd79a6db3cdf77dbc3026e15a9))
* **engine:** clamp default prefill chunks to FAST_MAX_ROWS and time P2P sums ([#655](https://github.com/kindlingai/tessera/issues/655)) ([2704f63](https://github.com/kindlingai/tessera/commit/2704f6332ef26f8e428ee7357df9e7d79b2e261b))
* **engine:** let guides edit logits, stack guides and apply penalties ([#621](https://github.com/kindlingai/tessera/issues/621)) ([8b285d6](https://github.com/kindlingai/tessera/commit/8b285d6af19d48248829bc95a07634a0fd78e4d4))
* **engine:** roll drafter KV window when BatchDFlash target context exceeds drafter ([#715](https://github.com/kindlingai/tessera/issues/715)) ([ea70dd5](https://github.com/kindlingai/tessera/commit/ea70dd5fa139db2ce9ef7fcd31cabcecdda48ca8))
* **engine:** support prefix reuse in BatchDFlash ([#688](https://github.com/kindlingai/tessera/issues/688)) ([0f4a6e6](https://github.com/kindlingai/tessera/commit/0f4a6e6d0c333cc9767ca0bb98fb2fd8cac5dacf))
* **engine:** support prefix reuse in BatchMtp ([#687](https://github.com/kindlingai/tessera/issues/687)) ([0b7f455](https://github.com/kindlingai/tessera/commit/0b7f455bb3cd992ee8e8c2417efce78ddd58d116))
* **engine:** support sampling parameters under speculative decoding ([#689](https://github.com/kindlingai/tessera/issues/689)) ([3e15b6d](https://github.com/kindlingai/tessera/commit/3e15b6d3fc7ea0f7c8ebd286ba085987ca03fcc4))
* **engine:** verify recurrent state from one checkpoint under speculation ([#636](https://github.com/kindlingai/tessera/issues/636)) ([3b41e5c](https://github.com/kindlingai/tessera/commit/3b41e5cea7c5e70a0718e5776c43533bdbf76b12))
* **gpukit,run:** report kernel register, memory, spill, and occupancy attrs ([#768](https://github.com/kindlingai/tessera/issues/768)) ([db95514](https://github.com/kindlingai/tessera/commit/db95514b6b147f5889fdaa122a3f825ae9538f28))
* **gpukit:** borrow GB10 display carveout from spark-attic for KV cache ([#714](https://github.com/kindlingai/tessera/issues/714)) ([4bb3510](https://github.com/kindlingai/tessera/commit/4bb35109ae36508debf546ed41b0e4693be57ebb))
* **graph,lower,engine:** add split_batch two-microbatch comm/compute overlap ([#733](https://github.com/kindlingai/tessera/issues/733)) ([5d9f87a](https://github.com/kindlingai/tessera/commit/5d9f87acf436221dc4d8e713db110ecdc15e9730))
* **graph:** add row ownership to the graph and the CPU oracle ([#668](https://github.com/kindlingai/tessera/issues/668)) ([ee60219](https://github.com/kindlingai/tessera/commit/ee6021919760cf98903c884e755db925a6eca6cf))
* **hy4:** add exlr8 latent-MoE/Engram loading and HY4-flash recipes ([#783](https://github.com/kindlingai/tessera/issues/783)) ([f44d221](https://github.com/kindlingai/tessera/commit/f44d221f0ed783ddc88371ed6e5146c2b6e65b4b))
* **kv,engine,serve:** add gr8-style --kv-store grammar and default host-RAM tier ([#758](https://github.com/kindlingai/tessera/issues/758)) ([ddd90be](https://github.com/kindlingai/tessera/commit/ddd90be7bb80ac585bb265562d514ea4a2e5192c))
* **kv,lower,run,device,engine,serve:** add TIER_HOST pinned host tier for sparse MLA KV ([#769](https://github.com/kindlingai/tessera/issues/769)) ([6abcd44](https://github.com/kindlingai/tessera/commit/6abcd4402baf0a00cd6f7a22e9f0ed63a748a8b6))
* **kv:** add content-addressed SSD KV page cache ([#692](https://github.com/kindlingai/tessera/issues/692)) ([3cc69dd](https://github.com/kindlingai/tessera/commit/3cc69ddb7fd3e073406630cc2192eb57acead6b7))
* **lower,run,device,engine:** add row ownership lowering, GPU collectives, and auto-activation ([#784](https://github.com/kindlingai/tessera/issues/784)) ([be2dad2](https://github.com/kindlingai/tessera/commit/be2dad2b87ac7c35e1f736dacbf169a1f86c5f4b))
* **lower:** add dtype rules by spot for recipes and --dtype ([#634](https://github.com/kindlingai/tessera/issues/634)) ([0b9ddef](https://github.com/kindlingai/tessera/commit/0b9ddef79eefd67a04b373d0ff67f44dc8782789))
* **lower:** add kernel shape rules for recipes and --shape ([#638](https://github.com/kindlingai/tessera/issues/638)) ([04a13e4](https://github.com/kindlingai/tessera/commit/04a13e45b155fbe3c5593aebf8550c03907d1d5a))
* **models,bundle:** add Hy4-flash (hy_v4_flash) model graph and loader ([#724](https://github.com/kindlingai/tessera/issues/724)) ([f3d58f0](https://github.com/kindlingai/tessera/commit/f3d58f091fbaa96dd076c7e8889c76c659fbf070))
* **models:** add qwen2 decoder graph with Q, K, and V projection biases ([#725](https://github.com/kindlingai/tessera/issues/725)) ([d6b711e](https://github.com/kindlingai/tessera/commit/d6b711e58bbe22ce87b6eece75e66df9e9306b8e))
* **models:** add qwen3_moe decoder graph with separate routed experts ([#730](https://github.com/kindlingai/tessera/issues/730)) ([573b726](https://github.com/kindlingai/tessera/commit/573b7265ce5d2b237dae166da641405d1bf1d987))
* **models:** add qwen35 stepper graph for serving hybrid DeltaNet models ([#726](https://github.com/kindlingai/tessera/issues/726)) ([519a2e6](https://github.com/kindlingai/tessera/commit/519a2e6b97fd318934770b2f37a0b5b3856ae04b))
* **models:** support Gemma 4 E2B double-wide MLP, unified 12B, and 31B tied-KV variants ([#700](https://github.com/kindlingai/tessera/issues/700)) ([8d620ff](https://github.com/kindlingai/tessera/commit/8d620ff44a6fffbb776f28cdd0e39152ad32e1b1))
* **p2p:** add block-scaled FP8 wire transport for P2P all-reduce ([#650](https://github.com/kindlingai/tessera/issues/650)) ([7ebbd04](https://github.com/kindlingai/tessera/commit/7ebbd043455769ec861ce76e86aa62dcc60b2f7f))
* **plan,gpukit:** add multi-lane streams and automatic cross-lane event sync ([#721](https://github.com/kindlingai/tessera/issues/721)) ([d8887d1](https://github.com/kindlingai/tessera/commit/d8887d196bdb684020b3b830a63afb44a54430c5))
* **recipes:** add GLM-5.3 exlr8 recipe form for four GB10 ranks ([#706](https://github.com/kindlingai/tessera/issues/706)) ([a75495d](https://github.com/kindlingai/tessera/commit/a75495d19a8159b00572c0a2fc3e997594ccdddd))
* report structured progress from downloads and model loads ([#619](https://github.com/kindlingai/tessera/issues/619)) ([8d8708e](https://github.com/kindlingai/tessera/commit/8d8708eba7d15f8dff24c514ba1c40681009dd58))
* **run,device:** profile inside CUDA graphs and flag-gate collective timing ([#755](https://github.com/kindlingai/tessera/issues/755)) ([7e540a4](https://github.com/kindlingai/tessera/commit/7e540a4483774c4bb8f9715867fa63b10ef84a28))
* **run:** profile rows by kernel sizes, with work and byte rates ([#666](https://github.com/kindlingai/tessera/issues/666)) ([b68e2da](https://github.com/kindlingai/tessera/commit/b68e2daeffefa373c6068e310e1a7b00bb0b36e0))
* **serve:** accept --port 0 and write the bound port to --port-file ([#756](https://github.com/kindlingai/tessera/issues/756)) ([51d83b8](https://github.com/kindlingai/tessera/commit/51d83b8badc99ea771d7f4d9bfc9a1c25985eb5b))
* **serve:** accept formats and penalties under solo speculative decoding ([#652](https://github.com/kindlingai/tessera/issues/652)) ([0e5b5df](https://github.com/kindlingai/tessera/commit/0e5b5dfdfc52e4885499875229ed6de72bb3d34f))
* **serve:** accept neutral OpenAI SDK request fields ([#748](https://github.com/kindlingai/tessera/issues/748)) ([c4e5c6c](https://github.com/kindlingai/tessera/commit/c4e5c6c66fffc257f08fc5fbfa3411865480c1dc))
* **serve:** accept top-level reasoning_effort on chat requests ([#681](https://github.com/kindlingai/tessera/issues/681)) ([3422c92](https://github.com/kindlingai/tessera/commit/3422c92e718ba606dcb629cdbb5275bf32bfdfa7))
* **serve:** add --layers to keep only the first n layers ([#628](https://github.com/kindlingai/tessera/issues/628)) ([3753d52](https://github.com/kindlingai/tessera/commit/3753d52c10d107c9a56ecd381ada10c97aecdce2))
* **serve:** add a sequence penalty against verbatim loops ([#657](https://github.com/kindlingai/tessera/issues/657)) ([d052993](https://github.com/kindlingai/tessera/commit/d052993d48f1d4e90447a5f5167e6ec24c2beb73))
* **serve:** add Anthropic /v1/messages endpoint ([#684](https://github.com/kindlingai/tessera/issues/684)) ([f99f695](https://github.com/kindlingai/tessera/commit/f99f6950054e3bbc11f167167f304662509e0570))
* **serve:** add GET /v1/models/{id} model retrieval route ([#683](https://github.com/kindlingai/tessera/issues/683)) ([e149b8a](https://github.com/kindlingai/tessera/commit/e149b8a90c6b721caf0bbb1b48bdc49e5c170fa2))
* **serve:** add optional --api-key authentication for API routes ([#699](https://github.com/kindlingai/tessera/issues/699)) ([1afcba7](https://github.com/kindlingai/tessera/commit/1afcba7df76f3d90dca665fe6013588e2ae746f8))
* **serve:** add optional --cors-origin headers and OPTIONS preflight ([#711](https://github.com/kindlingai/tessera/issues/711)) ([566f97f](https://github.com/kindlingai/tessera/commit/566f97fa71213a989d68a67f48c74972f34ec00d))
* **serve:** let scope moves match short token sequences ([#654](https://github.com/kindlingai/tessera/issues/654)) ([4cda636](https://github.com/kindlingai/tessera/commit/4cda6368e0239942d55ce260d8871e87d73a58cd))
* **serve:** profile single requests with TESSERA_PROFILE=dynamic ([#627](https://github.com/kindlingai/tessera/issues/627)) ([1d21e9d](https://github.com/kindlingai/tessera/commit/1d21e9df4d1ff4989bb374e3df89e6a91f093a81))
* **serve:** refuse to boot when lowering falls off the fast path ([#728](https://github.com/kindlingai/tessera/issues/728)) ([0cc126e](https://github.com/kindlingai/tessera/commit/0cc126e8be11b39c5f3e969c63a87fe69c28e3e4))
* **serve:** refuse to boot when weights must stream ([#729](https://github.com/kindlingai/tessera/issues/729)) ([7254c84](https://github.com/kindlingai/tessera/commit/7254c84c140dc47cb5752e339017ad0d791cb29b))
* **serve:** report load steps for klein and embed models ([#620](https://github.com/kindlingai/tessera/issues/620)) ([71b94cc](https://github.com/kindlingai/tessera/commit/71b94cc908373e659ca0fc8dd2815340ed1f99fb))
* **serve:** report reasoning_tokens in completion_tokens_details ([#705](https://github.com/kindlingai/tessera/issues/705)) ([200e9fb](https://github.com/kindlingai/tessera/commit/200e9fb05a9ea782487b5634a6395ff9ed7901a9))
* **serve:** scope logit penalties to answer, thinking and tool calls ([#647](https://github.com/kindlingai/tessera/issues/647)) ([9c8b96e](https://github.com/kindlingai/tessera/commit/9c8b96e35506095cabde8318cff146ad031c78a8))
* **serve:** serve several models that take turns on one device ([#642](https://github.com/kindlingai/tessera/issues/642)) ([641b9d7](https://github.com/kindlingai/tessera/commit/641b9d70a319de623dcb9ebc0cd7ef8088de96a1))
* **serve:** support chunked transfer-encoding on HTTP request bodies ([#685](https://github.com/kindlingai/tessera/issues/685)) ([e86ab9a](https://github.com/kindlingai/tessera/commit/e86ab9a60094f56fad609efa3856142c7de3a7b5))
* **serve:** support min_tokens on chat and completion requests ([#682](https://github.com/kindlingai/tessera/issues/682)) ([cdce1ff](https://github.com/kindlingai/tessera/commit/cdce1ff75955f047fb8690fdc19f6388c876c8b3))
* **serve:** support parallel_tool_calls=false on chat completions ([#743](https://github.com/kindlingai/tessera/issues/743)) ([1f69661](https://github.com/kindlingai/tessera/commit/1f6966172031953449c5a99c2d86813b9f1147e9))
* **serve:** support required and named tool_choice on chat completions ([#686](https://github.com/kindlingai/tessera/issues/686)) ([3fe4a2a](https://github.com/kindlingai/tessera/commit/3fe4a2a20d7ab2498cf6ce0ffd3ce35eb73b5f49))
* **serve:** warn at boot when a prefill step leaves the fast path ([#673](https://github.com/kindlingai/tessera/issues/673)) ([a91162b](https://github.com/kindlingai/tessera/commit/a91162b390226c73518435351a5b7b08ada7a8e5))
* **tiers:** add a board that sets PR tiers as a GitHub App ([#738](https://github.com/kindlingai/tessera/issues/738)) ([a6c5687](https://github.com/kindlingai/tessera/commit/a6c5687d1a7baf524500ef472d1ec1674a4001d7))


### Bug Fixes

* **bundle:** bound sliding-window DFlash drafter KV context ([#691](https://github.com/kindlingai/tessera/issues/691)) ([0193c9a](https://github.com/kindlingai/tessera/commit/0193c9afc3f056019dac40885e090fc0a6253fd7))
* **bundle:** forward manifest in load_module ([#694](https://github.com/kindlingai/tessera/issues/694)) ([cdccbac](https://github.com/kindlingai/tessera/commit/cdccbac156bbc2f95034f189adb5796a6b14f366))
* **bundle:** map developer role to system when template lacks developer ([#693](https://github.com/kindlingai/tessera/issues/693)) ([132d980](https://github.com/kindlingai/tessera/commit/132d980249954e70632a795342a91b4f9ea13357))
* **checkpoint:** say what to do when a manifest mixes widths ([#659](https://github.com/kindlingai/tessera/issues/659)) ([29e321d](https://github.com/kindlingai/tessera/commit/29e321d520dfacce3e29cad48e2cdd9117c31b04))
* **ci:** run the build jobs on pushes and pull requests again ([#772](https://github.com/kindlingai/tessera/issues/772)) ([cdeb01c](https://github.com/kindlingai/tessera/commit/cdeb01c79ad0ad215241430e026e332fb6ff6463))
* **comm:** report a peer's reset stream as a link error ([#757](https://github.com/kindlingai/tessera/issues/757)) ([d891228](https://github.com/kindlingai/tessera/commit/d8912288d411d98263204c5378fba0cbe32889b5))
* **device:** honor the mxfp8 splits knob at prefill and explain attention declines ([#667](https://github.com/kindlingai/tessera/issues/667)) ([a031663](https://github.com/kindlingai/tessera/commit/a0316638f4720ffd3c843168b8261369216ecc3b))
* **engine:** cap sliding-window drafter taps to window size ([#690](https://github.com/kindlingai/tessera/issues/690)) ([f265230](https://github.com/kindlingai/tessera/commit/f26523075dbb6703e82e8e61c1d728a604bbdb59))
* **engine:** map slot zero in solo speculative loops under shared paged KV ([#745](https://github.com/kindlingai/tessera/issues/745)) ([241f6bb](https://github.com/kindlingai/tessera/commit/241f6bbc74f7e04250c8cdd73dbc4f0d128833c6))
* **engine:** wire paged KV lanes in BatchMtp and MtpDrafter ([#744](https://github.com/kindlingai/tessera/issues/744)) ([345d42a](https://github.com/kindlingai/tessera/commit/345d42a14859418e677124cf74e1f04b49e20968))
* **glm53-moe:** use z_chunks=0 sentinel for prefill finish ([#782](https://github.com/kindlingai/tessera/issues/782)) ([5016e68](https://github.com/kindlingai/tessera/commit/5016e68a33b06ef98647bdcdaeb734ba76193068))
* **host:** read integer buffers with every bit in the lockstep executor ([#649](https://github.com/kindlingai/tessera/issues/649)) ([bc19bb1](https://github.com/kindlingai/tessera/commit/bc19bb1eec21456559bf0050b1c981975bc37b3b))
* **lower:** decline kernels whose launch grid exceeds device limits ([#676](https://github.com/kindlingai/tessera/issues/676)) ([dde3df7](https://github.com/kindlingai/tessera/commit/dde3df7c070d3e1d85d700293d2faacc0ffe35d2))
* **lower:** keep a swallowed cover as fallback when favoring a rule ([#716](https://github.com/kindlingai/tessera/issues/716)) ([859f11d](https://github.com/kindlingai/tessera/commit/859f11d666be04e1f6840a037f1eebaf0b142758))
* **metal:** drain autorelease pool around Metal command buffers ([#702](https://github.com/kindlingai/tessera/issues/702)) ([4dc397f](https://github.com/kindlingai/tessera/commit/4dc397fd27d7f97ceb2c1130efa3006c4e79659c))
* **models:** apply interleaved RoPE to MLA indexer queries and keys ([#742](https://github.com/kindlingai/tessera/issues/742)) ([65a67ea](https://github.com/kindlingai/tessera/commit/65a67eaaaa8cd9f83fe62925ec6a344cd5fe3256))
* **models:** apply RoPE to MLA Lightning Indexer queries and keys ([#737](https://github.com/kindlingai/tessera/issues/737)) ([ff4350b](https://github.com/kindlingai/tessera/commit/ff4350beead0f6e809f93ca4fce1e19b08cefb65))
* **p2p:** cap block threads at 512 with launch bounds to prevent register overflow ([#633](https://github.com/kindlingai/tessera/issues/633)) ([5fbedf1](https://github.com/kindlingai/tessera/commit/5fbedf160253eaea8f84765f28c03d53718d9992))
* **plan,device:** keep unoverlapped collectives on lane 0 and cap gather grids ([#741](https://github.com/kindlingai/tessera/issues/741)) ([3d1c6cd](https://github.com/kindlingai/tessera/commit/3d1c6cd7e4a538b5e9b1ec899e28926887ad5e25))
* **recipe:** allow PyTorch weight files in HF lookup ([#734](https://github.com/kindlingai/tessera/issues/734)) ([5b19783](https://github.com/kindlingai/tessera/commit/5b19783f0cad001a4d4203172c05e1305cc722f4))
* **recipe:** build modules from the recipe directory ([#658](https://github.com/kindlingai/tessera/issues/658)) ([cf83c1f](https://github.com/kindlingai/tessera/commit/cf83c1f8c65e8fc283900e28d9bf1c5518698c74))
* **run,lower:** reuse loaded weight arenas on subset plans and free unread temp scratch ([#679](https://github.com/kindlingai/tessera/issues/679)) ([c5c8df6](https://github.com/kindlingai/tessera/commit/c5c8df6f7e9f4cd6775fbb0a0181bfb4a4342fdb))
* **serve:** refuse sampling under speculative decoding ([#624](https://github.com/kindlingai/tessera/issues/624)) ([4361586](https://github.com/kindlingai/tessera/commit/43615864d057201ea3a0899aeedef9e3a3bf3f9b))
* **serve:** set min_tokens in the /v1/messages answer params ([ea972a1](https://github.com/kindlingai/tessera/commit/ea972a117af111a983f8ad738959d20fbc8cdfa3))
* **serve:** size ranked layouts offline without opening peer sockets ([#750](https://github.com/kindlingai/tessera/issues/750)) ([ba8924e](https://github.com/kindlingai/tessera/commit/ba8924e8231ec0fd52282a694fa8d452c24e3ef2))
* **serve:** wait for follower ranks to finish loading before serving ([#739](https://github.com/kindlingai/tessera/issues/739)) ([f133d60](https://github.com/kindlingai/tessera/commit/f133d60d1456c7fd9764c386c29632b15e8b06c2))


### Performance

* **arx:** add coalesced FP8 wire format, 48-block grid, and stub support ([#713](https://github.com/kindlingai/tessera/issues/713)) ([d6ee492](https://github.com/kindlingai/tessera/commit/d6ee492576f00e6267f7c6d73e7a6fd1b85c557c))
* **attend:** add 8-row query-tiled fast_indexer with register Q and shared K ([#664](https://github.com/kindlingai/tessera/issues/664)) ([fa4764e](https://github.com/kindlingai/tessera/commit/fa4764e9635f4aeb4064be1296c29ca2583f2c04))
* **attend:** fuse single-split MLA/GQA epilogue, reverse row order, and use native BF16 MMA ([#663](https://github.com/kindlingai/tessera/issues/663)) ([a1094fa](https://github.com/kindlingai/tessera/commit/a1094fae59d37fdf19ec96594fd4e110dbb5d166))
* **attend:** keep at least 4 K-splits for prefill MLA and GQA attention ([#637](https://github.com/kindlingai/tessera/issues/637)) ([56fa148](https://github.com/kindlingai/tessera/commit/56fa1484359ac5832be4636ab08ddd54136614dc))
* **attend:** support paged KV in fast_mla_attend, fast_gqa_attend, and fast_indexer ([#651](https://github.com/kindlingai/tessera/issues/651)) ([aa09da1](https://github.com/kindlingai/tessera/commit/aa09da1ebd49fc64658063cd179ff7f28002f5ea))
* **attend:** widen fast_mla_attend to 8 warps, 32-key tiles, ldmatrix, and FP8 prefetch ([#662](https://github.com/kindlingai/tessera/issues/662)) ([fb30263](https://github.com/kindlingai/tessera/commit/fb30263867233b881e7a01a1748194ffb891a6b4))
* **build:** fix fixture test timeouts for eg2 and klein flow ([#653](https://github.com/kindlingai/tessera/issues/653)) ([9fa34e2](https://github.com/kindlingai/tessera/commit/9fa34e226142758e3cff6eea635f68b9f3d8348a))
* **checkpoint:** read trellis weights directly into header-prefixed buffers ([#696](https://github.com/kindlingai/tessera/issues/696)) ([7581197](https://github.com/kindlingai/tessera/commit/758119798fa81ec46b5e4ef9839443da5aea8fcb))
* **device-linear:** add Blackwell 128x128 native MXFP8 MMA prefill kernel ([#762](https://github.com/kindlingai/tessera/issues/762)) ([413e55a](https://github.com/kindlingai/tessera/commit/413e55ab1e9a62616e46d81c7c861ca3b2d515a8))
* **device-linear:** add pre-rotated Blackwell mma_mx8 dense trellis prefill ([#678](https://github.com/kindlingai/tessera/issues/678)) ([e7960ae](https://github.com/kindlingai/tessera/commit/e7960ae2b9de0adca95d5dc1c68ad7c5943d0a12))
* **device-linear:** add widened 64x64 BF16 MMA stacked matmul prefill kernels ([#774](https://github.com/kindlingai/tessera/issues/774)) ([435da91](https://github.com/kindlingai/tessera/commit/435da917f146008fb1df523792a4281973fe9a50))
* **device:** add 64x64 staged-X prefill kernel for MXFP8 matmul ([#639](https://github.com/kindlingai/tessera/issues/639)) ([cf0f441](https://github.com/kindlingai/tessera/commit/cf0f44129c8adef9da7eb441f56c4af3258b852b))
* **device:** add Tensor-Core BF16 Lightning Indexer rule for CUDA ([#632](https://github.com/kindlingai/tessera/issues/632)) ([a8ad2e6](https://github.com/kindlingai/tessera/commit/a8ad2e69d1364dc2fe2dd6effe85605ac297a032))
* **device:** double P2P slot size to 16 MiB for 1-chunk FP8 all-reduce ([#773](https://github.com/kindlingai/tessera/issues/773)) ([4f43b09](https://github.com/kindlingai/tessera/commit/4f43b0900b9e0abd2a222101029bdaabbeef7e38))
* **device:** double-buffer MLA KV with cp.async and fuse 512-dim slice ([#780](https://github.com/kindlingai/tessera/issues/780)) ([bc08e40](https://github.com/kindlingai/tessera/commit/bc08e40f27b20ac7142ab3f90abfdfc0ceeddfa7))
* **device:** fuse row-batch permute and slice views into stacked matmul ([#764](https://github.com/kindlingai/tessera/issues/764)) ([bd9ec0b](https://github.com/kindlingai/tessera/commit/bd9ec0b4638d7af403f44bef676c7c84b4385320))
* **device:** pipeline and vectorize persistent grid sums over depth 4 ([#695](https://github.com/kindlingai/tessera/issues/695)) ([001333e](https://github.com/kindlingai/tessera/commit/001333e2cf7e281d4a36f8a709d2157665eedad4))
* **device:** support ring-buffer KV caches in CUDA MLA and GQA attention ([#776](https://github.com/kindlingai/tessera/issues/776)) ([ba9fec5](https://github.com/kindlingai/tessera/commit/ba9fec50a6e3259ad0368c5a11df95e089d0aebf))
* **embed:** preserve compact checkpoint pins and fix turned kernel row-count collisions ([#719](https://github.com/kindlingai/tessera/issues/719)) ([31dfa32](https://github.com/kindlingai/tessera/commit/31dfa32a38d31f0cd6977aa09c8ca2e21a5dc03e))
* **engine:** broadcast and upload only dirty page-table ranges ([#708](https://github.com/kindlingai/tessera/issues/708)) ([d7e482e](https://github.com/kindlingai/tessera/commit/d7e482e3cd8e97cb04e8f4c0aaa6e9ef9522b27e))
* **engine:** bucket prefill rows in steps of 64 up to 512 ([#665](https://github.com/kindlingai/tessera/issues/665)) ([2c4a368](https://github.com/kindlingai/tessera/commit/2c4a368497c2bdcafd2ebc79528b960f90e9c1da))
* **engine:** grow paged KV slots once per batch instead of per row ([#697](https://github.com/kindlingai/tessera/issues/697)) ([b345b95](https://github.com/kindlingai/tessera/commit/b345b95459f6cb7b981f081bf385642470d131eb))
* **engine:** skip the output head on prefill chunks whose pick is dropped ([#669](https://github.com/kindlingai/tessera/issues/669)) ([bbe3bb6](https://github.com/kindlingai/tessera/commit/bbe3bb6d6f5cff24b463c1efd5d977dd82781ea9))
* **glm53-moe,gpukit:** use Blackwell mma_mx8 FP8 Tensor Cores for MoE prefill ([#675](https://github.com/kindlingai/tessera/issues/675)) ([5ba9f05](https://github.com/kindlingai/tessera/commit/5ba9f05c64cf6920995033dbc41569568a151066))
* **glm53-moe:** coalesce fc2_pf writes, fuse output turn, and widen route_pf ([#779](https://github.com/kindlingai/tessera/issues/779)) ([c25d411](https://github.com/kindlingai/tessera/commit/c25d411dd92b9a269bd17ded00c1d67cb0ea3ed5))
* **glm53-moe:** coalesce prefill FC2 partial stores through shared memory ([#760](https://github.com/kindlingai/tessera/issues/760)) ([9298388](https://github.com/kindlingai/tessera/commit/929838861f48f08c6f80d79f4915a7b2a8471eae))
* **glm53-moe:** fuse 16x256 BF16 prefill router and k2 hot dispatch ([#674](https://github.com/kindlingai/tessera/issues/674)) ([a99e7f8](https://github.com/kindlingai/tessera/commit/a99e7f84bbf218125a51a4d64c727d29615c1d0d))
* **glm53-moe:** pre-turn MXFP8 activations once per slot for prefill fc1 ([#712](https://github.com/kindlingai/tessera/issues/712)) ([f17ab8d](https://github.com/kindlingai/tessera/commit/f17ab8d87a6c90a996b2bd6119110af377fbe435))
* **glm53-moe:** support 2048-row prefill with 64-token slots and fused fc1_pf ([#661](https://github.com/kindlingai/tessera/issues/661)) ([c337b4b](https://github.com/kindlingai/tessera/commit/c337b4b8bb624777731a88e65f7ba8eac966771a))
* **glm53-moe:** support 512 rows and 32-token NT=4 slots for prefill ([#641](https://github.com/kindlingai/tessera/issues/641)) ([d6ce02e](https://github.com/kindlingai/tessera/commit/d6ce02e71b11d9557b53177bb5f285da266e4407))
* **glm53-moe:** tile fc1 and fc2 over 16-token dual slots for prefill ([#635](https://github.com/kindlingai/tessera/issues/635)) ([4944295](https://github.com/kindlingai/tessera/commit/494429597920f4c5093824be020ac41b8e90dad4))
* **gpukit,run,kv:** batch KV page transfers over pinned async DMA ([#765](https://github.com/kindlingai/tessera/issues/765)) ([60c9d7e](https://github.com/kindlingai/tessera/commit/60c9d7e98d857b880dfed38799a810a8214b8668))
* **kernels:** cache pass-1 loads in registers for lane and block RMS norm ([#751](https://github.com/kindlingai/tessera/issues/751)) ([fed8267](https://github.com/kindlingai/tessera/commit/fed82671a73efe96c588a3385914edaee656f86c))
* **kernels:** enable vectorized x4 strided views for narrow float forms ([#753](https://github.com/kindlingai/tessera/issues/753)) ([e0d64bd](https://github.com/kindlingai/tessera/commit/e0d64bdd20e6ec7ce7a9af5e842c9d967edf0992))
* **kernels:** use 11-bit atomic shared histograms in radix_top_k ([#754](https://github.com/kindlingai/tessera/issues/754)) ([43c2781](https://github.com/kindlingai/tessera/commit/43c27815ae8aa516abee1fce9a08aae55f96508c))
* **kv,engine:** prioritize and promote hot and shared pages in TIER_HOST ([#775](https://github.com/kindlingai/tessera/issues/775)) ([8e8f0d8](https://github.com/kindlingai/tessera/commit/8e8f0d86a1e53b2d37326a78d4c61d4ef61b3fd5))
* **kv:** index retained prefixes in a compressed chunk trie ([#707](https://github.com/kindlingai/tessera/issues/707)) ([518c718](https://github.com/kindlingai/tessera/commit/518c7181b8779c441bf1b7c1d751ceb9aa95100f))
* **kv:** track active and reclaimable page counts in O(1) ([#698](https://github.com/kindlingai/tessera/issues/698)) ([b3b49ad](https://github.com/kindlingai/tessera/commit/b3b49ad0697f5c50f44c2ba79a5cbac450587612))
* **linear:** add Metal tile-streaming trellis decode and MMA prefill kernels ([#704](https://github.com/kindlingai/tessera/issues/704)) ([df0b58a](https://github.com/kindlingai/tessera/commit/df0b58a638d6da1f4896856b29108f79f67089c9))
* **lower:** check the grid only for each node's winning cover ([#677](https://github.com/kindlingai/tessera/issues/677)) ([ad462cc](https://github.com/kindlingai/tessera/commit/ad462ccbd768241050caa5cd6c35ed1e33ce8bd3))
* **lower:** close rotated matmul chains before elementwise fusion ([#763](https://github.com/kindlingai/tessera/issues/763)) ([5b2d1e4](https://github.com/kindlingai/tessera/commit/5b2d1e42ba1394be1af62a3f72416fbd2dee7df2))
* **lower:** use ring-buffer KV caches for sliding-window attention ([#732](https://github.com/kindlingai/tessera/issues/732)) ([f0c5586](https://github.com/kindlingai/tessera/commit/f0c5586f5719a9ab3bba3722f7aa164da3b1843c))
* **p2p:** add 16-byte wire transfers and 4-rank reduce-scatter/all-gather ([#626](https://github.com/kindlingai/tessera/issues/626)) ([4afc868](https://github.com/kindlingai/tessera/commit/4afc868145f1248da4a5226e9e2e3876213cc651))
* **p2p:** pack FP8/BF16 chunks per slot and tune scatter grid ([#671](https://github.com/kindlingai/tessera/issues/671)) ([6c19f09](https://github.com/kindlingai/tessera/commit/6c19f0933f977f49f8eac3cff8e1fd8c20604b4f))
* **prefill:** raise FAST_MAX_ROWS and wide block norm cap to 2048 ([#670](https://github.com/kindlingai/tessera/issues/670)) ([87d29ff](https://github.com/kindlingai/tessera/commit/87d29ff0137530f60bf9a211289c4565df85e55c))
* **rules:** extend fast_mla_attend, block norm, and fast_mm to prefill batches ([#622](https://github.com/kindlingai/tessera/issues/622)) ([75e1e27](https://github.com/kindlingai/tessera/commit/75e1e2729d82a7f1b1f2276a91a23a7ff92c2bf8))
* **serve:** pre-warm prefill and decode plans on all ranks at boot ([#749](https://github.com/kindlingai/tessera/issues/749)) ([08909cb](https://github.com/kindlingai/tessera/commit/08909cbb9f7f9bdaf8396629788175b523848bd2))

## [0.4.4](https://github.com/kindlingai/tessera/compare/v0.4.3...v0.4.4) (2026-11-25)


### Features

* **bundle:** pick built-in response templates by chat template, GGUF included ([#583](https://github.com/kindlingai/tessera/issues/583)) ([ff792a7](https://github.com/kindlingai/tessera/commit/ff792a7dd0f40640e3725a77f13d1fd33fc993eb))
* **checkpoint:** support manifests on remote HTTP exlr8 releases ([#610](https://github.com/kindlingai/tessera/issues/610)) ([18b69a0](https://github.com/kindlingai/tessera/commit/18b69a0e653ce3a20a18167e46efc171142cb81f))
* **cli:** serve the commands and tasks as MCP tools over stdio ([#617](https://github.com/kindlingai/tessera/issues/617)) ([209bc3c](https://github.com/kindlingai/tessera/commit/209bc3c4f049270d35831514471c3e77611716dd))
* **device:** add grouped SYRK and BF16 routed-expert kernels ([#600](https://github.com/kindlingai/tessera/issues/600)) ([6bc90ba](https://github.com/kindlingai/tessera/commit/6bc90ba0b2c60668d68ed57952ac88b5374c91dc))
* **engine:** interleave chunked prefill with active decode in BatchMtp ([#611](https://github.com/kindlingai/tessera/issues/611)) ([08c93bd](https://github.com/kindlingai/tessera/commit/08c93bd661c75de71f73da182218c734190e1329))
* **graph:** add Role::Calib taps to MLA and Qwen4 MoE layers ([#598](https://github.com/kindlingai/tessera/issues/598)) ([2c909be](https://github.com/kindlingai/tessera/commit/2c909be730d513a329687324f8c6a2a9877d9608))
* **hessians:** add Hessian file writers and the host calibration driver ([#601](https://github.com/kindlingai/tessera/issues/601)) ([47dcb31](https://github.com/kindlingai/tessera/commit/47dcb31698ff94b06b2ffd6f4c15a7b148d25d34))
* **hessians:** add the CUDA runner, kernel bench and parity gate ([#590](https://github.com/kindlingai/tessera/issues/590)) ([7b6d470](https://github.com/kindlingai/tessera/commit/7b6d4700c140d1ef92974bfa19d554dad0d339fe))
* **kv:** support shared paged KV pool capacity via --kv-cache-tokens ([#608](https://github.com/kindlingai/tessera/issues/608)) ([6009d0d](https://github.com/kindlingai/tessera/commit/6009d0df3fd89ec99e538465f61c1b110b523141))
* **serve:** forward clear_thinking chat_template_kwargs ([#613](https://github.com/kindlingai/tessera/issues/613)) ([51ac85f](https://github.com/kindlingai/tessera/commit/51ac85f1a4ba867eac2d642af38208b90a8934b6))


### Bug Fixes

* **device:** keep NaN and one overflow rule for FP16 sum wires ([#616](https://github.com/kindlingai/tessera/issues/616)) ([8a69c2c](https://github.com/kindlingai/tessera/commit/8a69c2c2a07c2238960a1fcb88db32595c3e7087))
* **docker:** install libibverbs runtime and providers in GPU images ([#609](https://github.com/kindlingai/tessera/issues/609)) ([4c679f5](https://github.com/kindlingai/tessera/commit/4c679f500e212158f823200acd963087e3bd058b))
* **graph:** shard residual matmuls read through row gather after trim ([#615](https://github.com/kindlingai/tessera/issues/615)) ([ecd205a](https://github.com/kindlingai/tessera/commit/ecd205a2f8c175775548dc952123814359499781))
* **lower:** keep MoE residual stages in the pinned router form ([#599](https://github.com/kindlingai/tessera/issues/599)) ([c3fbbaa](https://github.com/kindlingai/tessera/commit/c3fbbaa9867b79c9c0f15607dee852bee65ed3cc))
* **recipe:** fetch exlr8 expert widths required by manifest ([#612](https://github.com/kindlingai/tessera/issues/612)) ([224b4fa](https://github.com/kindlingai/tessera/commit/224b4fae5271e7f62d5e1526339306b96b5d4995))


### Performance

* **device:** add cross-CTA split-K for narrow BF16 Tensor-Core matmuls ([#602](https://github.com/kindlingai/tessera/issues/602)) ([da9bea6](https://github.com/kindlingai/tessera/commit/da9bea63af09235238bc80a437430e0a0342efcd))
* **device:** add FP16 wire transport for P2P all-reduce ([#595](https://github.com/kindlingai/tessera/issues/595)) ([fb0756c](https://github.com/kindlingai/tessera/commit/fb0756c92a84a9f1c48e1ab1988b1c08aef1c13a))
* **device:** add opt-in BF16 wire transport for P2P all-reduce ([#592](https://github.com/kindlingai/tessera/issues/592)) ([7ef5bff](https://github.com/kindlingai/tessera/commit/7ef5bfff4711987533f16c186a2028e0559f9944))
* **device:** add Tensor-Core grouped-Q split-K GQA attention for head_dim 128 ([#605](https://github.com/kindlingai/tessera/issues/605)) ([79341eb](https://github.com/kindlingai/tessera/commit/79341eb0d6199ed19c785e761a0cb15343bfd96a))
* **device:** add Tensor-Core grouped-Q split-K MLA attention kernel ([#587](https://github.com/kindlingai/tessera/issues/587)) ([a1c59af](https://github.com/kindlingai/tessera/commit/a1c59afbf050e8328b615efa9a95996b8463150e))
* **device:** use 16x16 BF16 Tensor-Core MMA for stacked_lanes ([#603](https://github.com/kindlingai/tessera/issues/603)) ([dc2113e](https://github.com/kindlingai/tessera/commit/dc2113eebf75f6b8684b483f796fabc9f70d7f1f))
* **device:** use 16x32 BF16 Tensor-Core MMA for stacked_wide ([#594](https://github.com/kindlingai/tessera/issues/594)) ([b6ac50c](https://github.com/kindlingai/tessera/commit/b6ac50c858e5f65daa596b88c572cdeebdb4a32f))
* **device:** vectorize MLA FP8 KV loads, use __expf, and cut barriers ([#597](https://github.com/kindlingai/tessera/issues/597)) ([7f68235](https://github.com/kindlingai/tessera/commit/7f68235dab4c68be34488faae2f3dcfacce12b0f))
* **device:** widen MXFP8 split-K to N&lt;4096 and add r16 split-K ([#591](https://github.com/kindlingai/tessera/issues/591)) ([02a4074](https://github.com/kindlingai/tessera/commit/02a407451551ad4eeb9e698ed092ddf63153e0f3))
* **engine:** wire DFlash selector log-probs into SpecLen confidence buckets ([#588](https://github.com/kindlingai/tessera/issues/588)) ([4416f68](https://github.com/kindlingai/tessera/commit/4416f68fecb917dda068d461a9a747cc60346192))
* **glm53-moe:** use Tensor-Core split-K and register top-k in glm53_route ([#607](https://github.com/kindlingai/tessera/issues/607)) ([de386a0](https://github.com/kindlingai/tessera/commit/de386a0053b759c12c0ef0ca0ffad4f248d81e4d))
* **kernels:** cache pass-1 sums in registers for add_rms_norm ([#604](https://github.com/kindlingai/tessera/issues/604)) ([c1e4ef8](https://github.com/kindlingai/tessera/commit/c1e4ef8f2c4be8df6e867653c05678400995c69d))
* **kernels:** parallelize argmax reduction across 256 threads per row ([#589](https://github.com/kindlingai/tessera/issues/589)) ([3f70bb6](https://github.com/kindlingai/tessera/commit/3f70bb6aca3ac6b63213bb85cee46ca9bdd95407))
* **kernels:** parallelize chunk_top across 128 threads and cache merge_top in shared memory ([#606](https://github.com/kindlingai/tessera/issues/606)) ([61c163a](https://github.com/kindlingai/tessera/commit/61c163ac80c15889246c19f8edb3a5ec1e693819))

## [0.4.3](https://github.com/kindlingai/tessera/compare/v0.4.2...v0.4.3) (2026-11-25)


### Features

* **attention:** fuse Lightning Indexer scoring over kept keys ([#553](https://github.com/kindlingai/tessera/issues/553)) ([3e875ea](https://github.com/kindlingai/tessera/commit/3e875ea1c0e6e82b52ba08d77b51bacc8f3e8ed9))
* **attention:** support narrow bf16 and fp8 KV in listed attention ([#557](https://github.com/kindlingai/tessera/issues/557)) ([8aa647e](https://github.com/kindlingai/tessera/commit/8aa647e0ef28a554379d6b3df7a11a25f7168e39))
* **bundle:** add Qwen3 and Qwen3.5 tool calling ([#572](https://github.com/kindlingai/tessera/issues/572)) ([c982121](https://github.com/kindlingai/tessera/commit/c982121380363b289bb2383984c5d623fe24d050))
* **calibrate:** check device kernels against the host and fallbacks ([#556](https://github.com/kindlingai/tessera/issues/556)) ([115be99](https://github.com/kindlingai/tessera/commit/115be99d5991d93b9f2598ba6001f7af3f8fb844))
* **checkpoint:** add quantization_config tensor-pairing adapter ([#544](https://github.com/kindlingai/tessera/issues/544)) ([a06433b](https://github.com/kindlingai/tessera/commit/a06433bc47a4ab0274ec0ba34fa3cb74cd8683af))
* **cli:** route a bare prompt through Gemma to a tesserax command ([#563](https://github.com/kindlingai/tessera/issues/563)) ([7b51496](https://github.com/kindlingai/tessera/commit/7b51496f9f2d20eb9a8ce235e5ee7f9dd97bbf98))
* **cli:** run routed tasks in-process and answer from their results ([#586](https://github.com/kindlingai/tessera/issues/586)) ([71ecb20](https://github.com/kindlingai/tessera/commit/71ecb20d72f0d87ca179441be0c00f1949f8db0e))
* **kernels:** add radix-select large-k TopK kernel ([#559](https://github.com/kindlingai/tessera/issues/559)) ([31e4a6c](https://github.com/kindlingai/tessera/commit/31e4a6ccacc796839c65a9537ad7a8c38f422231))
* **kernels:** fuse residual add and RMSNorm with multi-output lowering ([#569](https://github.com/kindlingai/tessera/issues/569)) ([85bd1f9](https://github.com/kindlingai/tessera/commit/85bd1f9469b3da46b754299305e417e5e28d146d))
* **lint:** let spec files hold near-copies of each other ([#524](https://github.com/kindlingai/tessera/issues/524)) ([1a37c5e](https://github.com/kindlingai/tessera/commit/1a37c5efd2d24597a1c042ba2eef206346090347))
* **serve:** add --kv-dtype flag and merge recipe float pins ([#564](https://github.com/kindlingai/tessera/issues/564)) ([c69f751](https://github.com/kindlingai/tessera/commit/c69f751dbcd209737a39665d428204eb358e97bc))
* **serve:** add DeepSeek V3 tool calling ([#573](https://github.com/kindlingai/tessera/issues/573)) ([a422cea](https://github.com/kindlingai/tessera/commit/a422cea70a5e931bde4705d1e058935d754dafdf))
* **serve:** add generic response-template tool calling ([#561](https://github.com/kindlingai/tessera/issues/561)) ([b0b58be](https://github.com/kindlingai/tessera/commit/b0b58be5f959a9524e47bf24d6f6119883e29264))
* **serve:** add GLM 5.3 tool calling ([#574](https://github.com/kindlingai/tessera/issues/574)) ([180eb95](https://github.com/kindlingai/tessera/commit/180eb95ec143c182e8deb3702cc691e2c3118769))
* **serve:** add SmolLM2 tool calling through a recipe ([#575](https://github.com/kindlingai/tessera/issues/575)) ([5ec1630](https://github.com/kindlingai/tessera/commit/5ec16305ee392cdd3ee89051252efaca71d5b0cc))
* **serve:** add tool calling for Granite ([#576](https://github.com/kindlingai/tessera/issues/576)) ([6229aee](https://github.com/kindlingai/tessera/commit/6229aeeb83fa894d100eea141364b8e6649f3a03))


### Bug Fixes

* **bundle:** strip regex thinking openers from reasoning ([#566](https://github.com/kindlingai/tessera/issues/566)) ([42c4197](https://github.com/kindlingai/tessera/commit/42c41973b446939b86de410976baec8f805ff3a0))
* **device:** leave bf16 GEMV widths off 256 to lanes ([#546](https://github.com/kindlingai/tessera/issues/546)) ([76fab3a](https://github.com/kindlingai/tessera/commit/76fab3a5abbb90dc4c54fe24aeeebe8549218e7f))
* **lower:** plan guessed GPU devices on the runtime's platform ([#554](https://github.com/kindlingai/tessera/issues/554)) ([64f9f5d](https://github.com/kindlingai/tessera/commit/64f9f5d8e7515279a2e3a828877879679bb4d480))
* **plan:** price fast_gemv, fast_stacked and stacked launches ([#571](https://github.com/kindlingai/tessera/issues/571)) ([0dd1409](https://github.com/kindlingai/tessera/commit/0dd1409888d0303374886aab958ee72c5e4b0649))
* **qwen4_exp:** size the PLE hash from the checkpoint and open the release once ([#547](https://github.com/kindlingai/tessera/issues/547)) ([09377df](https://github.com/kindlingai/tessera/commit/09377df86f7ba1c45c0bdce86a4e4b2dca936cc5))


### Performance

* **device:** add recursive-doubling butterfly P2P all-reduce ([#567](https://github.com/kindlingai/tessera/issues/567)) ([2b03ab4](https://github.com/kindlingai/tessera/commit/2b03ab49a0e41f4152a282119dbf5cfe05baf707))
* **device:** add split-K for narrow MXFP8 small-batch matmuls ([#585](https://github.com/kindlingai/tessera/issues/585)) ([2effe5f](https://github.com/kindlingai/tessera/commit/2effe5fccf8e5ed6a6dcf252d3c45a659d3b6205))
* **device:** implement CUDA/HIP graph-capturable P2P all-gather ([#584](https://github.com/kindlingai/tessera/issues/584)) ([224f78a](https://github.com/kindlingai/tessera/commit/224f78aa6265951fc9a238fcc866bde23fbb0e79))
* **device:** make P2P all-reduce CUDA/HIP graph capturable ([#582](https://github.com/kindlingai/tessera/issues/582)) ([b691203](https://github.com/kindlingai/tessera/commit/b691203b19c85e2e36bace5098e6d8213c3f3beb))
* **device:** sum MCG trellis halves on the FMA pipe ([#555](https://github.com/kindlingai/tessera/issues/555)) ([da5bfd3](https://github.com/kindlingai/tessera/commit/da5bfd3e6e751a0904816d55222f052006c89ef2))
* **glm53-moe:** fuse plan into route and finish into fc2 ([#565](https://github.com/kindlingai/tessera/issues/565)) ([b1ac13a](https://github.com/kindlingai/tessera/commit/b1ac13a42b77dedef02e9ca827cc5038997f2897))
* **glm53-moe:** restore parallel finish and cache route scores in registers ([#580](https://github.com/kindlingai/tessera/issues/580)) ([c5e405b](https://github.com/kindlingai/tessera/commit/c5e405bf102adf99babe980d7070a0fecd1d23f6))

## [0.4.2](https://github.com/kindlingai/tessera/compare/v0.4.1...v0.4.2) (2026-11-24)


### Features

* **cli:** add tesserax --version and a teleport verb ([#529](https://github.com/kindlingai/tessera/issues/529)) ([f8446b9](https://github.com/kindlingai/tessera/commit/f8446b978260b5e4ae759c1d4e5b240d21510e0d))
* **deploy:** build the tesserax image for ROCm as well as CUDA ([#530](https://github.com/kindlingai/tessera/issues/530)) ([96e3665](https://github.com/kindlingai/tessera/commit/96e3665e568f5a8de9a9e1fda5e9b6a37ffa1f5b))
* **dflash:** add Qwen 3.8 melded spine and compressed drafter primitives ([#540](https://github.com/kindlingai/tessera/issues/540)) ([de9616c](https://github.com/kindlingai/tessera/commit/de9616c14f94a4e426ae6925d69810886bd4d518))
* **gpukit:** bind GPU threads and pinned allocations to local NUMA node ([#541](https://github.com/kindlingai/tessera/issues/541)) ([417db6f](https://github.com/kindlingai/tessera/commit/417db6fc0ac3f1b8670779aec3cd8b7402501d37))
* **lower:** add fast-path lowering diagnostics, CLI flag, and boot warning ([#523](https://github.com/kindlingai/tessera/issues/523)) ([8cb9c9a](https://github.com/kindlingai/tessera/commit/8cb9c9a598bbc95b6d2b478d8db4fe5a7bf97ed3))
* **maps:** task maps, a checker and a query command ([#520](https://github.com/kindlingai/tessera/issues/520)) ([ad98139](https://github.com/kindlingai/tessera/commit/ad98139d7ec6b4717aa81b14bb4685f3fb34f173))


### Bug Fixes

* **checkpoint:** decode exlr8 FP8_BLOCK and FP8_ROW in Release::packed ([#545](https://github.com/kindlingai/tessera/issues/545)) ([5f34e59](https://github.com/kindlingai/tessera/commit/5f34e59677b0e7ebb97953b823570e73636d89c2))
* **comm:** fast-fail and bound timeouts in TCP tests ([#537](https://github.com/kindlingai/tessera/issues/537)) ([b186ba4](https://github.com/kindlingai/tessera/commit/b186ba4d698ae6718a78042aeeec52ad0a668c9d))
* **engine:** start PLE context fresh when a slot is reused ([#532](https://github.com/kindlingai/tessera/issues/532)) ([9e33ad6](https://github.com/kindlingai/tessera/commit/9e33ad64439240962a95c34215ac50e202c0ef2d))


### Performance

* **calibrate:** skip known steps, cache source hashes, and optimize dev JIT ([#536](https://github.com/kindlingai/tessera/issues/536)) ([ee4352c](https://github.com/kindlingai/tessera/commit/ee4352cf5ed1e7982a6e6a6f3201e371b99fad29))

## [0.4.1](https://github.com/kindlingai/tessera/compare/v0.4.0...v0.4.1) (2026-11-24)


### Features

* **qwen4_exp:** serve Qwen3.8-Flash-Next EXLR8 with PLE store and CUDA MoE trellis ([#508](https://github.com/kindlingai/tessera/issues/508)) ([ce53018](https://github.com/kindlingai/tessera/commit/ce53018b45a5321371213e2352194aaced73d8a4))
