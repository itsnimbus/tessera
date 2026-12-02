# Release Testing

Before we qualify a release, we need to test a few key flagship models using the
EXLR8 weights:

 - GLM 5.3 on TP=4 DGX Spark
 - Qwen Flash Next on AMD Strix Halo
 - Qwen 27B on Metal

For flagship models, run a short opencode session to generate a Rust or Python
leetcode-style answer.

In addition, we need to test:

 - The built-in Gemma on NVIDIA, AMD and Metal for various tasks
 - The built-in Flux Klein for "people sitting around a campfire"

## Prereleases

The latest tag is only moved once we promote a build. You will find all
releases, including pre-releases, here:

https://github.com/kindlingai/tessera/releases/

