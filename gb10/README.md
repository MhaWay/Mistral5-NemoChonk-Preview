# Spark GB10 • experimental hybrid Nano
Run bash gb10/start.sh from this checkout on Linux ARM64 with NVIDIA Docker, BuildKit, Git, curl and Python 3. Requires a running restartable qwen4-35b container without --rm. The launcher downloads the pinned public checkpoint, builds the fork and runs a synthetic GPU check before stopping Qwen. Nano binds only to 127.0.0.1:8000. It uses the official checkpoint identifier. Boot failures trigger a restart attempt for the original container. No persistent watchdog. See ~/.local/state/nano-gb10/latest.log for details and the manual restore command.

This branch changes the fp8_ds_mla path for Mistral Sparse MQA only. NANO_HYBRID_KV=1 is required. K/V uses E2M1 with per-16 E4M3 scales (288 bytes per row), indexer remains FP8 (132 bytes). 11 GiB gives a theoretical ceiling of 3,124,645 tokens with nine pairs of rows. The reported pool can be smaller. No shared prefix storage with other formats. Use upstream for normal FP8.

Experimental, not GPU validated. The synthetic check covers write, gather and attention. HTTP readiness does not guarantee generation quality. No automatic benchmark or external log uploads.
