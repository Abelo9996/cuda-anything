# Contributing

Bug reports and pull requests are welcome. Results from more GPUs are especially welcome: see "Add a measured example" below.

```sh
uv venv --python 3.13
uv pip install -e ".[dev]"
uv run --no-sync python -m pytest
```

The tests need no GPU. They use plain NumPy functions as stand-in ports and set `CUDA_ANYTHING_FORCE_DEVICE=1`.

Rules that keep the tool honest:

- **No silent pass.** A value that cannot be compared is a failure with a message.
- **Benchmarks include transfers.** Timing only the part that runs on the device is not allowed anywhere in this repo.
- **Numbers in the README are measured**, with the device named. Regenerate the terminal image from a real transcript:

```sh
python scripts/render_gif.py docs/assets/demo.txt docs/assets/demo.gif --title "examples/nbody on an NVIDIA RTX 4060"   # needs Pillow
```

## Add a measured example

1. Add a small program under `examples/<name>/` with a slow, deterministic function.
2. Run the loop from the README on your GPU and commit the port, the lock file and the transcript.
3. Put the device, driver and library versions next to the numbers.
