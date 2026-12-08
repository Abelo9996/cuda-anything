# minisom: porting a function inside a library you did not write

[MiniSom](https://github.com/JustGlowing/minisom) is a widely used self-organizing map library written in plain NumPy. Its batch training visits one sample at a time. This example moves that one method to the GPU without touching MiniSom's source: the port lives here, and `cuda_anything.activate()` swaps it in when MiniSom is imported.

It also shows the two hard parts of porting real code:

- **Tiny calls.** Most of the time is in three helpers that each run for a few microseconds, once per sample per iteration. Porting any of them would be slower than the CPU. `scan` flags them as "many tiny calls: port its caller instead".
- **Hidden state.** The method changes the object it is called on. Besides the trained weights it leaves behind the activation map of the last sample it looked at. `verify` compares the whole object after the call, so the port has to reproduce both.

## Reproduce

```sh
pip install git+https://github.com/Abelo9996/cuda-anything "cupy-cuda13x[ctk]"
pip install git+https://github.com/JustGlowing/minisom@480d354
cd examples/minisom

cuda-anything record minisom:MiniSom.train_batch_offline -- python run.py
cuda-anything verify minisom:MiniSom.train_batch_offline
cuda-anything bench minisom:MiniSom.train_batch_offline
cuda-anything enable minisom:MiniSom.train_batch_offline
cuda-anything app -- python run.py
```

## Measured

NVIDIA RTX 4060 (8 GB), Ryzen 7 5700X, Windows 11, Python 3.13, NumPy 2.5, CuPy 14.2, MiniSom at commit `480d354`. Transcript: [`docs/assets/demo-rtx4060-minisom.txt`](../../docs/assets/demo-rtx4060-minisom.txt).

| | original | port | |
|---|---|---|---|
| the method, 4 recorded calls | 9.59 s | 635 ms | 15.1x |
| the whole program, startup included | 10.13 s | 1.88 s | 5.4x |

969,328 float64 values compared across the trained weights and the object's remaining state. The largest relative error was 3.8e-12 on the first run and 6.7e-12 after the checker started shuffling the data held inside the object as well (version 0.4.1). The program prints the same quantization errors either way.

A second run on the same machine gave 15.2x and 5.4x. The result card in this folder is from that run and counts every compared value, 974,696, including the integers and settings that must match exactly.

The port covers MiniSom's default Euclidean distance and Gaussian neighborhood. For any other setting it calls the original.
