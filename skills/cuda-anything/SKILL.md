---
name: cuda-anything
description: Port slow CPU functions to the GPU and prove each port matches the original. Use when asked to speed up NumPy, SciPy or plain-Python code with a GPU, to use CuPy, Numba CUDA or CUDA kernels, or to check whether a GPU rewrite still gives the same results.
---

# cuda-anything

You write the port. `cuda-anything verify` decides whether it is right and `cuda-anything bench` decides whether it is worth it. Do not report success before both pass.

## Loop

1. `cuda-anything doctor`. If there is no GPU, you can still scan, record and write the port, but say clearly that verify and bench have not run.
2. `cuda-anything scan -- <command>`. Pick the top function. Skip any marked "many tiny calls" and port its caller instead: a GPU call that moves a few bytes is slower than the CPU. If scan says most of the time is inside an installed package, use the target it marks with an arrow: you port that function from the project, without editing the package.
3. `cuda-anything record <target> -- <command>`. Use a run with realistic input sizes. The cutoff that `bench` finds is only as good as the sizes recorded.
4. `cuda-anything port <target>`, then read the generated `cuda_ports/<name>.TASK.md`.
5. Write the port. Run `cuda-anything verify <target>` after every change.
6. `cuda-anything bench <target>`, then `cuda-anything enable <target>`.

If you are being driven by `cuda-anything go`, you only write the port file you were given. The tool runs every other step and sends your port back with the mismatch if it is rejected.

## Rules

- Same name and parameters as the original. Host data in, host data out: convert at the start, convert back at the end.
- Keep the dtype. Never drop float64 to float32 to go faster.
- If the original writes into an argument, write the same result into that argument.
- Fix the port, not the tolerance. Loosen `--rtol` only when the difference is rounding from a different order of operations, and say so with the number.
- Never read answers out of `.cuda-anything/`. Verification also runs inputs you have not seen.
- Do not edit the original function to make the port easier. If the original has a bug, report it separately.
- Remove the Python loop, do not move it. A loop of small GPU calls is usually slower than the CPU. Express the work as whole-array operations or one kernel.
- Watch memory. A vectorized all-pairs computation needs memory proportional to n squared. If that will not fit on the device for the recorded sizes, work in chunks.
- If no size cutoff saves the required 10% of total recorded time, report that result and stop. That is a valid result.

## Reading a failure

`verify` prints the case, the value and the size of the error. A relative error near 1e-7 on float32 or 1e-15 on float64 is rounding. Anything much larger is a real difference: check operation order in reductions, integer overflow, dtype promotion, and handling of NaN, zero and empty inputs.

## Check the library documentation

GPU library behavior changes between versions. Before relying on a function's exact semantics (dtype promotion, default dtypes, in-place behavior, synchronization), read the current CuPy or Numba documentation for the installed version shown by `cuda-anything doctor`.
