# Security

## What to know before you use it

- **Recorded cases are pickle files.** `cuda-anything record` saves the real arguments and results of your function under `.cuda-anything/`. Loading a pickle file runs code, so only verify cases you recorded yourself or got from someone you trust. The folder is ignored by git by default.
- **Recorded cases contain your data.** Whatever your function was called with is in those files. Do not publish them without looking.
- **A port is code that runs in your program.** `cuda-anything enable` switches in whatever is in `cuda_ports/`. Review a port like any other change, also when a coding agent wrote it.
- **`go --agent` runs the command you give it** in your project directory, with your permissions.

## Reporting a vulnerability

Please use GitHub's private reporting: the "Report a vulnerability" button under the Security tab of this repository. Do not open a public issue for a vulnerability.
