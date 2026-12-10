"""A result card for a pull request or a README, built from cuda-anything.lock."""

from __future__ import annotations

import html

FONT = "ui-monospace, SFMono-Regular, 'SF Mono', Menlo, Consolas, 'Liberation Mono', monospace"


def secs(seconds: float) -> str:
    if seconds >= 1:
        return f"{seconds:.2f} s"
    if seconds >= 1e-3:
        return f"{seconds * 1e3:.0f} ms"
    return f"{seconds * 1e6:.0f} us"


def output_note(app: dict) -> str:
    if app.get("same_output") is True:
        return ", same output"
    if app.get("same_output") is False:
        return ", output differed between runs"
    return ""


def card(lock: dict) -> str:
    ports = lock.get("ports", {})
    app = lock.get("app") or {}
    width, pad, row = 760, 32, 84
    height = 96 + row * len(ports) + (70 if app else 0) + 28
    device = next((entry.get("device") for entry in ports.values() if entry.get("device")), None) or "unknown device"
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-label="cuda-anything results on {html.escape(device)}" aria-describedby="result-summary">',
        '<defs><linearGradient id="bg" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#07110d"/><stop offset="1" stop-color="#0c2a22"/></linearGradient>'
        '<linearGradient id="ink" x1="0" y1="0" x2="1" y2="0"><stop offset="0" stop-color="#a3e635"/><stop offset="1" stop-color="#2dd4bf"/></linearGradient></defs>',
        f'<rect width="{width}" height="{height}" rx="14" fill="url(#bg)"/>',
        f'<g font-family="{FONT}">',
        f'<text x="{pad}" y="44" font-size="20" font-weight="700"><tspan fill="url(#ink)">cuda</tspan><tspan fill="#e8f3ee">-anything</tspan></text>',
        f'<text x="{width - pad}" y="44" font-size="13" fill="#7c968b" text-anchor="end">{html.escape(device)}</text>',
        f'<line x1="{pad}" y1="62" x2="{width - pad}" y2="62" stroke="#ffffff" stroke-opacity="0.12"/>',
    ]
    summary = []
    y = 96
    for entry in ports.values():
        name = entry["spec"].split(":", 1)[-1]
        speedup = entry.get("speedup") or 0
        values = entry.get("values_compared")
        detail = []
        if entry.get("original_seconds") and entry.get("port_seconds"):
            detail.append(f"{secs(entry['original_seconds'])} to {secs(entry['port_seconds'])}")
        if values:
            detail.append(f"{values:,} values match")
        if entry.get("max_rel_error") is not None:
            detail.append(f"largest error {entry['max_rel_error']:.1e}")
        summary.append(f"{name}: {speedup:.1f}x speedup" + (", " + ", ".join(detail) if detail else "") + ".")
        out.append(f'<text x="{pad}" y="{y}" font-size="17" font-weight="600" fill="#e8f3ee">{html.escape(name)}</text>')
        out.append(f'<text x="{pad}" y="{y + 26}" font-size="13" fill="#9db5aa">{html.escape(", ".join(detail))}</text>')
        out.append(f'<text x="{width - pad}" y="{y + 12}" font-size="34" font-weight="700" fill="url(#ink)" text-anchor="end">{speedup:.1f}x</text>')
        y += row
    if app:
        summary.append(
            f"Whole program including startup: {secs(app['original_seconds'])} to {secs(app['ported_seconds'])}, "
            f"{app['speedup']:.1f}x speedup{output_note(app)}."
        )
        out.append(f'<line x1="{pad}" y1="{y - 22}" x2="{width - pad}" y2="{y - 22}" stroke="#ffffff" stroke-opacity="0.12"/>')
        out.append(f'<text x="{pad}" y="{y + 8}" font-size="15" font-weight="600" fill="#e8f3ee">whole program, startup included</text>')
        out.append(f'<text x="{pad}" y="{y + 32}" font-size="13" fill="#9db5aa">{secs(app["original_seconds"])} to {secs(app["ported_seconds"])}{output_note(app)}</text>')
        out.append(f'<text x="{width - pad}" y="{y + 22}" font-size="28" font-weight="700" fill="#e8f3ee" text-anchor="end">{app["speedup"]:.1f}x</text>')
    out.insert(1, f'<desc id="result-summary">{html.escape(" ".join(summary))}</desc>')
    out.append("</g></svg>")
    return "\n".join(out) + "\n"


def markdown(lock: dict) -> str:
    lines = ["| function | before | after | speedup | checked |", "|---|---|---|---|---|"]
    for entry in lock.get("ports", {}).values():
        before = secs(entry["original_seconds"]) if entry.get("original_seconds") else ""
        after = secs(entry["port_seconds"]) if entry.get("port_seconds") else ""
        checked = f"{entry['values_compared']:,} values match" if entry.get("values_compared") else f"{entry.get('cases', '')} recorded calls"
        lines.append(f"| `{entry['spec']}` | {before} | {after} | {entry.get('speedup', 0):.1f}x | {checked} |")
    app = lock.get("app")
    if app:
        lines += ["", f"Whole program, startup included: {secs(app['original_seconds'])} to {secs(app['ported_seconds'])} ({app['speedup']:.1f}x){output_note(app)}."]
    device = next((entry.get("device") for entry in lock.get("ports", {}).values() if entry.get("device")), None)
    if device:
        lines += ["", f"Measured on {device} with [cuda-anything](https://github.com/Abelo9996/cuda-anything)."]
    return "\n".join(lines) + "\n"
