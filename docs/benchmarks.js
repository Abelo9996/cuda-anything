// Read the timings from the transcripts shipped with the examples.
const runs = {
  mds: {
    title: "scikit-learn MDS",
    example: "sklearn-mds",
    file: "demo-rtx4060-sklearn-mds.txt",
  },
  minisom: {
    title: "MiniSom",
    example: "minisom",
    file: "demo-rtx4060-minisom.txt",
  },
  nbody: { title: "N-body gravity", example: "nbody", file: "demo.txt" },
  "rbf-cuda": {
    title: "RBF kernel",
    example: "rbf",
    file: "demo-rtx4060-rbf.txt",
  },
  "rbf-m4": { title: "RBF kernel", example: "rbf", file: "demo-apple-m4.txt" },
};

function readTranscript(text) {
  const times = text.match(
    /^all \d+ benched case\(s\): original ([\d.]+ (?:us|ms|s)), port ([\d.]+ (?:us|ms|s)), ([\d.]+)x/m,
  );
  const off = text.match(/^ports off\s+([\d.]+ (?:us|ms|s))(?:\s+([\d.]+ (?:us|ms|s)))?/m);
  const on = text.match(/^ports on\s+([\d.]+ (?:us|ms|s))(?:\s+([\d.]+ (?:us|ms|s)))?/m);
  const repeats = text.match(/^(\d+) run\(s\) each, alternating\. Run-to-run spread: up to ([\d.]+)x\./m);
  const speed = text.match(/^The whole program is ([\d.]+)x (faster|slower) with ports on\./im);
  const output = text.match(/^Program output: (identical|differs between runs)\b/m);
  const error = text.match(/([\d.e+-]+) relative, over (\d+) values/);
  const replay = text.match(/^replayed (\d+\/\d+) recorded call\(s\), (\d+\/\d+) fresh input\(s\)$/m);
  const inputNote = text.match(/^Note: (the original rejects shuffled inputs here, .+)$/m);
  const device = text.match(/^on (.+)$/m);
  const firstCall = text.match(/^first port call: ([\d.]+ (?:us|ms|s)) \(includes one-time setup\)/m);
  const cases = Array.from(
    text.matchAll(
      /^(\d{4,})\s+([\d.]+ (?:B|kB|MB|GB))\s+([\d.]+ (?:us|ms|s))\s+([\d.]+ (?:us|ms|s))\s+([\d.]+)x\s*$/gm,
    ),
    ([, id, size, cpu, gpu, ratio]) => ({
      id,
      size,
      cpu,
      gpu,
      ratio: Number(ratio),
    }),
  );
  const cutoff = text.match(
    /^Best dispatch policy: use the port (?:for all recorded inputs|from [\d.]+ (?:B|kB|MB|GB) of input upward)\. Speedup across the recorded calls: [\d.]+x$/m,
  ) ?? text.match(
    /^The port wins (?:at every recorded input size|from [\d.]+ (?:B|kB|MB|GB) of input upward)\.(?: With that cutoff: [\d.]+x)?/m,
  );
  if (!times || !off || !on || !speed || !error || !device)
    throw new Error("Missing benchmark result");
  const functionRatio = Number(times[3]);
  const functionLabel = functionRatio < 1
    ? `${times[3]}× CPU-to-GPU · CPU faster`
    : functionRatio === 1 ? "1× · Same recorded time" : `${times[3]}× faster`;
  return {
    device: device[1],
    panels: [
      ["Ported function", times[1], times[2], functionLabel],
      ["Whole program", off[1], on[1], speed[1] + "× " + speed[2].toLowerCase()],
    ],
    output: output?.[1],
    replay: replay && { recorded: replay[1], fresh: replay[2], note: inputNote?.[1] },
    values: Number(error[2]),
    error: error[1],
    repetitions: repeats && off[2] && on[2]
      ? { count: repeats[1], spread: repeats[2], slowestOff: off[2], slowestOn: on[2] }
      : null,
    firstCall: firstCall?.[1],
    cases,
    cutoff: cutoff?.[0],
  };
}

function seconds(label) {
  const [value, unit] = label.split(" ");
  return Number(value) * { s: 1, ms: 1e-3, us: 1e-6 }[unit];
}

function element(tag, content, className) {
  const node = document.createElement(tag);
  if (content) node.textContent = content;
  if (className) node.className = className;
  return node;
}

function chart([title, original, port, ratio], labels) {
  const panel = element("section", "", "panel");
  const heading = element("div", "", "heading");
  heading.append(element("h3", title), element("strong", ratio));
  panel.append(heading);
  const scale = Math.max(seconds(original), seconds(port));
  for (const [name, label, style] of [
    [labels[0], original, "cpu"],
    [labels[1], port, "gpu"],
  ]) {
    const row = element("div", "", "timing");
    const track = element("div", "", "track");
    const bar = element("div", "", style);
    bar.style.width = (100 * seconds(label)) / scale + "%";
    track.append(bar);
    row.append(element("span", name), track, element("b", label));
    panel.append(row);
  }
  return panel;
}

function inputSizes(result) {
  const section = element("section", "", "sizes");
  section.append(element("h3", "Function speedup by input size"));
  if (!result.cases.length) {
    section.append(
      element("p", "See the transcript for individual case timings."),
    );
    return section;
  }
  if (result.cutoff) section.append(element("p", result.cutoff));
  const sizes = new Map();
  for (const { size, ratio } of result.cases) {
    const values = sizes.get(size) ?? [];
    values.push(ratio);
    sizes.set(size, values);
  }
  section.append(
    element(
      "p",
      "Each dot is a case printed in the transcript. The scale doubles at equal intervals. Below 1× the CPU was faster.",
      "scale-note",
    ),
  );
  const limit = Math.max(
    6,
    ...result.cases.map(({ ratio }) =>
      Math.ceil(Math.abs(Math.log2(ratio || 1))),
    ),
  );
  for (const [size, values] of sizes) {
    const row = element("div", "", "size-row");
    const plot = element("div", "", "size-plot");
    plot.setAttribute("aria-hidden", "true");
    for (const value of values) {
      const point = element("i", "", value < 1 ? "cpu-win" : "gpu-win");
      point.style.left =
        (value > 0 ? 50 + (50 * Math.log2(value)) / limit : 0) + "%";
      plot.append(point);
    }
    const low = Math.min(...values),
      high = Math.max(...values);
    const range =
      low === high ? high.toFixed(2) : low.toFixed(2) + "–" + high.toFixed(2);
    row.append(element("span", size), plot, element("span", range + "×"));
    section.append(row);
  }
  const axis = element("div", "", "size-axis");
  axis.setAttribute("aria-hidden", "true");
  const ticks = element("span");
  ticks.append(
    element("span", "1/" + 2 ** limit + "×"),
    element("span", "1×"),
    element("span", 2 ** limit + "×"),
  );
  axis.append(ticks);
  section.append(axis);

  const detail = element("details");
  detail.append(
    element("summary", "Case timings (" + result.cases.length + " shown)"),
  );
  const table = element("table");
  const header = table.createTHead().insertRow();
  for (const label of ["Case", "Input", "CPU", "GPU", "Speedup"]) {
    const th = element("th", label);
    th.scope = "col";
    header.append(th);
  }
  const body = table.createTBody();
  for (const sample of result.cases) {
    const row = body.insertRow();
    const caseHeader = element("th", sample.id);
    caseHeader.scope = "row";
    row.append(caseHeader);
    for (const cell of [
      sample.size,
      sample.cpu,
      sample.gpu,
      sample.ratio.toFixed(2) + "×",
    ]) {
      row.insertCell().textContent = cell;
    }
  }
  const scroll = element("div", "", "case-timings-scroll");
  scroll.tabIndex = 0;
  scroll.setAttribute("role", "region");
  scroll.setAttribute("aria-label", "Case timings table");
  scroll.append(table);
  detail.append(scroll);
  section.append(detail);
  return section;
}

let selection = 0;
async function show() {
  const key = location.hash.slice(1);
  const compareRbf = key === "rbf-comparison";
  const id = compareRbf ? "rbf-cuda" : Object.hasOwn(runs, key) ? key : "mds";
  const run = runs[id];
  const current = ++selection;
  const comparison = document.getElementById("rbf-comparison");
  comparison.hidden = run.example !== "rbf";
  if (compareRbf) comparison.open = true;
  document.querySelectorAll("#runs a").forEach((link) => {
    if (link.hash === "#" + id) link.setAttribute("aria-current", "true");
    else link.removeAttribute("aria-current");
  });
  const raw = document.getElementById("raw");
  const path = "assets/" + run.file;
  raw.href = path;
  document.getElementById("example").href =
    "https://github.com/Abelo9996/cuda-anything/tree/main/examples/" +
    run.example;
  document.getElementById("name").textContent = run.title;
  const panels = document.getElementById("panels");
  const validation = document.getElementById("validation");
  const device = document.getElementById("device");
  const status = document.getElementById("status");
  panels.replaceChildren();
  const sizes = document.getElementById("input-sizes");
  sizes.replaceChildren();
  device.textContent = "";
  validation.textContent = "";
  status.removeAttribute("data-ready");
  status.textContent = "Loading the recorded timings…";
  try {
    const response = await fetch(path);
    if (!response.ok) throw new Error("Transcript unavailable");
    const result = readTranscript(await response.text());
    if (current !== selection) return;
    device.textContent = result.device;
    const fn = chart(result.panels[0], ["Original", "Port"]);
    const app = chart(result.panels[1], ["Ports off", "Ports on"]);
    if (result.firstCall) {
      fn.append(element("p", "First port call including setup: " + result.firstCall));
    }
    if (result.repetitions) {
      const { count, spread, slowestOff, slowestOn } = result.repetitions;
      app.append(element("p",
        `Bars show the fastest of ${count} alternating runs per configuration. ` +
        `Slowest runs took ${slowestOff} with ports off and ${slowestOn} with ports on. ` +
        `The largest run-to-run spread was ${spread}×.`,
      ));
    }
    if (result.output) app.append(element("p", "Program output: " + result.output + "."));
    panels.replaceChildren(fn, app);
    sizes.replaceChildren(inputSizes(result));
    validation.textContent =
      result.values.toLocaleString("en-US") +
      " values compared · largest relative error " +
      result.error;
    if (result.replay) {
      const { recorded, fresh, note } = result.replay;
      validation.append(element("p", `Replayed ${recorded} recorded calls and ${fresh} fresh inputs.`));
      if (note) validation.append(element("p", note));
    }
    status.setAttribute("data-ready", "");
    status.textContent = `Showing recorded timings for ${run.title}.`;
  } catch {
    if (current !== selection) return;
    status.textContent = "Could not display the recorded timings. ";
    const transcriptLink = element("a", "Open the transcript for this run.");
    transcriptLink.href = path;
    status.append(transcriptLink);
  } finally {
    if (current === selection && compareRbf && comparison.open) {
      comparison.scrollIntoView({ block: "start" });
    }
  }
}

window.addEventListener("hashchange", show);
show();
