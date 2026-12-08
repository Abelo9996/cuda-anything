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
    /^all \d+ benched case\(s\): original ([\d.]+ (?:ms|s)), port ([\d.]+ (?:ms|s)), ([\d.]+)x/m,
  );
  const off = text.match(/^ports off\s+([\d.]+ (?:ms|s))/m);
  const on = text.match(/^ports on\s+([\d.]+ (?:ms|s))/m);
  const speed = text.match(/The whole program is ([\d.]+)x faster/);
  const error = text.match(/([\d.e+-]+) relative, over (\d+) values/);
  const device = text.match(/^on (.+)$/m);
  if (!times || !off || !on || !speed || !error || !device)
    throw new Error("Missing benchmark result");
  return {
    device: device[1],
    panels: [
      ["Ported function", times[1], times[2], times[3]],
      ["Whole program", off[1], on[1], speed[1]],
    ],
    values: Number(error[2]),
    error: error[1],
  };
}

function seconds(label) {
  const [value, unit] = label.split(" ");
  return Number(value) / (unit === "ms" ? 1000 : 1);
}

function element(tag, content, className) {
  const node = document.createElement(tag);
  if (content) node.textContent = content;
  if (className) node.className = className;
  return node;
}

function chart([title, original, port, ratio]) {
  const panel = element("section", "", "panel");
  const heading = element("div", "", "heading");
  heading.append(element("h3", title), element("strong", ratio + "× faster"));
  panel.append(heading);
  const scale = Math.max(seconds(original), seconds(port));
  for (const [name, label, style] of [
    ["CPU", original, "cpu"],
    ["GPU", port, "gpu"],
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

let selection = 0;
async function show() {
  const key = location.hash.slice(1);
  const id = Object.hasOwn(runs, key) ? key : "mds";
  const run = runs[id];
  const current = ++selection;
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
  device.textContent = "";
  validation.textContent = "";
  status.textContent = "Loading the recorded timings…";
  try {
    const response = await fetch(path);
    if (!response.ok) throw new Error("Transcript unavailable");
    const result = readTranscript(await response.text());
    if (current !== selection) return;
    device.textContent = result.device;
    panels.replaceChildren(...result.panels.map(chart));
    validation.textContent =
      result.values.toLocaleString("en-US") +
      " values compared · largest relative error " +
      result.error;
    status.textContent = "";
  } catch {
    if (current === selection)
      status.textContent =
        "Could not display these timings. Open the transcript below for the recorded run.";
  }
}

window.addEventListener("hashchange", show);
show();
