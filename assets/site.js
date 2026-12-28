const $ = (s) => document.querySelector(s);
const gh = "https://github.com/cheesejaguar/aerospace-mcp";
const icon = (id) =>
  `<svg class="icon" aria-hidden="true"><use href="assets/icons.svg#${id}"/></svg>`;
const escape = (s) =>
  String(s)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;");
const domains = {
  all: ["All tools", "layout-grid"],
  core: ["Flight planning", "plane", "#5de2c5"],
  orbits: ["Orbital mechanics", "orbit", "#56d9ff"],
  rockets: ["Rockets", "rocket", "#ffa969"],
  aerodynamics: ["Aerodynamics", "wind", "#bb9afa"],
  atmosphere: ["Atmosphere", "cloud", "#70afff"],
  frames: ["Coordinate frames", "axis-3d", "#f3cb71"],
  performance: ["Aircraft performance", "gauge", "#8ad9ac"],
  propellers: ["Propellers", "fan", "#92b3ff"],
  optimization: ["Optimization", "route", "#f8a4c3"],
  gnc: ["Guidance & control", "crosshair", "#6adddd"],
  agents: ["AI agents", "bot", "#c8a5fb"],
};
const featured = [
  "hohmann_transfer",
  "plan_flight",
  "rocket_3dof_trajectory",
  "get_atmosphere_profile",
  "propagate_orbit_j2",
  "wing_vlm_analysis",
  "calculate_distance",
  "convert_units",
];
const main = $("main");
let tools = [],
  discovery = [],
  domain = "all",
  query = "",
  grid = false;
function code(title, str) {
  return `<div class="codeblock"><div class="codehead">${title}<button data-copy>${icon("copy")}Copy</button></div><pre>${escape(str)}</pre></div>`;
}
main.addEventListener("click", async (e) => {
  const btn = e.target.closest("[data-copy]");
  if (!btn) return;
  const pre = btn.parentElement.nextElementSibling;
  try {
    await navigator.clipboard.writeText(pre.textContent);
    btn.innerHTML = icon("check") + "Copied";
  } catch {
    const range = document.createRange();
    range.selectNodeContents(pre);
    getSelection().removeAllRanges();
    getSelection().addRange(range);
    btn.textContent = "Selected · copy manually";
  }
  setTimeout(() => (btn.innerHTML = icon("copy") + "Copy"), 2000);
});
function cli(t) {
  return (
    "uvx --from aerospace-mcp aerospace-mcp-cli run " +
    t.name +
    Object.entries(t.example)
      .map(([key, value]) => {
        const raw = typeof value === "string" ? value : JSON.stringify(value);
        return (
          " --" +
          key +
          " " +
          (/^[\w.-]+$/.test(raw)
            ? raw
            : "'" + raw.replaceAll("'", "'\\''") + "'")
        );
      })
      .join("")
  );
}
function type(p) {
  return p.anyOf
    ? p.anyOf.map(type).join(" | ")
    : p.enum
      ? p.enum.join(" / ")
      : p.type === "array"
        ? type(p.items || {}) + "[]"
        : p.type || "any";
}
function detail(t) {
  const { properties, required = [] } = t.inputSchema;
  return `<h2>Parameters</h2>${
    Object.entries(properties)
      .map(
        ([name, p]) =>
          `<div class="param"><code>${name}</code><small>${escape(type(p))} · ${required.includes(name) ? "required" : "optional"}${p.default != null ? " · default " + escape(JSON.stringify(p.default)) : ""}</small><p>${escape(p.description)}</p></div>`,
      )
      .join("") || "<p>No parameters required.</p>"
  }
 ${t.domain === "agents" ? "<p>Requires the llm extra, LLM_TOOLS_ENABLED=true and an API key. Inputs go to the configured provider.</p>" : ""}
 ${code("MCP · tools/call params", JSON.stringify({ name: t.name, arguments: t.example }, null, 2))}
 ${code("Command line · Bash", cli(t))}
 <a href="#setup">Setup instructions ↗</a>`;
}
function row(t) {
  const [label, symbol, color] = domains[t.domain];
  return `<details style="--accent:${color}" id="${t.name}"><summary><span class="badge">${icon(symbol)}</span><div class="copytext"><div class="name">${t.name}</div><p class="description">${escape(t.description)}.</p></div><span class="tag">${label}</span>${icon("chevron-down")}</summary><div class="body"></div></details>`;
}
function results() {
  const terms = query.trim().toLowerCase().split(/\s+/);
  const filtered = tools.filter(
    (t) =>
      (domain === "all" || domain === t.domain) &&
      terms.every((word) => t.index.includes(word)),
  );
  $("#results").innerHTML =
    filtered.map(row).join("") ||
    '<div class="empty">No matching tools.<br><button id="reset">Clear filters</button></div>';
  $("#count").textContent = filtered.length + " tools";
  if ($("#reset"))
    $("#reset").onclick = () => {
      domain = "all";
      query = "";
      explore();
    };
  document.querySelectorAll("details").forEach(
    (el) =>
      (el.ontoggle = () => {
        if (el.open && !el.lastElementChild.hasChildNodes())
          el.lastElementChild.innerHTML = detail(
            tools.find((t) => t.name === el.id),
          );
      }),
  );
}
function setDomain(id) {
  domain = id;
  $("select").value = id;
  document
    .querySelectorAll(".domain")
    .forEach((b) => b.setAttribute("aria-pressed", b.dataset.id === id));
  results();
}
function explore() {
  main.className = "wrap explore";
  const groups = Object.entries(domains).map(([id, [label, symbol]]) => ({
    id,
    label,
    symbol,
    count: tools.filter((t) => id === "all" || t.domain === id).length,
  }));
  main.innerHTML = `<aside><h2>Domains</h2>${groups.map((g) => `<button class="domain" data-id="${g.id}">${icon(g.symbol)}${g.label}<small>${g.count}</small></button>`).join("")}</aside>
 <section><select aria-label="Domain">${groups.map((g) => `<option value="${g.id}">${g.label} (${g.count})</option>`).join("")}</select>
 <div class="filters"><label class="search">${icon("search")}<input type="search" aria-label="Search tools" placeholder="Search tools by name, parameter, or keyword…"><kbd>/</kbd></label>
 <div class="toggle">${["list", "layout-grid"].map((id, i) => `<button aria-label="${i ? "Grid" : "List"} view" aria-pressed="${grid === Boolean(i)}">${icon(id)}</button>`).join("")}</div></div>
 <span class="sr" id="count" role="status"></span><div id="results" class="${grid ? "grid" : ""}"></div></section>`;
  if (matchMedia("(max-width:640px)").matches)
    $("input").placeholder = "Search tools…";
  $("input").value = query;
  $("input").oninput = (e) => {
    query = e.target.value;
    results();
  };
  $("select").onchange = (e) => setDomain(e.target.value);
  document
    .querySelectorAll(".domain")
    .forEach((b) => (b.onclick = () => setDomain(b.dataset.id)));
  document.querySelectorAll(".toggle button").forEach(
    (b, i) =>
      (b.onclick = () => {
        grid = Boolean(i);
        $("#results").classList.toggle("grid", grid);
        document
          .querySelectorAll(".toggle button")
          .forEach((el) => el.setAttribute("aria-pressed", el === b));
      }),
  );
  setDomain(domain);
}
document.addEventListener("keydown", (e) => {
  if (
    e.key === "/" &&
    !e.ctrlKey &&
    !e.metaKey &&
    $("input") &&
    e.target !== $("input")
  ) {
    e.preventDefault();
    $("input").focus();
  }
});
function setup() {
  main.innerHTML = `<div class="doc"><h2>01 / Environment</h2><p>Install <a href="https://docs.astral.sh/uv/getting-started/installation/">uv ↗</a> and run the command below to download the package and list available tools. The first launch can take a few minutes.</p>${code("Terminal", "uvx --from aerospace-mcp aerospace-mcp-cli list")}</div>
 <div class="doc"><h2>02 / Connect a client</h2><p>Merge this entry into your MCP client configuration and restart the client. If it cannot find uvx, use its absolute path.</p>${code("MCP configuration", JSON.stringify({ mcpServers: { aerospace: { command: "uvx", args: ["aerospace-mcp"] } } }, null, 2))}
 <p>For Claude Code, register the same stdio server from the terminal.</p>${code("Claude Code", "claude mcp add aerospace -- uvx aerospace-mcp")}</div>
 <div class="doc"><h2>03 / Verify a calculation</h2><p>Use Earth-centered radii in meters. This example should return a total delta-v near 3,854 m/s.</p>${code("Command line", cli(tools[0]))}<a href="${gh}#readme">Full documentation ↗</a></div>`;
}
function skills() {
  const labels = {
    "aerospace-tools": "Tool discovery and command reference",
    "orbital-mechanics": "Transfers, propagation and rendezvous",
    "flight-planning": "Airport lookup, routing and distance",
    "aircraft-performance": "Airspeed, loading, runway and fuel estimates",
    aerodynamics: "Wing analysis, airfoil polars and stability",
    atmosphere: "Atmospheric properties and wind profiles",
    rockets: "Trajectory simulation and sizing",
  };
  main.innerHTML = `<div class="doc"><h2>Install agent skills</h2><p>Requires Node.js and <a href="https://docs.astral.sh/uv/">uv</a>. Choose your agent and skills in the installer.</p>${code("Terminal", "npx skills add cheesejaguar/aerospace-mcp")}</div>
 ${Object.entries(labels)
   .map(
     ([id, label]) =>
       `<a class="skill" href="${gh}/blob/main/skills/${id}/SKILL.md">${icon("book-open")}<b>${id}</b><span>${label}</span>${icon("arrow-up-right")}</a>`,
   )
   .join("")}
 <div class="doc" style="margin-top:24px"><h2>Deferred discovery</h2><p>Keep these two discovery tools available. Load only the matching domain schemas before a calculation.</p>${discovery.map((t) => code(t.name, JSON.stringify({ name: t.name, arguments: t.example }, null, 2))).join("")}<a href="assets/catalog.json">Download schemas and examples ↗</a></div>`;
}
function render() {
  const page = ["setup", "skills"].includes(location.hash.slice(1))
    ? location.hash.slice(1)
    : "explorer";
  document
    .querySelectorAll("nav a")
    .forEach((a) =>
      a.hash === "#" + page
        ? a.setAttribute("aria-current", "page")
        : a.removeAttribute("aria-current"),
    );
  const [title, subtitle, show] = {
    explorer: [
      "Tool explorer",
      "Aerospace computations for AI agents via the Model Context Protocol.",
      explore,
    ],
    setup: [
      "Setup",
      "Connect an MCP client or run computations from the command line.",
      setup,
    ],
    skills: [
      "Agent skills",
      "Installation and domain guides for aerospace computations.",
      skills,
    ],
  }[page];
  $("h1").textContent = title;
  $("#subtitle").textContent = subtitle;
  document.title = title + " · AeroAstro";
  main.className = "wrap";
  show();
  window.scrollTo(0, 0);
}
try {
  const catalog = await (await fetch("assets/catalog.json")).json();
  tools = catalog.tools;
  discovery = catalog.discovery;
  const rank = (t) =>
    featured.includes(t.name) ? featured.indexOf(t.name) : 100;
  tools.sort((a, b) => rank(a) - rank(b));
  for (const t of tools)
    t.index = [
      t.name,
      t.domain,
      domains[t.domain][0],
      t.description,
      ...t.keywords,
      ...Object.entries(t.inputSchema.properties).map(
        ([name, p]) => name + " " + p.description,
      ),
    ]
      .join(" ")
      .toLowerCase();
  $("#version").textContent = "v" + catalog.version;
  $("#stats").innerHTML =
    `<span>${icon("wrench")}${tools.length} tools</span><span>${icon("layers")}${new Set(tools.map((t) => t.domain)).size} domains</span><span>${icon("scale")}<a href="${gh}/blob/main/LICENSE">MIT license</a></span>`;
  render();
  window.addEventListener("hashchange", render);
} catch (err) {
  main.innerHTML =
    '<p>Unable to load the catalog. <a href="./">Retry</a> or <a href="' +
    gh +
    '">view the repository</a>.</p>';
  console.error(err);
}
