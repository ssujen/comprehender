/* Comprehender Story Studio — Vanilla JS Client */

const state = {
  currentSlug: null,
  brief: createEmptyBrief(),
  bible: null,
  outline: null,
  storyState: null,
  scenes: {},
  behaviors: {},
  activeSceneId: null,
  lastCritic: null,
  worlds: [],
  searchHits: [],
  activeRunId: null,
  activeRun: null,
  agentEventSource: null,
  agentLastSeq: 0,
};

function createEmptyBrief() {
  return {
    slug: "",
    title: "",
    format: "short_story",
    remix_mode: "harmonized_adaptation",
    language: "auto",
    tone: "dramatic and immersive",
    pov: "third_limited",
    target_chapters: 3,
    scenes_per_chapter: 2,
    words_per_scene: 900,
    primary_world_id: null,
    primary_world_name: "",
    secondary_world_ids: [],
    characters: [],
    events: [],
    location_ids: [],
    organization_ids: [],
    storyline: "",
    constraints: [],
  };
}

const $ = (id) => document.getElementById(id);

function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function toast(msg, ms = 3200) {
  const el = $("toast");
  el.textContent = msg;
  el.classList.remove("hidden");
  clearTimeout(toast._t);
  toast._t = setTimeout(() => el.classList.add("hidden"), ms);
}

async function api(path, opts = {}) {
  const res = await fetch(path, {
    headers: { "Content-Type": "application/json", ...(opts.headers || {}) },
    ...opts,
  });
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const data = await res.json();
      detail = data.detail || JSON.stringify(data);
    } catch (_) {}
    throw new Error(detail);
  }
  return res.json();
}

async function streamSSE(url, bodyObj, handlers) {
  const res = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(bodyObj || {}),
  });
  if (!res.ok) {
    throw new Error(await res.text());
  }
  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let currentEvent = "message";

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const parts = buffer.split("\n\n");
    buffer = parts.pop() || "";
    for (const part of parts) {
      let evName = currentEvent;
      let dataLine = "";
      for (const line of part.split("\n")) {
        if (line.startsWith("event:")) evName = line.slice(6).trim();
        else if (line.startsWith("data:")) dataLine += line.slice(5).trim();
      }
      if (!dataLine) continue;
      let parsed = dataLine;
      try { parsed = JSON.parse(dataLine); } catch (_) {}
      if (handlers[evName]) handlers[evName](parsed);
    }
  }
}

// ---------------- Tabs ----------------
function switchTab(tabName) {
  document.querySelectorAll(".tab").forEach((b) =>
    b.classList.toggle("active", b.dataset.tab === tabName)
  );
  document.querySelectorAll(".tab-panel").forEach((p) =>
    p.classList.toggle("active", p.id === `tab-${tabName}`)
  );
  if (tabName === "agent") {
    refreshAgentRuns();
  }
}

document.querySelectorAll(".tab").forEach((btn) => {
  btn.addEventListener("click", () => switchTab(btn.dataset.tab));
});

// ---------------- Boot & DB Loading ----------------
async function loadHealthAndMeta() {
  try {
    const h = await api("/api/health");
    const dbOk = h.falkordb.ok ? "FalkorDB OK" : "FalkorDB OFF";
    const llmOk = h.story_llm.ok ? `Story LLM: ${h.story_llm.model}` : `LLM ERR (${h.story_llm.model})`;
    const s = h.stats || {};
    $("healthBanner").textContent =
      `${dbOk} | ${llmOk} | Worlds: ${s.World || 0}, Characters: ${s.Character || 0}, Events: ${s.Event || 0}, Embeddings: ${h.embeddings_cached || 0}`;
  } catch (err) {
    $("healthBanner").textContent = `Health check error: ${err.message}`;
  }

  try {
    const wData = await api("/api/worlds");
    state.worlds = wData.worlds || [];
    const sel = $("filterWorld");
    sel.innerHTML = `<option value="">All Worlds</option>` +
      state.worlds.map((w) => `<option value="${escapeHtml(w.id)}">${escapeHtml(w.name)} (${escapeHtml(w.origin)})</option>`).join("");
  } catch (_) {}

  try {
    const tax = await api("/api/taxonomy");
    const archSel = $("filterArchetype");
    archSel.innerHTML = `<option value="">All Archetypes</option>` +
      (tax.archetypes || []).map((a) => `<option value="${escapeHtml(a.name)}">${escapeHtml(a.name)}</option>`).join("");
  } catch (_) {}

  await loadStoriesList();
  await runSearch();
}

async function loadStoriesList() {
  try {
    const data = await api("/api/stories");
    const sel = $("storySelect");
    const cur = state.currentSlug || "";
    sel.innerHTML = `<option value="">+ New Story Project</option>` +
      (data.stories || []).map((st) =>
        `<option value="${escapeHtml(st.slug)}">${escapeHtml(st.title)} (${st.drafted_scenes}/${st.total_scenes} scenes)</option>`
      ).join("");
    sel.value = cur;
  } catch (_) {}
}

// ---------------- Library Search ----------------
async function runSearch() {
  const params = new URLSearchParams();
  const q = $("searchInput").value.trim();
  const kind = $("filterKind").value;
  const worldId = $("filterWorld").value;
  const arch = $("filterArchetype").value;
  if (q) params.set("q", q);
  if (kind) params.set("kind", kind);
  if (worldId) params.set("world_id", worldId);
  if (arch) params.set("archetype", arch);

  try {
    const data = await api(`/api/search?${params.toString()}`);
    state.searchHits = data.hits || [];
    $("searchMeta").textContent = `Showing ${state.searchHits.length} item(s)`;
    renderEntityGrid();
  } catch (err) {
    $("searchMeta").textContent = `Search error: ${err.message}`;
  }
}

function renderEntityGrid() {
  const grid = $("entityGrid");
  if (!state.searchHits.length) {
    grid.innerHTML = `<div class="muted">No matching items in the Stories Database. Ingest books/videos first or adjust your filters.</div>`;
    return;
  }
  grid.innerHTML = state.searchHits.map((hit) => {
    const tags = [
      `<span class="tag ${escapeHtml(hit.label)}">${escapeHtml(hit.label)}</span>`,
      hit.world_name && hit.label !== "World" ? `<span class="tag">World: ${escapeHtml(hit.world_name)}</span>` : "",
      ...(hit.tags || []).slice(0, 4).map((t) => `<span class="tag">${escapeHtml(t)}</span>`),
    ].filter(Boolean).join("");

    let addBtnLabel = "+ Add to Basket";
    if (hit.label === "World") addBtnLabel = "Set Primary World";

    return `
      <div class="entity-card">
        <div class="row-between">
          <div class="entity-title">${escapeHtml(hit.name)}</div>
          <button class="btn tiny ghost" onclick="inspectEntity('${escapeHtml(hit.label)}', '${escapeHtml(hit.id)}')">Inspect</button>
        </div>
        <div class="tags">${tags}</div>
        <div class="entity-summary">${escapeHtml((hit.summary || "").slice(0, 180) || "No summary yet.")}</div>
        <div class="btn-row">
          <button class="btn tiny secondary grow" onclick="pickHit('${escapeHtml(hit.id)}')">${addBtnLabel}</button>
        </div>
      </div>
    `;
  }).join("");
}

window.inspectEntity = async function (label, id) {
  try {
    const detail = await api(`/api/entities/${encodeURIComponent(label)}/${encodeURIComponent(id)}`);
    $("modalTitle").textContent = `${label} Detail`;
    $("modalBody").innerHTML = `<pre>${escapeHtml(JSON.stringify(detail, null, 2))}</pre>`;
    $("detailModal").classList.remove("hidden");
  } catch (err) {
    toast(`Failed to load detail: ${err.message}`);
  }
};

window.pickHit = function (id) {
  const hit = state.searchHits.find((h) => h.id === id);
  if (!hit) return;

  if (hit.label === "World") {
    state.brief.primary_world_id = hit.id;
    state.brief.primary_world_name = hit.name;
    toast(`Primary World set to ${hit.name}`);
  } else if (hit.label === "Character") {
    if (!state.brief.characters.some((c) => c.entity_id === hit.id)) {
      state.brief.characters.push({
        entity_id: hit.id,
        name: hit.name,
        source_world: hit.world_name || "",
        role_in_story: state.brief.characters.length === 0 ? "protagonist" : "supporting",
        custom_notes: "",
      });
      toast(`Added character: ${hit.name}`);
    }
  } else if (hit.label === "Event") {
    if (!state.brief.events.some((e) => e.entity_id === hit.id)) {
      state.brief.events.push({
        entity_id: hit.id,
        name: hit.name,
        source_world: hit.world_name || "",
        placement_hint: "any",
        adaptation_notes: "",
      });
      toast(`Added event: ${hit.name}`);
    }
  } else if (hit.label === "Location") {
    if (!state.brief.location_ids.includes(hit.id)) {
      state.brief.location_ids.push(hit.id);
      toast(`Added location: ${hit.name}`);
    }
  } else if (hit.label === "Organization") {
    if (!state.brief.organization_ids.includes(hit.id)) {
      state.brief.organization_ids.push(hit.id);
      toast(`Added organization: ${hit.name}`);
    }
  }
  renderBasket();
};

function renderBasket() {
  const b = state.brief;
  const count = (b.primary_world_id ? 1 : 0) + b.characters.length + b.events.length + b.location_ids.length + b.organization_ids.length;
  $("basketCount").textContent = `${count} item${count === 1 ? "" : "s"}`;

  $("basketPrimaryWorld").innerHTML = b.primary_world_id
    ? `<div class="basket-item"><div class="basket-item-top"><strong>${escapeHtml(b.primary_world_name || b.primary_world_id)}</strong><button class="btn tiny ghost" onclick="clearWorld()">✕</button></div></div>`
    : `<span class="empty-hint">Click "Set Primary World" on any World card.</span>`;

  $("basketCharacters").innerHTML = b.characters.length
    ? b.characters.map((c, idx) => `
      <div class="basket-item">
        <div class="basket-item-top">
          <strong>${escapeHtml(c.name)}</strong>
          <button class="btn tiny ghost" onclick="removeChar(${idx})">✕</button>
        </div>
        <div class="small muted">${escapeHtml(c.source_world || "Original")}</div>
        <select class="input" onchange="updateCharRole(${idx}, this.value)">
          ${["protagonist", "antagonist", "mentor", "ally", "rival", "wildcard", "supporting"].map(
            (r) => `<option value="${r}" ${c.role_in_story === r ? "selected" : ""}>Role: ${r}</option>`
          ).join("")}
        </select>
      </div>
    `).join("")
    : `<span class="empty-hint">No characters picked yet.</span>`;

  $("basketEvents").innerHTML = b.events.length
    ? b.events.map((e, idx) => `
      <div class="basket-item">
        <div class="basket-item-top">
          <strong>${escapeHtml(e.name)}</strong>
          <button class="btn tiny ghost" onclick="removeEvent(${idx})">✕</button>
        </div>
        <select class="input" onchange="updateEventHint(${idx}, this.value)">
          ${["any", "inciting_incident", "rising_action", "midpoint", "climax", "resolution"].map(
            (h) => `<option value="${h}" ${e.placement_hint === h ? "selected" : ""}>Placement: ${h}</option>`
          ).join("")}
        </select>
      </div>
    `).join("")
    : `<span class="empty-hint">No events picked yet.</span>`;

  const extras = [
    ...b.location_ids.map((id, i) => ({ kind: "Location", id, i })),
    ...b.organization_ids.map((id, i) => ({ kind: "Org", id, i })),
  ];
  $("basketExtras").innerHTML = extras.length
    ? extras.map((x) => `<div class="basket-item"><div class="basket-item-top"><span>${x.kind}: ${escapeHtml(x.id)}</span><button class="btn tiny ghost" onclick="removeExtra('${x.kind}', ${x.i})">✕</button></div></div>`).join("")
    : `<span class="empty-hint">Optional — add from Library.</span>`;
}

window.clearWorld = () => { state.brief.primary_world_id = null; state.brief.primary_world_name = ""; renderBasket(); };
window.removeChar = (i) => { state.brief.characters.splice(i, 1); renderBasket(); };
window.updateCharRole = (i, val) => { state.brief.characters[i].role_in_story = val; };
window.removeEvent = (i) => { state.brief.events.splice(i, 1); renderBasket(); };
window.updateEventHint = (i, val) => { state.brief.events[i].placement_hint = val; };
window.removeExtra = (kind, i) => {
  if (kind === "Location") state.brief.location_ids.splice(i, 1);
  else state.brief.organization_ids.splice(i, 1);
  renderBasket();
};

$("btnAddOriginalChar").addEventListener("click", () => {
  const name = prompt("Original character name:");
  if (!name || !name.trim()) return;
  const notes = prompt("Brief description / traits / goal:") || "";
  state.brief.characters.push({
    entity_id: null,
    name: name.trim(),
    source_world: "Original",
    role_in_story: state.brief.characters.length === 0 ? "protagonist" : "supporting",
    custom_notes: notes.trim(),
  });
  renderBasket();
});

// ---------------- Story Brief & Bible ----------------
function syncFormFromBrief() {
  const b = state.brief;
  $("briefSlugBadge").textContent = b.slug || "unsaved";
  $("briefTitle").value = b.title || "";
  $("briefFormat").value = b.format || "short_story";
  $("briefRemix").value = b.remix_mode || "harmonized_adaptation";
  $("briefLang").value = b.language || "auto";
  $("briefTone").value = b.tone || "";
  $("briefPov").value = b.pov || "third_limited";
  $("briefChapters").value = b.target_chapters || 3;
  $("briefScenesPerChap").value = b.scenes_per_chapter || 2;
  $("briefWordsPerScene").value = b.words_per_scene || 900;
  $("briefStoryline").value = b.storyline || "";
  $("briefConstraints").value = (b.constraints || []).join("\n");
  renderBasket();
}

function readBriefFromForm() {
  state.brief.title = $("briefTitle").value.trim() || "Untitled Story";
  if (!state.brief.slug) {
    state.brief.slug = state.brief.title.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "") || "story";
  }
  state.brief.format = $("briefFormat").value;
  state.brief.remix_mode = $("briefRemix").value;
  state.brief.language = $("briefLang").value;
  state.brief.tone = $("briefTone").value.trim();
  state.brief.pov = $("briefPov").value;
  state.brief.target_chapters = parseInt($("briefChapters").value, 10) || 3;
  state.brief.scenes_per_chapter = parseInt($("briefScenesPerChap").value, 10) || 2;
  state.brief.words_per_scene = parseInt($("briefWordsPerScene").value, 10) || 900;
  state.brief.storyline = $("briefStoryline").value;
  state.brief.constraints = $("briefConstraints").value
    .split("\n")
    .map((s) => s.trim())
    .filter(Boolean);
  return state.brief;
}

async function saveBrief() {
  const brief = readBriefFromForm();
  const data = await api("/api/stories", {
    method: "POST",
    body: JSON.stringify(brief),
  });
  state.brief = data.brief;
  state.currentSlug = state.brief.slug;
  syncFormFromBrief();
  await loadStoriesList();
  toast(`Saved Story Brief: ${state.brief.slug}`);
  return state.brief;
}

function renderBible() {
  const b = state.bible;
  if (!b) {
    $("biblePreview").innerHTML = `<span class="muted">No Story Bible generated yet.</span>`;
    $("bibleJsonEditor").value = "";
    return;
  }
  $("bibleJsonEditor").value = JSON.stringify(b, null, 2);
  $("biblePreview").innerHTML = `
    <div><strong>${escapeHtml(b.title)}</strong> — <span class="badge">${escapeHtml(b.world_name)}</span></div>
    <p class="small">${escapeHtml(b.premise)}</p>
    <p class="small muted">${escapeHtml(b.setting_overview)}</p>
    <h4 class="small">World Rules</h4>
    <ul class="small">${(b.world_rules || []).map((r) => `<li>${escapeHtml(r)}</li>`).join("")}</ul>
    <h4 class="small">Harmonized Cast (${(b.cast || []).length})</h4>
    ${(b.cast || []).map((c) => `
      <div class="basket-item">
        <strong>${escapeHtml(c.name)}</strong> <span class="badge">${escapeHtml(c.role_in_story)}</span>
        <div class="small muted">${escapeHtml(c.adapted_background)}</div>
        <div class="small"><em>Flaws:</em> ${escapeHtml((c.flaws || []).join(", "))} | <em>Voice:</em> ${escapeHtml(c.voice_style)}</div>
      </div>
    `).join("")}
  `;
}

// ---------------- Outline Architect ----------------
function renderOutline() {
  const o = state.outline;
  if (!o) {
    $("outlineLogline").textContent = "";
    $("outlineChapters").innerHTML = `<div class="muted">Click <strong>Generate Outline</strong> to design chapters &amp; scene beats.</div>`;
    $("outlineJsonEditor").value = "";
    renderDeskScenes();
    return;
  }
  $("outlineLogline").textContent = o.logline || "";
  $("outlineJsonEditor").value = JSON.stringify(o, null, 2);
  $("outlineChapters").innerHTML = (o.chapters || []).map((ch) => `
    <div class="chapter-card">
      <div class="row-between">
        <strong>Chapter ${ch.chapter_number}: ${escapeHtml(ch.title)}</strong>
        <span class="small muted">${(ch.scenes || []).length} scene(s)</span>
      </div>
      <div class="small muted">${escapeHtml(ch.summary)}</div>
      ${(ch.scenes || []).map((sc) => `
        <div class="scene-beat-card">
          <div class="row-between">
            <strong>${escapeHtml(sc.scene_id)} — ${escapeHtml(sc.title)}</strong>
            <span class="badge status-${escapeHtml(sc.status)}">${escapeHtml(sc.status)}</span>
          </div>
          <div class="small muted">POV: ${escapeHtml(sc.pov_character)} | Location: ${escapeHtml(sc.location)} | Cast: ${escapeHtml((sc.present_characters || []).join(", "))}</div>
          <div class="small mt-8"><strong>Goal:</strong> ${escapeHtml(sc.dramatic_goal)} &nbsp;|&nbsp; <strong>Conflict:</strong> ${escapeHtml(sc.conflict)} &nbsp;|&nbsp; <strong>Outcome:</strong> ${escapeHtml(sc.outcome)}</div>
        </div>
      `).join("")}
    </div>
  `).join("");
  renderDeskScenes();
}

// ---------------- Writing Desk ----------------
function renderDeskScenes() {
  const list = $("deskSceneList");
  const scenes = state.outline ? state.outline.chapters.flatMap((c) => c.scenes) : [];
  if (!scenes.length) {
    list.innerHTML = `<div class="muted small">Generate an outline first.</div>`;
    return;
  }
  if (!state.activeSceneId || !scenes.some((s) => s.scene_id === state.activeSceneId)) {
    state.activeSceneId = scenes[0].scene_id;
  }
  list.innerHTML = scenes.map((sc) => `
    <button class="scene-nav-btn ${sc.scene_id === state.activeSceneId ? "active" : ""}" onclick="selectScene('${escapeHtml(sc.scene_id)}')">
      <div class="row-between">
        <strong>${escapeHtml(sc.scene_id)}</strong>
        <span class="badge status-${escapeHtml(sc.status)}">${escapeHtml(sc.status)}</span>
      </div>
      <div class="small muted">${escapeHtml(sc.title)}</div>
    </button>
  `).join("");
  renderActiveScene();
}

window.selectScene = function (sceneId) {
  state.activeSceneId = sceneId;
  state.lastCritic = null;
  $("criticBox").classList.add("hidden");
  renderDeskScenes();
};

function renderActiveScene() {
  const scenes = state.outline ? state.outline.chapters.flatMap((c) => c.scenes) : [];
  const sc = scenes.find((s) => s.scene_id === state.activeSceneId);
  if (!sc) return;
  $("activeSceneTitle").textContent = `${sc.scene_id}: ${sc.title}`;
  $("activeSceneMeta").textContent = `POV: ${sc.pov_character} | Location: ${sc.location} | Conflict: ${sc.conflict}`;
  $("sceneProse").value = state.scenes[sc.scene_id] || "";

  const beh = state.behaviors[sc.scene_id];
  if (beh) {
    $("behaviorBox").classList.remove("hidden");
    $("behaviorContent").innerHTML = (beh.character_plans || []).map((p) => `
      <div class="state-card small">
        <strong>${escapeHtml(p.character_name)}</strong> (${escapeHtml(p.current_emotional_state)})<br/>
        <em>Objective:</em> ${escapeHtml(p.immediate_objective)}<br/>
        <em>Hidden tension:</em> ${escapeHtml(p.hidden_tension)}<br/>
        <em>Likely reaction:</em> ${escapeHtml(p.predicted_actions_and_reactions)}<br/>
        <em>Voice cues:</em> ${escapeHtml(p.voice_cues)}
      </div>
    `).join("") + (beh.expected_friction_points?.length
      ? `<div class="small"><strong>Friction points:</strong> ${escapeHtml(beh.expected_friction_points.join(" • "))}</div>`
      : "");
  } else {
    $("behaviorBox").classList.add("hidden");
  }
}

function renderStoryState() {
  const st = state.storyState;
  const el = $("stateSidebar");
  if (!st) {
    el.innerHTML = `<span class="muted">No live state yet.</span>`;
    return;
  }
  const chars = Object.values(st.character_states || {});
  el.innerHTML = `
    <div><strong>Timeline:</strong> ${escapeHtml(st.current_timeline_marker)}</div>
    <div><strong>Completed:</strong> ${(st.completed_scenes || []).length} scene(s)</div>
    <h4>Characters</h4>
    ${chars.map((c) => `
      <div class="state-card">
        <strong>${escapeHtml(c.name)}</strong> <span class="muted">(${escapeHtml(c.status)})</span><br/>
        <span class="muted">@ ${escapeHtml(c.location)} — ${escapeHtml(c.emotional_state)}</span>
        ${c.known_facts_or_secrets?.length ? `<div><em>Knows:</em> ${escapeHtml(c.known_facts_or_secrets.slice(-2).join("; "))}</div>` : ""}
      </div>
    `).join("")}
    <h4>Open Plot Threads</h4>
    <ul>${(st.open_plot_threads || []).map((t) => `<li>${escapeHtml(t)}</li>`).join("") || "<li>None</li>"}</ul>
    <h4>Relationship Shifts</h4>
    <ul>${(st.relationship_updates || []).slice(-6).map((r) => `<li>${escapeHtml(r)}</li>`).join("") || "<li>None</li>"}</ul>
  `;
}

// ---------------- Load Project ----------------
async function loadProject(slug) {
  if (!slug) {
    state.currentSlug = null;
    state.brief = createEmptyBrief();
    state.bible = null;
    state.outline = null;
    state.storyState = null;
    state.scenes = {};
    state.behaviors = {};
    state.activeSceneId = null;
    syncFormFromBrief();
    renderBible();
    renderOutline();
    renderStoryState();
    return;
  }
  try {
    const data = await api(`/api/stories/${encodeURIComponent(slug)}`);
    state.currentSlug = slug;
    state.brief = data.brief;
    state.bible = data.bible;
    state.outline = data.outline;
    state.storyState = data.state;
    state.scenes = data.scenes || {};
    state.behaviors = data.behaviors || {};
    syncFormFromBrief();
    renderBible();
    renderOutline();
    renderStoryState();
    toast(`Loaded story: ${state.brief.title}`);
  } catch (err) {
    toast(`Failed to load story: ${err.message}`);
  }
}

// ---------------- Wire Actions ----------------
$("btnSearch").addEventListener("click", runSearch);
$("searchInput").addEventListener("keydown", (e) => { if (e.key === "Enter") runSearch(); });
$("filterKind").addEventListener("change", runSearch);
$("filterWorld").addEventListener("change", runSearch);
$("filterArchetype").addEventListener("change", runSearch);

$("storySelect").addEventListener("change", (e) => loadProject(e.target.value));
$("btnNewStory").addEventListener("click", () => {
  $("storySelect").value = "";
  loadProject("");
  switchTab("library");
});

$("btnReindex").addEventListener("click", async () => {
  toast("Reindexing Stories DB...");
  try {
    const r = await api("/api/reindex", { method: "POST" });
    toast(`Indexed ${r.total_docs} docs (${r.indexed_vectors} new vectors, ${r.migrated_nodes} migrated)`);
    await loadHealthAndMeta();
  } catch (err) {
    toast(`Reindex error: ${err.message}`);
  }
});

$("btnProceedToBrief").addEventListener("click", () => switchTab("brief"));
$("btnToOutline").addEventListener("click", () => switchTab("outline"));
$("btnToDesk").addEventListener("click", () => switchTab("desk"));

$("btnSaveBrief").addEventListener("click", async () => {
  try { await saveBrief(); } catch (err) { toast(`Save error: ${err.message}`); }
});

$("btnHarmonize").addEventListener("click", async () => {
  const btn = $("btnHarmonize");
  btn.disabled = true;
  toast("Stage 1: Harmonizing Story Bible...");
  try {
    const b = await saveBrief();
    const res = await api(`/api/stories/${encodeURIComponent(b.slug)}/harmonize`, { method: "POST" });
    state.bible = res.bible;
    state.storyState = res.state;
    renderBible();
    renderStoryState();
    toast("Story Bible harmonized!");
  } catch (err) {
    toast(`Harmonize failed: ${err.message}`);
  } finally {
    btn.disabled = false;
  }
});

$("btnSaveBibleJson").addEventListener("click", async () => {
  if (!state.currentSlug) return;
  try {
    const parsed = JSON.parse($("bibleJsonEditor").value);
    const res = await api(`/api/stories/${encodeURIComponent(state.currentSlug)}/bible`, {
      method: "PUT",
      body: JSON.stringify(parsed),
    });
    state.bible = res.bible;
    renderBible();
    toast("Saved Story Bible edits.");
  } catch (err) {
    toast(`Invalid Bible JSON: ${err.message}`);
  }
});

$("btnGenerateOutline").addEventListener("click", async () => {
  if (!state.currentSlug) { toast("Save a Brief first."); return; }
  const btn = $("btnGenerateOutline");
  btn.disabled = true;
  toast("Stage 2: Generating Outline...");
  try {
    const res = await api(`/api/stories/${encodeURIComponent(state.currentSlug)}/outline`, { method: "POST" });
    state.outline = res.outline;
    renderOutline();
    toast("Outline ready!");
  } catch (err) {
    toast(`Outline failed: ${err.message}`);
  } finally {
    btn.disabled = false;
  }
});

$("btnReviseOutline").addEventListener("click", async () => {
  const fb = $("outlineFeedback").value.trim();
  if (!state.currentSlug || !fb) return;
  const btn = $("btnReviseOutline");
  btn.disabled = true;
  toast("Revising outline...");
  try {
    const res = await api(`/api/stories/${encodeURIComponent(state.currentSlug)}/outline/revise`, {
      method: "POST",
      body: JSON.stringify({ feedback: fb }),
    });
    state.outline = res.outline;
    $("outlineFeedback").value = "";
    renderOutline();
    toast("Outline revised!");
  } catch (err) {
    toast(`Revise outline failed: ${err.message}`);
  } finally {
    btn.disabled = false;
  }
});

$("btnSaveOutlineJson").addEventListener("click", async () => {
  if (!state.currentSlug) return;
  try {
    const parsed = JSON.parse($("outlineJsonEditor").value);
    const res = await api(`/api/stories/${encodeURIComponent(state.currentSlug)}/outline`, {
      method: "PUT",
      body: JSON.stringify(parsed),
    });
    state.outline = res.outline;
    renderOutline();
    toast("Saved Outline edits.");
  } catch (err) {
    toast(`Invalid Outline JSON: ${err.message}`);
  }
});

$("btnPredictBehavior").addEventListener("click", async () => {
  if (!state.currentSlug || !state.activeSceneId) return;
  const btn = $("btnPredictBehavior");
  btn.disabled = true;
  toast("Simulating character behavior...");
  try {
    const res = await api(
      `/api/stories/${encodeURIComponent(state.currentSlug)}/scenes/${encodeURIComponent(state.activeSceneId)}/behavior`,
      { method: "POST" }
    );
    state.behaviors[state.activeSceneId] = res.behavior;
    renderActiveScene();
    toast("Behavior forecast ready!");
  } catch (err) {
    toast(`Behavior error: ${err.message}`);
  } finally {
    btn.disabled = false;
  }
});

$("btnDraftScene").addEventListener("click", async () => {
  if (!state.currentSlug || !state.activeSceneId) return;
  const btn = $("btnDraftScene");
  btn.disabled = true;
  $("sceneProse").value = "";
  toast(`Drafting ${state.activeSceneId}...`);
  try {
    await streamSSE(
      `/api/stories/${encodeURIComponent(state.currentSlug)}/scenes/${encodeURIComponent(state.activeSceneId)}/draft?stream=true`,
      {},
      {
        behavior: (beh) => {
          state.behaviors[state.activeSceneId] = beh;
          renderActiveScene();
        },
        token: (tok) => {
          $("sceneProse").value += tok.text || "";
          $("sceneProse").scrollTop = $("sceneProse").scrollHeight;
        },
        done: (payload) => {
          state.scenes[state.activeSceneId] = payload.prose;
          state.storyState = payload.state;
          const sc = state.outline.chapters.flatMap((c) => c.scenes).find((s) => s.scene_id === state.activeSceneId);
          if (sc) sc.status = "drafted";
          renderDeskScenes();
          renderStoryState();
          loadStoriesList();
          toast(`Scene ${state.activeSceneId} drafted & continuity updated!`);
        },
        error: (err) => toast(`Draft error: ${err.error || "unknown"}`),
      }
    );
  } catch (err) {
    toast(`Draft failed: ${err.message}`);
  } finally {
    btn.disabled = false;
  }
});

$("btnCritiqueScene").addEventListener("click", async () => {
  if (!state.currentSlug || !state.activeSceneId) return;
  const btn = $("btnCritiqueScene");
  btn.disabled = true;
  toast("Running Critic check...");
  try {
    const res = await api(
      `/api/stories/${encodeURIComponent(state.currentSlug)}/scenes/${encodeURIComponent(state.activeSceneId)}/critique`,
      { method: "POST" }
    );
    const c = res.critic;
    state.lastCritic = c;
    $("criticBox").classList.remove("hidden");
    $("criticContent").innerHTML = `
      <div class="small">
        <strong>In-Character:</strong> ${c.in_character_score}/5 &nbsp;|&nbsp;
        <strong>World Consistency:</strong> ${c.world_consistency_score}/5 &nbsp;|&nbsp;
        <strong>Pacing:</strong> ${c.pacing_score}/5
      </div>
      <div class="small mt-8"><strong>Issues:</strong> ${(c.issues || []).map((i) => `<div>• ${escapeHtml(i)}</div>`).join("") || "None"}</div>
      <div class="small mt-8"><strong>Suggested Fixes:</strong> ${(c.suggested_fixes || []).map((f) => `<div>• ${escapeHtml(f)}</div>`).join("") || "None"}</div>
    `;
  } catch (err) {
    toast(`Critique failed: ${err.message}`);
  } finally {
    btn.disabled = false;
  }
});

async function runSceneRevision(feedbackText) {
  if (!state.currentSlug || !state.activeSceneId || !feedbackText) return;
  const btn = $("btnReviseScene");
  btn.disabled = true;
  $("sceneProse").value = "";
  toast(`Revising ${state.activeSceneId}...`);
  try {
    await streamSSE(
      `/api/stories/${encodeURIComponent(state.currentSlug)}/scenes/${encodeURIComponent(state.activeSceneId)}/revise?stream=true`,
      { feedback: feedbackText },
      {
        token: (tok) => {
          $("sceneProse").value += tok.text || "";
          $("sceneProse").scrollTop = $("sceneProse").scrollHeight;
        },
        done: (payload) => {
          state.scenes[state.activeSceneId] = payload.prose;
          state.storyState = payload.state;
          const sc = state.outline.chapters.flatMap((c) => c.scenes).find((s) => s.scene_id === state.activeSceneId);
          if (sc) sc.status = "revised";
          $("sceneReviseFeedback").value = "";
          renderDeskScenes();
          renderStoryState();
          toast(`Scene ${state.activeSceneId} revised!`);
        },
        error: (err) => toast(`Revision error: ${err.error || "unknown"}`),
      }
    );
  } catch (err) {
    toast(`Revision failed: ${err.message}`);
  } finally {
    btn.disabled = false;
  }
}

$("btnReviseScene").addEventListener("click", () => {
  runSceneRevision($("sceneReviseFeedback").value.trim());
});

$("btnApplyCritic").addEventListener("click", () => {
  if (!state.lastCritic) return;
  const fixes = [...(state.lastCritic.issues || []), ...(state.lastCritic.suggested_fixes || [])].join("; ");
  runSceneRevision(`Fix these critic findings: ${fixes}`);
});

// Modals & Export & Publish
$("btnCloseModal").addEventListener("click", () => $("detailModal").classList.add("hidden"));
$("btnOpenInject").addEventListener("click", () => $("injectModal").classList.remove("hidden"));
$("btnCloseInject").addEventListener("click", () => $("injectModal").classList.add("hidden"));

$("btnConfirmInject").addEventListener("click", async () => {
  if (!state.currentSlug) return;
  const btn = $("btnConfirmInject");
  btn.disabled = true;
  try {
    const res = await api(`/api/stories/${encodeURIComponent(state.currentSlug)}/inject`, {
      method: "POST",
      body: JSON.stringify({
        entity_label: $("injectLabel").value,
        entity_ref: $("injectRef").value.trim(),
        integration_note: $("injectNote").value.trim(),
      }),
    });
    state.bible = res.bible;
    state.storyState = res.state;
    renderBible();
    renderStoryState();
    $("injectModal").classList.add("hidden");
    $("injectRef").value = "";
    $("injectNote").value = "";
    toast(`Injected into active story: ${res.injection.integration_summary || "done"}`);
  } catch (err) {
    toast(`Inject failed: ${err.message}`);
  } finally {
    btn.disabled = false;
  }
});

$("btnExportMd").addEventListener("click", () => {
  if (!state.currentSlug) return;
  window.open(`/api/stories/${encodeURIComponent(state.currentSlug)}/export?format=md`, "_blank");
});

$("btnExportEpub").addEventListener("click", () => {
  if (!state.currentSlug) return;
  window.open(`/api/stories/${encodeURIComponent(state.currentSlug)}/export?format=epub`, "_blank");
});

$("btnPublishGraph").addEventListener("click", async () => {
  if (!state.currentSlug) return;
  const worldName = prompt("World name for this generated story in FalkorDB (leave blank for default):") || null;
  const btn = $("btnPublishGraph");
  btn.disabled = true;
  try {
    const res = await api(`/api/stories/${encodeURIComponent(state.currentSlug)}/publish`, {
      method: "POST",
      body: JSON.stringify({ world_name: worldName }),
    });
    toast(`Published to FalkorDB as '${res.world_name}' (${res.characters_published} chars, ${res.events_published} events)`);
    await loadHealthAndMeta();
  } catch (err) {
    toast(`Publish failed: ${err.message}`);
  } finally {
    btn.disabled = false;
  }
});

// ---------------- Tab 5: Autonomous Agent Mission Console ----------------

function closeAgentStream() {
  if (state.agentEventSource) {
    state.agentEventSource.close();
    state.agentEventSource = null;
  }
}

function updateAgentControls(run) {
  state.activeRun = run || null;
  $("agentStoryBadge").textContent = state.currentSlug || "no story";
  if (!run) {
    $("agentBudgetBar").classList.add("hidden");
    $("agentGateBanner").classList.add("hidden");
    $("btnPauseRun").disabled = true;
    $("btnResumeRun").disabled = true;
    $("btnAbortRun").disabled = true;
    return;
  }

  $("agentRunTitle").textContent = `Mission ${run.run_id} (${run.slug})`;
  $("agentRunMeta").textContent = `Mode: ${run.mode} · Tool protocol: ${run.config?.tool_mode || "auto"} · Goal: ${run.goal || "(from brief)"}`;
  $("agentBudgetBar").classList.remove("hidden");
  $("meterStatus").textContent = run.status;
  $("meterPhase").textContent = `phase: ${run.current_phase}${run.current_scene_id ? ` (${run.current_scene_id})` : ""}`;
  const u = run.usage || {};
  const b = run.config?.budget || {};
  $("meterUsage").textContent =
    `Steps: ${u.steps_used || 0}/${b.max_steps || 80} · Tools: ${u.tool_calls_used || 0} · Revisions: ${u.revisions_used || 0} · Scenes: ${u.scenes_drafted || 0}`;

  const isRunning = run.status === "running";
  const isResumable = run.status === "paused" || run.status === "failed";
  const isTerminal = run.status === "completed" || run.status === "aborted";
  $("btnPauseRun").disabled = !isRunning;
  $("btnResumeRun").disabled = !isResumable;
  $("btnAbortRun").disabled = isTerminal;

  if (run.status === "waiting_approval" && run.pending_gate) {
    const g = run.pending_gate;
    $("agentGateBanner").classList.remove("hidden");
    $("gateTitle").textContent = g.title || "Approval Required";
    $("gateKindBadge").textContent = g.gate_kind || "gate";
    $("gateSummary").textContent = g.summary || "";
    $("gatePreview").textContent = JSON.stringify(g.artifact_preview || {}, null, 2);
  } else {
    $("agentGateBanner").classList.add("hidden");
  }
}

function appendTraceCard(ev) {
  if (!ev || ev.event === "heartbeat") return;
  if (ev.event === "prose_token") {
    const wrap = $("agentLiveProseWrap");
    wrap.classList.remove("hidden");
    const sc = ev.data?.scene_id || "";
    const rev = ev.data?.revision ? ` (rev ${ev.data.revision})` : "";
    const header = `Live Stream: ${sc}${rev}`;
    if ($("agentLiveProseTitle").textContent !== header) {
      $("agentLiveProseTitle").textContent = header;
      $("agentLiveProse").value = "";
    }
    $("agentLiveProse").value += ev.data?.text || "";
    $("agentLiveProse").scrollTop = $("agentLiveProse").scrollHeight;
    return;
  }

  let cls = "trace-item";
  let title = `${ev.event}`;
  let body = "";
  const d = ev.data || {};

  if (ev.event === "tool_call") {
    cls += " trace-tool";
    title = `Tool Call → ${d.tool} (${d.mode || "auto"})`;
    body = JSON.stringify(d.arguments || {}, null, 2);
  } else if (ev.event === "tool_result") {
    cls += d.ok ? " trace-tool" : " trace-warn";
    title = `Tool Result ← ${d.tool} (${d.ok ? "ok" : "error"})`;
    body = d.ok ? (d.preview || "") : (d.error || "failed");
  } else if (ev.event === "thought") {
    title = `Thought (${ev.specialist})`;
    body = d.text || "";
  } else if (ev.event === "critic_report") {
    cls += " trace-critic";
    title = `Critic (${d.scene_id}, attempt ${d.attempt ?? 0}) — IC: ${d.in_character_score}/5 · World: ${d.world_consistency_score}/5 · Pacing: ${d.pacing_score}/5`;
    const issues = (d.issues || []).map((i) => `• ${i}`).join("\n");
    body = issues || "No issues flagged.";
  } else if (ev.event === "gate_waiting") {
    cls += " trace-critic";
    title = `Paused at Gate: ${d.title || d.gate_kind}`;
    body = d.summary || "";
  } else if (ev.event === "run_completed" || ev.event === "story_exported" || ev.event === "story_published") {
    cls += " trace-success";
    title = ev.event;
    body = JSON.stringify(d, null, 2);
  } else if (ev.event === "run_failed" || ev.event === "budget_warning" || ev.event === "run_aborted") {
    cls += " trace-warn";
    title = ev.event;
    body = d.error || d.message || d.reason || JSON.stringify(d);
  } else {
    title = `${ev.event} [${ev.phase}]`;
    body = Object.keys(d).length ? JSON.stringify(d) : "";
  }

  const item = document.createElement("div");
  item.className = cls;
  item.innerHTML = `
    <div class="trace-head">
      <strong>#${ev.seq || "-"} ${escapeHtml(title)}</strong>
      <span class="muted">${escapeHtml(ev.specialist || "showrunner")}</span>
    </div>
    ${body ? `<div class="trace-body">${escapeHtml(body)}</div>` : ""}
  `;
  const timeline = $("agentTimeline");
  timeline.appendChild(item);
  timeline.scrollTop = timeline.scrollHeight;
}

async function refreshAgentRuns() {
  $("agentStoryBadge").textContent = state.currentSlug || "no story";
  try {
    const q = state.currentSlug ? `?slug=${encodeURIComponent(state.currentSlug)}` : "";
    const data = await api(`/api/agent/runs${q}`);
    const runs = data.runs || [];
    $("agentRunsList").innerHTML = runs.length
      ? runs.map((r) => `
        <button class="scene-nav-btn ${r.run_id === state.activeRunId ? "active" : ""}" onclick="selectAgentRun('${escapeHtml(r.run_id)}')">
          <div><strong>${escapeHtml(r.run_id)}</strong></div>
          <div class="small muted">${escapeHtml(r.status)} · ${escapeHtml(r.current_phase)} (${escapeHtml(r.slug)})</div>
        </button>
      `).join("")
      : `<div class="muted small">No runs yet.</div>`;
  } catch (err) {
    toast(`Failed loading runs: ${err.message}`);
  }
}

async function syncProjectAfterAgentUpdate(slug) {
  if (!slug || slug !== state.currentSlug) return;
  try {
    const proj = await api(`/api/stories/${encodeURIComponent(slug)}`);
    state.brief = proj.brief;
    state.bible = proj.bible;
    state.outline = proj.outline;
    state.storyState = proj.state;
    state.scenes = proj.scenes || {};
    state.behaviors = proj.behaviors || {};
    renderBible();
    renderOutline();
    renderDeskScenes();
    renderStoryState();
  } catch (_) {}
}

function connectAgentStream(runId, afterSeq = 0) {
  closeAgentStream();
  const es = new EventSource(`/api/agent/runs/${encodeURIComponent(runId)}/stream?after_seq=${afterSeq}`);
  state.agentEventSource = es;

  const handleTrace = (e) => {
    let payload = {};
    try { payload = JSON.parse(e.data); } catch (_) {}
    if (payload.seq && payload.seq <= state.agentLastSeq) return;
    if (payload.seq) state.agentLastSeq = payload.seq;
    appendTraceCard(payload);
  };

  [
    "run_started", "phase_changed", "specialist_started", "thought", "protocol_fallback",
    "tool_call", "tool_result", "research_completed", "bible_ready", "outline_ready",
    "behavior_forecast", "prose_token", "scene_drafted", "scene_revised", "critic_report",
    "gate_waiting", "gate_resolved", "budget_warning", "story_exported", "story_published",
    "run_paused", "run_aborted", "run_completed", "run_failed",
  ].forEach((evName) => es.addEventListener(evName, handleTrace));

  es.addEventListener("run_snapshot", async (e) => {
    let snap = null;
    try { snap = JSON.parse(e.data); } catch (_) {}
    if (snap) {
      updateAgentControls(snap);
      await syncProjectAfterAgentUpdate(snap.slug);
      await refreshAgentRuns();
    }
    closeAgentStream();
  });

  es.onerror = async () => {
    closeAgentStream();
    if (state.activeRunId === runId) {
      try {
        const res = await api(`/api/agent/runs/${encodeURIComponent(runId)}`);
        updateAgentControls(res.run);
        await refreshAgentRuns();
      } catch (_) {}
    }
  };
}

window.selectAgentRun = async (runId) => {
  closeAgentStream();
  state.activeRunId = runId;
  state.agentLastSeq = 0;
  $("agentTimeline").innerHTML = "";
  $("agentLiveProseWrap").classList.add("hidden");
  $("agentLiveProse").value = "";
  try {
    const res = await api(`/api/agent/runs/${encodeURIComponent(runId)}`);
    updateAgentControls(res.run);
    (res.trace || []).forEach((ev) => {
      state.agentLastSeq = Math.max(state.agentLastSeq, ev.seq || 0);
      appendTraceCard(ev);
    });
    if (res.run.status === "running") {
      connectAgentStream(runId, state.agentLastSeq);
    }
    await refreshAgentRuns();
  } catch (err) {
    toast(`Failed loading run: ${err.message}`);
  }
};

$("btnLaunchMission").addEventListener("click", async () => {
  if (!state.currentSlug) {
    toast("Save or select a Story Project in Tab 2 first.");
    return;
  }
  const gates = [];
  if ($("gateBible").checked) gates.push("bible");
  if ($("gateOutline").checked) gates.push("outline");
  if ($("gateInject").checked) gates.push("inject");
  if ($("gatePublish").checked) gates.push("publish");

  const exportFormats = ["md"];
  if ($("agentExportEpub").checked) exportFormats.push("epub");

  const btn = $("btnLaunchMission");
  btn.disabled = true;
  try {
    const res = await api("/api/agent/runs", {
      method: "POST",
      body: JSON.stringify({
        slug: state.currentSlug,
        goal: $("agentGoal").value.trim(),
        mode: $("agentMode").value,
        tool_mode: $("agentToolMode").value,
        gates,
        export_formats: exportFormats,
        allow_publish: $("agentAllowPublish").checked,
        run_research: $("agentRunResearch").checked,
        critic_min_score: Number($("agentCriticMin").value || 4),
        max_revisions_per_scene: Number($("agentMaxRev").value || 2),
        max_steps: Number($("agentMaxSteps").value || 80),
      }),
    });
    state.activeRunId = res.run.run_id;
    state.agentLastSeq = 0;
    $("agentTimeline").innerHTML = "";
    $("agentLiveProseWrap").classList.add("hidden");
    $("agentLiveProse").value = "";
    updateAgentControls(res.run);
    connectAgentStream(res.run.run_id, 0);
    await refreshAgentRuns();
    toast(`Launched autonomous mission ${res.run.run_id}`);
  } catch (err) {
    toast(`Launch failed: ${err.message}`);
  } finally {
    btn.disabled = false;
  }
});

async function sendGateDecision(action) {
  if (!state.activeRunId) return;
  const feedback = $("gateFeedback").value.trim();
  if (action === "steer" && !feedback) {
    toast("Enter steering feedback before clicking Steer.");
    return;
  }
  try {
    const res = await api(`/api/agent/runs/${encodeURIComponent(state.activeRunId)}/decision`, {
      method: "POST",
      body: JSON.stringify({ action, feedback }),
    });
    $("gateFeedback").value = "";
    updateAgentControls(res.run);
    await syncProjectAfterAgentUpdate(res.run.slug);
    if (res.run.status === "running") {
      connectAgentStream(res.run.run_id, state.agentLastSeq);
    }
    await refreshAgentRuns();
    toast(`Gate ${action} applied.`);
  } catch (err) {
    toast(`Gate decision failed: ${err.message}`);
  }
}

$("btnGateApprove").addEventListener("click", () => sendGateDecision("approve"));
$("btnGateSteer").addEventListener("click", () => sendGateDecision("steer"));
$("btnGateAbort").addEventListener("click", () => sendGateDecision("abort"));
$("btnRefreshRuns").addEventListener("click", refreshAgentRuns);

$("btnPauseRun").addEventListener("click", async () => {
  if (!state.activeRunId) return;
  try {
    const res = await api(`/api/agent/runs/${encodeURIComponent(state.activeRunId)}/pause`, { method: "POST" });
    updateAgentControls(res.run);
    toast("Pause requested.");
  } catch (err) {
    toast(`Pause failed: ${err.message}`);
  }
});

$("btnResumeRun").addEventListener("click", async () => {
  if (!state.activeRunId) return;
  try {
    const res = await api(`/api/agent/runs/${encodeURIComponent(state.activeRunId)}/resume`, { method: "POST" });
    updateAgentControls(res.run);
    connectAgentStream(res.run.run_id, state.agentLastSeq);
    toast("Mission resumed.");
  } catch (err) {
    toast(`Resume failed: ${err.message}`);
  }
});

$("btnAbortRun").addEventListener("click", async () => {
  if (!state.activeRunId) return;
  try {
    const res = await api(`/api/agent/runs/${encodeURIComponent(state.activeRunId)}/abort`, { method: "POST" });
    updateAgentControls(res.run);
    closeAgentStream();
    await refreshAgentRuns();
    toast("Mission aborted.");
  } catch (err) {
    toast(`Abort failed: ${err.message}`);
  }
});

loadHealthAndMeta();
