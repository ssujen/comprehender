# Comprehender — Story Writing Primer

A practical author's guide to turning rich knowledge from your **FalkorDB Stories Database** into character-true, continuity-tight fiction using the **Local Web Studio** and the **Multi-Stage Storyteller Agent**.

---

## 1. Why Database-Grounded Writing Beats Prompting from Scratch

When you prompt a raw LLM to "write a chapter," characters drift into generic voices, world rules vanish by Chapter 3, and plot threads quietly disappear. Comprehender solves this by separating **narrative memory** (FalkorDB + live `StoryState`) from **staged creative reasoning** (Harmonizer → Architect → Behavior Predictor → Scene Writer → Continuity Tracker → Critic).

Every time you assemble a **Story Basket** in the Studio, `StoryContextRetriever` automatically harvests a deep, structured slice of your graph—not just character names, but their **flaws**, **behavioral tendencies**, **voice styles**, **arc notes**, **archetypes**, **pairwise relationships between characters you picked together**, **causal event chains (`LEADS_TO`)**, **location atmospheres**, and **world magic/tech rules**.

Your job as the author isn't to micromanage every sentence—it's to **curate great ingredients from the database and steer the agent at 5 high-leverage checkpoints**.

---

## 2. Step 0: Priming Your Database for Richer Stories

The Storyteller Agent is only as rich as the graph dossiers it retrieves. Before opening the Studio for a major project, run this quick prep checklist:

1. **Group series into a single `--world`**: Ingest all volumes of a book series or episodes of a YouTube saga under the *same* `--world "Series Name"` so character traits, flaws, and relationships accumulate onto unified nodes.
2. **Refresh World & key Character dossiers**: Synthesis populates `World.magic_or_tech_rules`, `World.core_conflicts`, `World.genre`, `World.tone`, and `Character.behavioral_profile`—fields the Storyteller Agent reads directly!
   ```bash
   uv run comprehender summarize world --world "Eldoria Chronicles" --refresh
   uv run comprehender summarize character "Elena Vance" --refresh
   ```
3. **Deduplicate & Reindex**: Merge any duplicate character names and refresh hybrid search vectors so the Studio Library finds every character, event, and archetype cleanly:
   ```bash
   uv run comprehender consolidate
   uv run comprehender reindex
   ```

### What the Database Feeds Into Your Story (`StoryContextRetriever`)

| Picked Item | Exact FalkorDB Data Pulled for Stage 1 | Why It Matters in Prose |
| :--- | :--- | :--- |
| **Primary & Secondary Worlds** | `genre`, `tone`, `summary`, up to 12 `magic_or_tech_rules`, 10 `core_conflicts`, 12 `locations` (with `atmosphere`), 10 `organizations`, 15 `world_elements` | Anchors setting texture, social norms, and hard rules the Critic enforces. |
| **Picked Characters** | `summary`, `traits`, `flaws`, `goals`, `behavioral_tendencies`, `voice_style`, `arc_notes`, `archetypes_and_roles`, `behavioral_profile`, top 8 `key_relationships`, plus your `role_in_story` | Drives the **Behavior Predictor** so characters make flawed, unmistakable choices and speak in distinct cadences. |
| **Pairwise Relationships** | Any FalkorDB edge directly connecting **two characters you both picked** (`type`, `sentiment`, `description`) | Preserves canon rivalries, mentorships, betrayals, or secret alliances automatically. |
| **Picked Events** | `summary`, `conflict_type`, `stakes`, `causes`, `consequences`, `original_participants`, causal `leads_to` chains, plus your `placement_hint` | Gives the **Architect** ready-made dramatic engines rather than vague summaries. |
| **Extra Locations & Organizations** | `location_type`, `atmosphere`, `org_type`, `summary` | Lets you transplant iconic venues or factions from *other* Worlds into your story. |

---

## 3. The Storyteller Agent Flow (Under the Hood)

Comprehender runs a **6-step human-in-the-loop pipeline**. Every stage saves editable files in `data/stories/<slug>/` so you can inspect, tweak, or steer before moving forward.

```mermaid
flowchart TD
    DB[("FalkorDB Stories Database<br/>Worlds · Characters · Pairwise Edges · Events · Locations")]
    Basket["Tab 1: Story Basket + Tab 2: StoryBrief<br/>(brief.yaml)"]
    Ret["Stage 0: StoryContextRetriever<br/>Pulls subgraph dossiers & pairwise relationships"]
    S1["Stage 1: Cast & World Harmonizer<br/>Applies Remix Mode → StoryBible (bible.json)<br/>+ seeds initial StoryState (state.json)"]
    LP1{{"Author Checkpoint #1<br/>Review & edit Story Bible"}}
    S2["Stage 2: Plot & Scene Architect<br/>Weaves storyline + picked events → StoryOutline (outline.json)"]
    LP2{{"Author Checkpoint #2<br/>Revise Outline with feedback"}}
    S3a["Stage 3a: Behavior Predictor<br/>Simulates present cast emotions, hidden tension & voice cues<br/>(behavior/chXX_scYY.json)"]
    LP3{{"Author Checkpoint #3<br/>Inspect Behavior Forecast"}}
    S3b["Stage 3b: Scene Writer (SSE Stream)<br/>Conditions on Beat + Behavior + Live State<br/>+ last 1,200 chars of prior scene + next-scene foreshadow hint"]
    S3c["Stage 3c: Continuity State Updater<br/>Extracts factual SceneStateDelta → updates state.json"]
    S3d["Stage 3d: Critic & Reviser<br/>Scores In-Character / World / Pacing (1–5)<br/>Revises prose & refreshes state.json"]
    Inject["Optional Mid-Story DB Injection<br/>Harmonizes new DB Character / Event / Location<br/>into live StoryBible & StoryState"]
    Out["Stage 4: Export (.md / .epub)<br/>& Opt-In Publish (origin='generated' World for Sequels)"]

    DB --> Ret
    Basket --> Ret --> S1 --> LP1 --> S2 --> LP2 --> S3a --> LP3 --> S3b --> S3c --> S3d
    S3d -->|"Next scene"| S3a
    Inject -.->|"Add surprise entity mid-story"| S3a
    S3d -->|"Story complete"| Out
    Out -.->|"Sequel fuel"| DB
```

### Key Behind-the-Scenes Mechanics Worth Knowing

- **Focused Scene Context**: During Stage 3a and 3b, the engine automatically filters `bible.cast` down to `present_characters` + `pov_character` and matches `scene.location` to its full location card (`atmosphere`). Keeping `present_characters` accurate on every beat gives the writer laser focus.
- **Seamless Scene Transitions**: The Scene Writer receives both the last 3 scene summaries AND the **trailing 1,200 characters of the immediately preceding scene** (`previous_scene_tail`), plus a **foreshadow hint for the next scene** (`next_scene_foreshadow_hint`) so endings flow organically into the next beat.
- **Fact-Grounded Continuity**: After every drafted or revised scene, `extract_state_delta` reads the *actual drafted prose* (not just the outline) to record where characters moved, what secrets they learned, how relationships shifted, and which plot threads opened or closed in `state.json`.
- **Safe Outline Revisions Mid-Story**: `StoryArchitect.revise_outline` preserves scenes already marked `drafted` or `revised` unless you explicitly ask to change them—so you can reshape upcoming chapters after an unexpected twist or mid-story injection!

---

## 4. Web Studio How-To: Step-by-Step Writing Workflow

Launch the Web Studio (using your configured Storyteller LLM—e.g., Vertex AI Gemini Helium in `.env`):

```bash
uv run comprehender studio
# Opens http://127.0.0.1:8765
```

Check the health banner at the top-left to confirm both **FalkorDB** and your **Storyteller LLM** are connected. Click **Reindex DB** in the top-right if you recently ingested new material.

---

### Tab 1 — `1. Library & Story Basket` (Curating Your Ingredients)

**Goal:** Build a cast, world, and set of dramatic catalysts with strong built-in friction.

1. **Explore with Hybrid Search & Filters**:
   - Type thematic queries in the search box—not just names! Try *"ruthless strategist"*, *"forbidden ritual"*, *"corrupt guild"*, or *"tragic betrayal"*.
   - Combine **All Kinds** (`Worlds`, `Characters`, `Events`, `Locations`, `Organizations`, `World Elements`), **All Worlds**, and **All Archetypes** (e.g., filter by `Mentor` or `Rebel` across *all* Worlds to find unexpected cross-world cast pairings).
2. **Inspect Before Picking**:
   - Click any card to open the **Entity Detail** modal. Look closely at **Flaws**, **Behavioral Tendencies**, **Voice Style**, and **Relationships**—characters with sharp flaws and conflicting goals create the best dialogue.
3. **Assemble the Story Basket (right sidebar)**:
   - **Primary World**: Click **Set Primary World** on one World card. This sets the home rules, era, tone, and default locations.
   - **Picked Characters**: Click **+ Add to Basket** on 2–6 characters (from one World or mixed across multiple Worlds).
     - Assign each character a **Role** dropdown: `protagonist`, `antagonist`, `mentor`, `ally`, `rival`, `wildcard`, or `supporting`.
     - Need a fresh viewpoint character? Click **+ Original** in the basket header to add a custom original character with notes.
   - **Picked Events**: Add 1–4 dramatic events from the database and set each event's **Placement** dropdown: `inciting_incident`, `rising_action`, `midpoint`, `climax`, `resolution`, or `any`.
   - **Extra Locations & Organizations** *(optional)*: Add iconic venues or factions you want woven into the setting.
4. Click **Configure Storyline & Brief →**.

> **Craft Tip — The "Pairwise Spark" Rule:** Pick at least **two characters who already share a FalkorDB relationship** (for instant canon history) PLUS **one wildcard character from a different World** whose worldview clashes with theirs. The Harmonizer will preserve the canon bond and invent high-tension hooks for the newcomer.

---

### Tab 2 — `2. Story Brief & Bible` (Directing Stage 1 Harmonization)

**Goal:** Lock in your creative direction and produce a rock-solid **Story Bible** (`bible.json`).

1. **Configure the Story Brief**:
   - **Title**: Your working title (becomes the folder slug under `data/stories/<slug>/`).
   - **Format Template**:
     - `Short Story`: Tight dramatic focus, rapid hook, resonant payoff.
     - `Multi-Chapter Novel`: Layered arcs, subplots, rich world-building, chapter turns.
     - `Light Novel`: Brisk pacing, expressive character chemistry, punchy dialogue, crisp reveals.
     - `Episodic Narration Script`: Cold-open hooks, spoken narration cadence, and `[VISUAL / ATMOSPHERE]` cues for YouTube/audio storytelling.
   - **Remix Mode**:
     - **Harmonized Adaptation** *(best for cross-world remixes)*: Adapts imported characters' backgrounds, gear, and titles to fit naturally inside the Primary World's era and rules while keeping their core personality, flaws, behavioral tendencies, and voice intact.
     - **Portal Crossover** *(best for isekai / multiverse collisions)*: Preserves original-world origins and abilities as genuine cross-world arrivals.
     - **Faithful to Primary World Canon** *(best for sequels / canon side-stories)*: Stays tightly aligned with the Primary World's canon rules and relationships.
   - **Language** (`Auto`, `English`, `Japanese`), **Tone**, **POV** (`Third Person Limited`, `First Person`, `Third Person Omniscient`), **Chapters**, **Scenes / Chapter**, and **Target Words / Scene** (`250`–`5000`).
2. **Write a High-Leverage Storyline & Constraints**:
   - **Your Storyline**: State the *inciting dilemma*, *central conflict*, *1–2 major turns/twists*, and *emotional direction of the ending*. One solid paragraph beats a single vague sentence.
   - **Constraints** *(one per line)*: Add hard guardrails—for example:
     ```text
     Keep Vespera's true allegiance ambiguous until Chapter 2
     Never solve conflicts with sudden overpowered magic; require social leverage or sacrifice
     End Chapter 1 on an irreversible decision
     ```
3. Click **Save Brief**, then **Stage 1: Harmonize Story Bible**.
4. **Author Checkpoint #1 (Edit the Story Bible)**:
   - Read the rendered Story Bible carefully: check each character's `adapted_background`, `flaws`, `voice_style`, `starting_relationships`, and the `world_rules`.
   - Expand **Edit Raw Story Bible JSON** if you want to sharpen a character's voice cue, tighten a world rule, or adjust a starting relationship, then click **Save Bible Edits**.
   - *Why spend 2 minutes here?* Every future stage—Outline, Behavior Forecast, Scene Writer, and Critic—treats `bible.json` as ground truth.
5. Click **Outline →**.

---

### Tab 3 — `3. Outline Architect` (Designing Beats Before Prose)

**Goal:** Ensure every single scene has a clear turn (no filler scenes) and places your picked DB events right where they hit hardest.

1. Click **Generate Outline**.
2. Inspect each **Chapter** and **Scene Beat** card (`ch01_sc01`, `ch01_sc02`, ...):
   - Verify **POV**, **Location**, and **Present Characters** (remember: the Behavior Predictor and Scene Writer only load detailed cards for characters listed in `present_characters`!).
   - Verify **Dramatic Goal**, **Conflict**, **Outcome**, and **Emotional Shift**.
3. **Author Checkpoint #2 (Iterate with Natural-Language Feedback)**:
   - Type specific structural notes in the feedback bar and click **Revise Outline**, e.g.:
     - *"Give Elena a quiet scene with Inspector Kai in ch01_sc02 before the banquet so his suspicion feels earned."*
     - *"Move The Red Toast to the end of Chapter 2 as a cliffhanger, and make Chapter 3 the aftermath escape."*
   - For pinpoint edits (like adding a character to `present_characters` or changing a scene's `location`), expand **Edit Raw StoryOutline JSON**, edit, and click **Save JSON Edits**.
4. Click **Open Writing Desk →**.

---

### Tab 4 — `4. Writing Desk` (The Scene-by-Scene Co-Writing Loop)

**Goal:** Draft scenes sequentially so live Continuity State accumulates cleanly from scene to scene.

For each scene in the left-hand **Scenes** list:

1. **Click `1. Behavior Forecast` (Author Checkpoint #3)**:
   - Review the **Pre-Scene Character Behavior Forecast** box:
     - Check each character's **Immediate Objective**, **Hidden Tension**, **Predicted Actions/Reactions**, and **Voice Cues**.
     - Read **Expected Friction Points**—these are the sparks that make dialogue crackle.
   - If a character feels too compliant or out of character, tweak the scene beat (Tab 3) or Story Bible (Tab 2) and re-run **1. Behavior Forecast** before spending time drafting prose.
2. **Click `2. Draft Scene (Stream)`**:
   - Watch the scene stream live into the prose editor.
   - When streaming finishes, the **Live Continuity State** sidebar (right panel) updates automatically—inspect it to verify character locations, newly revealed secrets, relationship changes, and open/resolved plot threads!
3. **Click `3. Critique` (Author Checkpoint #4)**:
   - Review the **Critic Report** scores (`In-Character`, `World Consistency`, `Pacing` out of 5) plus concrete `issues` and `suggested_fixes`.
   - If any score is below 4 or an issue catches a real slip, click **Revise Using Critic Fixes** to stream a corrected draft (which also refreshes `state.json`).
4. **Apply Your Own Voice with `Revise Scene`**:
   - Type targeted craft feedback in the bottom bar and click **Revise Scene**, e.g.:
     - *"Cut the exposition in paragraph 2; show her nervousness through her hands and clipped answers instead."*
     - *"Slow down the final confrontation and emphasize the rain-soaked harbor atmosphere."*
   - Previous drafts are automatically backed up in `data/stories/<slug>/scenes/`.
5. **Mid-Story Plot Twists (`+ Inject DB Entity Mid-Story`)**:
   - Halfway through Chapter 2 and suddenly want to drop a favorite antagonist, faction, or historical event from FalkorDB into the story?
   - Click **+ Inject DB Entity Mid-Story** in the left panel, choose `Character`, `Event`, or `Location`, enter its name or FalkorDB ID, describe how it enters (*"Arrives as a surprise imperial auditor holding forged guild ledgers"*), and click **Harmonize & Inject**.
   - The Harmonizer integrates the newcomer into your live `StoryBible` and `StoryState` with fresh `new_plot_hooks` and `relationship_hooks` without contradicting earlier scenes. Then hop to Tab 3 and run **Revise Outline** to weave them into upcoming undrafted scenes!
6. **Export or Publish When Finished**:
   - Click **Export .md** or **Export .epub** to download your compiled story.
   - Click **Publish Story to FalkorDB** to save the finished narrative as an isolated `origin="generated"` World so you can write a sequel next!

---

## 5. Practical Craft Playbooks

### Playbook 1: Cross-World Remix (`Harmonized Adaptation`)
- **Basket**: Set World A (e.g., *Regency England*) as **Primary World**; pick 2 characters with an existing relationship from World A + 1 cunning protagonist or rival from World B (e.g., *Eldoria Chronicles*); pick 1 high-stakes **Event** from World B with placement `midpoint` or `climax`.
- **Brief**: Remix Mode = `Harmonized Adaptation`; add a constraint like *"Translate all magic/guild politics into period-accurate social and financial leverage."*
- **Result**: The imported character keeps their exact flaws, speech habits, and strategic instincts while feeling 100% native to World A.

### Playbook 2: Deep Canon Side-Story (`Faithful`)
- **Basket**: Set a single richly ingested World as **Primary World**; pick characters who share `RIVALS_WITH`, `MENTORS`, or `BETRAYS` edges in FalkorDB; pick an Event that has a `LEADS_TO` causal chain.
- **Brief**: Remix Mode = `Faithful to Primary World Canon`; POV = `Third Person Limited` focused on a supporting character from the original books.
- **Result**: The Behavior Predictor uses their canon `behavioral_profile` and pairwise tensions to illuminate an unseen angle of the original story.

### Playbook 3: YouTube / Audio Light-Novel Episode (`narration_script`)
- **Basket**: Primary World from ingested Japanese or English light-novel videos (`comprehender watch`); 3–4 vivid characters; 1 inciting Event (`inciting_incident`) + 1 climax Event (`climax`).
- **Brief**: Format = `Episodic Narration Script`; Language = `Japanese` or `English`; Chapters = `3` (episodes), Scenes/Chapter = `2`, Words/Scene = `700`.
- **Result**: Produces crisp cold-open hooks, spoken narration rhythm, sharp dialogue, and `[VISUAL / ATMOSPHERE]` cues ready for voiceover or video storyboarding.

### Playbook 4: Multi-Book Series via `Publish Story to FalkorDB`
1. Finish Book 1 and click **Publish Story to FalkorDB** (or run `uv run comprehender story publish <slug> --world-name "Ashes of Eldoria — Book 1"`).
2. Comprehender writes the finished story's cast, evolved relationships, locations, and events into a dedicated `origin="generated"` World (leaving original ingested canon untouched).
3. Start Book 2 in Tab 1: filter by your newly published World, pick your surviving cast and unresolved threads into a fresh Story Basket, and co-write the sequel!

---

## 6. Tuning Your Storyteller LLM & Local Workspace Tips

- **Cloud Creative Model (Vertex AI Gemini Helium)**: With `COMPREHENDER_STORY_LLM_BASE_URL` pointing to Vertex AI, `COMPREHENDER_STORY_LLM_API_KEY=adc`, `COMPREHENDER_STORY_LLM_MODEL=google/gemini-helium`, and `COMPREHENDER_STORY_LLM_THINK=true` in `.env`, you get deep character psychology and long-range continuity across multi-chapter outlines while keeping bulk book/video ingestion free on your local Gemma 4 model.
- **Temperature & Length Sweet Spots**:
  - `COMPREHENDER_STORY_LLM_TEMPERATURE=0.75` balances vivid imagery with tight JSON reliability for Story Bible, Outline, and Behavior stages. Try `0.8`–`0.9` for more lyrical prose, or `0.65` for strict mystery/political plots.
  - Keep `Target Words / Scene` around `800–1500` words per scene (with `COMPREHENDER_STORY_LLM_MAX_TOKENS=8192`) so each scene stays focused and hits its dramatic turn cleanly.
- **Direct File Power-Editing**: Everything in the Studio is backed by plain files under `data/stories/<slug>/` (`brief.yaml`, `bible.json`, `outline.json`, `state.json`, `scenes/ch01_sc01.md`). You can edit any file in your code editor or text editor and refresh the Studio tab to pick up your changes immediately.
- **CLI Companion**: Want to batch-draft remaining scenes overnight after approving your outline in the Studio? Run:
  ```bash
  uv run comprehender story draft <slug> --all --critic
  uv run comprehender story export <slug> --format epub
  ```
