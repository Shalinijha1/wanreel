import { api, el, mediaUrl } from "./api.js";
import { formatLength, rendersFor } from "./lengths.js";

const POLL_MS = 1000;
const POLL_MS_PER_SHOT = 2; // a film of thousands of shots is asked about less often
const SHELF_POLL_MS = 5000;
const MAX_FILM_SECONDS = 24 * 3600;
const DEFAULT_SECONDS = 4;
const SECONDS_PER_REPLY = 60; // the same as in director.py
const ACTIVE = new Set(["queued", "rendering"]);
const SHOT_STATES = { queued: "Waiting", done: "Done", failed: "Failed", cancelled: "Not rendered" };

const $ = (id) => document.getElementById(id);

// The one piece of changing data. `film` is null while the shots are still a plan.
let state = {
  status: null,
  films: [],
  film: null,
  title: "Untitled film",
  approach: "",
  shots: [],
  selected: 0,
  picture: null,
  reviews: {},
  drafts: {}, // words changed on a rendered shot but not retaken yet, by film and shot
  busy: false,
};
let pollTimer = null;
let shelfTimer = null;
let latestFit = 0;
let fitted = { from: null, to: null }; // the shots before and after the last fit to a length
let planning = null; // stops the plan being made, when there is one

const update = (changes) => { state = { ...state, ...changes }; };
const engine = () => state.status?.engines.find((item) => item.id === $("engine").value);
const model = () => engine()?.models.find((item) => item.id === $("model").value);
const isActive = () => ACTIVE.has(state.film?.status);
const totalSeconds = (shots) => shots.reduce((sum, shot) => sum + shot.seconds, 0);
const plural = (count, word) => `${count} ${word}${count === 1 ? "" : "s"}`;

function notice(message) {
  $("notice").textContent = message ?? "";
  $("notice").hidden = !message;
  if (message) $("notice").scrollIntoView({ block: "nearest" });
}

/** Run a request with the buttons disabled, and show what went wrong if it fails. */
async function attempt(button, workingLabel, action) {
  if (state.busy) return notice("Wait for the current step to finish, then try again.");
  const label = button.textContent;
  notice(null);
  update({ busy: true });
  button.textContent = workingLabel;
  button.disabled = true;
  try {
    await action();
  } catch (error) {
    notice(error.message);
  } finally {
    update({ busy: false });
    button.textContent = label;
    button.disabled = false;
    renderSetup();
  }
}

// Setup

function fillSelect(select, items, describe) {
  const previous = select.value;
  select.replaceChildren(...items.map((item) => el("option", { value: item.id }, describe(item))));
  if (items.some((item) => item.id === previous)) select.value = previous;
}

function chooseEngines() {
  const { engines } = state.status;
  fillSelect($("engine"), engines, (item) => (item.ready ? item.label : `${item.label} (not set up)`));
  if (!engine()?.ready) $("engine").value = engines.find((item) => item.ready)?.id ?? engines[0].id;
  chooseModels();
}

function chooseModels() {
  fillSelect($("model"), engine().models, (item) => item.label);
  renderSetup();
}

function renderSetup() {
  if (!state.status) return;
  const place = engine();
  const spec = model();
  const sends = place.sends_data_to ? ` Your prompts and pictures are sent to ${place.sends_data_to}.` : "";
  $("engine-note").textContent = place.ready ? place.summary + sends : `${place.summary} ${place.detail}`;
  $("model-note").textContent = `${spec.note} ${lengthNote(spec)}`;
  $("picture-row").hidden = !spec.from_image;
  const portrait = $("shape").querySelector('[value="portrait"]');
  portrait.disabled = !spec.portrait;
  if (!spec.portrait) $("shape").value = "landscape";
  const { director } = state.status;
  $("plan").disabled = !director.ready || state.busy;
  $("plan").classList.toggle("primary", director.ready);
  $("split").classList.toggle("primary", !director.ready);
  $("plan-hint").textContent = director.ready
    ? `Claude turns a rough idea into shots with detailed prompts. You can edit everything before rendering.${requestsNote()}`
    : `Claude is not set up. ${director.detail}`;
  $("director-state").textContent = director.ready ? "Claude is directing" : "Claude is not set up";
  $("note-form").hidden = !director.ready || Boolean(state.film);
}

function lengthNote(spec) {
  if (spec.max_seconds >= MAX_FILM_SECONDS) return "";
  return spec.from_image
    ? `Makes ${spec.max_seconds} seconds at a time. Longer shots are made in parts that carry on from each other.`
    : `Up to ${spec.max_seconds} seconds per shot. Longer films use more shots.`;
}

/** The film length asked for in seconds, or null when it was left open. */
function wantedLength() {
  const amount = Number($("length").value);
  if (!$("length").value.trim()) return null;
  const seconds = Math.round(amount * Number($("length-unit").value) * 10) / 10;
  if (!(seconds >= 1 && seconds <= MAX_FILM_SECONDS)) throw new Error("Choose a film length from 1 second to 24 hours.");
  return seconds;
}

/** Claude plans a long film about a minute at a time, and each request is billed. */
function requestsNote() {
  const seconds = Number($("length").value) * Number($("length-unit").value);
  if (!(seconds > SECONDS_PER_REPLY && seconds <= MAX_FILM_SECONDS)) return "";
  return ` This length takes at least ${Math.ceil(seconds / SECONDS_PER_REPLY) + 1} Claude requests.`;
}

// Plans

async function plan(note = "") {
  const idea = $("idea").value.trim();
  if (!idea) throw new Error("Write what happens in your film first.");
  // Claude's answer replaces the shots, so nothing below can be edited while it works.
  const parts = [$("brief"), $("cut"), $("shelf")];
  const seconds = wantedLength();
  const stopper = new AbortController();
  planning = stopper;
  parts.forEach((part) => { part.inert = true; });
  $("planning").hidden = false;
  $("planning-state").textContent = "Claude is planning.";
  let shown = false;
  const showStep = (result) => {
    if (!result.shots.length) {
      // Only the outline so far. The old shots stay until there are new ones.
      $("planning-state").textContent = "Claude has outlined the film and is planning the first scene.";
      return;
    }
    const length = formatLength(totalSeconds(result.shots));
    $("planning-state").textContent = `Claude is planning: ${plural(result.shots.length, "shot")}, ${length}${seconds ? ` of ${formatLength(seconds)}` : ""} so far.`;
    showPlan(result.shots, result.title, result.approach, !shown);
    shown = true;
  };
  try {
    await api.plan({
      idea,
      note,
      engine: engine().id,
      model: model().id,
      shape: $("shape").value,
      image: model().from_image ? state.picture : null,
      shots: note ? state.shots : [],
      seconds,
    }, showStep, stopper.signal);
  } catch (error) {
    if (!stopper.signal.aborted) throw error;
    notice(shown ? "Planning stopped. The shots planned so far are kept." : "Planning stopped.");
  } finally {
    planning = null;
    $("planning").hidden = true;
    parts.forEach((part) => { part.inert = false; });
  }
}

/** Ask the server to make the shots add up to the chosen film length. */
async function fitToLength(shots) {
  const seconds = wantedLength();
  if (seconds === null) return shots;
  // The server needs words in every shot, so a blank one is sent with a stand-in.
  const filled = shots.map((shot) => ({ ...asDraft(shot), prompt: shot.prompt.trim() ? shot.prompt : BLANK }));
  const fitted = await api.fit({ engine: engine().id, model: model().id, seconds, shots: filled });
  return fitted.map((shot) => (shot.prompt === BLANK ? { ...shot, prompt: "" } : shot));
}

/** Run after the length or the model changes, while the shots are still a plan. */
async function refit() {
  notice(null);
  renderSetup();
  if (state.film || !state.shots.length) return;
  latestFit += 1;
  const turn = latestFit;
  const before = state.shots;
  // Start from the shots as written, so that repeats added for one model go away with it.
  const source = before === fitted.to ? fitted.from : before;
  try {
    if (wantedLength() === null) return fitShots(source);
    const shots = await fitToLength(source);
    // A newer change is on its way, or the shots were edited while waiting.
    if (turn !== latestFit || state.shots !== before) return;
    fitted = { from: source, to: shots };
    update({ shots, selected: Math.min(state.selected ?? 0, shots.length - 1) });
  } catch (error) {
    if (turn !== latestFit) return;
    fitShots(source);
    notice(error.message);
  } finally {
    if (turn === latestFit) renderAll();
  }
}

/** Keep an unrendered plan inside what the chosen model can do. */
function fitShots(source) {
  const { from_image: chains, max_seconds } = model();
  const longest = chains ? MAX_FILM_SECONDS : max_seconds;
  const shots = source.map((shot) => ({
    ...shot,
    seconds: Math.min(shot.seconds, longest),
    continues_previous: shot.continues_previous && chains,
  }));
  fitted = { from: source, to: shots };
  update({ shots, selected: Math.min(state.selected ?? 0, shots.length - 1) });
}

async function splitIdea() {
  const lines = $("idea").value.split("\n").map((line) => line.trim()).filter(Boolean);
  if (!lines.length) throw new Error("Write what happens in your film first.");
  const written = lines.map((prompt) => newShot(prompt));
  const shots = await fitToLength(written);
  fitted = { from: written, to: shots };
  showPlan(shots);
}

const BLANK = "(no words yet)";

const newShot = (prompt = "") => ({
  title: "",
  prompt,
  seconds: Math.min(DEFAULT_SECONDS, model().max_seconds),
  continues_previous: false,
});

function showPlan(shots, title = "Untitled film", approach = "", scroll = true) {
  stopPolling();
  update({ film: null, shots, title, approach, selected: 0, reviews: {} });
  renderAll();
  if (scroll) $("cut").scrollIntoView({ block: "start" });
}

function changeShot(index, changes) {
  update({ shots: state.shots.map((shot, i) => (i === index ? { ...shot, ...changes } : shot)) });
}

const draftKey = (index) => `${state.film?.id}/${index}`;

function changeDraft(index, changes) {
  const key = draftKey(index);
  update({ drafts: { ...state.drafts, [key]: { ...state.drafts[key], ...changes } } });
}

function removeShot(index) {
  const shots = state.shots
    .filter((_, i) => i !== index)
    .map((shot, i) => (i === 0 ? { ...shot, continues_previous: false } : shot));
  update({ shots, selected: Math.max(0, Math.min(index, shots.length - 1)) });
  renderAll();
}

async function renderFilm() {
  const blank = state.shots.findIndex((shot) => !shot.prompt.trim());
  if (blank >= 0) {
    update({ selected: blank });
    renderAll();
    throw new Error(`Shot ${blank + 1} has no description yet.`);
  }
  const film = await api.create({
    title: state.title.trim() || "Untitled film",
    engine: engine().id,
    model: model().id,
    shape: $("shape").value,
    quality: $("quality").value,
    image: model().from_image ? state.picture : null,
    shots: state.shots,
  });
  openFilm(film, 0);
}

// Films

function openFilm(film, selected = null) {
  update({ film, shots: film.shots, title: film.title, approach: "", selected, reviews: {} });
  renderAll();
  poll();
}

function stopPolling() {
  clearTimeout(pollTimer);
  pollTimer = null;
}

function poll() {
  stopPolling();
  if (!isActive()) return;
  const { id } = state.film;
  pollTimer = setTimeout(async () => {
    try {
      const film = await api.film(id);
      if (state.film?.id !== id) return;
      receiveFilm(film);
    } catch (error) {
      notice(error.message);
    }
    poll();
  }, Math.max(POLL_MS, state.shots.length * POLL_MS_PER_SHOT));
}

/** Take in new progress without redrawing the words someone may be reading or editing. */
function receiveFilm(film) {
  const before = state.film;
  const settled = before.status !== film.status || film.shots.some((shot, i) => shot.status !== before.shots[i].status);
  const finished = film.status === "done" && before.status !== "done";
  update({ film, shots: film.shots, selected: finished ? null : state.selected });
  renderHead();
  renderStrip();
  if (settled) {
    renderDesk();
    refreshFilms();
  }
}

async function refreshFilms() {
  try {
    const films = await api.films();
    const changed = JSON.stringify(films) !== JSON.stringify(state.films);
    update({ films });
    if (changed) renderShelf();
  } catch (error) {
    notice(error.message);
  }
  clearTimeout(shelfTimer);
  const waiting = state.films.some((film) => ACTIVE.has(film.status));
  if (waiting) shelfTimer = setTimeout(refreshFilms, SHELF_POLL_MS);
}

// Drawing

function renderAll() {
  $("cut").hidden = !state.shots.length;
  renderSetup();
  if (state.shots.length) {
    renderHead();
    renderStrip();
    renderDesk();
  }
}

function button(label, onClick, className = "") {
  const node = el("button", { type: "button", className }, label);
  node.addEventListener("click", () => onClick(node));
  return node;
}

function renderHead() {
  const { film, shots, approach } = state;
  if ($("film-title").value !== state.title) $("film-title").value = state.title;
  $("film-title").readOnly = Boolean(film);
  const size = `${plural(shots.length, "shot")}, ${formatLength(totalSeconds(shots))}.`;
  $("film-state").textContent = film ? `${size} ${film.message}` : `${size} ${approach || "Not rendered yet."}`;
  const place = film ? film.id : $("engine").value;
  const renders = film ? 0 : paidNote(engine(), shots, model());
  const signature = `${place}/${film?.status}/${film?.video}/${shots.length}/${renders}`;
  if ($("film-actions").dataset.signature === signature) return;
  $("film-actions").dataset.signature = signature;
  $("film-actions").replaceChildren(...(film ? filmActions(film) : planActions()));
}

/** Paid places charge for every render, and a long shot takes several. */
function paidNote(place, shots, spec) {
  if (!place?.costs_money) return "";
  const count = shots.reduce((sum, shot) => sum + rendersFor(shot.seconds, spec.max_seconds), 0);
  return ` (${plural(count, "paid render")})`;
}

function planActions() {
  return [
    button("Add a shot", () => {
      update({ shots: [...state.shots, newShot()], selected: state.shots.length });
      renderAll();
      document.querySelector("#editor textarea")?.focus();
    }),
    button(`Render film${paidNote(engine(), state.shots, model())}`, (node) => attempt(node, "Starting", renderFilm), "primary"),
  ];
}

function filmActions(film) {
  if (isActive()) {
    return [button("Stop", (node) => attempt(node, "Stopping", async () => receiveFilm(await api.cancel(film.id))))];
  }
  const unfinished = film.shots.some((shot) => shot.status !== "done") || !film.video;
  return [
    button("Copy shots to a new film", () => showPlan(film.shots.map(asDraft), film.title)),
    film.video && el("a", { className: "button", href: mediaUrl(film.id, film.video), download: `${film.title}.mp4` }, "Download film"),
    unfinished && button("Render missing shots", (node) => attempt(node, "Starting", async () => openFilm(await api.resume(film.id), state.selected)), "primary"),
  ].filter(Boolean);
}

const asDraft = ({ title, prompt, seconds, continues_previous }) => ({ title, prompt, seconds, continues_previous });

function renderStrip() {
  const focused = document.activeElement?.closest?.("#strip li")?.dataset.index;
  const strip = $("strip");
  while (strip.children.length > state.shots.length) strip.lastElementChild.remove();
  // Redraw only the shots that changed, because a long film has thousands.
  state.shots.forEach((shot, index) => {
    const look = JSON.stringify([state.film?.id, state.selected === index, shot]);
    const old = strip.children[index];
    if (old?.dataset.look === look) return;
    const item = stripItem(shot, index);
    item.dataset.look = look;
    if (old) old.replaceWith(item);
    else strip.append(item);
  });
  if (focused !== undefined) $("strip").children[focused]?.firstChild.focus({ preventScroll: true });
}

function stripItem(shot, index) {
  const rendering = shot.status === "rendering";
  const stateText = rendering ? shot.message : SHOT_STATES[shot.status];
  const frame = el(
    "button",
    { type: "button", className: `frame ${shot.status ?? "plan"}`, "aria-pressed": String(state.selected === index) },
    el("span", { className: "state" }, stateText ?? formatLength(shot.seconds)),
    el("span", { className: "name" }, `${index + 1}. ${shot.title || shot.prompt || "New shot"}`),
  );
  if (shot.poster) frame.style.backgroundImage = `url("${mediaUrl(state.film.id, shot.poster)}")`;
  if (rendering) {
    const known = shot.progress !== null;
    const meter = el("i", { className: known ? "meter" : "meter unknown" });
    if (known) meter.style.transform = `scaleX(${shot.progress})`;
    frame.append(meter);
  }
  frame.addEventListener("click", () => {
    update({ selected: index });
    renderStrip();
    renderDesk();
  });
  const item = el("li", { className: shot.continues_previous ? "chained" : "" }, frame);
  item.dataset.index = index;
  item.style.setProperty("--seconds", shot.seconds);
  return item;
}

function renderDesk() {
  renderViewer();
  renderEditor();
}

function renderViewer() {
  const { film, selected } = state;
  const shot = state.shots[selected];
  const name = selected === null ? film?.video : shot?.clip;
  const src = name && mediaUrl(film.id, name);
  const current = $("viewer").querySelector("video");
  if (src && current?.getAttribute("src") === src) return;
  if (src) {
    const video = el("video", { src, controls: true, loop: true, playsInline: true });
    video.setAttribute("aria-label", selected === null ? "Your film" : `Shot ${selected + 1}`);
    const back = selected !== null && film.video
      ? button("Watch the whole film", () => { update({ selected: null }); renderStrip(); renderDesk(); })
      : null;
    $("viewer").replaceChildren(video, ...(back ? [el("div", {}, back)] : []));
    return;
  }
  const text = !film
    ? "Check the shots, then choose Render film."
    : isActive() ? "The picture appears here when the shot is ready." : "This shot has not been rendered.";
  $("viewer").replaceChildren(el("p", { className: "empty" }, text));
}

function renderEditor() {
  const { selected, film } = state;
  if (selected === null) {
    $("editor").replaceChildren(el("p", {}, "Choose a shot in the strip to change its words or retake it."));
    return;
  }
  const locked = isActive();
  const spec = film ? filmModel(film) : model();
  const shot = { ...state.shots[selected], ...state.drafts[draftKey(selected)] };
  const edit = (changes) => (film ? changeDraft(selected, changes) : changeShot(selected, changes));

  const prompt = el("textarea", { id: "shot-prompt", rows: 9, maxLength: 2000, value: shot.prompt, disabled: locked });
  prompt.addEventListener("input", () => edit({ prompt: prompt.value }));
  const longest = spec.from_image ? MAX_FILM_SECONDS : spec.max_seconds;
  const seconds = el("input", { id: "shot-seconds", type: "number", min: 1, max: longest, step: 0.1, value: shot.seconds, disabled: locked, className: "length" });
  seconds.addEventListener("change", () => {
    const value = Math.min(longest, Math.max(1, Number(seconds.value) || DEFAULT_SECONDS));
    seconds.value = value;
    edit({ seconds: value });
    partsNote.textContent = describeParts(value, spec);
    if (!film) { renderHead(); renderStrip(); }
  });
  const partsNote = el("p", { className: "hint" }, describeParts(shot.seconds, spec));
  const parts = [
    el("h2", {}, `Shot ${selected + 1}${shot.title ? `: ${shot.title}` : ""}`),
    shot.error ? el("p", { className: "failure" }, shot.error) : null,
    el("label", { htmlFor: "shot-prompt" }, "What the camera sees", prompt),
    el("label", { htmlFor: "shot-seconds" }, "Seconds", seconds),
    partsNote,
  ];
  if (selected > 0 && spec.from_image) {
    const chain = el("input", { type: "checkbox", checked: shot.continues_previous, disabled: locked });
    chain.addEventListener("change", () => {
      edit({ continues_previous: chain.checked });
      if (!film) renderStrip();
    });
    parts.push(el("label", { className: "check" }, chain, "Carry on from the previous shot's last frame"));
  }
  if (!film) parts.push(planShotActions(selected));
  else if (!locked) parts.push(...takeActions(film, selected));
  $("editor").replaceChildren(...parts.filter(Boolean));
}

function describeParts(seconds, spec) {
  const count = rendersFor(seconds, spec.max_seconds);
  return count > 1 ? `Made in ${count} parts, each carrying on from the last. The picture can drift over many parts.` : "";
}

const filmModel = (film) =>
  state.status.engines.find((item) => item.id === film.engine)?.models.find((item) => item.id === film.model)
  ?? { max_seconds: MAX_FILM_SECONDS, from_image: true };

const planShotActions = (index) =>
  el("div", { className: "actions" }, button("Remove shot", () => removeShot(index), "quiet"));

function takeActions(film, index) {
  const shot = film.shots[index];
  const chained = film.shots.slice(index + 1).findIndex((later) => !later.continues_previous);
  const followers = chained === -1 ? film.shots.length - index - 1 : chained;
  const paid = paidNote(filmEngine(film), film.shots.slice(index, index + followers + 1), filmModel(film));
  const actions = el(
    "div",
    { className: "actions" },
    button(`Retake shot${paid}`, (node) => attempt(node, "Starting", async () => {
      const words = { ...asDraft(film.shots[index]), ...state.drafts[draftKey(index)] };
      const started = await api.retake(film.id, index + 1, words);
      const { [draftKey(index)]: _used, ...drafts } = state.drafts;
      update({ drafts });
      openFilm(started, index);
    }), "primary"),
  );
  if (shot.status === "done" && state.status.director.ready) {
    actions.append(button("Ask Claude to check it", (node) => attempt(node, "Claude is looking", async () => {
      const review = await api.review(film.id, index + 1);
      if (state.film?.id !== film.id) return;
      update({ reviews: { ...state.reviews, [`${index}/${shot.take}`]: review } });
      if (state.selected === index) renderEditor();
    })));
  }
  const review = state.reviews[`${index}/${shot.take}`];
  return [
    actions,
    followers ? el("p", { className: "hint" }, `Also renders the ${plural(followers, "shot")} chained after it.`) : null,
    review ? reviewCard(review, index) : null,
  ];
}

const filmEngine = (film) => state.status.engines.find((item) => item.id === film.engine);

function reviewCard(review, index) {
  const card = el(
    "div",
    { className: "review", role: "status" },
    el("p", {}, `${review.keep ? "Keep this take." : "Worth a retake."} ${review.verdict}`),
  );
  if (review.problems.length) card.append(el("ul", {}, ...review.problems.map((text) => el("li", {}, text))));
  if (review.better_prompt) {
    card.append(el("div", {}, button("Use Claude's new prompt", () => {
      changeDraft(index, { prompt: review.better_prompt });
      renderEditor();
      $("shot-prompt").focus();
    })));
  }
  return card;
}

function renderShelf() {
  $("shelf").hidden = !state.films.length;
  $("films").replaceChildren(...state.films.map((film) => {
    const poster = film.shots.find((shot) => shot.poster)?.poster;
    const remove = button("Delete", (node) => {
      if (state.busy) return notice("Wait for the current step to finish, then try again.");
      if (!window.confirm(`Delete "${film.title}" and its video files?`)) return;
      attempt(node, "Deleting", async () => {
        if (state.film?.id === film.id) startOver();
        await api.remove(film.id);
        await refreshFilms();
      });
    }, "quiet");
    remove.setAttribute("aria-label", `Delete ${film.title}`);
    const open = button("Open", (node) => attempt(node, "Opening", async () => {
      const current = await api.film(film.id);
      openFilm(current, current.video ? null : 0);
      $("cut").scrollIntoView({ block: "start" });
    }));
    open.setAttribute("aria-label", `Open ${film.title}`);
    return el(
      "li",
      {},
      poster ? el("img", { src: mediaUrl(film.id, poster), alt: "", loading: "lazy" }) : el("div", { className: "blank" }),
      el("div", {}, el("strong", {}, film.title), `${plural(film.shots.length, "shot")}, ${new Date(film.created_at).toLocaleString()}. ${film.message}`),
      el("div", { className: "actions" }, open, ACTIVE.has(film.status) ? null : remove),
    );
  }));
}

function startOver() {
  stopPolling();
  update({ film: null, shots: [], title: "Untitled film", approach: "", selected: 0, reviews: {} });
  $("viewer").replaceChildren();
  renderAll();
}

// The first-frame picture

async function choosePicture() {
  const [file] = $("picture").files;
  if (!file) return;
  clearPicture(false);
  notice(null);
  update({ busy: true });
  try {
    const { id } = await api.upload(file);
    update({ picture: id });
    $("picture-preview").src = URL.createObjectURL(file);
    $("picture-chosen").hidden = false;
  } catch (error) {
    clearPicture();
    notice(error.message);
  } finally {
    update({ busy: false });
    renderSetup();
  }
}

function clearPicture(forgetFile = true) {
  URL.revokeObjectURL($("picture-preview").src);
  update({ picture: null });
  if (forgetFile) $("picture").value = "";
  $("picture-chosen").hidden = true;
}

// Start

$("film-title").addEventListener("input", (event) => update({ title: event.currentTarget.value }));
$("plan").addEventListener("click", (event) => attempt(event.currentTarget, "Claude is planning", () => plan()));
$("split").addEventListener("click", (event) => attempt(event.currentTarget, "Splitting", splitIdea));
$("planning-stop").addEventListener("click", () => planning?.abort());
$("engine").addEventListener("change", () => { chooseModels(); renderAll(); refit(); });
$("model").addEventListener("change", () => { renderAll(); refit(); });
$("length").addEventListener("change", refit);
$("length-unit").addEventListener("change", refit);
$("picture").addEventListener("change", choosePicture);
$("picture-remove").addEventListener("click", () => clearPicture());
$("new-film").addEventListener("click", () => { startOver(); $("idea").focus(); });
$("note-form").addEventListener("submit", (event) => {
  event.preventDefault();
  const note = $("note").value.trim();
  if (!note) return;
  attempt(event.submitter, "Claude is changing it", async () => {
    await plan(note);
    $("note").value = "";
  });
});

try {
  update({ status: await api.status() });
  chooseEngines();
  await refreshFilms();
  const running = state.films.find((film) => ACTIVE.has(film.status));
  if (running) openFilm(running, 0);
} catch (error) {
  notice(error.message);
}
