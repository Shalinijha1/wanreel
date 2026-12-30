// Talks to the WanReel server. Every failure becomes an Error with a readable message.

function explain(body, status) {
  if (typeof body?.detail === "string") return body.detail;
  if (Array.isArray(body?.detail)) {
    return body.detail.map((item) => `${item.loc?.at(-1) ?? "Request"}: ${item.msg}`).join(". ");
  }
  return `The server returned an error (${status}).`;
}

async function send(method, path, body, signal) {
  const headers = { "X-WanReel": "1" };
  const isForm = body instanceof FormData;
  if (body !== undefined && !isForm) headers["Content-Type"] = "application/json";
  try {
    return await fetch(path, {
      method,
      headers,
      signal,
      body: isForm || body === undefined ? body : JSON.stringify(body),
    });
  } catch (error) {
    if (signal?.aborted) throw error;
    throw new Error("WanReel is not answering. Check that it is still running.");
  }
}

async function call(method, path, body) {
  const response = await send(method, path, body);
  if (response.status === 204) return null;
  const data = await response.json().catch(() => null);
  if (!response.ok) throw new Error(explain(data, response.status));
  return data;
}

/** Planning a long film takes many steps. Each line that arrives is the whole plan so far. */
async function planInSteps(request, onPlan, signal) {
  const response = await send("POST", "/api/plan", request, signal);
  if (!response.ok) throw new Error(explain(await response.json().catch(() => null), response.status));
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let waiting = "";
  for (;;) {
    const { done, value } = await reader.read();
    if (done) return;
    const lines = (waiting + value).split("\n");
    waiting = lines.pop();
    for (const line of lines) {
      const step = JSON.parse(line);
      if (step.error) throw new Error(step.error);
      onPlan(step);
    }
  }
}

export const api = {
  status: () => call("GET", "/api/status"),
  films: () => call("GET", "/api/films"),
  film: (id) => call("GET", `/api/films/${id}`),
  create: (film) => call("POST", "/api/films", film),
  cancel: (id) => call("POST", `/api/films/${id}/cancel`),
  resume: (id) => call("POST", `/api/films/${id}/resume`),
  remove: (id) => call("DELETE", `/api/films/${id}`),
  retake: (id, number, draft) => call("POST", `/api/films/${id}/shots/${number}/retake`, draft),
  review: (id, number) => call("POST", `/api/films/${id}/shots/${number}/review`),
  plan: planInSteps,
  fit: (request) => call("POST", "/api/fit", request),
  upload: (file) => {
    const form = new FormData();
    form.append("file", file);
    return call("POST", "/api/uploads", form);
  },
};

export const mediaUrl = (filmId, name) => `/media/${filmId}/${name}`;

/** Build an element. Text is always set as text, so prompts can never become markup. */
export function el(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(props)) {
    if (key in node) node[key] = value;
    else node.setAttribute(key, value);
  }
  node.append(...children.filter((child) => child !== null && child !== undefined));
  return node;
}
