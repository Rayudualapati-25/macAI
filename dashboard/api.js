// Talks to the local API. The token arrives after "#" in the link from the terminal.

const STORED = "personal-ai-token";

function takeToken() {
  const fromLink = new URLSearchParams(location.hash.slice(1)).get("token");
  if (fromLink) {
    sessionStorage.setItem(STORED, fromLink);
    history.replaceState(null, "", "#ask");
  }
  return sessionStorage.getItem(STORED) ?? "";
}

const token = takeToken();

async function request(path, options = {}) {
  let response;
  try {
    response = await fetch(`/api${path}`, {
      ...options,
      headers: { "X-Personal-AI-Token": token, "Content-Type": "application/json" },
    });
  } catch {
    throw new Error("The dashboard server is not running. Start it again in the terminal.");
  }
  const answer = await response.json();
  if (!answer.success) throw new Error(answer.error);
  return answer.data;
}

export const get = (path) => request(path);
export const post = (path, body = {}) => request(path, { method: "POST", body: JSON.stringify(body) });
