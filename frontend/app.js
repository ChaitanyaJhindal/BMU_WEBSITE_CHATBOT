const API_BASE_URL = "http://127.0.0.1:8000";

const chatMessages = document.getElementById("chatMessages");
const chatForm = document.getElementById("chatForm");
const queryInput = document.getElementById("queryInput");
const sendBtn = document.getElementById("sendBtn");
const suggestionButtons = document.querySelectorAll(".suggestion-btn");

function addMessage(role, text, sources = []) {
  const node = document.createElement("article");
  node.className = `msg ${role}`;
  node.textContent = text;

  if (role === "bot" && Array.isArray(sources) && sources.length > 0) {
    const metaCard = document.createElement("div");
    metaCard.className = "meta-card";

    const header = document.createElement("strong");
    header.textContent = "References";
    metaCard.appendChild(header);

    sources.forEach((item, idx) => {
      const source = document.createElement("div");
      source.className = "source-item";
      const score = Number(item.score ?? 0).toFixed(3);
      source.innerHTML = `${idx + 1}. <a href="${item.url}" target="_blank" rel="noopener noreferrer">${item.url}</a> (score ${score})`;
      metaCard.appendChild(source);
    });

    node.appendChild(metaCard);
  }

  chatMessages.appendChild(node);
  chatMessages.scrollTop = chatMessages.scrollHeight;
}

async function askBackend(query) {
  const response = await fetch(`${API_BASE_URL}/ask`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
    },
    body: JSON.stringify({ query }),
  });

  if (!response.ok) {
    let details = "Request failed";
    try {
      const body = await response.json();
      details = body.detail || details;
    } catch (error) {
      details = response.statusText || details;
    }
    throw new Error(details);
  }

  return response.json();
}

async function submitQuery(query) {
  const userQuery = query.trim();
  if (!userQuery) {
    return;
  }

  addMessage("user", userQuery);
  queryInput.value = "";
  sendBtn.disabled = true;

  try {
    const data = await askBackend(userQuery);
    addMessage("bot", data.answer || "No answer returned", data.top_results || []);
  } catch (error) {
    addMessage("bot", `Unable to process request: ${error.message}`);
  } finally {
    sendBtn.disabled = false;
    queryInput.focus();
  }
}

chatForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  await submitQuery(queryInput.value);
});

suggestionButtons.forEach((button) => {
  button.addEventListener("click", async () => {
    const q = button.dataset.query || "";
    queryInput.value = q;
    await submitQuery(q);
  });
});

addMessage("bot", "Hi! Ask me anything about BMU.");
