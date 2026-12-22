const BRIDGE_URL = "ws://127.0.0.1:9223";
let ws = null;
let reconnectTimer = null;

function scheduleReconnect() {
  if (reconnectTimer) return;
  reconnectTimer = setTimeout(() => {
    reconnectTimer = null;
    connect();
  }, 2000);
}

async function getActiveTab() {
  const tabs = await chrome.tabs.query({ active: true, lastFocusedWindow: true });
  if (tabs && tabs.length > 0) return tabs[0];
  const fallback = await chrome.tabs.query({ active: true });
  return fallback && fallback.length > 0 ? fallback[0] : null;
}

async function sendToTab(tabId, payload) {
  try {
    return await chrome.tabs.sendMessage(tabId, payload);
  } catch (_) {
    // Inject content script on demand if tab was already open before extension loaded
    try {
      await chrome.scripting.executeScript({ target: { tabId }, files: ["content.js"] });
      return await chrome.tabs.sendMessage(tabId, payload);
    } catch (err) {
      return { ok: false, message: "Cannot access tab DOM: " + String(err) };
    }
  }
}

async function handleRequest(msg) {
  const tab = await getActiveTab();
  if (!tab || !tab.id) {
    return { ok: false, message: "No active browser tab found." };
  }
  if (msg.cmd === "navigate") {
    let url = String(msg.url || "").trim();
    if (url && !/^(https?|file|about|chrome):/i.test(url)) {
      url = "https://" + url;
    }
    await chrome.tabs.update(tab.id, { url });
    return { ok: true, message: `Navigated active tab to ${url}.`, url };
  }
  if (msg.cmd === "ping") {
    return { ok: true, url: tab.url || "", title: tab.title || "" };
  }
  return await sendToTab(tab.id, msg);
}

function connect() {
  try {
    ws = new WebSocket(BRIDGE_URL);
  } catch (_) {
    scheduleReconnect();
    return;
  }

  ws.onopen = () => {
    try {
      ws.send(JSON.stringify({ type: "hello", client: "chrome_extension_v1" }));
    } catch (_) {}
  };

  ws.onmessage = async (event) => {
    let req;
    try {
      req = JSON.parse(event.data);
    } catch (_) {
      return;
    }
    if (req.type === "ping") {
      try { ws.send(JSON.stringify({ type: "pong" })); } catch (_) {}
      return;
    }
    const reqId = req.id;
    let res;
    try {
      res = await handleRequest(req);
    } catch (err) {
      res = { ok: false, message: String(err) };
    }
    try {
      if (ws && ws.readyState === WebSocket.OPEN) {
        ws.send(JSON.stringify({ id: reqId, result: res }));
      }
    } catch (_) {}
  };

  ws.onclose = () => {
    ws = null;
    scheduleReconnect();
  };

  ws.onerror = () => {
    try { ws && ws.close(); } catch (_) {}
  };
}

// Keepalive ping every 20s so MV3 service worker stays connected while agent runs
setInterval(() => {
  if (ws && ws.readyState === WebSocket.OPEN) {
    try { ws.send(JSON.stringify({ type: "keepalive" })); } catch (_) {}
  } else {
    connect();
  }
}, 20000);

connect();
