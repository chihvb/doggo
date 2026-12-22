(() => {
  if (window.__GEMINI_LIVE_DOM_BRIDGE_LOADED__) return;
  window.__GEMINI_LIVE_DOM_BRIDGE_LOADED__ = true;

  const INTERACTIVE_TAGS = new Set(["A", "BUTTON", "INPUT", "TEXTAREA", "SELECT", "OPTION", "SUMMARY"]);
  const INTERACTIVE_ROLES = new Set([
    "button", "link", "textbox", "searchbox", "combobox", "menuitem",
    "tab", "checkbox", "radio", "switch", "option", "slider", "listbox"
  ]);
  const EDITABLE_TAGS = new Set(["INPUT", "TEXTAREA", "SELECT"]);

  function cleanText(s) {
    return (s || "").replace(/\s+/g, " ").trim();
  }

  function isVisible(el, vw, vh) {
    const style = window.getComputedStyle(el);
    if (!style || style.display === "none" || style.visibility === "hidden" || parseFloat(style.opacity || "1") < 0.05) {
      return false;
    }
    const r = el.getBoundingClientRect();
    if (r.width < 6 || r.height < 6) return false;
    if (r.bottom <= 0 || r.top >= vh || r.right <= 0 || r.left >= vw) return false;
    return true;
  }

  function isInteractive(el) {
    if (el.disabled || el.getAttribute("aria-disabled") === "true") return false;
    const tag = el.tagName;
    if (tag === "INPUT" && (el.type || "").toLowerCase() === "hidden") return false;
    if (INTERACTIVE_TAGS.has(tag)) return true;
    const role = (el.getAttribute("role") || "").toLowerCase();
    if (INTERACTIVE_ROLES.has(role)) return true;
    if (el.isContentEditable) return true;
    if (el.hasAttribute("onclick")) return true;
    const ti = el.getAttribute("tabindex");
    if (ti !== null && parseInt(ti, 10) >= 0) return true;
    return false;
  }

  function getLabel(el) {
    const aria = cleanText(el.getAttribute("aria-label"));
    if (aria) return aria;
    const title = cleanText(el.getAttribute("title"));
    if (title) return title;
    const ph = cleanText(el.getAttribute("placeholder"));
    const txt = cleanText(el.innerText || el.textContent);
    if (txt) return txt.slice(0, 90);
    if (ph) return ph.slice(0, 90);
    const val = cleanText(el.value);
    if (val && el.tagName === "INPUT") return val.slice(0, 60);
    const alt = cleanText(el.getAttribute("alt"));
    if (alt) return alt;
    const img = el.querySelector && el.querySelector("img[alt]");
    if (img) return cleanText(img.getAttribute("alt")).slice(0, 80);
    return cleanText(el.getAttribute("name") || el.id || "");
  }

  function findTagged(root, domId) {
    const direct = root.querySelector(`[data-gemini-dom-id="${domId}"]`);
    if (direct) return direct;
    const all = root.querySelectorAll("*");
    for (const el of all) {
      if (el.shadowRoot) {
        const hit = findTagged(el.shadowRoot, domId);
        if (hit) return hit;
      }
    }
    return null;
  }

  function extractDom(maxItems) {
    const vw = window.innerWidth || document.documentElement.clientWidth || 1280;
    const vh = window.innerHeight || document.documentElement.clientHeight || 720;

    for (const oldEl of document.querySelectorAll("[data-gemini-dom-id]")) {
      oldEl.removeAttribute("data-gemini-dom-id");
    }

    const collected = [];
    const seenRects = new Set();

    function walk(root) {
      if (!root || collected.length >= maxItems) return;
      const walker = document.createTreeWalker(root, NodeFilter.SHOW_ELEMENT);
      let node = walker.nextNode();
      while (node && collected.length < maxItems) {
        if (isInteractive(node) && isVisible(node, vw, vh)) {
          const r = node.getBoundingClientRect();
          const key = `${Math.round(r.left / 6)}:${Math.round(r.top / 6)}:${Math.round(r.width / 6)}:${Math.round(r.height / 6)}`;
          if (!seenRects.has(key)) {
            const label = getLabel(node);
            const tag = node.tagName.toLowerCase();
            const role = (node.getAttribute("role") || "").toLowerCase();
            const inputType = (node.getAttribute("type") || "").toLowerCase();
            const editable = Boolean(
              (EDITABLE_TAGS.has(node.tagName) && !["button", "submit", "reset", "checkbox", "radio", "file", "image"].includes(inputType))
              || node.isContentEditable
              || role === "textbox"
              || role === "searchbox"
              || role === "combobox"
            );
            if (label || editable) {
              seenRects.add(key);
              const id = collected.length + 1;
              node.setAttribute("data-gemini-dom-id", String(id));
              collected.push({
                dom_id: id,
                tag: tag,
                role: role || inputType || tag,
                name: label.slice(0, 90),
                placeholder: cleanText(node.getAttribute("placeholder")).slice(0, 60),
                href: (node.tagName === "A" && node.href) ? String(node.href).slice(0, 140) : "",
                value: (editable && typeof node.value === "string") ? node.value.slice(0, 60) : "",
                editable: editable,
                x: Math.round(r.left + r.width / 2),
                y: Math.round(r.top + r.height / 2),
                width: Math.round(r.width),
                height: Math.round(r.height),
              });
            }
          }
        }
        if (node.shadowRoot) walk(node.shadowRoot);
        node = walker.nextNode();
      }
    }

    walk(document.body || document.documentElement);
    return {
      ok: true,
      url: window.location.href || "",
      title: document.title || "",
      elements: collected,
    };
  }

  function clickDom(domId, doubleClick) {
    const el = findTagged(document, domId);
    if (!el) return { ok: false, message: `DOM element #${domId} no longer exists on page.` };
    el.scrollIntoView({ block: "center", inline: "center", behavior: "instant" });
    const r = el.getBoundingClientRect();
    const cx = r.left + r.width / 2;
    const cy = r.top + r.height / 2;
    const opts = { bubbles: true, cancelable: true, view: window, clientX: cx, clientY: cy, button: 0 };
    try { el.focus(); } catch (_) {}
    el.dispatchEvent(new PointerEvent("pointerdown", opts));
    el.dispatchEvent(new MouseEvent("mousedown", opts));
    el.dispatchEvent(new PointerEvent("pointerup", opts));
    el.dispatchEvent(new MouseEvent("mouseup", opts));
    el.click();
    if (doubleClick) {
      el.dispatchEvent(new MouseEvent("dblclick", opts));
    }
    const label = getLabel(el).slice(0, 60);
    return { ok: true, message: `Extension clicked [DOM #${domId}] <${el.tagName.toLowerCase()}> '${label}'.` };
  }

  function typeDom(domId, text, clearFirst, pressEnter) {
    const el = findTagged(document, domId);
    if (!el) return { ok: false, message: `DOM input #${domId} not found on page.` };
    el.scrollIntoView({ block: "center", inline: "center", behavior: "instant" });
    el.focus();
    el.click();

    if ("value" in el && !el.isContentEditable) {
      const proto = el.tagName === "TEXTAREA" ? window.HTMLTextAreaElement.prototype : window.HTMLInputElement.prototype;
      const setter = Object.getOwnPropertyDescriptor(proto, "value")?.set;
      const nextVal = clearFirst ? text : (el.value || "") + text;
      if (setter) setter.call(el, nextVal);
      else el.value = nextVal;
      el.dispatchEvent(new Event("input", { bubbles: true }));
      el.dispatchEvent(new Event("change", { bubbles: true }));
    } else if (el.isContentEditable) {
      el.innerText = clearFirst ? text : (el.innerText || "") + text;
      el.dispatchEvent(new Event("input", { bubbles: true }));
    }

    if (pressEnter) {
      const kd = new KeyboardEvent("keydown", { key: "Enter", code: "Enter", keyCode: 13, which: 13, bubbles: true, cancelable: true });
      const ku = new KeyboardEvent("keyup", { key: "Enter", code: "Enter", keyCode: 13, which: 13, bubbles: true, cancelable: true });
      el.dispatchEvent(kd);
      el.dispatchEvent(ku);
      if (el.form && typeof el.form.requestSubmit === "function") {
        try { el.form.requestSubmit(); } catch (_) {}
      }
    }
    return { ok: true, message: `Extension typed into [DOM #${domId}] <${el.tagName.toLowerCase()}> (enter=${!!pressEnter}).` };
  }

  function readPage(maxChars) {
    const raw = (document.body && document.body.innerText) ? document.body.innerText : "";
    return {
      ok: true,
      url: window.location.href || "",
      title: document.title || "",
      text: raw.replace(/\n{3,}/g, "\n\n").trim().slice(0, maxChars || 3500),
      scroll_y: Math.round(window.scrollY || 0),
    };
  }

  chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
    try {
      if (msg.cmd === "extract_dom") {
        sendResponse(extractDom(msg.max_items || 65));
      } else if (msg.cmd === "click_dom") {
        sendResponse(clickDom(msg.dom_id, !!msg.double_click));
      } else if (msg.cmd === "type_dom") {
        sendResponse(typeDom(msg.dom_id, String(msg.text || ""), msg.clear_first !== false, !!msg.press_enter));
      } else if (msg.cmd === "hover_dom") {
        const el = findTagged(document, msg.dom_id);
        if (!el) { sendResponse({ ok: false, message: `DOM #${msg.dom_id} not found.` }); }
        else {
          el.scrollIntoView({ block: "center", inline: "center", behavior: "instant" });
          const r = el.getBoundingClientRect();
          const opts = { bubbles: true, cancelable: true, view: window, clientX: r.left + r.width / 2, clientY: r.top + r.height / 2 };
          el.dispatchEvent(new PointerEvent("pointerover", opts));
          el.dispatchEvent(new MouseEvent("mouseover", opts));
          el.dispatchEvent(new MouseEvent("mouseenter", opts));
          sendResponse({ ok: true, message: `Hovered [DOM #${msg.dom_id}].` });
        }
      } else if (msg.cmd === "read_page") {
        sendResponse(readPage(msg.max_chars || 3500));
      } else {
        sendResponse({ ok: false, message: "Unknown command: " + msg.cmd });
      }
    } catch (err) {
      sendResponse({ ok: false, message: String(err) });
    }
    return true;
  });
})();
