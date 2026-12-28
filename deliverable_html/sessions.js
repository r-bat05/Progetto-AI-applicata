"use strict";
(() => {
  const $ = (id) => document.getElementById(id);
  // Solo textContent: comandi e risposte del VLM non vengono mai interpretati come HTML.
  const el = (tag, props = {}, ...children) => {
    const node = Object.assign(document.createElement(tag), props);
    node.append(...children.filter(Boolean));
    return node;
  };
  const list = (title, items) => items.length
    ? el("div", {}, el("strong", { textContent: title }), el("ul", {}, ...items)) : null;
  const items = (values) => values.map((v) => el("li", { textContent: v }));
  const LABEL = { valid: "Verifica superata", invalid: "Verifica non superata",
    skipped: "Verifica saltata", off: "Senza verifica VLM", error: "Render fallito" };

  const zoom = $("zoom");
  zoom.addEventListener("click", () => zoom.close());

  function attemptCard(a) {
    const v = a.verdict;
    const image = a.render && el("img", { src: a.render, alt: `Render del tentativo ${a.attempt}`, tabIndex: 0 });
    if (image) {
      const open = () => { zoom.querySelector("img").src = a.render; zoom.showModal(); };
      image.addEventListener("click", open);
      image.addEventListener("keydown", (e) => { if (e.key === "Enter") open(); });
    }
    return el("article", { className: "attempt" },
      el("h3", { textContent: a.attempt ? `Correzione ${a.attempt}` : "Primo tentativo" }),
      image || el("p", { textContent: "Nessun render disponibile." }),
      el("p", { className: v.status, textContent: LABEL[v.status] }),
      list("Oggetti mancanti", items(v.missing || [])),
      list("Relazioni fallite", items(v.failed || [])),
      v.suggestion && el("p", { textContent: v.suggestion }),
      a.transcript && el("p", { textContent: `Trascrizione: ${a.transcript}` }),
      list("Azioni del piano", items(a.actions)),
      list("Modifiche alla scena", a.diff.map((d) => el("li", { className: d.kind,
        textContent: `${{ added: "+", removed: "−", changed: "~" }[d.kind]} ${d.text}` }))),
      list("Asset", items(a.assets.map((s) => `${s.source} ${s.score}: ${s.name}`))),
      el("small", { textContent: `${a.duration} s` }));
  }

  function show(session, button) {
    document.querySelectorAll("#list button").forEach((b) => b.removeAttribute("aria-current"));
    button.setAttribute("aria-current", "true");
    $("session").replaceChildren(
      el("h1", { textContent: session.id }),
      el("small", { textContent: session.source }),
      ...session.turns.map((t) => {
        const audio = t.attempts.find((a) => a.audio);
        return el("section", { className: "turn" },
          el("h2", { textContent: `Turno ${t.turn}: ${t.command}` }),
          audio && el("audio", { controls: true, src: audio.audio }),
          el("div", { className: "attempts" }, ...t.attempts.map(attemptCard)));
      }));
  }

  function render() {
    const query = $("filter").value.trim().toLowerCase();
    const found = SITE.sessions.filter((s) =>
      [s.id, ...s.turns.map((t) => t.command)].join(" ").toLowerCase().includes(query));
    const buttons = found.map((s) => {
      const button = el("button", { type: "button" }, el("div", { textContent: s.id }),
        el("small", { textContent: s.turns[0].command }));
      button.addEventListener("click", () => show(s, button));
      return button;
    });
    $("list").replaceChildren(...buttons.map((b) => el("li", {}, b)));
    if (found.length) show(found[0], buttons[0]);
    else $("session").replaceChildren(el("p", { textContent: "Nessuna sessione trovata: cambia la ricerca." }));
  }

  $("banner").hidden = !SITE.mock;
  $("filter").addEventListener("input", render);
  render();
})();
