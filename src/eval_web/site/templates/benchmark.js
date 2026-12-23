"use strict";
(() => {
  const $ = (id) => document.getElementById(id);
  const el = (tag, props = {}, ...children) => {
    const node = Object.assign(document.createElement(tag), props);
    node.append(...children.filter(Boolean));
    return node;
  };
  const MODES = { baseline: "Senza VLM", verified: "Con VLM" };
  const OUTCOMES = { recovered: "Recuperate dal VLM", worsened: "Peggiorate dal VLM",
    both_ok: "Riuscite in entrambe", both_failed: "Fallite in entrambe", unpaired: "Senza confronto" };
  const pct = (v) => (v == null ? "n/d" : `${(v * 100).toFixed(1)}%`);
  const num = (v) => (v == null ? "n/d" : v.toFixed(2));
  const table = (head, rows) => el("table", {},
    el("thead", {}, el("tr", {}, ...head.map((h) => el("th", { textContent: h })))),
    el("tbody", {}, ...rows.map((cells) => el("tr", {}, ...cells.map((c) => el("td", { textContent: c }))))));
  const missing = (text) => el("p", { className: "off", textContent: `Non disponibile. ${text}` });

  const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  Chart.defaults.color = css("--muted");
  Chart.defaults.borderColor = css("--line");
  const COLORS = [css("--muted"), css("--accent")];
  const chart = (canvas, type, labels, series, y = {}) => new Chart(canvas, {
    type,
    data: { labels, datasets: series.map(([label, data], i) =>
      ({ label, data, backgroundColor: COLORS[i], borderColor: COLORS[i] })) },
    options: { animation: false, scales: { y: { beginAtZero: true, ...y } } },
  });

  function benchmark(b) {
    const modes = Object.keys(MODES).filter((m) => b.summary[m]);
    const ROWS = [
      ["Relazioni soddisfatte (RSR)", (s) => pct(s.rsr)],
      ["Scene con tutte le relazioni", (s) => pct(s.scene_success)],
      ["Scene del tutto corrette", (s) => pct(s.full_success)],
      ["Tentativi per turno", (s) => num(s.attempts_per_turn)],
      ["Secondi per turno", (s) => num(s.seconds_per_turn)],
      ["Asset mock", (s) => pct(s.mock_share)],
      ["Esecuzioni incomplete", (s) => `${s.incomplete} su ${s.runs}`],
      ["Verifiche VLM saltate", (s) => s.vlm_skipped],
    ];
    $("kpi").replaceChildren(table(["Metrica", ...modes.map((m) => MODES[m])],
      ROWS.map(([name, value]) => [name, ...modes.map((m) => value(b.summary[m]))])));
    $("paired").textContent = `Recuperate dal VLM: ${b.paired.recovered.length}. Peggiorate: ` +
      `${b.paired.worsened.length}. McNemar esatto p = ${b.paired.mcnemar_p.toFixed(4)}.`;

    const groups = { ...b.by_category, insidiose: b.trap_scenes };
    chart($("categories"), "bar", Object.keys(groups), modes.map((m) => [MODES[m],
      Object.values(groups).map((g) => (g[m]?.rsr == null ? null : g[m].rsr * 100))]), { max: 100 });
    const bins = [...new Set(modes.flatMap((m) => Object.keys(b.summary[m].attempts_histogram)))].sort((x, y) => x - y);
    chart($("attempts"), "bar", bins, modes.map((m) => [MODES[m],
      bins.map((k) => b.summary[m].attempts_histogram[k] || 0)]));

    const outcomeOf = (id) => Object.keys(OUTCOMES).find((k) => b.paired[k].includes(id));
    const scenes = [...new Set(b.runs.map((r) => r.scene_id))].sort();
    const runsOf = (id) => b.runs.filter((r) => r.scene_id === id);
    const score = (runs) => {
      const all = runs.flatMap((r) => r.relations);
      return all.length ? `${all.filter((r) => r.status === "satisfied").length}/${all.length}` : "-";
    };

    function runCard(run) {
      const session = SITE.sessions.find((s) => s.id === `${run.scene_id}-${run.mode === "verified" ? "ver" : "base"}-r${run.repeat}`
        && s.source === run.source);
      const last = session?.turns.at(-1).attempts.at(-1);
      const v = last?.verdict;
      return el("article", { className: "attempt" },
        el("h3", { textContent: `${MODES[run.mode]}, ripetizione ${run.repeat}` }),
        !run.completed && el("p", { className: "error", textContent: "Esecuzione incompleta." }),
        last?.render ? el("img", { src: last.render, alt: `Render finale di ${run.scene_id}` })
          : el("p", { textContent: "Render non incluso." }),
        el("ul", {}, ...run.relations.map((r) => el("li", {
          className: r.status === "satisfied" ? "valid" : "invalid",
          textContent: `${r.status === "satisfied" ? "✔" : "✘"} ${r.subject} ${r.relation} ${r.target}: ${r.detail}` }))),
        v?.suggestion && el("p", { textContent: `Feedback del VLM: ${v.suggestion}` }),
        v?.status === "valid" && el("p", { textContent: "Feedback del VLM: scena valida." }));
    }

    function show(id) {
      $("detail").replaceChildren(...runsOf(id).map(runCard));
      $("detail").scrollIntoView({ block: "nearest" });
    }

    function filter() {
      const found = scenes.filter((id) =>
        (!$("category").value || runsOf(id)[0].category === $("category").value) &&
        (!$("outcome").value || outcomeOf(id) === $("outcome").value));
      const node = table(["Scena", "Categoria", ...modes.map((m) => MODES[m]), "Esito"],
        found.map((id) => [id, runsOf(id)[0].category,
          ...modes.map((m) => score(runsOf(id).filter((r) => r.mode === m))), OUTCOMES[outcomeOf(id)]]));
      node.querySelectorAll("tbody tr").forEach((row, i) => {
        const button = el("button", { type: "button", textContent: found[i] });
        row.firstChild.replaceChildren(button);
        row.addEventListener("click", () => show(found[i]));
      });
      $("scenes").replaceChildren(found.length ? node : el("p", { textContent: "Nessuna scena con questi filtri." }));
      $("detail").replaceChildren();
    }

    $("category").replaceChildren(new Option("Tutte le categorie", ""),
      ...Object.keys(b.by_category).map((c) => new Option(c)));
    $("outcome").replaceChildren(new Option("Tutti gli esiti", ""),
      ...Object.entries(OUTCOMES).map(([k, text]) => new Option(text, k)));
    $("category").addEventListener("change", filter);
    $("outcome").addEventListener("change", filter);
    filter();
  }

  function calibration(c) {
    if (!c) return $("calibration").replaceChildren(missing("Esegui il comando calibrate e rigenera il sito."));
    const row = (name, s) => [name, pct(s.precision), pct(s.recall), pct(s.f1), pct(s.accuracy)];
    $("calibration").replaceChildren(
      el("p", { textContent: `Modello ${c.model}: ${c.n_evaluated} casi valutati su ${c.n_cases}. ` +
        `Oggetti mancanti trovati: ${c.missing_objects.found}/${c.missing_objects.expected}, ` +
        `falsi allarmi: ${c.missing_objects.false_alarms}.` }),
      el("div", { className: "scroll" }, table(["Errore rilevato", "Precision", "Recall", "F1", "Accuracy"],
        [row("Relazioni", c.relations), row("Scene non valide", c.scene_validity)])));
  }

  function clip(c) {
    if (!c) return $("clip").replaceChildren(missing("Passa le metriche del Modulo C con --clip-metrics."));
    const canvas = el("canvas");
    $("clip").replaceChildren(
      table(["Modello", "Recall@1", "Recall@5"], [["zero_shot", "Zero-shot"], ["fine_tuned", "Fine-tuned"]]
        .map(([key, name]) => [name, pct(c.recall[key]?.["R@1"]), pct(c.recall[key]?.["R@5"])])),
      el("div", { className: "charts" }, el("section", {}, el("h3", { textContent: "Loss per epoca" }), canvas)));
    chart(canvas, "line", c.epochs.map((e) => e.epoch),
      [["Train", c.epochs.map((e) => e.train_loss)], ["Validation", c.epochs.map((e) => e.val_loss)]]);
  }

  $("banner").hidden = !SITE.mock;
  $("empty").hidden = !!BENCH.benchmark;
  $("bench").hidden = !BENCH.benchmark;
  if (BENCH.benchmark) benchmark(BENCH.benchmark);
  calibration(BENCH.calibration);
  clip(BENCH.clip);
})();
