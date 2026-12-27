"use strict";
(() => {
  const FPS = 24;            // frequenza dei keyframe (da confermare col Modulo A)
  const SENSOR_MM = 36;      // sensore Blender, lato lungo (fit "Auto")
  const $ = (id) => document.getElementById(id);
  const mv = $("mv"), play = $("play"), time = $("time");
  let view = null, keys = [], frame = 0, raf = 0, ready = false;

  const lerp = (a, b, t) => a + (b - a) * t;
  const mix = (a, b, t) => a.map((v, i) => lerp(v, b[i], t));

  function poseAt(f) {
    const next = keys.findIndex((k) => k.frame >= f);
    if (next === 0) return keys[0];
    if (next < 0) return keys[keys.length - 1];
    const a = keys[next - 1], b = keys[next], t = (f - a.frame) / (b.frame - a.frame);
    return { position: mix(a.position, b.position, t), target: mix(a.target, b.target, t),
      focal_mm: lerp(a.focal_mm, b.focal_mm, t) };
  }

  // Blender (x, y, z), Z in alto -> glTF (x, z, -y), Y in alto.
  const toGltf = ([x, y, z]) => [x, z, -y];

  function apply(pose) {
    const p = toGltf(pose.position), t = toGltf(pose.target);
    const [dx, dy, dz] = p.map((v, i) => v - t[i]);
    const r = Math.hypot(dx, dy, dz) || 0.001;
    const theta = Math.atan2(dx, dz), phi = Math.acos(Math.max(-1, Math.min(1, dy / r)));
    // FOV verticale della camera Blender, per il formato del render.
    const half = (SENSOR_MM / 2) / pose.focal_mm / Math.max(view.aspect, 1);
    // model-viewer allarga il FOV se il riquadro e' piu' stretto del modello: si compensa.
    const widen = Math.max(1, mv.getIdealAspect() / (mv.clientWidth / mv.clientHeight));
    mv.cameraTarget = t.map((v) => `${v}m`).join(" ");
    mv.cameraOrbit = `${theta}rad ${phi}rad ${r}m`;
    mv.fieldOfView = `${2 * Math.atan(half / widen) * 180 / Math.PI}deg`;
    mv.jumpCameraToGoal();
  }

  function seek(f) {
    frame = f;
    time.value = f;
    $("frame").textContent = keys.length > 1 ? `${Math.round(f)} (${((f - keys[0].frame) / FPS).toFixed(1)} s)` : "";
    if (ready) apply(poseAt(f));
  }

  function stop() {
    cancelAnimationFrame(raf);
    raf = 0;
    play.textContent = "Play";
  }

  function start() {
    const end = keys[keys.length - 1].frame;
    const from = frame >= end ? keys[0].frame : frame;
    let origin = null;
    play.textContent = "Pausa";
    const step = (now) => {
      origin ??= now;
      const f = Math.min(end, from + (now - origin) / 1000 * FPS);
      seek(f);
      if (f < end) raf = requestAnimationFrame(step);
      else stop();
    };
    raf = requestAnimationFrame(step);
  }

  function enable() {
    const animated = ready && keys.length > 1;
    play.disabled = time.disabled = !animated;
    $("reset").disabled = !ready;
  }

  const cell = (text) => Object.assign(document.createElement("td"), { textContent: text });
  const vec = (v) => v.map((n) => n.toFixed(2)).join(", ");

  function loadScript(name) {
    return new Promise((resolve, reject) => {
      if (window.GLB?.[name]) return resolve();
      const script = document.createElement("script");
      script.src = `data/glb/${name}.js`;
      script.onload = resolve;
      script.onerror = reject;
      document.head.append(script);
    });
  }

  async function showTurn() {
    stop();
    ready = false;
    const turn = SITE.sessions[$("session").value].turns[$("turn").value];
    const current = view = turn.view;
    const flythrough = view.keyframes.length > 0;
    keys = flythrough ? [...view.keyframes].sort((a, b) => a.frame - b.frame) : [{ frame: 0, ...view.camera }];
    time.min = keys[0].frame;
    time.max = keys[keys.length - 1].frame;
    mv.style.aspectRatio = view.aspect;
    mv.removeAttribute("src");
    enable();
    $("keys").replaceChildren(...view.keyframes.map((k) => {
      const row = document.createElement("tr");
      row.append(cell(k.frame), cell(vec(k.position)), cell(vec(k.target)), cell(k.focal_mm));
      row.addEventListener("click", () => { stop(); seek(k.frame); });
      return row;
    }));
    seek(keys[0].frame);
    $("message").textContent = !view.glb ? "Modello 3D non incluso per questo turno."
      : flythrough ? "" : "Nessun keyframe: vista del render, navigazione libera col mouse.";
    if (!view.glb) return;
    try {
      await loadScript(view.glb);
    } catch {
      $("message").textContent = "File del modello mancante: rigenera il sito.";
      return;
    }
    if (current === view) mv.src = `data:model/gltf-binary;base64,${GLB[view.glb]}`;
  }

  mv.addEventListener("load", () => { ready = true; enable(); seek(frame); });
  mv.addEventListener("error", () => { $("message").textContent = "Il modello 3D non si può leggere."; });
  mv.addEventListener("camera-change", (e) => { if (e.detail.source === "user-interaction") stop(); });
  play.addEventListener("click", () => (raf ? stop() : start()));
  $("reset").addEventListener("click", () => { stop(); seek(keys[0].frame); });
  time.addEventListener("input", () => { stop(); seek(Number(time.value)); });
  window.addEventListener("resize", () => { if (!raf) seek(frame); });

  const option = (text, value) => new Option(text, value);
  function showSession() {
    const turns = SITE.sessions[$("session").value].turns;
    $("turn").replaceChildren(...turns.map((t, i) => option(`Turno ${t.turn}: ${t.command}`, i)));
    $("turn").value = turns.length - 1;
    showTurn();
  }
  $("banner").hidden = !SITE.mock;
  $("session").replaceChildren(...SITE.sessions.map((s, i) => option(s.id, i)));
  $("session").addEventListener("change", showSession);
  $("turn").addEventListener("change", showTurn);
  showSession();
})();
