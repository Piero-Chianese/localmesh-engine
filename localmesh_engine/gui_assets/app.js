(function () {
  "use strict";

  const $ = (sel) => document.querySelector(sel);
  const $$ = (sel) => Array.from(document.querySelectorAll(sel));

  const state = {
    mode: "single",
    tier: "standard",
    info: null,
    images: {}, // role -> { name, dataUrl?, serverPath? }
    activeItem: null,
    activeVersion: "final", // "final" | "ai"
    lastPreviewSeq: 0,
    lastJobIdFinished: null,
    pollingTimer: null,
  };

  let viewer = null;

  function setStatusBadge(status) {
    const badge = $("#statusBadge");
    badge.className = "badge " + (
      status === "running" ? "badge-running" :
      status === "done" ? "badge-done" :
      status === "error" ? "badge-error" : "badge-idle"
    );
    badge.textContent =
      status === "running" ? "IN CORSO" :
      status === "done" ? "COMPLETATO" :
      status === "error" ? "ERRORE" :
      status === "cancelled" ? "ANNULLATO" : "PRONTO";
  }

  function formatDuration(sec) {
    const s = Math.max(0, Math.round(sec || 0));
    if (s < 60) return `${s}s`;
    const m = Math.floor(s / 60);
    return `${m}m ${s % 60}s`;
  }

  function setMode(mode) {
    state.mode = mode;
    $("#modeSingle").classList.toggle("active", mode === "single");
    $("#modeMulti").classList.toggle("active", mode === "multiview");
    const grid = $("#dropGrid");
    grid.classList.toggle("single", mode === "single");
    grid.classList.toggle("multi", mode === "multiview");
    $$(".mv-only").forEach((el) => el.classList.toggle("hidden", mode !== "multiview"));
    $("#mvHint").classList.toggle("hidden", mode !== "multiview");
  }

  function readFileAsDataUrl(file) {
    return new Promise((resolve, reject) => {
      const r = new FileReader();
      r.onload = () => resolve(r.result);
      r.onerror = () => reject(new Error("Lettura file fallita"));
      r.readAsDataURL(file);
    });
  }

  function updateSlotUi(role, previewSrc) {
    const slot = document.querySelector(`.drop-slot[data-role="${role}"]`);
    if (!slot) return;
    const img = slot.querySelector(".slot-preview");
    const empty = slot.querySelector(".slot-empty");
    const clearBtn = slot.querySelector(".slot-clear");
    if (previewSrc) {
      img.src = previewSrc;
      img.classList.remove("hidden");
      empty.classList.add("hidden");
      clearBtn.classList.remove("hidden");
    } else {
      img.src = "";
      img.classList.add("hidden");
      empty.classList.remove("hidden");
      clearBtn.classList.add("hidden");
    }
  }

  async function assignFileToSlot(role, file) {
    if (!file || !file.type.startsWith("image/")) return;
    const dataUrl = await readFileAsDataUrl(file);
    state.images[role] = { name: file.name, dataUrl };
    updateSlotUi(role, dataUrl);
  }

  function bindDropSlots() {
    $$(".drop-slot").forEach((slot) => {
      const role = slot.dataset.role;
      const input = slot.querySelector("input[type='file']");
      const clearBtn = slot.querySelector(".slot-clear");

      input.addEventListener("change", () => {
        if (input.files && input.files[0]) assignFileToSlot(role, input.files[0]);
      });

      clearBtn.addEventListener("click", (e) => {
        e.preventDefault();
        e.stopPropagation();
        delete state.images[role];
        input.value = "";
        updateSlotUi(role, null);
      });

      slot.addEventListener("dragover", (e) => {
        e.preventDefault();
        slot.classList.add("dragover");
      });
      slot.addEventListener("dragleave", () => slot.classList.remove("dragover"));
      slot.addEventListener("drop", (e) => {
        e.preventDefault();
        slot.classList.remove("dragover");
        const f = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
        if (f) assignFileToSlot(role, f);
      });
    });
  }

  function renderTiers(tiers) {
    const wrap = $("#tierGrid");
    wrap.innerHTML = "";
    tiers.forEach((t) => {
      const card = document.createElement("button");
      card.type = "button";
      card.className = "tier-card" + (state.tier === t.id ? " selected" : "");
      card.disabled = !t.supported;
      card.innerHTML = `
        <div class="tier-name"><span>${t.label}</span><span>${t.grid}</span></div>
        <div class="tier-specs">${(t.faces / 1000).toFixed(0)}k facce · ${t.steps} step · ${(t.texture_size / 1024).toFixed(0)}K</div>
        <div class="tier-desc">${t.description}</div>
      `;
      card.addEventListener("click", () => {
        state.tier = t.id;
        $$(".tier-card").forEach((c) => c.classList.remove("selected"));
        card.classList.add("selected");
      });
      wrap.appendChild(card);
    });
  }

  async function loadModelIntoViewer(url, titleText, metaItem, version) {
    if (!viewer || !url) return;
    $("#viewerPlaceholder").classList.add("hidden");
    $("#viewerLoading").classList.remove("hidden");
    try {
      const info = await viewer.loadUrl(url);
      $("#viewerTitle").textContent = titleText || "Modello 3D";
      const stats = [];
      if (metaItem && metaItem.faces) stats.push(`${Number(metaItem.faces).toLocaleString("it-IT")} facce`);
      else if (info.triangles) stats.push(`${info.triangles.toLocaleString("it-IT")} triangoli`);
      if (metaItem && metaItem.file_size_mb) stats.push(`${metaItem.file_size_mb} MB`);
      if (metaItem && metaItem.duration_s) stats.push(`${metaItem.duration_s}s`);
      if (metaItem && metaItem.peak_vram_gb) stats.push(`picco ${metaItem.peak_vram_gb} GB`);
      if (metaItem && metaItem.seed !== undefined && metaItem.seed !== "") stats.push(`seed ${metaItem.seed}`);
      $("#meshStats").textContent = stats.join(" · ") || "Caricato nel viewport";

      const dl = $("#btnDownloadGlb");
      dl.href = url + (url.includes("?") ? "&" : "?") + "download=1";
      dl.classList.remove("hidden");

      const folderBtn = $("#btnOpenResultFolder");
      if (metaItem && (metaItem.folder || metaItem.dir)) {
        folderBtn.dataset.folder = metaItem.folder || metaItem.dir;
        folderBtn.classList.remove("hidden");
      } else {
        folderBtn.classList.add("hidden");
      }

      const hasAi = !!(metaItem && metaItem.glb_ai_url);
      $("#btnVerFinal").classList.toggle("hidden", !hasAi);
      $("#btnVerAi").classList.toggle("hidden", !hasAi);
      $("#btnVerFinal").classList.toggle("active", version !== "ai");
      $("#btnVerAi").classList.toggle("active", version === "ai");
    } catch (err) {
      $("#errorBox").textContent = `Errore caricamento viewer 3D: ${err.message}`;
      $("#errorBox").classList.remove("hidden");
    } finally {
      $("#viewerLoading").classList.add("hidden");
    }
  }

  function selectLibraryItem(item, el) {
    state.activeItem = item;
    state.activeVersion = "final";
    $$(".lib-item").forEach((c) => c.classList.remove("active"));
    if (el) el.classList.add("active");
    loadModelIntoViewer(item.glb_url, `${item.name} · ${item.tier || ""}`, item, "final");
  }

  async function refreshLibrary(autoSelectLatest = false) {
    const resp = await fetch("/api/library");
    const data = await resp.json();
    $("#libraryPath").textContent = data.output_root || "";
    const list = $("#libraryList");
    list.innerHTML = "";
    const items = data.items || [];
    if (!items.length) {
      list.innerHTML = `<div class="muted-path">Nessun modello trovato in ${data.output_root}</div>`;
      return;
    }
    items.forEach((item, idx) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "lib-item";
      const thumbHtml = item.thumbnail_url
        ? `<img class="lib-thumb" src="${item.thumbnail_url}" alt="${item.name}" loading="lazy" />`
        : `<div class="lib-thumb-empty">Nessuna miniatura</div>`;
      const metaBits = [item.tier || "", `${item.file_size_mb} MB`];
      if (item.faces) metaBits.push(`${Math.round(item.faces / 1000)}k`);
      btn.innerHTML = `
        ${thumbHtml}
        <div class="lib-meta">
          <div class="lib-name" title="${item.name}">${item.name}</div>
          <div class="lib-sub">${metaBits.filter(Boolean).join(" · ")} · ${item.mtime}</div>
        </div>
      `;
      btn.addEventListener("click", () => selectLibraryItem(item, btn));
      list.appendChild(btn);
      if (autoSelectLatest && idx === 0 && !state.activeItem) {
        selectLibraryItem(item, btn);
      }
    });
  }

  async function pollState() {
    try {
      const resp = await fetch("/api/state");
      const job = await resp.json();
      setStatusBadge(job.status);
      $("#stageLabel").textContent = job.stage_label || "Pronto";
      const pct = Math.round((job.progress || 0) * 100);
      $("#progressFill").style.width = `${pct}%`;
      $("#pctLabel").textContent = `${pct}%`;
      $("#elapsedLabel").textContent = formatDuration(job.elapsed_s);

      const running = job.status === "running";
      $("#btnGenerate").disabled = running;
      $("#btnCancel").classList.toggle("hidden", !running);

      const errBox = $("#errorBox");
      if (job.error) {
        errBox.textContent = job.error;
        errBox.classList.remove("hidden");
      } else if (running) {
        errBox.classList.add("hidden");
      }

      const notesBox = $("#notesBox");
      if (job.notes && job.notes.length) {
        notesBox.textContent = job.notes.join("\n");
        notesBox.classList.remove("hidden");
      } else if (running) {
        notesBox.classList.add("hidden");
      }

      if (job.logs && job.logs.length) {
        const pre = $("#logConsole");
        pre.textContent = job.logs.join("\n");
        pre.scrollTop = pre.scrollHeight;
      }

      if (running && job.preview_url && job.preview_seq > state.lastPreviewSeq) {
        state.lastPreviewSeq = job.preview_seq;
        loadModelIntoViewer(job.preview_url, `Anteprima live (${job.preview_kind})`, null, "final");
      }

      if (job.status === "done" && job.result && state.lastJobIdFinished !== job.id) {
        state.lastJobIdFinished = job.id;
        state.activeItem = job.result;
        state.activeVersion = "final";
        await refreshLibrary(false);
        loadModelIntoViewer(
          job.result.glb_url,
          `${job.result.project} · ${job.result.tier}`,
          job.result,
          "final"
        );
      }
    } catch (e) {
      // Ignore transient poll errors on server stop
    }
  }

  async function init() {
    try {
      viewer = new window.PiChiGlbViewer($("#glCanvas"));
    } catch (err) {
      $("#viewerPlaceholder").textContent = err.message;
    }

    bindDropSlots();

    $("#modeSingle").addEventListener("click", () => setMode("single"));
    $("#modeMulti").addEventListener("click", () => setMode("multiview"));

    $("#btnRandSeed").addEventListener("click", () => {
      $("#seedInput").value = Math.floor(Math.random() * 999999);
    });

    $("#btnLoadSamurai").addEventListener("click", async () => {
      const resp = await fetch("/api/example/samurai");
      const data = await resp.json();
      if (data.error) {
        $("#errorBox").textContent = data.error;
        $("#errorBox").classList.remove("hidden");
        return;
      }
      setMode("multiview");
      for (const role of ["front", "right", "left", "back"]) {
        if (data[role]) {
          state.images[role] = { name: data[role].name, serverPath: data[role].serverPath };
          updateSlotUi(role, data[role].url);
        }
      }
      if (!$("#projectName").value) $("#projectName").value = "samurai_pichi";
    });

    $("#btnGenerate").addEventListener("click", async () => {
      $("#errorBox").classList.add("hidden");
      if (!state.images.front) {
        $("#errorBox").textContent = "Carica almeno la foto frontale prima di avviare.";
        $("#errorBox").classList.remove("hidden");
        return;
      }
      if (state.mode === "multiview" && (!state.images.right || !state.images.left || !state.images.back)) {
        $("#errorBox").textContent = "In modalità 4 Viste servono tutte e 4 le immagini (Fronte, Destra, Sinistra, Retro).";
        $("#errorBox").classList.remove("hidden");
        return;
      }

      const payload = {
        mode: state.mode,
        tier: state.tier,
        project_name: $("#projectName").value,
        output_root: $("#outputRootInput").value,
        seed: Number($("#seedInput").value),
        projection_texture: $("#projectionCheck").checked,
        bake_normal_map: $("#normalBakeCheck").checked,
        up_axis: $("#upAxis").value,
        transparency: $("#transparencySelect").value,
        real_size_mm: $("#realSizeInput").value,
        images: state.images,
      };

      state.lastPreviewSeq = 0;
      const resp = await fetch("/api/generate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const res = await resp.json();
      if (!resp.ok) {
        $("#errorBox").textContent = res.error || "Errore avvio generazione";
        $("#errorBox").classList.remove("hidden");
        return;
      }
      pollState();
    });

    $("#btnCancel").addEventListener("click", async () => {
      await fetch("/api/cancel", { method: "POST", body: "{}" });
      pollState();
    });

    $("#btnOpenOutputRoot").addEventListener("click", async () => {
      await fetch("/api/open-folder", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ path: $("#outputRootInput").value || (state.info && state.info.output_root) }),
      });
    });

    $("#btnOpenResultFolder").addEventListener("click", async () => {
      const f = $("#btnOpenResultFolder").dataset.folder;
      if (!f) return;
      await fetch("/api/open-folder", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ path: f }),
      });
    });

    $("#btnRefreshLib").addEventListener("click", () => refreshLibrary(false));

    $$("[data-render]").forEach((btn) => {
      btn.addEventListener("click", () => {
        $$("[data-render]").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        if (viewer) viewer.setRenderMode(btn.dataset.render);
      });
    });

    $$("[data-cam]").forEach((btn) => {
      btn.addEventListener("click", () => {
        if (viewer) viewer.setCameraPreset(btn.dataset.cam);
      });
    });

    $("#btnResetCam").addEventListener("click", () => { if (viewer) viewer.setCameraPreset("reset"); });
    $("#btnAutoRotate").addEventListener("click", () => {
      if (!viewer) return;
      viewer.autoRotate = !viewer.autoRotate;
      $("#btnAutoRotate").classList.toggle("active", viewer.autoRotate);
    });

    $("#btnVerFinal").addEventListener("click", () => {
      if (!state.activeItem) return;
      state.activeVersion = "final";
      const label = state.activeItem.name || state.activeItem.project || "Modello";
      loadModelIntoViewer(state.activeItem.glb_url, `${label} · Finale`, state.activeItem, "final");
    });

    $("#btnVerAi").addEventListener("click", () => {
      if (!state.activeItem || !state.activeItem.glb_ai_url) return;
      state.activeVersion = "ai";
      const label = state.activeItem.name || state.activeItem.project || "Modello";
      loadModelIntoViewer(state.activeItem.glb_ai_url, `${label} · Solo AI`, state.activeItem, "ai");
    });

    const infoResp = await fetch("/api/info");
    state.info = await infoResp.json();
    const g = state.info.gpu || {};
    $("#gpuText").textContent = `${g.name || "GPU"} · ${g.total_vram_gb || "?"} GB · Multivista ${state.info.multiview_ready ? "OK" : "assente"}`;
    $("#outputRootInput").value = state.info.output_root || "";
    if (!state.info.samurai_ready) $("#btnLoadSamurai").classList.add("hidden");
    renderTiers(state.info.tiers || []);

    await refreshLibrary(true);
    await pollState();
    state.pollingTimer = setInterval(pollState, 650);
  }

  window.addEventListener("DOMContentLoaded", init);
})();
