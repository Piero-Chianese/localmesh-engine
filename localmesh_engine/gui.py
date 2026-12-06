"""PiChi Studio — Local Web Workbench for LocalMesh Engine."""

from __future__ import annotations

import argparse
import base64
import json
import logging
import mimetypes
import os
import re
import shutil
import socket
import threading
import time
import urllib.parse
import webbrowser
from dataclasses import asdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

log = logging.getLogger("localmesh_engine.gui")

_ASSETS_DIR = Path(__file__).resolve().parent / "gui_assets"
_REPO_ROOT = Path(__file__).resolve().parent.parent
_EXAMPLES_DIR = _REPO_ROOT / "examples"

_STAGE_IT = {
    "loading models": "Caricamento modelli AI",
    "models ready": "Modelli pronti",
    "reading reference": "Lettura foto di riferimento",
    "cutting out the subject": "Scontorno soggetto (BiRefNet)",
    "checking the two profiles": "Analisi profili e angoli (DA3)",
    "generating shape": "Generazione geometria 3D",
    "cleaning the mesh": "Pulizia mesh",
    "filling holes": "Chiusura fori",
    "remeshing": "Remaillage Dual Contouring",
    "removing debris": "Rimozione frammenti isolati",
    "decimating": "Ottimizzazione poligoni",
    "closing cavities": "Chiusura cavità",
    "texturing": "Preparazione texturing",
    "encodage de la forme": "Codifica superficie per texture",
    "échantillonnage de la texture": "Sintesi texture PBR",
    "projection de la photo": "Proiezione dettagli dalle foto",
    "finishing": "Esportazione GLB",
    "rendering the thumbnail": "Rendering miniatura",
    "done": "Completato",
}

_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _translate_stage(stage: str) -> str:
    return _STAGE_IT.get(stage.strip().lower(), stage)


def _slugify(name: str, fallback: str = "modello") -> str:
    cleaned = _SAFE_NAME_RE.sub("_", (name or "").strip()).strip("._-")
    return cleaned[:64] or fallback


def _decode_image_payload(item: dict[str, Any], dest_dir: Path, role: str, allowed_roots: list[Path]) -> Path:
    server_path = item.get("serverPath")
    if server_path:
        p = Path(server_path).resolve()
        if not any(p == r or r in p.parents for r in allowed_roots):
            raise ValueError(f"Percorso immagine non consentito: {p}")
        if not p.is_file():
            raise FileNotFoundError(f"Immagine non trovata: {p}")
        return p

    data_url = item.get("dataUrl") or ""
    if not data_url:
        raise ValueError(f"Immagine '{role}' mancante")
    if "," in data_url:
        header, b64 = data_url.split(",", 1)
    else:
        header, b64 = "image/png", data_url
    ext = ".png"
    if "jpeg" in header or "jpg" in header:
        ext = ".jpg"
    elif "webp" in header:
        ext = ".webp"
    raw = base64.b64decode(b64, validate=True)
    if len(raw) > 40 * 1024 * 1024:
        raise ValueError(f"Immagine '{role}' troppo grande (max 40 MB)")
    out = dest_dir / f"{role}{ext}"
    out.write_bytes(raw)
    return out


class _StudioBackend:
    """Thread-safe controller bridging HTTP handlers and the single-GPU Engine."""

    def __init__(self, output_root: Path):
        self.output_root = output_root.resolve()
        self.output_root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._engine = None
        self._cancel_event = threading.Event()
        self._worker: threading.Thread | None = None
        self._job_counter = 0
        self._preview_dir = self.output_root / ".pichi_previews"
        self._job: dict[str, Any] = {
            "id": None,
            "status": "idle",
            "stage": "",
            "stage_label": "Pronto",
            "progress": 0.0,
            "started_at": None,
            "finished_at": None,
            "elapsed_s": 0.0,
            "mode": "single",
            "tier": "standard",
            "output_dir": None,
            "preview_kind": None,
            "preview_url": None,
            "preview_seq": 0,
            "result": None,
            "error": None,
            "notes": [],
            "logs": [],
        }
        self._info_cache: dict[str, Any] | None = None

    def _allowed_roots(self) -> list[Path]:
        roots = [self.output_root]
        if _EXAMPLES_DIR.is_dir():
            roots.append(_EXAMPLES_DIR.resolve())
        return roots

    def is_allowed_path(self, path: Path) -> bool:
        try:
            resolved = path.resolve()
        except OSError:
            return False
        return any(resolved == r or r in resolved.parents for r in self._allowed_roots())

    def file_url(self, path: Path | str) -> str:
        return "/api/file?path=" + urllib.parse.quote(str(Path(path).resolve()), safe="")

    def system_info(self) -> dict[str, Any]:
        if self._info_cache is not None:
            return self._info_cache
        from . import config

        try:
            gpu = config.gpu_report().as_dict()
            vram_gb = float(gpu["total_vram_gb"])
        except Exception as exc:
            gpu = {"name": f"GPU non rilevata ({exc})", "total_vram_gb": 0.0, "compute_capability": "?", "cuda": "?"}
            vram_gb = 0.0

        tiers = []
        tier_meta = {
            "draft": ("Draft", "Veloce per testare silhouette e pose"),
            "standard": ("Standard", "Miglior equilibrio tra qualità e tempo"),
            "high": ("High", "Massimo dettaglio e 250k facce su 8 GB"),
            "max": ("Extreme", "Richiede 24 GB VRAM (griglia 1536)"),
        }
        for key in ("draft", "standard", "high", "max"):
            r = config.PALIERS[key]
            label, desc = tier_meta[key]
            tiers.append({
                "id": key,
                "label": label,
                "description": desc,
                "grid": 1536 if r.pipeline_type.startswith("1536") else int(r.pipeline_type),
                "steps": r.steps_shape,
                "texture_size": r.texture_size,
                "faces": r.faces,
                "supported": config.palier_tenable(key, vram_gb) if vram_gb > 0 else (key != "max"),
                "vram_min_gb": r.vram_min_gb,
            })

        mv_ready = False
        try:
            from .multivue import Poids
            mv_ready = Poids.depuis(config.MODELS_ROOT).pretes()
        except Exception:
            pass

        samurai_ready = (_EXAMPLES_DIR / "samurai" / "front.png").is_file()
        self._info_cache = {
            "studio": "PiChi Studio",
            "engine_version": "1.2.0",
            "gpu": gpu,
            "models_root": str(config.MODELS_ROOT),
            "output_root": str(self.output_root),
            "multiview_ready": mv_ready,
            "samurai_ready": samurai_ready,
            "tiers": tiers,
        }
        return self._info_cache

    def samurai_paths(self) -> dict[str, dict[str, str]]:
        base = _EXAMPLES_DIR / "samurai"
        roles: dict[str, dict[str, str]] = {}
        for key, fname in (("front", "front.png"), ("right", "right.png"), ("left", "left.png"), ("back", "back.png")):
            p = base / fname
            if not p.is_file():
                raise FileNotFoundError(f"Esempio non trovato: {p}")
            roles[key] = {"url": self.file_url(p), "serverPath": str(p.resolve()), "name": fname}
        return roles

    def state_snapshot(self) -> dict[str, Any]:
        with self._lock:
            snap = json.loads(json.dumps(self._job))
        if snap["status"] == "running" and snap["started_at"] is not None:
            snap["elapsed_s"] = round(time.time() - snap["started_at"], 1)
        return snap

    def _append_log(self, msg: str) -> None:
        with self._lock:
            logs = self._job["logs"]
            stamp = time.strftime("%H:%M:%S")
            logs.append(f"[{stamp}] {msg}")
            if len(logs) > 80:
                del logs[:-80]

    def cancel_job(self) -> bool:
        with self._lock:
            if self._job["status"] != "running":
                return False
            self._cancel_event.set()
            self._job["stage_label"] = "Annullamento richiesto..."
        self._append_log("Annullamento richiesto dall'utente.")
        return True

    def start_job(self, payload: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            if self._job["status"] == "running":
                raise RuntimeError("È già in corso una generazione. Attendi o annulla prima di avviarne un'altra.")

            mode = "multiview" if payload.get("mode") == "multiview" else "single"
            tier = str(payload.get("tier") or "standard")
            if tier not in ("draft", "standard", "high", "max"):
                raise ValueError(f"Tier non valido: {tier}")

            custom_out = (payload.get("output_root") or "").strip()
            base_out = Path(custom_out).resolve() if custom_out else self.output_root
            if custom_out:
                base_out.mkdir(parents=True, exist_ok=True)
                self.output_root = base_out

            proj_raw = (payload.get("project_name") or "").strip()
            stamp = time.strftime("%Y%m%d_%H%M%S")
            proj_name = _slugify(proj_raw, f"pichi_{stamp}")
            job_dir = base_out / proj_name
            if job_dir.exists() and any(job_dir.glob("model_*.glb")):
                job_dir = base_out / f"{proj_name}_{stamp}"
            job_dir.mkdir(parents=True, exist_ok=True)
            inputs_dir = job_dir / "_inputs"
            inputs_dir.mkdir(exist_ok=True)

            imgs = payload.get("images") or {}
            if not isinstance(imgs, dict) or "front" not in imgs:
                raise ValueError("Carica almeno la foto frontale.")

            allowed = self._allowed_roots()
            front_path = _decode_image_payload(imgs["front"], inputs_dir, "front", allowed)
            vues: dict[str, Path] = {}
            if mode == "multiview":
                role_map = (("droite", "right"), ("gauche", "left"), ("dos", "back"))
                for api_role, ui_role in role_map:
                    if ui_role not in imgs or not imgs[ui_role]:
                        raise ValueError("In modalità 4 Viste servono Fronte, Destra, Sinistra e Retro.")
                    vues[api_role] = _decode_image_payload(imgs[ui_role], inputs_dir, ui_role, allowed)

            seed_val = payload.get("seed", -1)
            seed = int(seed_val) if str(seed_val).strip() != "" else -1
            projection_texture = bool(payload.get("projection_texture", True))
            bake_normal_map = bool(payload.get("bake_normal_map", True))
            up_axis = "z" if payload.get("up_axis") == "z" else "y"
            transparency = str(payload.get("transparency") or "auto")
            if transparency not in ("auto", "opaque", "mask", "blend"):
                transparency = "auto"
            real_size_raw = payload.get("real_size_mm")
            real_size_mm = float(real_size_raw) if real_size_raw not in (None, "", 0, "0") else None

            self._job_counter += 1
            job_id = f"job-{self._job_counter}"
            self._cancel_event.clear()
            self._job = {
                "id": job_id,
                "status": "running",
                "stage": "starting",
                "stage_label": "Avvio generazione...",
                "progress": 0.01,
                "started_at": time.time(),
                "finished_at": None,
                "elapsed_s": 0.0,
                "mode": mode,
                "tier": tier,
                "output_dir": str(job_dir),
                "preview_kind": None,
                "preview_url": None,
                "preview_seq": 0,
                "result": None,
                "error": None,
                "notes": [],
                "logs": [f"[{time.strftime('%H:%M:%S')}] Job {job_id} avviato ({mode}, tier={tier}) in {job_dir}"],
            }

        params = {
            "job_id": job_id,
            "job_dir": job_dir,
            "front_path": front_path,
            "vues": vues,
            "tier": tier,
            "seed": seed,
            "projection_texture": projection_texture,
            "bake_normal_map": bake_normal_map,
            "up_axis": up_axis,
            "transparency": transparency,
            "real_size_mm": real_size_mm,
        }
        self._worker = threading.Thread(target=self._run_worker, args=(params,), daemon=True)
        self._worker.start()
        return {"job_id": job_id, "output_dir": str(job_dir)}

    def _run_worker(self, p: dict[str, Any]) -> None:
        from . import config
        from .pipeline import Engine, GenerateSettings, JobCancelled

        job_dir: Path = p["job_dir"]
        last_logged_stage = {"stage": None}

        def on_progress(stage: str, frac: float) -> None:
            label = _translate_stage(stage)
            with self._lock:
                self._job["stage"] = stage
                self._job["stage_label"] = label
                self._job["progress"] = round(float(frac), 4)
            if stage != last_logged_stage["stage"]:
                last_logged_stage["stage"] = stage
                self._append_log(f"{int(round(frac * 100)):3d}% · {label}")

        def on_preview(kind: str, path: Path) -> None:
            try:
                self._preview_dir.mkdir(parents=True, exist_ok=True)
                copy_path = self._preview_dir / f"{p['job_id']}_{kind}.glb"
                shutil.copy2(path, copy_path)
                url = self.file_url(copy_path) + f"&v={int(time.time() * 1000)}"
                with self._lock:
                    self._job["preview_kind"] = kind
                    self._job["preview_url"] = url
                    self._job["preview_seq"] += 1
                self._append_log(f"Anteprima intermedia pronta: {kind}")
            except Exception as exc:
                log.warning("Copia preview fallita: %s", exc)

        try:
            if not config.palier_tenable(p["tier"]):
                raise RuntimeError(f"Il tier '{p['tier']}' richiede più VRAM di quella disponibile sulla scheda.")

            if self._engine is None:
                self._engine = Engine()

            settings = GenerateSettings(
                images=[p["front_path"]],
                vues=p["vues"],
                detail=p["tier"],
                seed=p["seed"],
                projection_texture=p["projection_texture"],
                bake_normal_map=p["bake_normal_map"],
                up_axis=p["up_axis"],
                transparency=p["transparency"],
                real_size_mm=p["real_size_mm"],
            )
            res = self._engine.generate(
                settings,
                job_dir,
                progress=on_progress,
                should_cancel=self._cancel_event.is_set,
                on_preview=on_preview,
            )

            meta = {
                "studio": "PiChi Studio",
                "project": job_dir.name,
                "mode": "4 viste" if p["vues"] else "1 foto",
                "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "tier": res.detail,
                "seed": res.seed,
                "faces": res.faces,
                "vertices": res.vertices,
                "duration_s": round(res.duration_s, 1),
                "peak_vram_gb": round(res.peak_vram_gb, 2),
                "file_size_mb": round(res.file_size_mb, 2),
                "notes": res.notes,
                "glb": res.glb_path.name,
                "glb_ai": res.glb_ai.name if res.glb_ai else None,
                "thumbnail": res.thumbnail.name if res.thumbnail else None,
            }
            (job_dir / f"meta_{res.seed}.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

            res_payload = {
                **meta,
                "dir": str(job_dir),
                "glb_url": self.file_url(res.glb_path),
                "glb_ai_url": self.file_url(res.glb_ai) if res.glb_ai else None,
                "thumbnail_url": self.file_url(res.thumbnail) if res.thumbnail else None,
            }
            with self._lock:
                self._job["status"] = "done"
                self._job["progress"] = 1.0
                self._job["stage"] = "done"
                self._job["stage_label"] = "Completato"
                self._job["finished_at"] = time.time()
                self._job["elapsed_s"] = round(res.duration_s, 1)
                self._job["result"] = res_payload
                self._job["notes"] = res.notes
            self._append_log(f"Completato: {res.glb_path.name} ({res.faces:,} facce, {res.duration_s:.0f}s, {res.peak_vram_gb:.2f} GB)")

        except JobCancelled:
            with self._lock:
                self._job["status"] = "cancelled"
                self._job["stage_label"] = "Annullato"
                self._job["finished_at"] = time.time()
                if self._job["started_at"]:
                    self._job["elapsed_s"] = round(time.time() - self._job["started_at"], 1)
            self._append_log("Generazione annullata.")
        except Exception as exc:
            log.exception("Errore durante generazione GUI")
            with self._lock:
                self._job["status"] = "error"
                self._job["stage_label"] = "Errore"
                self._job["error"] = str(exc)
                self._job["finished_at"] = time.time()
                if self._job["started_at"]:
                    self._job["elapsed_s"] = round(time.time() - self._job["started_at"], 1)
            self._append_log(f"ERRORE: {exc}")

    def list_library(self) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        if not self.output_root.is_dir():
            return items

        glbs: list[Path] = []
        for p in self.output_root.rglob("model_*.glb"):
            if p.name.endswith(".ai.glb") or p.name.endswith(".partiel.glb"):
                continue
            if ".pichi_previews" in p.parts or "_inputs" in p.parts:
                continue
            glbs.append(p)

        glbs.sort(key=lambda x: x.stat().st_mtime, reverse=True)
        for glb in glbs[:40]:
            stem = glb.stem  # model_<seed>
            seed_str = stem.replace("model_", "")
            ai_path = glb.with_name(f"{stem}.ai.glb")
            png_path = glb.with_suffix(".png")
            meta_path = glb.with_name(f"meta_{seed_str}.json")
            meta: dict[str, Any] = {}
            if meta_path.is_file():
                try:
                    meta = json.loads(meta_path.read_text(encoding="utf-8"))
                except Exception:
                    pass
            stat = glb.stat()
            items.append({
                "name": meta.get("project") or glb.parent.name,
                "folder": str(glb.parent),
                "filename": glb.name,
                "seed": meta.get("seed", seed_str),
                "tier": meta.get("tier") or ("high" if "high" in glb.parent.name else "draft" if stat.st_size < 18_000_000 else "standard"),
                "mode": meta.get("mode") or ("4 viste" if "4_vist" in glb.parent.name else ""),
                "faces": meta.get("faces"),
                "vertices": meta.get("vertices"),
                "duration_s": meta.get("duration_s"),
                "peak_vram_gb": meta.get("peak_vram_gb"),
                "file_size_mb": round(stat.st_size / (1024 ** 2), 2),
                "mtime": time.strftime("%d/%m %H:%M", time.localtime(stat.st_mtime)),
                "glb_url": self.file_url(glb),
                "glb_ai_url": self.file_url(ai_path) if ai_path.is_file() else None,
                "thumbnail_url": self.file_url(png_path) if png_path.is_file() else None,
            })
        return items


def _make_handler(backend: _StudioBackend):
    class PiChiHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            log.debug("HTTP %s", format % args)

        def _send_json(self, data: Any, status: int = HTTPStatus.OK) -> None:
            body = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_file(self, path: Path, as_attachment: bool = False) -> None:
            if not path.is_file():
                self.send_error(HTTPStatus.NOT_FOUND, "File non trovato")
                return
            ctype, _ = mimetypes.guess_type(str(path))
            if path.suffix.lower() == ".glb":
                ctype = "model/gltf-binary"
            elif path.suffix.lower() == ".js":
                ctype = "application/javascript; charset=utf-8"
            elif path.suffix.lower() == ".css":
                ctype = "text/css; charset=utf-8"
            elif path.suffix.lower() == ".html":
                ctype = "text/html; charset=utf-8"
            elif not ctype:
                ctype = "application/octet-stream"

            data = path.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store" if path.suffix == ".glb" else "public, max-age=60")
            if as_attachment:
                self.send_header("Content-Disposition", f'attachment; filename="{path.name}"')
            self.end_headers()
            self.wfile.write(data)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            return json.loads(raw.decode("utf-8"))

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            route = parsed.path

            if route == "/" or route == "/index.html":
                self._send_file(_ASSETS_DIR / "index.html")
                return
            if route.startswith("/assets/"):
                rel = route[len("/assets/"):]
                if ".." in rel or "/" in rel or "\\" in rel:
                    self.send_error(HTTPStatus.FORBIDDEN)
                    return
                self._send_file(_ASSETS_DIR / rel)
                return
            if route == "/api/info":
                self._send_json(backend.system_info())
                return
            if route == "/api/state":
                self._send_json(backend.state_snapshot())
                return
            if route == "/api/library":
                self._send_json({"items": backend.list_library(), "output_root": str(backend.output_root)})
                return
            if route == "/api/example/samurai":
                try:
                    self._send_json(backend.samurai_paths())
                except Exception as exc:
                    self._send_json({"error": str(exc)}, status=HTTPStatus.NOT_FOUND)
                return
            if route == "/api/file":
                qs = urllib.parse.parse_qs(parsed.query)
                raw_path = (qs.get("path") or [""])[0]
                if not raw_path:
                    self.send_error(HTTPStatus.BAD_REQUEST)
                    return
                target = Path(raw_path)
                if not backend.is_allowed_path(target):
                    self.send_error(HTTPStatus.FORBIDDEN, "Accesso negato")
                    return
                dl = (qs.get("download") or ["0"])[0] == "1"
                self._send_file(target.resolve(), as_attachment=dl)
                return

            self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            route = parsed.path
            try:
                if route == "/api/generate":
                    payload = self._read_json()
                    res = backend.start_job(payload)
                    self._send_json(res, status=HTTPStatus.ACCEPTED)
                    return
                if route == "/api/cancel":
                    cancelled = backend.cancel_job()
                    self._send_json({"cancelled": cancelled})
                    return
                if route == "/api/open-folder":
                    payload = self._read_json()
                    folder = Path(payload.get("path") or backend.output_root).resolve()
                    if not backend.is_allowed_path(folder):
                        self._send_json({"error": "Percorso non consentito"}, status=HTTPStatus.FORBIDDEN)
                        return
                    if hasattr(os, "startfile"):
                        os.startfile(str(folder))
                    self._send_json({"opened": str(folder)})
                    return
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                return

            self.send_error(HTTPStatus.NOT_FOUND)

    return PiChiHandler


def _pick_port(host: str, preferred: int) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind((host, preferred))
            return preferred
        except OSError:
            s.bind((host, 0))
            return int(s.getsockname()[1])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="localmesh_engine.gui",
        description="PiChi Studio — Interfaccia Web locale per LocalMesh Engine",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    from . import config

    default_out = args.output_dir or (config.RUNTIME_ROOT / "output")
    backend = _StudioBackend(default_out)
    # Warm up system info once so first browser load is instant.
    backend.system_info()

    port = _pick_port(args.host, args.port)
    server = ThreadingHTTPServer((args.host, port), _make_handler(backend))
    url = f"http://{args.host}:{port}/"
    print(f"PiChi Studio pronto su {url}", flush=True)
    if not args.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nChiusura PiChi Studio...")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
