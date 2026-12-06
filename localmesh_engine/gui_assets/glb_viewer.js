/* Zero-dependency offline WebGL2 glTF 2.0 (.glb) Studio Viewer for PiChi Studio */

(function () {
  "use strict";

  const TYPE_COMPONENTS = { SCALAR: 1, VEC2: 2, VEC3: 3, VEC4: 4, MAT4: 16 };
  const COMP_ARRAY = {
    5120: Int8Array,
    5121: Uint8Array,
    5122: Int16Array,
    5123: Uint16Array,
    5125: Uint32Array,
    5126: Float32Array,
  };
  const COMP_BYTES = { 5120: 1, 5121: 1, 5122: 2, 5123: 2, 5125: 4, 5126: 4 };

  function mat4Identity() {
    const m = new Float32Array(16);
    m[0] = m[5] = m[10] = m[15] = 1;
    return m;
  }

  function mat4Mul(a, b) {
    const out = new Float32Array(16);
    for (let c = 0; c < 4; c++) {
      for (let r = 0; r < 4; r++) {
        out[c * 4 + r] =
          a[0 * 4 + r] * b[c * 4 + 0] +
          a[1 * 4 + r] * b[c * 4 + 1] +
          a[2 * 4 + r] * b[c * 4 + 2] +
          a[3 * 4 + r] * b[c * 4 + 3];
      }
    }
    return out;
  }

  function mat4FromTRS(t, r, s) {
    const x = r[0], y = r[1], z = r[2], w = r[3];
    const x2 = x + x, y2 = y + y, z2 = z + z;
    const xx = x * x2, xy = x * y2, xz = x * z2;
    const yy = y * y2, yz = y * z2, zz = z * z2;
    const wx = w * x2, wy = w * y2, wz = w * z2;
    const sx = s[0], sy = s[1], sz = s[2];
    const out = new Float32Array(16);
    out[0] = (1 - (yy + zz)) * sx;
    out[1] = (xy + wz) * sx;
    out[2] = (xz - wy) * sx;
    out[4] = (xy - wz) * sy;
    out[5] = (1 - (xx + zz)) * sy;
    out[6] = (yz + wx) * sy;
    out[8] = (xz + wy) * sz;
    out[9] = (yz - wx) * sz;
    out[10] = (1 - (xx + yy)) * sz;
    out[12] = t[0];
    out[13] = t[1];
    out[14] = t[2];
    out[15] = 1;
    return out;
  }

  function mat4Perspective(fovRad, aspect, near, far) {
    const f = 1.0 / Math.tan(fovRad / 2);
    const nf = 1 / (near - far);
    const out = new Float32Array(16);
    out[0] = f / aspect;
    out[5] = f;
    out[10] = (far + near) * nf;
    out[11] = -1;
    out[14] = 2 * far * near * nf;
    return out;
  }

  function mat4LookAt(eye, target, up) {
    let zx = eye[0] - target[0], zy = eye[1] - target[1], zz = eye[2] - target[2];
    let len = Math.hypot(zx, zy, zz) || 1;
    zx /= len; zy /= len; zz /= len;
    let xx = up[1] * zz - up[2] * zy;
    let xy = up[2] * zx - up[0] * zz;
    let xz = up[0] * zy - up[1] * zx;
    len = Math.hypot(xx, xy, xz) || 1;
    xx /= len; xy /= len; xz /= len;
    const yx = zy * xz - zz * xy;
    const yy = zz * xx - zx * xz;
    const yz = zx * xy - zy * xx;
    const out = mat4Identity();
    out[0] = xx; out[4] = xy; out[8] = xz; out[12] = -(xx * eye[0] + xy * eye[1] + xz * eye[2]);
    out[1] = yx; out[5] = yy; out[9] = yz; out[13] = -(yx * eye[0] + yy * eye[1] + yz * eye[2]);
    out[2] = zx; out[6] = zy; out[10] = zz; out[14] = -(zx * eye[0] + zy * eye[1] + zz * eye[2]);
    return out;
  }

  function readAccessor(gltf, binBuffer, accessorIdx) {
    const acc = gltf.accessors[accessorIdx];
    const bv = gltf.bufferViews[acc.bufferView];
    const numComp = TYPE_COMPONENTS[acc.type];
    const Ctor = COMP_ARRAY[acc.componentType];
    const elemBytes = COMP_BYTES[acc.componentType];
    const baseOffset = (bv.byteOffset || 0) + (acc.byteOffset || 0);
    const stride = bv.byteStride || numComp * elemBytes;

    if (stride === numComp * elemBytes) {
      return new Ctor(binBuffer, baseOffset, acc.count * numComp);
    }
    const out = new Ctor(acc.count * numComp);
    const dv = new DataView(binBuffer);
    for (let i = 0; i < acc.count; i++) {
      const off = baseOffset + i * stride;
      for (let c = 0; c < numComp; c++) {
        const p = off + c * elemBytes;
        if (acc.componentType === 5126) out[i * numComp + c] = dv.getFloat32(p, true);
        else if (acc.componentType === 5125) out[i * numComp + c] = dv.getUint32(p, true);
        else if (acc.componentType === 5123) out[i * numComp + c] = dv.getUint16(p, true);
        else if (acc.componentType === 5121) out[i * numComp + c] = dv.getUint8(p);
      }
    }
    return out;
  }

  function parseGlb(arrayBuffer) {
    const dv = new DataView(arrayBuffer);
    const magic = dv.getUint32(0, true);
    if (magic !== 0x46546c67) throw new Error("File GLB non valido");
    let offset = 12;
    let gltf = null;
    let binSlice = new ArrayBuffer(0);
    while (offset < arrayBuffer.byteLength) {
      const len = dv.getUint32(offset, true);
      const chunkType = dv.getUint32(offset + 4, true);
      const start = offset + 8;
      if (chunkType === 0x4e4f534a) {
        const txt = new TextDecoder("utf-8").decode(new Uint8Array(arrayBuffer, start, len));
        gltf = JSON.parse(txt);
      } else if (chunkType === 0x004e4942) {
        binSlice = arrayBuffer.slice(start, start + len);
      }
      offset = start + len;
    }
    if (!gltf) throw new Error("Chunk JSON mancante nel GLB");
    return { gltf, bin: binSlice };
  }

  const VS_MESH = `#version 300 es
    precision highp float;
    layout(location = 0) in vec3 aPos;
    layout(location = 1) in vec3 aNorm;
    layout(location = 2) in vec2 aUv;
    uniform mat4 uProj;
    uniform mat4 uView;
    uniform mat4 uModel;
    out vec3 vWorldPos;
    out vec3 vNormal;
    out vec2 vUv;
    void main() {
      vec4 wp = uModel * vec4(aPos, 1.0);
      vWorldPos = wp.xyz;
      vNormal = mat3(uModel) * aNorm;
      vUv = aUv;
      gl_Position = uProj * uView * wp;
    }
  `;

  const FS_MESH = `#version 300 es
    precision highp float;
    in vec3 vWorldPos;
    in vec3 vNormal;
    in vec2 vUv;
    uniform vec3 uCamPos;
    uniform sampler2D uBaseTex;
    uniform int uHasTex;
    uniform int uHasNorm;
    uniform int uRenderMode; // 0=textured, 1=clay, 2=wireframe
    uniform vec4 uBaseFactor;
    out vec4 fragColor;

    void main() {
      if (uRenderMode == 2) {
        fragColor = vec4(1.0, 0.62, 0.22, 1.0);
        return;
      }
      vec3 N;
      if (uHasNorm == 1 && length(vNormal) > 0.0001) {
        N = normalize(vNormal);
      } else {
        N = normalize(cross(dFdx(vWorldPos), dFdy(vWorldPos)));
      }
      if (!gl_FrontFacing) N = -N;

      vec3 albedo;
      float alpha = 1.0;
      if (uRenderMode == 0 && uHasTex == 1) {
        vec4 texel = texture(uBaseTex, vUv) * uBaseFactor;
        albedo = texel.rgb;
        alpha = texel.a;
        if (alpha < 0.08) discard;
      } else {
        albedo = uRenderMode == 1 ? vec3(0.76, 0.77, 0.80) : uBaseFactor.rgb;
      }

      vec3 V = normalize(uCamPos - vWorldPos);
      vec3 keyDir = normalize(vec3(0.55, 0.85, 0.75));
      vec3 fillDir = normalize(vec3(-0.75, 0.25, -0.55));
      vec3 keyCol = vec3(1.12, 1.08, 1.02);
      vec3 fillCol = vec3(0.32, 0.37, 0.48);

      float ndl1 = max(dot(N, keyDir), 0.0);
      float ndl2 = max(dot(N, fillDir), 0.0);
      float hemi = 0.5 + 0.5 * N.y;
      vec3 ambient = mix(vec3(0.14, 0.15, 0.20), vec3(0.34, 0.36, 0.42), hemi);

      vec3 H = normalize(keyDir + V);
      float spec = pow(max(dot(N, H), 0.0), 36.0) * (uRenderMode == 1 ? 0.14 : 0.10);
      float rim = pow(1.0 - max(dot(N, V), 0.0), 3.0) * 0.16;

      vec3 lit = albedo * (ambient + keyCol * ndl1 + fillCol * ndl2) + vec3(spec + rim * 0.7);
      fragColor = vec4(clamp(lit, 0.0, 1.0), alpha);
    }
  `;

  const VS_GRID = `#version 300 es
    precision highp float;
    layout(location = 0) in vec3 aPos;
    uniform mat4 uProj;
    uniform mat4 uView;
    void main() {
      gl_Position = uProj * uView * vec4(aPos, 1.0);
    }
  `;

  const FS_GRID = `#version 300 es
    precision highp float;
    uniform vec4 uColor;
    out vec4 fragColor;
    void main() { fragColor = uColor; }
  `;

  class PiChiGlbViewer {
    constructor(canvas) {
      this.canvas = canvas;
      this.gl = canvas.getContext("webgl2", { antialias: true, alpha: true });
      if (!this.gl) throw new Error("WebGL2 non supportato dal browser");
      this.yaw = 0.55;
      this.pitch = 0.25;
      this.dist = 1.9;
      this.target = [0, 0.5, 0];
      this.defaultTarget = [0, 0.5, 0];
      this.defaultDist = 1.9;
      this.renderMode = 0;
      this.autoRotate = false;
      this.meshes = [];
      this.textures = [];
      this._initShaders();
      this._initGrid();
      this._bindControls();
      this._lastTs = performance.now();
      const loop = (ts) => {
        const dt = Math.min(0.05, (ts - this._lastTs) / 1000);
        this._lastTs = ts;
        if (this.autoRotate && this.meshes.length) this.yaw += dt * 0.55;
        this.draw();
        requestAnimationFrame(loop);
      };
      requestAnimationFrame(loop);
    }

    _compile(type, src) {
      const gl = this.gl;
      const sh = gl.createShader(type);
      gl.shaderSource(sh, src);
      gl.compileShader(sh);
      if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
        throw new Error(gl.getShaderInfoLog(sh) || "Shader compile error");
      }
      return sh;
    }

    _program(vs, fs) {
      const gl = this.gl;
      const p = gl.createProgram();
      gl.attachShader(p, this._compile(gl.VERTEX_SHADER, vs));
      gl.attachShader(p, this._compile(gl.FRAGMENT_SHADER, fs));
      gl.linkProgram(p);
      if (!gl.getProgramParameter(p, gl.LINK_STATUS)) {
        throw new Error(gl.getProgramInfoLog(p) || "Program link error");
      }
      return p;
    }

    _initShaders() {
      const gl = this.gl;
      this.progMesh = this._program(VS_MESH, FS_MESH);
      this.uMesh = {
        proj: gl.getUniformLocation(this.progMesh, "uProj"),
        view: gl.getUniformLocation(this.progMesh, "uView"),
        model: gl.getUniformLocation(this.progMesh, "uModel"),
        camPos: gl.getUniformLocation(this.progMesh, "uCamPos"),
        baseTex: gl.getUniformLocation(this.progMesh, "uBaseTex"),
        hasTex: gl.getUniformLocation(this.progMesh, "uHasTex"),
        hasNorm: gl.getUniformLocation(this.progMesh, "uHasNorm"),
        renderMode: gl.getUniformLocation(this.progMesh, "uRenderMode"),
        baseFactor: gl.getUniformLocation(this.progMesh, "uBaseFactor"),
      };
      this.progGrid = this._program(VS_GRID, FS_GRID);
      this.uGrid = {
        proj: gl.getUniformLocation(this.progGrid, "uProj"),
        view: gl.getUniformLocation(this.progGrid, "uView"),
        color: gl.getUniformLocation(this.progGrid, "uColor"),
      };
    }

    _initGrid() {
      const gl = this.gl;
      const lines = [];
      const half = 1.0, step = 0.2;
      for (let i = -5; i <= 5; i++) {
        const p = i * step;
        lines.push(-half, 0, p, half, 0, p);
        lines.push(p, 0, -half, p, 0, half);
      }
      const vao = gl.createVertexArray();
      gl.bindVertexArray(vao);
      const buf = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, buf);
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(lines), gl.STATIC_DRAW);
      gl.enableVertexAttribArray(0);
      gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
      gl.bindVertexArray(null);
      this.gridVao = vao;
      this.gridCount = lines.length / 3;
    }

    _bindControls() {
      let mode = null, lx = 0, ly = 0;
      const c = this.canvas;
      c.addEventListener("contextmenu", (e) => e.preventDefault());
      c.addEventListener("pointerdown", (e) => {
        c.setPointerCapture(e.pointerId);
        lx = e.clientX; ly = e.clientY;
        mode = (e.button === 2 || e.shiftKey) ? "pan" : "orbit";
      });
      c.addEventListener("pointermove", (e) => {
        if (!mode) return;
        const dx = e.clientX - lx, dy = e.clientY - ly;
        lx = e.clientX; ly = e.clientY;
        if (mode === "orbit") {
          this.yaw -= dx * 0.008;
          this.pitch = Math.max(-1.45, Math.min(1.45, this.pitch + dy * 0.008));
        } else {
          const panScale = this.dist * 0.0016;
          const cx = Math.cos(this.yaw), sx = Math.sin(this.yaw);
          this.target[0] -= cx * dx * panScale;
          this.target[2] += sx * dx * panScale;
          this.target[1] += dy * panScale;
        }
      });
      c.addEventListener("pointerup", () => { mode = null; });
      c.addEventListener("pointercancel", () => { mode = null; });
      c.addEventListener("wheel", (e) => {
        e.preventDefault();
        const factor = e.deltaY > 0 ? 1.1 : 0.9;
        this.dist = Math.max(0.25, Math.min(14.0, this.dist * factor));
      }, { passive: false });
    }

    setRenderMode(modeStr) {
      this.renderMode = modeStr === "clay" ? 1 : modeStr === "wire" ? 2 : 0;
    }

    setCameraPreset(preset) {
      if (preset === "front") { this.yaw = 0.0; this.pitch = 0.14; }
      else if (preset === "right") { this.yaw = Math.PI * 0.5; this.pitch = 0.14; }
      else if (preset === "back") { this.yaw = Math.PI; this.pitch = 0.14; }
      else if (preset === "left") { this.yaw = -Math.PI * 0.5; this.pitch = 0.14; }
      else { this.yaw = 0.55; this.pitch = 0.25; }
      this.target = [...this.defaultTarget];
      this.dist = this.defaultDist;
    }

    clear() {
      const gl = this.gl;
      for (const m of this.meshes) {
        gl.deleteVertexArray(m.vao);
        m.buffers.forEach((b) => gl.deleteBuffer(b));
      }
      this.textures.forEach((t) => gl.deleteTexture(t));
      this.meshes = [];
      this.textures = [];
    }

    async loadUrl(url) {
      const resp = await fetch(url);
      if (!resp.ok) throw new Error(`HTTP ${resp.status} caricando GLB`);
      const buf = await resp.arrayBuffer();
      const { gltf, bin } = parseGlb(buf);
      const gl = this.gl;

      const glTextures = [];
      if (gltf.textures && gltf.images) {
        for (const tex of gltf.textures) {
          const imgMeta = gltf.images[tex.source];
          const bv = gltf.bufferViews[imgMeta.bufferView];
          const blob = new Blob([new Uint8Array(bin, bv.byteOffset || 0, bv.byteLength)], {
            type: imgMeta.mimeType || "image/png",
          });
          const bmp = await createImageBitmap(blob);
          const glTex = gl.createTexture();
          gl.bindTexture(gl.TEXTURE_2D, glTex);
          gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
          gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, bmp);
          gl.generateMipmap(gl.TEXTURE_2D);
          gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
          gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
          bmp.close();
          glTextures.push(glTex);
        }
      }

      const nodeMatrices = new Map();
      const walk = (nodeIdx, parentMat) => {
        const n = gltf.nodes[nodeIdx];
        let local = mat4Identity();
        if (n.matrix) local = new Float32Array(n.matrix);
        else if (n.translation || n.rotation || n.scale) {
          local = mat4FromTRS(
            n.translation || [0, 0, 0],
            n.rotation || [0, 0, 0, 1],
            n.scale || [1, 1, 1]
          );
        }
        const world = mat4Mul(parentMat, local);
        if (n.mesh !== undefined) nodeMatrices.set(n.mesh, world);
        if (n.children) n.children.forEach((c) => walk(c, world));
      };
      const scene = gltf.scenes ? gltf.scenes[gltf.scene || 0] : null;
      if (scene && scene.nodes) scene.nodes.forEach((r) => walk(r, mat4Identity()));

      let minX = Infinity, minY = Infinity, minZ = Infinity;
      let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
      const newMeshes = [];

      for (let mi = 0; mi < (gltf.meshes || []).length; mi++) {
        const mesh = gltf.meshes[mi];
        const modelMat = nodeMatrices.get(mi) || mat4Identity();
        for (const prim of mesh.primitives) {
          const pos = readAccessor(gltf, bin, prim.attributes.POSITION);
          const norm = prim.attributes.NORMAL !== undefined ? readAccessor(gltf, bin, prim.attributes.NORMAL) : null;
          const uv = prim.attributes.TEXCOORD_0 !== undefined ? readAccessor(gltf, bin, prim.attributes.TEXCOORD_0) : null;
          const rawIdx = prim.indices !== undefined ? readAccessor(gltf, bin, prim.indices) : null;

          for (let i = 0; i < pos.length; i += 3) {
            const x = modelMat[0] * pos[i] + modelMat[4] * pos[i + 1] + modelMat[8] * pos[i + 2] + modelMat[12];
            const y = modelMat[1] * pos[i] + modelMat[5] * pos[i + 1] + modelMat[9] * pos[i + 2] + modelMat[13];
            const z = modelMat[2] * pos[i] + modelMat[6] * pos[i + 1] + modelMat[10] * pos[i + 2] + modelMat[14];
            if (x < minX) minX = x; if (x > maxX) maxX = x;
            if (y < minY) minY = y; if (y > maxY) maxY = y;
            if (z < minZ) minZ = z; if (z > maxZ) maxZ = z;
          }

          const vao = gl.createVertexArray();
          gl.bindVertexArray(vao);
          const buffers = [];

          const pBuf = gl.createBuffer();
          gl.bindBuffer(gl.ARRAY_BUFFER, pBuf);
          gl.bufferData(gl.ARRAY_BUFFER, pos, gl.STATIC_DRAW);
          gl.enableVertexAttribArray(0);
          gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
          buffers.push(pBuf);

          if (norm) {
            const nBuf = gl.createBuffer();
            gl.bindBuffer(gl.ARRAY_BUFFER, nBuf);
            gl.bufferData(gl.ARRAY_BUFFER, norm, gl.STATIC_DRAW);
            gl.enableVertexAttribArray(1);
            gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 0, 0);
            buffers.push(nBuf);
          } else {
            gl.disableVertexAttribArray(1);
            gl.vertexAttrib3f(1, 0, 1, 0);
          }

          if (uv) {
            const uBuf = gl.createBuffer();
            gl.bindBuffer(gl.ARRAY_BUFFER, uBuf);
            gl.bufferData(gl.ARRAY_BUFFER, uv, gl.STATIC_DRAW);
            gl.enableVertexAttribArray(2);
            gl.vertexAttribPointer(2, 2, gl.FLOAT, false, 0, 0);
            buffers.push(uBuf);
          } else {
            gl.disableVertexAttribArray(2);
            gl.vertexAttrib2f(2, 0, 0);
          }

          let idxType = gl.UNSIGNED_INT, idxCount = pos.length / 3, idxBuf = null, wireBuf = null, wireCount = 0;
          if (rawIdx) {
            const eBuf = gl.createBuffer();
            idxBuf = eBuf;
            gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, eBuf);
            let u32;
            if (rawIdx instanceof Uint16Array) {
              gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, rawIdx, gl.STATIC_DRAW);
              idxType = gl.UNSIGNED_SHORT;
              u32 = rawIdx;
            } else {
              u32 = rawIdx instanceof Uint32Array ? rawIdx : new Uint32Array(rawIdx);
              gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, u32, gl.STATIC_DRAW);
              idxType = gl.UNSIGNED_INT;
            }
            buffers.push(eBuf);
            idxCount = u32.length;

            // Prebuild wireframe line index buffer if tri count <= 300k
            if (idxCount <= 900000) {
              const w = new Uint32Array(idxCount * 2);
              let k = 0;
              for (let t = 0; t + 2 < idxCount; t += 3) {
                const a = u32[t], b = u32[t + 1], c = u32[t + 2];
                w[k++] = a; w[k++] = b; w[k++] = b; w[k++] = c; w[k++] = c; w[k++] = a;
              }
              wireBuf = gl.createBuffer();
              gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, wireBuf);
              gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, w, gl.STATIC_DRAW);
              buffers.push(wireBuf);
              wireCount = w.length;
              // Restore triangle index buffer binding on VAO
              gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, eBuf);
            }
          }

          gl.bindVertexArray(null);
          const matDef = prim.material !== undefined && gltf.materials ? gltf.materials[prim.material] : null;
          const pbr = (matDef && matDef.pbrMetallicRoughness) || {};
          const texIdx = pbr.baseColorTexture ? pbr.baseColorTexture.index : -1;
          newMeshes.push({
            vao,
            buffers,
            modelMat,
            hasIdx: !!rawIdx,
            idxBuf,
            idxType,
            idxCount,
            wireBuf,
            wireCount,
            hasNorm: !!norm,
            tex: texIdx >= 0 ? glTextures[texIdx] : null,
            baseFactor: pbr.baseColorFactor || [1, 1, 1, 1],
          });
        }
      }

      this.clear();
      this.meshes = newMeshes;
      this.textures = glTextures;

      if (isFinite(minX)) {
        const cx = (minX + maxX) * 0.5;
        const cy = (minY + maxY) * 0.5;
        const cz = (minZ + maxZ) * 0.5;
        const span = Math.max(maxX - minX, maxY - minY, maxZ - minZ, 0.25);
        this.defaultTarget = [cx, cy, cz];
        this.defaultDist = span * 1.85;
        this.target = [...this.defaultTarget];
        this.dist = this.defaultDist;
      }
      return {
        triangles: newMeshes.reduce((s, m) => s + Math.floor(m.idxCount / 3), 0),
      };
    }

    draw() {
      const gl = this.gl;
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const w = Math.max(1, Math.floor(this.canvas.clientWidth * dpr));
      const h = Math.max(1, Math.floor(this.canvas.clientHeight * dpr));
      if (this.canvas.width !== w || this.canvas.height !== h) {
        this.canvas.width = w;
        this.canvas.height = h;
      }

      gl.viewport(0, 0, w, h);
      gl.clearColor(0, 0, 0, 0);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      gl.enable(gl.DEPTH_TEST);

      const cp = Math.cos(this.pitch), sp = Math.sin(this.pitch);
      const cy = Math.cos(this.yaw), sy = Math.sin(this.yaw);
      const camPos = [
        this.target[0] + this.dist * cp * sy,
        this.target[1] + this.dist * sp,
        this.target[2] + this.dist * cp * cy,
      ];
      const proj = mat4Perspective((40 * Math.PI) / 180, w / h, 0.02, 100.0);
      const view = mat4LookAt(camPos, this.target, [0, 1, 0]);

      // Ground studio grid
      gl.useProgram(this.progGrid);
      gl.uniformMatrix4fv(this.uGrid.proj, false, proj);
      gl.uniformMatrix4fv(this.uGrid.view, false, view);
      gl.uniform4f(this.uGrid.color, 0.27, 0.33, 0.48, 0.45);
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
      gl.bindVertexArray(this.gridVao);
      gl.drawArrays(gl.LINES, 0, this.gridCount);
      gl.bindVertexArray(null);
      gl.disable(gl.BLEND);

      if (!this.meshes.length) return;

      gl.useProgram(this.progMesh);
      gl.uniformMatrix4fv(this.uMesh.proj, false, proj);
      gl.uniformMatrix4fv(this.uMesh.view, false, view);
      gl.uniform3fv(this.uMesh.camPos, camPos);
      gl.uniform1i(this.uMesh.renderMode, this.renderMode);

      for (const m of this.meshes) {
        gl.bindVertexArray(m.vao);
        gl.uniformMatrix4fv(this.uMesh.model, false, m.modelMat);
        gl.uniform1i(this.uMesh.hasNorm, m.hasNorm ? 1 : 0);
        gl.uniform4fv(this.uMesh.baseFactor, m.baseFactor);
        if (m.tex) {
          gl.activeTexture(gl.TEXTURE0);
          gl.bindTexture(gl.TEXTURE_2D, m.tex);
          gl.uniform1i(this.uMesh.baseTex, 0);
          gl.uniform1i(this.uMesh.hasTex, 1);
        } else {
          gl.uniform1i(this.uMesh.hasTex, 0);
        }

        if (this.renderMode === 2 && m.wireBuf) {
          gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, m.wireBuf);
          gl.drawElements(gl.LINES, m.wireCount, gl.UNSIGNED_INT, 0);
        } else if (m.hasIdx && m.idxBuf) {
          gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, m.idxBuf);
          gl.drawElements(gl.TRIANGLES, m.idxCount, m.idxType, 0);
        } else {
          gl.drawArrays(gl.TRIANGLES, 0, m.idxCount);
        }
        gl.bindVertexArray(null);
      }
    }
  }

  window.PiChiGlbViewer = PiChiGlbViewer;
})();
