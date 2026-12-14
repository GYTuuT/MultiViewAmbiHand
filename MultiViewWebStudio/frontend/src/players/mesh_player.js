import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

const engines = new WeakMap();
const checkerSizeM = 1 / 30;
const sceneBackground = 0x121923;
const materialAssets = "/studio-assets/materials";
const handColors = [
  new THREE.Color(0.448, 0.703, 1),
  new THREE.Color(1, 0.524, 0.532),
];
const scatterColors = [new THREE.Color(0.32, 0.61, 0.72), new THREE.Color(0.72, 0.30, 0.34)];
const referenceAxes = [
  { axis: new THREE.Vector3(1, 0, 0), label: "X", color: "#ff8e76" },
  { axis: new THREE.Vector3(0, 1, 0), label: "Y", color: "#92d99b" },
  { axis: new THREE.Vector3(0, 0, 1), label: "Z", color: "#89c5ff" },
];

function referencePlane(bounds, radius) {
  const tile = document.createElement("canvas");
  tile.width = tile.height = 64;
  const pattern = tile.getContext("2d");
  pattern.fillStyle = "#272a2e";
  pattern.fillRect(0, 0, 64, 64);
  pattern.fillStyle = "#35383c";
  pattern.fillRect(0, 0, 32, 32);
  pattern.fillRect(32, 32, 32, 32);

  const margin = Math.max(0.6, radius * 2.4);
  const period = checkerSizeM * 2;
  const x0 = Math.floor((bounds.min.x - margin) / period) * period;
  const z0 = Math.floor((bounds.min.z - margin) / period) * period;
  const xTiles = Math.ceil((bounds.max.x + margin - x0) / period);
  const zTiles = Math.ceil((bounds.max.z + margin - z0) / period);
  const width = xTiles * period;
  const depth = zTiles * period;
  const texture = new THREE.CanvasTexture(tile);
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.wrapS = texture.wrapT = THREE.RepeatWrapping;
  texture.repeat.set(xTiles, zTiles);
  texture.magFilter = THREE.NearestFilter;
  texture.anisotropy = 2;

  const plane = new THREE.Mesh(
    new THREE.PlaneGeometry(width, depth, 24, 24),
    new THREE.MeshBasicMaterial({ map: texture, toneMapped: false }),
  );
  plane.rotation.x = Math.PI / 2;
  // Reference +Y points down for display. The plane stays below the complete motion envelope.
  plane.position.set(x0 + width / 2, bounds.max.y + 0.035, z0 + depth / 2);
  return plane;
}

function applySatin(material, grainTexture) {
  grainTexture.wrapS = grainTexture.wrapT = THREE.RepeatWrapping;
  material.onBeforeCompile = shader => {
    shader.uniforms.studioSatinGrain = { value: grainTexture };
    shader.vertexShader = shader.vertexShader
      .replace("#include <common>", "#include <common>\nvarying vec4 studioSatinView;")
      .replace("#include <project_vertex>", `#include <project_vertex>
        vec3 pointWorld = (modelMatrix * vec4(position, 1.0)).xyz;
        vec3 toEye = normalize(cameraPosition - pointWorld);
        studioSatinView = vec4(normalize(toEye + vec3(-0.4082, -0.8165, -0.4082)), 1.0 - clamp(-toEye.y, 0.0, 1.0));
      `);
    shader.fragmentShader = shader.fragmentShader
      .replace("#include <common>", `#include <common>
        varying vec4 studioSatinView;
        uniform sampler2D studioSatinGrain;
      `)
      .replace("#include <map_fragment>", `#include <map_fragment>
        vec3 grain = texture2D(studioSatinGrain, vMapUv).rgb;
        vec3 surfaceNormal = vec3((grain.r - 0.5) * 0.20, -1.0, (grain.b - 0.5) * 0.20);
        float highlight = clamp(dot(surfaceNormal, studioSatinView.xyz), 0.0, 1.0);
        float rounded = highlight * highlight;
        rounded *= rounded;
        rounded *= rounded;
        float satin = mix(rounded * rounded, rounded, clamp((grain.g - 0.36) / 0.12, 0.0, 1.0));
        float grazing = studioSatinView.w;
        diffuseColor.rgb += vec3(0.88, 0.95, 1.0) * (0.027 * satin + 0.014 * grazing * grazing);
      `);
  };
  material.needsUpdate = true;
}

function handMaterial(side) {
  const material = new THREE.MeshStandardMaterial({
    color: handColors[side], roughness: 0.85, metalness: 0.15,
    side: THREE.DoubleSide, fog: false,
  });
  // Wrap some key light past the terminator to approximate scattering in the hand surface.
  material.onBeforeCompile = shader => {
    shader.uniforms.studioScatterColor = { value: scatterColors[side] };
    shader.fragmentShader = shader.fragmentShader
      .replace("#include <common>", "#include <common>\nuniform vec3 studioScatterColor;")
      .replace("#include <lights_fragment_end>", `#include <lights_fragment_end>
        #if NUM_DIR_LIGHTS > 0
          float keyAngle = dot(geometryNormal, directionalLights[0].direction);
          float wrapped = max((keyAngle + 0.4) / 1.4, 0.0) - max(keyAngle, 0.0);
          float rim = 1.0 - clamp(dot(geometryNormal, geometryViewDir), 0.0, 1.0);
          reflectedLight.directDiffuse += studioScatterColor * directionalLights[0].color *
            (0.6 * wrapped * (0.35 + 0.65 * rim * rim));
        #endif
      `);
  };
  return material;
}

async function loadStudioEnvironment() {
  const response = await fetch(`${materialAssets}/brown-photostudio-02.rgba16f`);
  if (!response.ok) throw new Error(`Studio HDRI: HTTP ${response.status}`);
  const pixels = new Uint16Array(await response.arrayBuffer());
  const texture = new THREE.DataTexture(pixels, 512, 256, THREE.RGBAFormat, THREE.HalfFloatType);
  texture.colorSpace = THREE.LinearSRGBColorSpace;
  texture.mapping = THREE.EquirectangularReflectionMapping;
  texture.minFilter = texture.magFilter = THREE.LinearFilter;
  texture.needsUpdate = true;
  return texture;
}

function drawAxes(context, camera) {
  const worldToCamera = camera.quaternion.clone().invert();
  const arrows = referenceAxes.map(axis => ({
    ...axis,
    direction: axis.axis.clone().applyQuaternion(worldToCamera),
  }));
  arrows.sort((a, b) => a.direction.z - b.direction.z);
  context.clearRect(0, 0, 144, 144);
  context.lineWidth = 4;
  context.lineCap = "round";
  context.font = "600 21px system-ui";
  context.textAlign = "center";
  context.textBaseline = "middle";
  for (const { direction, label, color } of arrows) {
    const x = direction.x * 41;
    const y = -direction.y * 41;
    const length = Math.hypot(x, y);
    context.strokeStyle = context.fillStyle = color;
    if (length < 5) {
      context.beginPath();
      context.arc(72, 72, 5, 0, 2 * Math.PI);
      context.fill();
      context.fillText(label, 85, 61);
      continue;
    }
    const angle = Math.atan2(y, x);
    const tipLength = Math.min(13, length * 0.6);
    context.beginPath();
    context.moveTo(72, 72);
    context.lineTo(72 + x, 72 + y);
    context.stroke();
    context.beginPath();
    context.moveTo(72 + x, 72 + y);
    for (const offset of [-0.4, 0.4]) {
      context.lineTo(72 + x - tipLength * Math.cos(angle + offset), 72 + y - tipLength * Math.sin(angle + offset));
    }
    context.fill();
    context.fillText(label, 72 + x + 15 * Math.cos(angle), 72 + y + 15 * Math.sin(angle));
  }
}

export default {
  props: ["url", "count", "rate", "blockSize", "vertexCount", "faces", "bounds", "labels"],
  emits: ["dismiss"],
  template: `
    <div class="studio-mesh-content">
      <header class="studio-mesh-header">
        <h2 id="studio-mesh-title" class="studio-dialog-title">{{ labels.mesh_title }}</h2>
        <div class="studio-header-actions">
          <button type="button" class="studio-button studio-mesh-icon" :disabled="!ready"
                  :aria-label="labels.mesh_reset" :title="labels.mesh_reset" @click="resetView">
            <i class="material-icons" aria-hidden="true">center_focus_strong</i>
          </button>
          <button type="button" class="studio-button studio-mesh-icon" :aria-label="labels.close"
                  :title="labels.close" @click="$emit('dismiss')">
            <i class="material-icons" aria-hidden="true">close</i>
          </button>
        </div>
      </header>
      <div ref="canvas" class="studio-mesh-canvas">
        <div class="studio-mesh-reference" v-show="ready">
          <canvas ref="axes" width="144" height="144" aria-hidden="true"></canvas>
          <span>{{ labels.mesh_reference }}</span>
        </div>
        <div v-if="status" class="studio-mesh-status" role="status">
          {{ labels[status] }}
          <button v-if="status === 'mesh_fetch_failed'" type="button" class="studio-button"
                  @click="seek(wanted)">{{ labels.retry }}</button>
        </div>
      </div>
      <div class="studio-transport studio-mesh-controls">
        <div class="studio-playback-buttons">
          <button type="button" class="studio-button studio-primary" :disabled="!ready || !!status || count < 2"
                  @click="toggle">{{ labels[playing ? 'pause' : 'play'] }}</button>
          <button type="button" class="studio-button studio-quiet" :disabled="!ready || count < 2"
                  @click="seek(0, true)">{{ labels.replay }}</button>
        </div>
        <div class="studio-seek">
          <input type="range" :aria-label="labels.mesh_seek" min="0" :max="count - 1" step="1"
                 :value="wanted" :disabled="!ready || count < 2" @input="seek($event.target.valueAsNumber)" />
          <output>{{ (frame / rate).toFixed(2) }} / {{ ((count - 1) / rate).toFixed(2) }} s</output>
        </div>
      </div>
    </div>`,
  data() {
    return { frame: 0, wanted: 0, ready: false, playing: false, status: "mesh_loading" };
  },
  async mounted() {
    let renderer;
    try {
      renderer = new THREE.WebGLRenderer();
    } catch {
      this.status = "mesh_webgl_failed";
      return;
    }
    renderer.domElement.className = "studio-mesh-render";
    renderer.toneMapping = THREE.AgXToneMapping;
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = THREE.PCFShadowMap;
    const bounds = new THREE.Box3(...this.bounds.map(point => new THREE.Vector3().fromArray(point)));
    const radius = Math.max(bounds.getSize(new THREE.Vector3()).length() / 2, 0.05);
    const scene = new THREE.Scene();
    scene.background = new THREE.Color(sceneBackground);
    scene.fog = new THREE.Fog(sceneBackground, radius * 4 + 0.5, radius * 12 + 2);
    const floor = referencePlane(bounds, radius);
    const shadow = floor.clone();
    shadow.material = new THREE.ShadowMaterial({ opacity: 0.32 });
    shadow.position.y -= 0.001;
    shadow.receiveShadow = true;
    scene.add(floor, shadow);
    const camera = new THREE.PerspectiveCamera(42, 1, radius / 100, radius * 80);
    // Use image-up and view into the reference camera's positive Z half-space.
    camera.up.set(0, -1, 0);
    const controls = new OrbitControls(camera, renderer.domElement);
    const meshes = this.faces.map((indices, side) => {
      const geometry = new THREE.BufferGeometry();
      geometry.setIndex(indices);
      const positions = new THREE.BufferAttribute(new Float32Array(this.vertexCount * 3), 3);
      positions.setUsage(THREE.DynamicDrawUsage);
      geometry.setAttribute("position", positions);
      const normals = new THREE.BufferAttribute(new Float32Array(this.vertexCount * 3), 3);
      normals.setUsage(THREE.DynamicDrawUsage);
      geometry.setAttribute("normal", normals);
      const mesh = new THREE.Mesh(geometry, handMaterial(side));
      mesh.castShadow = true;
      mesh.receiveShadow = true;
      mesh.frustumCulled = false;
      mesh.visible = false;
      scene.add(mesh);
      return mesh;
    });
    const ambient = new THREE.HemisphereLight(0xffffff, 0xaab5cd, 0.38);
    ambient.position.set(0, -1, 0);
    const key = new THREE.DirectionalLight(0xffeee2, 2.2);
    bounds.getCenter(key.target.position);
    const lightDistance = Math.max(0.6, radius * 4);
    key.position.set(-1, -2, -1).normalize().multiplyScalar(lightDistance).add(key.target.position);
    const shadowExtent = Math.max(0.2, radius * 1.7);
    key.castShadow = true;
    key.shadow.mapSize.set(512, 512);
    key.shadow.radius = 2;
    key.shadow.bias = -0.00025;
    key.shadow.normalBias = 1.6 * (2 * shadowExtent / key.shadow.mapSize.x);
    key.shadow.camera.left = key.shadow.camera.bottom = -shadowExtent;
    key.shadow.camera.right = key.shadow.camera.top = shadowExtent;
    key.shadow.camera.near = lightDistance * 0.1;
    key.shadow.camera.far = lightDistance * 2;
    key.shadow.camera.updateProjectionMatrix();
    const fill = new THREE.DirectionalLight(0xd7e7ff, 0.85);
    fill.position.set(1, -0.4, 1);
    scene.add(ambient, key, key.target, fill);
    this.$refs.canvas.prepend(renderer.domElement);
    const axes = this.$refs.axes.getContext("2d");
    const draw = () => renderer.render(scene, camera);
    let fitted = false;
    const resize = new ResizeObserver(([entry]) => {
      const { width, height } = entry.contentRect;
      if (!width || !height) return;
      camera.aspect = width / height;
      camera.updateProjectionMatrix();
      // Keep the shaded canvas within a fixed raster budget on high-DPI displays.
      renderer.setPixelRatio(Math.min(window.devicePixelRatio, 1.5, Math.sqrt(900_000 / (width * height))));
      renderer.setSize(width, height, false);
      if (!fitted) {
        fitted = true;
        this.resetView();
      }
      draw();
    });
    resize.observe(this.$refs.canvas);
    controls.addEventListener("change", () => {
      draw();
      drawAxes(axes, camera);
    });
    const engine = {
      renderer, scene, camera, controls, meshes, floor, shadow, key, bounds, grainTexture: null,
      draw, resize, blocks: new Map(), raf: null, request: 0,
    };
    engines.set(this, engine);
    this.resetView();
    // Load the first mesh block alongside the material assets before enabling playback.
    this.needBlock(0).catch(() => {});
    const [environment, grain] = await Promise.allSettled([
      loadStudioEnvironment(),
      new THREE.TextureLoader().loadAsync(`${materialAssets}/satin-grain.webp`),
    ]);
    if (engines.get(this) !== engine) {
      if (environment.status === "fulfilled") environment.value.dispose();
      if (grain.status === "fulfilled") grain.value.dispose();
      return;
    }
    if (environment.status === "fulfilled") {
      scene.environment = environment.value;
      scene.environmentIntensity = 0.35;
    } else {
      console.warn("Studio environment lighting", environment.reason);
    }
    if (grain.status === "fulfilled") {
      engine.grainTexture = grain.value;
      applySatin(floor.material, engine.grainTexture);
    } else {
      console.warn("Studio floor material", grain.reason);
    }
    this.seek(0);
  },
  beforeUnmount() {
    const engine = engines.get(this);
    if (!engine) return;
    this.stop();
    engines.delete(this);
    engine.resize.disconnect();
    for (const entry of engine.blocks.values()) entry.controller.abort();
    engine.controls.dispose();
    for (const mesh of engine.meshes) {
      mesh.geometry.dispose();
      mesh.material.dispose();
    }
    engine.scene.environment?.dispose();
    engine.floor.material.map.dispose();
    engine.grainTexture?.dispose();
    engine.floor.material.dispose();
    engine.floor.geometry.dispose();
    engine.shadow.material.dispose();
    engine.key.shadow.dispose();
    engine.renderer.dispose();
    engine.renderer.forceContextLoss();
  },
  methods: {
    resetView() {
      const { camera, controls, bounds } = engines.get(this);
      bounds.getCenter(controls.target);
      const backward = new THREE.Vector3(0.32, -0.95, -1).normalize();
      const right = new THREE.Vector3().crossVectors(camera.up, backward).normalize();
      const up = new THREE.Vector3().crossVectors(backward, right);
      const halfHeight = 0.88 * Math.tan(THREE.MathUtils.degToRad(camera.fov / 2));
      const halfWidth = halfHeight * camera.aspect;
      let distance = 0.18;
      // Fit each corner of the motion envelope in the oblique camera's frustum.
      for (const x of [bounds.min.x, bounds.max.x]) {
        for (const y of [bounds.min.y, bounds.max.y]) {
          for (const z of [bounds.min.z, bounds.max.z]) {
            const offset = new THREE.Vector3(x, y, z).sub(controls.target);
            const depth = Math.max(
              Math.abs(offset.dot(right)) / halfWidth,
              Math.abs(offset.dot(up)) / halfHeight,
              camera.near,
            );
            distance = Math.max(distance, offset.dot(backward) + depth);
          }
        }
      }
      camera.position.copy(controls.target).addScaledVector(backward, distance);
      controls.update();
    },
    blockIndex(frame) {
      return Math.floor(frame / this.blockSize);
    },
    needBlock(index) {
      const { blocks } = engines.get(this);
      const existing = blocks.get(index);
      if (existing) return existing.promise;
      const controller = new AbortController();
      const entry = { controller, data: null, promise: null };
      blocks.set(index, entry);
      entry.promise = fetch(`${this.url}/${index}`, { signal: controller.signal }).then(async (response) => {
        if (!response.ok) throw new Error(`Mesh data: HTTP ${response.status}`);
        const buffer = await response.arrayBuffer();
        const frames = Math.min(this.blockSize, this.count - index * this.blockSize);
        const coordinates = frames * 2 * this.vertexCount * 3;
        entry.data = {
          vertices: new Float32Array(buffer, 0, coordinates),
          valid: new Uint8Array(buffer, coordinates * Float32Array.BYTES_PER_ELEMENT),
        };
      }).catch(error => {
        if (blocks.get(index) === entry) blocks.delete(index);
        throw error;
      });
      return entry.promise;
    },
    prefetch(index) {
      const { blocks } = engines.get(this);
      for (const [key, entry] of blocks) {
        if (key >= index - 1 && key <= index + 2) continue;
        entry.controller.abort();
        blocks.delete(key);
      }
      const last = this.blockIndex(this.count - 1);
      for (let next = index + 1; next <= Math.min(last, index + 2); ++next) {
        this.needBlock(next).catch(() => {});
      }
    },
    paint(frame) {
      const engine = engines.get(this);
      const index = this.blockIndex(frame);
      const data = engine.blocks.get(index)?.data;
      if (!data) return false;
      const changedBlock = !this.ready || index !== this.blockIndex(this.frame);
      const firstHand = (frame - index * this.blockSize) * 2;
      const stride = this.vertexCount * 3;
      engine.meshes.forEach((mesh, side) => {
        const hand = firstHand + side;
        mesh.visible = data.valid[hand] !== 0;
        if (!mesh.visible) return;
        const positions = mesh.geometry.attributes.position;
        positions.array.set(data.vertices.subarray(hand * stride, (hand + 1) * stride));
        positions.needsUpdate = true;
        mesh.geometry.computeVertexNormals();
      });
      this.frame = this.wanted = frame;
      this.ready = true;
      engine.draw();
      if (changedBlock) this.prefetch(index);
      return true;
    },
    async seek(frame, resume = false) {
      this.stop();
      const engine = engines.get(this);
      const request = ++engine.request;
      const index = this.blockIndex(frame);
      this.wanted = frame;
      if (!this.paint(frame)) {
        this.status = this.ready ? "mesh_buffering" : "mesh_loading";
        const target = this.needBlock(index);
        this.prefetch(index);
        try {
          await target;
        } catch {
          if (engines.get(this) === engine && request === engine.request) this.status = "mesh_fetch_failed";
          return;
        }
        if (engines.get(this) !== engine || request !== engine.request) return;
        this.paint(frame);
      }
      this.status = null;
      if (resume) this.play();
    },
    toggle() {
      if (this.playing) this.stop();
      else if (this.frame === this.count - 1) this.seek(0, true);
      else this.play();
    },
    play() {
      if (this.frame === this.count - 1) return;
      const engine = engines.get(this);
      const first = this.frame;
      const frameDurationMs = 1000 / this.rate;
      const refreshToleranceMs = Math.min(5, frameDurationMs / 2);
      let start;
      this.playing = true;
      const step = (now) => {
        start ??= now;
        // Keep nearly coincident sample and refresh boundaries together as their clocks drift.
        const elapsedFrames = (now - start + refreshToleranceMs) / frameDurationMs;
        const frame = Math.min(this.count - 1, first + Math.floor(elapsedFrames));
        if (frame !== this.frame && !this.paint(frame)) {
          this.seek(frame, true);
          return;
        }
        if (frame === this.count - 1) this.stop();
        else engine.raf = requestAnimationFrame(step);
      };
      engine.raf = requestAnimationFrame(step);
    },
    stop() {
      const engine = engines.get(this);
      if (engine.raf !== null) cancelAnimationFrame(engine.raf);
      engine.raf = null;
      this.playing = false;
    },
  },
};
