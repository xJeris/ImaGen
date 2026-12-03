/**
 * ImaGen API Client — fetch wrappers + WebSocket for progress.
 */

const API = {
  /** Base URL (same origin) */
  base: '',

  /** Active WebSocket connection */
  ws: null,

  /** Registered progress/status handlers */
  _handlers: [],

  /** True after the server sends a shutdown message — suppresses reconnect */
  _shuttingDown: false,

  /** Consecutive reconnect failures (reset on successful open) */
  _reconnectFails: 0,

  // ── WebSocket ─────────────────────────────────────────────

  connectWebSocket() {
    if (this._shuttingDown) return;

    const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
    const url = `${proto}//${location.host}/ws/progress`;
    this.ws = new WebSocket(url);

    this.ws.onopen = () => {
      this._reconnectFails = 0;
    };

    this.ws.onmessage = (evt) => {
      try {
        const data = JSON.parse(evt.data);
        if (data.type === 'shutdown') {
          this._shuttingDown = true;
          this._showShutdownScreen();
          return;
        }
        this._handlers.forEach(fn => fn(data));
      } catch (e) {
        console.error('WebSocket parse error:', e);
      }
    };

    this.ws.onclose = () => {
      if (this._shuttingDown) return;
      this._reconnectFails++;
      // After 3 consecutive failures, the server is gone
      if (this._reconnectFails >= 3) {
        this._showShutdownScreen();
        return;
      }
      setTimeout(() => this.connectWebSocket(), 2000);
    };

    this.ws.onerror = () => {
      this.ws.close();
    };
  },

  _showShutdownScreen() {
    document.title = 'ImaGen — Stopped';
    document.body.innerHTML = '';
    document.body.style.cssText =
      'display:flex;align-items:center;justify-content:center;' +
      'height:100vh;margin:0;background:#1a1a2e;color:#94a3b8;' +
      'font-family:system-ui,sans-serif;text-align:center;';
    const msg = document.createElement('div');
    msg.innerHTML =
      '<h1 style="color:#c88cff;font-size:24px;margin-bottom:12px;">ImaGen has stopped</h1>' +
      '<p style="font-size:14px;">The server has been shut down.<br>This window can now be closed.</p>';
    document.body.appendChild(msg);
  },

  /** Register a handler for WebSocket messages */
  onProgress(fn) {
    this._handlers.push(fn);
  },

  // ── Generic fetch helpers ─────────────────────────────────

  async get(path) {
    const res = await fetch(`${this.base}${path}`);
    if (!res.ok) {
      const err = await res.json().catch(() => ({ error: res.statusText }));
      throw new Error(err.error || res.statusText);
    }
    return res.json();
  },

  async post(path, body = {}) {
    const res = await fetch(`${this.base}${path}`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({ error: res.statusText }));
      throw new Error(err.error || res.statusText);
    }
    return res.json();
  },

  async postForm(path, formData) {
    const res = await fetch(`${this.base}${path}`, {
      method: 'POST',
      body: formData,
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({ error: res.statusText }));
      throw new Error(err.error || res.statusText);
    }
    return res.json();
  },

  async del(path) {
    const res = await fetch(`${this.base}${path}`, { method: 'DELETE' });
    if (!res.ok) {
      const err = await res.json().catch(() => ({ error: res.statusText }));
      throw new Error(err.error || res.statusText);
    }
    return res.json();
  },

  // ── Token Count ──────────────────────────────────────────

  tokenCount(text, architecture, mode = 'image') {
    return this.post('/api/token-count', { text, architecture, mode });
  },

  // ── Status ────────────────────────────────────────────────

  getStatus() {
    return this.get('/api/status');
  },

  // ── Architecture ──────────────────────────────────────────

  getArchitectures() {
    return this.get('/api/architectures');
  },

  switchArchitecture(arch) {
    return this.post('/api/architecture', { architecture: arch });
  },

  // ── Models ────────────────────────────────────────────────

  getModels() {
    return this.get('/api/models');
  },

  getModelsForArch(arch) {
    return this.get(`/api/models-for-arch?arch=${encodeURIComponent(arch)}`);
  },

  loadModel(model) {
    return this.post('/api/model', { model });
  },

  // ── LoRAs ─────────────────────────────────────────────────

  getLoras() {
    return this.get('/api/loras');
  },

  getLoraTriggers(name) {
    return this.get(`/api/lora-triggers?name=${encodeURIComponent(name)}`);
  },

  // ── VAEs ──────────────────────────────────────────────────

  getVaes() {
    return this.get('/api/vaes');
  },

  loadVae(vae) {
    return this.post('/api/vae', { vae });
  },

  // ── Upscalers ─────────────────────────────────────────────

  getUpscalers() {
    return this.get('/api/upscalers');
  },

  // ── Schedulers ────────────────────────────────────────────

  getSchedulers() {
    return this.get('/api/schedulers');
  },

  // ── Generation ────────────────────────────────────────────

  generate(params) {
    return this.post('/api/generate', params);
  },

  img2img(formData) {
    return this.postForm('/api/img2img', formData);
  },

  inpaint(formData) {
    return this.postForm('/api/inpaint', formData);
  },

  interrupt() {
    return this.post('/api/interrupt');
  },

  // ── Save ──────────────────────────────────────────────────

  saveImage(mode, saveHistory, index = null) {
    const body = { mode, save_history: saveHistory };
    if (index !== null) body.index = index;
    return this.post('/api/save', body);
  },

  saveAll(saveHistory) {
    return this.post('/api/save-all', { save_history: saveHistory });
  },

  // ── Outputs ───────────────────────────────────────────────

  getOutputs(filterType = 'All', sortOrder = 'Newest First') {
    const params = new URLSearchParams({ filter_type: filterType, sort_order: sortOrder });
    return this.get(`/api/outputs?${params}`);
  },

  getOutputUrl(filename) {
    return `/api/outputs/${encodeURIComponent(filename)}`;
  },

  getOutputThumbUrl(filename) {
    return `/api/outputs/thumb/${encodeURIComponent(filename)}`;
  },

  deleteOutput(filename) {
    return this.del(`/api/outputs/${encodeURIComponent(filename)}`);
  },

  deleteOutputsBatch(filenames) {
    return this.post('/api/outputs/delete-batch', { filenames });
  },

  // ── Video ──────────────────────────────────────────────────

  getVideoArchitectures() {
    return this.get('/api/video/architectures');
  },

  switchVideoArchitecture(arch) {
    return this.post('/api/video/architecture', { architecture: arch });
  },

  getVideoModels() {
    return this.get('/api/video/models');
  },

  loadVideoModel(model) {
    return this.post('/api/video/model', { model });
  },

  getVideoLoras() {
    return this.get('/api/video/loras');
  },

  getVideoVramEstimate(duration, fps, resolution = '480p') {
    return this.get(`/api/video/vram-estimate?duration=${duration}&fps=${fps}&resolution=${resolution}`);
  },

  generateVideo(params) {
    return this.post('/api/video/generate', params);
  },

  getVideoPreviewUrl() {
    return `/api/video/preview?t=${Date.now()}`;
  },

  interruptVideo() {
    return this.post('/api/video/interrupt');
  },

  saveVideo() {
    return this.post('/api/video/save');
  },

  // ── Image-to-Video ───────────────────────────────────────

  getI2VModels() {
    return this.get('/api/video/i2v/models');
  },

  loadI2VModel(model) {
    return this.post('/api/video/i2v/model', { model });
  },

  generateI2V(formData) {
    return this.postForm('/api/video/img2vid', formData);
  },

  getI2VPreviewUrl() {
    return `/api/video/i2v/preview?t=${Date.now()}`;
  },

  interruptI2V() {
    return this.post('/api/video/i2v/interrupt');
  },

  saveI2V() {
    return this.post('/api/video/i2v/save');
  },

  // ── First-Last-Frame-to-Video ─────────────────────────────

  getFLF2VModels() {
    return this.get('/api/video/flf2v/models');
  },

  loadFLF2VModel(model) {
    return this.post('/api/video/flf2v/model', { model });
  },

  generateFLF2V(formData) {
    return this.postForm('/api/video/flf2v/generate', formData);
  },

  getFLF2VPreviewUrl() {
    return `/api/video/flf2v/preview?t=${Date.now()}`;
  },

  interruptFLF2V() {
    return this.post('/api/video/flf2v/interrupt');
  },

  saveFLF2V() {
    return this.post('/api/video/flf2v/save');
  },

  // ── ControlNet ──────────────────────────────────────────────

  getControlNetModels() {
    return this.get('/api/controlnet/models');
  },

  getControlNetPreprocessors() {
    return this.get('/api/controlnet/preprocessors');
  },

  loadControlNet(model) {
    return this.post('/api/controlnet/load', { model });
  },

  preprocessControlNet(formData) {
    return this.postForm('/api/controlnet/preprocess', formData);
  },

  generateControlNet(formData) {
    return this.postForm('/api/controlnet/generate', formData);
  },

  interruptControlNet() {
    return this.post('/api/controlnet/interrupt');
  },

  saveControlNet(saveHistory) {
    return this.post('/api/controlnet/save', { save_history: saveHistory });
  },

  // ── AnimateDiff ────────────────────────────────────────────

  getAnimateModels() {
    return this.get('/api/animate/models');
  },

  loadAnimateModels(base_model, motion_adapter, sparsectrl) {
    return this.post('/api/animate/load', { base_model, motion_adapter, sparsectrl });
  },

  getAnimateVramEstimate(num_frames, fps) {
    return this.get(`/api/animate/vram-estimate?num_frames=${num_frames}&fps=${fps}`);
  },

  generateAnimation(formData) {
    return this.postForm('/api/animate/generate', formData);
  },

  getAnimatePreviewUrl() {
    return `/api/animate/preview?t=${Date.now()}`;
  },

  interruptAnimation() {
    return this.post('/api/animate/interrupt');
  },

  saveAnimation() {
    return this.post('/api/animate/save');
  },

  // ── CivitAI Browser ──────────────────────────────────────

  getCivitaiEnabled() {
    return this.get('/api/civitai/enabled');
  },

  setCivitaiEnabled(enabled) {
    return this.post('/api/civitai/enabled', { enabled });
  },

  searchCivitai(params) {
    const qs = new URLSearchParams(params);
    return this.get(`/api/civitai/search?${qs}`);
  },

  downloadCivitai(body) {
    return this.post('/api/civitai/download', body);
  },

  getCivitaiKey() {
    return this.get('/api/civitai/apikey');
  },

  saveCivitaiKey(key) {
    return this.post('/api/civitai/apikey', { key });
  },

  // ── LoRA Training ────────────────────────────────────────

  startTraining(body) {
    return this.post('/api/train/start', body);
  },

  stopTraining() {
    return this.post('/api/train/stop');
  },

  // ── Profiles ─────────────────────────────────────────────

  getProfiles() {
    return this.get('/api/profiles');
  },

  loadProfile(name) {
    return this.get(`/api/profiles/${encodeURIComponent(name)}`);
  },

  saveProfile(name, body) {
    return this.post(`/api/profiles/${encodeURIComponent(name)}`, body);
  },

  deleteProfile(name) {
    return this.del(`/api/profiles/${encodeURIComponent(name)}`);
  },

  // ── Shutdown ──────────────────────────────────────────────

  shutdown() {
    return this.post('/api/shutdown');
  },
};
