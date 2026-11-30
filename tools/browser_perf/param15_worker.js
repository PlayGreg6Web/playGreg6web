/* Original synthetic WGPK -> default production worker -> GPU readback. */
importScripts('./wgpu_worker.js', './render_state_packets.js');

self.onmessage = async ({ data: { variant } }) => {
  const results = {};
  let device;
  try {
    const packs = {}, reflections = {};
    for (const mode of ['normal', 'identity']) {
      const prefix = `/fixture/${variant}/${mode}`;
      packs[mode] = await (await fetch(prefix + '/pack')).arrayBuffer();
      reflections[mode] = await (await fetch(prefix + '/reflect')).json();
    }
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter) throw Error('No WebGPU adapter');
    device = await adapter.requestDevice();
    let vertexCompatModules = 0;
    const createShaderModule = device.createShaderModule.bind(device);
    device.createShaderModule = descriptor => {
      if (String(descriptor.label || '').endsWith(':interstage-compat')) vertexCompatModules += 1;
      return createShaderModule(descriptor);
    };
    let lost = null;
    const uncaptured = [];
    device.lost.then(info => { if (info.reason !== 'destroyed') lost = info.message; });
    device.addEventListener('uncapturederror', event => uncaptured.push(event.error.message));
    const stageHash = stage => Object.keys(reflections.normal.stages)
      .find(key => reflections.normal.stages[key].stage === stage);
    const vsHash = stageHash('vertex'), psHash = stageHash('fragment');

    function packet(opcode, size = 0, write = () => {}) {
      const bytes = new Uint8Array(8 + size), view = new DataView(bytes.buffer);
      view.setUint16(0, opcode, true); view.setUint32(4, size, true); write(view, 8);
      return bytes;
    }
    function concat(...packets) {
      const bytes = new Uint8Array(packets.reduce((sum, value) => sum + value.length, 0));
      let offset = 0;
      for (const value of packets) { bytes.set(value, offset); offset += value.length; }
      return bytes;
    }
    function shader(id, stage, hash) {
      const text = new TextEncoder().encode('hash:' + hash);
      return packet(5, (16 + text.length + 3) & ~3, (view, offset) => {
        view.setUint32(offset, id, true); view.setUint32(offset + 4, stage, true);
        view.setUint32(offset + 8, text.length, true);
        new Uint8Array(view.buffer, offset + 16, text.length).set(text);
      });
    }
    function pipeline() {
      return packet(24, 392, (view, offset) => {
        view.setUint32(offset, 90, true); view.setUint32(offset + 4, 10, true);
        view.setUint32(offset + 8, 11, true);
        const key = offset + 16;
        view.setUint32(key + 20, 1, true); view.setUint8(key + 24, 22);
        view.setUint8(key + 26, 15); view.setUint8(key + 152, 4);
        view.setUint32(key + 160, 1, true); view.setUint32(key + 164, 0xffffffff, true);
      });
    }
    async function run(mode, asyncMode) {
      const compatBefore = vertexCompatModules;
      device.pushErrorScope('validation');
      const context = new OffscreenCanvas(1, 1).getContext('webgpu');
      context.configure({ device, format: 'rgba8unorm' });
      // Pipeline cache is null on the production RP2 route; fallback stays enabled.
      const processor = new PlayGta6Wgpu.WgpuCommandProcessor(device, context, {
        format: 'rgba8unorm', enablePipelineCache: false,
        ...(asyncMode ? {} : { enableAsyncPipelines: false }),
      });
      PlayGta6RenderState.installRenderStatePackets(processor);
      const selected = mode === 'identity' ? 'identity' : 'normal';
      processor.loadWgslPack(packs[selected], selected);
      if (mode === 'normal' || mode === 'identity') processor.loadStageReflection(reflections[selected]);
      processor.executeCommandBuffer(concat(shader(10, 0, vsHash), shader(11, 1, psHash)));
      if (mode === 'late') {
        processor.ensureShaderModule(11);
        processor.loadStageReflection(reflections.normal);
      }
      processor.executeCommandBuffer(pipeline());
      const deadline = performance.now() + 5000;
      while (!processor.pipelines.has(90) && performance.now() < deadline) {
        await new Promise(resolve => setTimeout(resolve, 5));
      }
      const validPipeline = processor.pipelines.has(90);
      const texture = packet(12, 32, (view, offset) => {
        [20, 1, 1, 1, 1, 0, 19, 1].forEach((value, i) => view.setUint32(offset + i * 4, value, true));
      });
      const begin = packet(26, 368, (view, offset) => {
        view.setUint32(offset, 1, true); view.setUint32(offset + 8, 20, true);
        view.setUint8(offset + 12, 2); view.setUint8(offset + 13, 1);
      });
      const bind = packet(9, 4, (view, offset) => view.setUint32(offset, 90, true));
      const draw = packet(6, 16, (view, offset) => {
        view.setUint32(offset, 1, true); view.setUint32(offset + 4, 1, true);
      });
      processor.executeCommandBuffer(concat(texture, packet(1), begin, bind, draw, packet(27), packet(7)),
        { coalescePresents: false });
      const target = processor.textures.get(20);
      if (!target) throw Error('Missing readback target');
      const output = device.createBuffer({ size: 256, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
      const encoder = device.createCommandEncoder();
      encoder.copyTextureToBuffer({ texture: target }, { buffer: output, bytesPerRow: 256 }, { width: 1, height: 1 });
      device.queue.submit([encoder.finish()]);
      await output.mapAsync(GPUMapMode.READ);
      const pixel = Array.from(new Uint8Array(output.getMappedRange(), 0, 4));
      output.unmap(); output.destroy();
      const gpuError = (await device.popErrorScope())?.message || null;
      const result = { pixel, validPipeline, gpuError, errors: processor.getValidationErrors(),
        shaderSources: [10, 11].map(id => processor.shaderModules.get(id)?.source), lost, uncaptured,
        vertexCompatModules: vertexCompatModules - compatBefore };
      processor.destroy();
      return result;
    }
    for (const mode of ['normal', 'identity', 'missing', 'late']) results[mode] = await run(mode, true);
    results.sync = await run('normal', false);
  } catch (error) {
    results.exception = String(error.stack || error);
  } finally {
    device?.destroy();
  }
  self.postMessage(results);
};
