importScripts('./wgpu_worker.js', './resource_table.js');
self.onmessage = async () => {
  const result = {};
  try {
    const {WgslPackCache, buildWgslPackBuffer} = await import('./wgsl_pack_loader.js');
    const adapter = await navigator.gpu.requestAdapter();
    const device = await adapter.requestDevice();
    result.adapter = {vendor:adapter.info.vendor, architecture:adapter.info.architecture, device:adapter.info.device};
    let lost = false; device.lost.then(() => { lost = true; });
    device.pushErrorScope('validation');
    const cache = new WgslPackCache();
    const table = new PlayGta6ResourceTable.ResourceTable(device);
    const processor = new PlayGta6Wgpu.WgpuCommandProcessor(device, null, {wgslPackCache:cache,resourceTable:table,memoryProfile:'low',enableStagingPool:true,enableSwapchain:false});
    const source = n => `@group(0) @binding(0) var<storage, read_write> out: array<u32>; @compute @workgroup_size(1) fn main(@builtin(global_invocation_id) id:vec3<u32>) { out[id.x] = ${n}u + id.x; }`;
    let firstBuffer = buildWgslPackBuffer([{hash:1n,stage:'compute',wgsl:source(3) + '\n/*'+'x'.repeat(8*1024*1024)+'*/'}]);
    result.firstPackBytes = firstBuffer.byteLength;
    processor.loadWgslPack(firstBuffer, 'main'); firstBuffer = null;
    async function execute() {
      const module = cache.getOrCreateShaderModule(device,1n);
      const pipeline = await device.createComputePipelineAsync({layout:'auto',compute:{module,entryPoint:'main'}});
      const table = processor.resourceTable;
      table.createBuffer(11,{size:16,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC|GPUBufferUsage.COPY_DST});
      const buffer=table.getBuffer(11);
      const read=device.createBuffer({size:16,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});
      const group=device.createBindGroup({layout:pipeline.getBindGroupLayout(0),entries:[{binding:0,resource:{buffer}}]});
      const encoder=device.createCommandEncoder(), pass=encoder.beginComputePass();
      pass.setPipeline(pipeline);pass.setBindGroup(0,group);pass.dispatchWorkgroups(4);pass.end();
      encoder.copyBufferToBuffer(buffer,0,read,0,16);device.queue.submit([encoder.finish()]);
      await read.mapAsync(GPUMapMode.READ);const values=Array.from(new Uint32Array(read.getMappedRange()));read.unmap();read.destroy();
      const live=table.getStats().liveBufferBytes;table.destroyBuffer(11);
      return {values,live,afterDestroy:table.getStats().liveBufferBytes};
    }
    result.before=await execute();
    const firstStats=cache.getStats();
    processor.loadWgslPack(buildWgslPackBuffer([{hash:1n,stage:'compute',wgsl:source(5)}]),'main');
    result.replacementOldStampCount=(cache._cachedPackStamps || []).reduce((sum,x)=>sum+Number(x.pack !== cache._packs.get('main')),0);
    result.staleReferencedPackBytes=(cache._cachedPackStamps || []).reduce((sum,x)=>sum+(x.pack !== cache._packs.get('main') ? x.pack.byteLength : 0),0);
    result.after=await execute();
    result.afterStats=cache.getStats();
    cache.clear();
    result.clearStampCount=cache._cachedPackStamps?.length || 0;
    result.clearReferencedPackBytes=(cache._cachedPackStamps || []).reduce((sum,x)=>sum+x.pack.byteLength,0);
    result.initialPackReportedBytes=firstStats.totalPackBytes;
    const n=2*1024*1024, src=new Uint8Array(n);for(let i=0;i<n;i++)src[i]=i%251;
    table.createBuffer(22,{size:n,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.COPY_SRC});
    const dst=table.getBuffer(22), rb=device.createBuffer({size:n,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});
    const enc=device.createCommandEncoder(), pool=processor.stagingPool; pool.beginFrame(0);
    pool.stageBufferUpload(enc,dst,0,src.subarray(0,n/2));pool.stageBufferUpload(enc,dst,n/2,src.subarray(n/2));
    enc.copyBufferToBuffer(dst,0,rb,0,n);pool.prepareSubmit();device.queue.submit([enc.finish()]);pool.endFrame();
    await rb.mapAsync(GPUMapMode.READ);const received=new Uint8Array(rb.getMappedRange());let mismatch=0;for(let i=0;i<n;i++)if(received[i]!==src[i])mismatch++;rb.unmap();rb.destroy();
    await device.queue.onSubmittedWorkDone();await pool.waitForPendingMaps();
    result.upload={bytes:n,mismatch,pool:pool.getMemoryStats(),poolStats:pool.getStats()};table.destroyBuffer(22);
    result.staging=processor._stagingHelper.getStats();
    result.table=processor.resourceTable.getStats();
    result.error=(await device.popErrorScope())?.message || null;result.deviceLost=lost;
    processor.destroy(); device.destroy();
  } catch (e) { result.exception=String(e.stack||e); }
  self.postMessage(result);
};
