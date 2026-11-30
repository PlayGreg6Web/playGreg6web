'use strict';
// Instrument queue calls while running the unmodified production worker handler.
const originalWriteTexture = GPUQueue.prototype.writeTexture;
GPUQueue.prototype.writeTexture = function(destination, data, layout, size) {
  postMessage({ type: 'probe-texture-write', bytes: data.byteLength });
  return originalWriteTexture.call(this, destination, data, layout, size);
};
const originalImportScripts = importScripts;
self.importScripts = (...paths) => originalImportScripts(...paths.map((path) =>
  path.startsWith('./') ? '../../web/workers/' + path.slice(2) : path));
importScripts('../../web/workers/wgpu_worker.js');
