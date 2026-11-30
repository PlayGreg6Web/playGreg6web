const fs=require('fs'),http=require('http'),os=require('os'),path=require('path'),{spawn}=require('child_process');
// Usage: node tools/browser_perf/check_shader_cache_lifetime.cjs REPOSITORY_ROOT CHROME
// The worker exercises original synthetic WGSL and GPU data only.
const root=path.resolve(process.argv[2] || '.'),chrome=process.argv[3],sleep=ms=>new Promise(r=>setTimeout(r,ms));
function probePassed(result) {
  return Boolean(result && !result.exception && !result.error && !result.deviceLost &&
    result.upload?.mismatch === 0 &&
    result.before?.values?.join(',') === '3,4,5,6' &&
    result.after?.values?.join(',') === '5,6,7,8' &&
    result.replacementOldStampCount === 0 && result.staleReferencedPackBytes === 0 &&
    result.clearStampCount === 0 && result.clearReferencedPackBytes === 0);
}
module.exports = { probePassed };
if (require.main === module) {
if (!chrome) throw Error('Provide REPOSITORY_ROOT CHROME');
(async()=>{const server=http.createServer((req,res)=>{res.setHeader('Cross-Origin-Opener-Policy','same-origin');res.setHeader('Cross-Origin-Embedder-Policy','require-corp');res.setHeader('Cache-Control','no-store');let u=new URL(req.url,'http://localhost');if(u.pathname==='/'){res.setHeader('Content-Type','text/html');res.end('<script>window.result=null;let w=new Worker("/workers/probe-worker.js");w.onmessage=e=>window.result=e.data;w.onerror=e=>window.result={error:e.message};w.postMessage({});</script>');return}let file=u.pathname==='/workers/probe-worker.js'?path.join(__dirname,'shader_cache_lifetime_worker.js'):path.join(root,'web',u.pathname);if(!fs.existsSync(file)){res.writeHead(404).end();return}res.setHeader('Content-Type','text/javascript');fs.createReadStream(file).pipe(res)});await new Promise(r=>server.listen(0,'127.0.0.1',r));let dir=fs.mkdtempSync(path.join(os.tmpdir(),'pg6-mem-'));let proc=spawn(chrome,['--headless=new','--no-first-run','--disable-background-networking','--enable-unsafe-webgpu','--remote-debugging-port=0','--user-data-dir='+dir,'about:blank'],{stdio:'ignore'});let ws;try{let port;for(let i=0;i<150&&!port;i++){try{port=fs.readFileSync(path.join(dir,'DevToolsActivePort'),'utf8').split('\n')[0]}catch{} await sleep(100)}if(!port)throw Error('No CDP');let v=await(await fetch('http://127.0.0.1:'+port+'/json/version')).json();ws=new WebSocket(v.webSocketDebuggerUrl);await new Promise((r,j)=>{ws.onopen=r;ws.onerror=j});let id=0,p=new Map();ws.onmessage=e=>{let m=JSON.parse(e.data),f=p.get(m.id);if(f){p.delete(m.id);m.error?f[1](m.error):f[0](m.result)}};let send=(method,params={},sessionId)=>new Promise((r,j)=>{let i=++id;p.set(i,[r,j]);ws.send(JSON.stringify({id:i,method,params,...(sessionId?{sessionId}:{})}))});let t=await send('Target.createTarget',{url:'http://127.0.0.1:'+server.address().port});let {sessionId}=await send('Target.attachToTarget',{targetId:t.targetId,flatten:true});await send('Runtime.enable',{},sessionId);let result;for(let i=0;i<600;i++){let x=await send('Runtime.evaluate',{expression:'window.result',returnByValue:true},sessionId);if(x.result.value){result=x.result.value;break}await sleep(100)}console.log(JSON.stringify(result||{error:'timeout'}));if(!probePassed(result)) throw Error('GPU lifecycle probe failed')}finally{ws?.close();proc.kill();server.close();await sleep(500);fs.rmSync(dir,{recursive:true,force:true,maxRetries:5,retryDelay:100})}})().catch(e=>{console.error(e);process.exitCode=1});

}
