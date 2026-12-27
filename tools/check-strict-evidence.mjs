import assert from 'node:assert/strict';
import { stripTypeScriptTypes } from 'node:module';
import { readFileSync } from 'node:fs';
import vm from 'node:vm';

// Exercise the real answer function without a browser, model downloads or user documents.
const read = name => stripTypeScriptTypes(readFileSync(new URL('../frontend/src/lib/llm/'+name+'.ts',import.meta.url),'utf8')).replace(/^import .*$/gm,'').replace(/^export /gm,'');
let chunks = [], calls = 0;
const ctx = { retrieve: async () => chunks, getLLMWorker: () => ({ generate: async () => { calls++; return 'generated' } }) };
vm.runInNewContext(read('confidence')+'\n'+read('engine'),ctx);
const ask = () => ctx.answerQuery('deadline', {mode:'StrictDocumentOnly'});
for(const sample of [[], [{score:0.1,text:'low'}], [{score:1,text:'  '}], [{score:NaN,text:'invalid'}]]){
  chunks = sample;
  const answer = await ask();
  assert.match(answer.text,/could not find evidence/);
  assert.equal(answer.result.chunks.length,0);
}
assert.equal(calls,0);
chunks = [{score:0.5,text:'Deadline is Friday',docId:'a',chunkId:'b'}, {score:0.2,text:'unrelated',chunkId:'c'}];
assert.equal((await ask()).result.retrieved_chunks.join(','),'b');
assert.equal(calls,1);
chunks = [];
await ctx.answerQuery('hello',{mode:'General'});
assert.equal(calls,2);
console.log('Strict evidence checks passed');

const workspaceChunks = [{id:'x',docId:'course',text:'The deadline is Tuesday.',page:3}];
const options={workspaceChunks,mode:'StrictDocumentOnly',threshold:0.5};
const hit=await ctx.answerQuery('When is the deadline?',options);
assert.equal(hit.result.chunks[0].page,3);
assert.match(hit.text,/Tuesday/);
assert.equal((await ctx.answerQuery('Who is the lecturer?',options)).result.chunks.length,0);
console.log('Workspace tests passed');
const worker = stripTypeScriptTypes(readFileSync(new URL('../frontend/src/workers/indexing.worker.ts',import.meta.url),'utf8'));
let modelStarts = 0;
let modelStops = 0;
const offline = {
  TextEncoder,setTimeout,clearTimeout,
  EmbeddingWorker: class { constructor() { modelStarts++; } terminate() { modelStops++; } },
  cleanText:clean=>({clean}),chunkText:text=>[{text}],sha256Hex:async()=>'hash',
  putDocument:async(...args)=>offline.out=args,
  Comlink:{proxy:f=>f,expose:api=>offline.api=api,wrap:()=>({embed:async()=>{throw Error('offline')}})}
};
vm.runInNewContext(worker.slice(worker.indexOf('const TEXT_DENSITY_FLOOR')),offline);
await offline.api.ingest({file:new File(['Deadline Tuesday'],'test.txt'),format:'TXT',docId:'1'});
assert.equal(offline.out[1][0].text,'Deadline Tuesday');
assert.equal(offline.out[2].length,0);
assert.equal(modelStarts,0);
await offline.api.ingest({file:new File(['Deadline Tuesday'],'test.txt'),format:'TXT',docId:'2',modelId:'optional-model'});
assert.equal(modelStarts,1);
assert.equal(modelStops,1);
assert.equal(offline.out[1][0].text,'Deadline Tuesday');
assert.equal(offline.out[2].length,0);
console.log('Source-only ingestion skipped the model; optional offline indexing fell back and stopped its worker.');
