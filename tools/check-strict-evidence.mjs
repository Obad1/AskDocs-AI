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
