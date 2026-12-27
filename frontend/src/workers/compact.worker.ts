import { env, pipeline } from '@xenova/transformers';
env.allowLocalModels=false;
env.backends.onnx.wasm.numThreads=1;
let model: any;
self.onmessage=async ({data})=>{
 try {
  model ??= await pipeline("text2text-generation","Xenova/flan-t5-small",{quantized:true});
  const result=await model("question: "+data.question+" context: "+data.passage,{max_new_tokens:48,do_sample:false});
  self.postMessage({answer:result[0].generated_text});
 }catch(e){self.postMessage({error:String(e)})}
}
