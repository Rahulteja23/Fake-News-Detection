const test = require('node:test');
const assert = require('node:assert/strict');
const path = require('node:path');
const {endpoint} = require(path.resolve(process.argv[2] || 'artifacts/site', 'lib/service.js'));

function call(fn, body, method='POST', content='application/json') {
  const messages = [], headers = {};
  const res = {setHeader(k,v){headers[k]=v}, end(data){this.data=JSON.parse(data)}};
  const {log,error} = console;
  console.log=console.error=msg=>messages.push(JSON.parse(msg));
  try {fn({body,method,headers:{'content-type':content}},res)}
  finally {console.log=log;console.error=error}
  assert.equal(messages.length,1);
  assert.equal(messages[0].status,res.statusCode);
  assert.ok(res.data.duration_ms >= 0);
  assert.match(headers['Server-Timing'], /dur=/);
  assert.equal(headers['Cache-Control'],'no-store');
  return {status:res.statusCode,data:res.data,log:messages[0]};
}

test('health runs both paths and returns the model digest',()=>{
  const x=call(endpoint('health'),null,'GET');
  assert.equal(x.status,200);
  assert.equal(x.data.status,'ready');
  assert.equal(x.data.model_version,x.data.sha256.slice(0,12));
});
test('input validation and method errors',()=>{
  const fn=endpoint('predict');
  for (const bad of [{},{text:' '},{text:'a'.repeat(301)},{text:'ok',extra:true}])
    assert.equal(call(fn,bad).status,422);
  assert.equal(call(fn,'{').status,400);
  assert.equal(call(fn,null,'GET').status,405);
  assert.equal(call(fn,'bad','POST','text/plain').status,415);
});
test('predictions and logs',()=>{
  const fn=endpoint('predict');
  const out=call(fn,{text:'city council announces privateExample park'});
  assert.ok(out.data.contributions.length > 0);
  assert.ok(!JSON.stringify(out.log).includes('privateExample'));
  assert.equal(call(fn,{text:'Qzxwjk Vvzyyqq'}).data.label,'ABSTAIN');
});
test('errors are observable without exposing the input or stack',()=>{
  const fn=endpoint('predict',()=>{throw Error('privateExample')});
  const out=call(fn,{text:'privateExample'});
  assert.equal(out.status,500);
  assert.equal(out.log.outcome,'inference_failed');
  assert.ok(!JSON.stringify(out).includes('privateExample'));
});
