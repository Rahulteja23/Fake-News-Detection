'use strict';
const {performance} = require('node:perf_hooks');
const {gunzipSync} = require('node:zlib');
const {createHash} = require('node:crypto');
const scorer = require('./offline');
let cached;

function load() {
  if (!cached) {
    const bytes = gunzipSync(Buffer.from(require('./weights.json').gzip, 'base64'));
    const digest = createHash('sha256').update(bytes).digest('hex');
    const data = JSON.parse(bytes);
    if (data.schema !== 'headline-tfidf-en-v1' ||
        data.terms.length !== data.idf.length || data.terms.length !== data.coefficients.length) {
      throw Error('unexpected model');
    }
    cached = {score: scorer(data, digest.slice(0, 12)), digest};
  }
  return cached;
}

function endpoint(route, getModel = load) {
  return (req, res) => {
    const start = performance.now();
    const health = route === 'health';
    const method = health ? 'GET' : 'POST';
    let version = 'unavailable';
    function finish(status, data) {
      const ms = Number((performance.now()-start).toFixed(3));
      const event = {route, status, duration_ms:ms, model:version, outcome:data.label || data.error || 'ready'};
      // Never include the headline, client identifiers or exception text.
      (status >= 500 ? console.error : console.log)(JSON.stringify(event));
      res.setHeader('Cache-Control','no-store');
      res.setHeader('Server-Timing','inference;dur=' + ms);
      res.setHeader('Content-Type','application/json; charset=utf-8');
      res.statusCode = status;
      res.end(JSON.stringify({...data, duration_ms:ms, model_version:version}));
    }
    try {
      if (req.method !== method) {
        res.setHeader('Allow', method);
        return finish(405, {error:'method_not_allowed'});
      }
      if (health) {
        const model = getModel();
        version = model.digest.slice(0,12);
        const ok = model.score('City council announces a new park').matched_terms > 0 &&
                   model.score('Qzxwjk Vvzyyqq').label === 'ABSTAIN';
        return ok ? finish(200, {status:'ready', sha256:model.digest}) :
                    finish(503, {error:'self_check_failed'});
      }
      if (!/^application\/json(?:;|$)/i.test(req.headers['content-type'] || '')) {
        return finish(415,{error:'json_required'});
      }
      let body;
      try {
        body = req.body;
        if (typeof body === 'string') body = JSON.parse(body);
      } catch {
        return finish(400,{error:'invalid_json'});
      }
      if (!body || typeof body.text !== 'string' || Object.keys(body).length !== 1 ||
          !body.text.trim() || Array.from(body.text.trim()).length > 300) {
        return finish(422,{error:'expected_one_headline_1_to_300_characters'});
      }
      const model = getModel();
      version = model.digest.slice(0,12);
      return finish(200,model.score(body.text.trim()));
    } catch {
      return finish(500,{error:'inference_failed'});
    }
  };
}
module.exports = {endpoint};
