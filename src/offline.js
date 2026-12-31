// The vocabulary already excludes English stop words. Each matching term
// contributes count * idf * coefficient / the document's L2 norm.
function createPredictor(model, version) {
  const index = new Map(model.terms.map((term, i) => [term, i]));
  const rounded = value => Number(value.toFixed(6));

  return function score(text) {
    const tokens = text.toLowerCase().match(/[\p{L}\p{N}_]{2,}/gu) || [];
    const counts = new Map();
    for (const word of tokens) {
      const i = index.get(word);
      if (i !== undefined) counts.set(i, (counts.get(i) || 0) + 1);
    }
    const info = {model_version: version, matched_terms: counts.size};
    if (!counts.size) {
      return {...info, label: 'ABSTAIN', margin: null, contributions: []};
    }

    const features = Array.from(counts, ([i, count]) => ({
      i, value: count * model.idf[i]
    })).sort((a, b) => a.i - b.i);
    const norm = Math.sqrt(features.reduce((s, item) => s + item.value ** 2, 0));
    const terms = features.map(({i, value}) => ({
      term: model.terms[i],
      weight: (value / norm) * model.coefficients[i]
    }));
    const margin = model.intercept + terms.reduce((s, term) => s + term.weight, 0);
    const contributions = terms
      .sort((a, b) => Math.abs(b.weight) - Math.abs(a.weight))
      .slice(0, 5)
      .map(({term, weight}) => ({term, weight: rounded(weight)}));
    return {...info, label: margin > 0 ? 'REAL' : 'FAKE',
            margin: rounded(margin), contributions};
  };
}

if (typeof module !== 'undefined') module.exports = createPredictor;
