import { useEffect, useState } from 'react'
import { fetchNeighbours, fetchPrediction } from '../api'

const ASPECTS = [
  { key: 'problem', label: 'Problem', hint: 'PhySH Research Areas: what question the paper studies' },
  { key: 'object', label: 'Object', hint: 'PhySH Physical Systems: what system or material it studies' },
  { key: 'method', label: 'Method', hint: 'PhySH Techniques: how it studies it' },
]
const MODEL_OPTIONS = [
  ['level2', 'L2 · decomposed'],
  ['level1', 'L1 · shared vector'],
]

function Segmented({ value, options, onChange, label }) {
  return (
    <div className="segmented" role="radiogroup" aria-label={label}>
      {options.map(([v, text, title]) => (
        <button key={v} role="radio" aria-checked={value === v} title={title} className={value === v ? 'on' : ''} onClick={() => onChange(v)}>{text}</button>
      ))}
    </div>
  )
}

/** Predicted labels per aspect (top 5 with probabilities), with a check mark when the label is recorded for the paper. */
function Predictions({ res }) {
  return (
    <div className="aspect-grid">
      {ASPECTS.map(({ key, label, hint }) => {
        const a = res.aspects[key]
        const outside = a.recorded.filter((r) => !r.in_vocab).length
        return (
          <div key={key} className="aspect-col">
            <h4 title={hint}>{label}</h4>
            {a.top.map((t) => (
              <div className="bar-row" key={t.label} title={t.recorded ? 'recorded PhySH label of this paper' : 'not recorded for this paper'}>
                <span className={`bar-label ${t.recorded ? 'hit' : ''}`}>{t.recorded ? '✓ ' : ''}{t.label}</span>
                <span className="bar"><i style={{ width: `${Math.min(100, t.prob * 100)}%` }} /></span>
                <span className="bar-pct">{(t.prob * 100).toFixed(0)}%</span>
              </div>
            ))}
            <p className="small muted recorded">
              Recorded: {a.recorded.length ? a.recorded.map((r) => r.label).join('; ') : 'none'}
              {outside > 0 && ` (${outside} outside the model's ${label.toLowerCase()} labels)`}
            </p>
          </div>
        )
      })}
    </div>
  )
}

/**
 * The HW4 model output for one paper: predicted problem / object / method labels, and the nearest papers along the
 * chosen aspect. `settings` = {model, aspect, otherDisciplines} lives in App so it survives selecting another paper.
 */
export default function FacetPanel({ doi, backendOnline, settings, setSettings, onSelect, onNeighbours }) {
  const [pred, setPred] = useState(null)
  const [nbrs, setNbrs] = useState(null)
  const [err, setErr] = useState(null)
  const [loading, setLoading] = useState(false)
  const { model, aspect, otherDisciplines } = settings
  const set = (k, v) => setSettings((s) => ({ ...s, [k]: v }))

  useEffect(() => {
    if (!backendOnline) return
    let alive = true
    setErr(null)
    fetchPrediction(doi, model).then((r) => alive && setPred(r)).catch((e) => alive && setErr(e.message))
    return () => { alive = false }
  }, [doi, model, backendOnline])

  useEffect(() => {
    if (!backendOnline) return
    let alive = true
    setLoading(true)
    fetchNeighbours(doi, { aspect, model, k: 10, otherDisciplines })
      .then((r) => {
        if (!alive) return
        setNbrs(r)
        onNeighbours(r.results.map((p) => p.viewer_id).filter((v) => v != null))
      })
      .catch((e) => alive && setErr(e.message))
      .finally(() => alive && setLoading(false))
    return () => { alive = false }
  }, [doi, model, aspect, otherDisciplines, backendOnline]) // eslint-disable-line react-hooks/exhaustive-deps

  if (!backendOnline) {
    return <section className="facet-panel"><h3>Problem · object · method</h3><p className="muted small">The model needs the backend (see README).</p></section>
  }
  const aspectLabel = ASPECTS.find((a) => a.key === aspect).label.toLowerCase()
  return (
    <section className="facet-panel">
      <div className="facet-head">
        <h3>Problem · object · method</h3>
        <Segmented label="Model" value={model} onChange={(v) => set('model', v)}
          options={MODEL_OPTIONS.map(([v, t]) => [v, t, v === 'level2' ? 'hidden layer split into one 85-unit sub-vector per aspect' : 'one 255-unit hidden layer shared by all aspects (comparison model)'])} />
      </div>
      {err && <p className="small error-text">{err}</p>}
      {pred ? (
        <>
          <p className="small muted">
            Predicted PhySH labels ({pred.model_name}). This paper was {pred.split}.
            {!pred.has_abstract && ' It has no abstract, so the prediction uses the title only.'}
          </p>
          <Predictions res={pred} />
        </>
      ) : !err && <p className="muted small">Predicting…</p>}

      <h3 className="similar-head">Similar papers by
        <Segmented label="Aspect" value={aspect} onChange={(v) => set('aspect', v)} options={ASPECTS.map((a) => [a.key, a.label, a.hint])} />
      </h3>
      <label className="check small">
        <input type="checkbox" checked={otherDisciplines} onChange={(e) => set('otherDisciplines', e.target.checked)} />
        Only papers from other disciplines {nbrs?.query_discipline ? `(not ${nbrs.query_discipline})` : ''}
      </label>
      <p className="small muted">
        {model === 'level2'
          ? `Ranked by the ${aspectLabel} sub-vector only, among ${'28,930'} APS papers.`
          : 'L1 has one vector, so the ranking is the same for every aspect; the tags show what is shared for the chosen aspect.'}
        {' '}Green tags = {aspectLabel} labels shared with this paper. Map: highlighted dots are neighbours in the sample.
      </p>
      {loading && !nbrs && <p className="muted small">Searching…</p>}
      {nbrs && (
        <ol className={`nbr-list ${loading ? 'stale' : ''}`}>
          {nbrs.results.map((p) => (
            <li key={p.doi}>
              {p.viewer_id != null ? (
                <button className="nbr-title link" onClick={() => onSelect(p.viewer_id, true)} title="In the map sample: click to open">{p.title}</button>
              ) : (
                <a className="nbr-title" href={`https://doi.org/${p.doi}`} target="_blank" rel="noreferrer" title="Not in the map sample: opens the paper">{p.title} ↗</a>
              )}
              <span className="r-meta">{p.journal} {p.year} · {p.discipline || 'no discipline'} · similarity {p.score.toFixed(2)}</span>
              <span className="nbr-tags">
                {p.labels.length === 0 && <span className="muted small">no recorded {aspectLabel} labels</span>}
                {p.labels.map((l) => <span key={l} className={p.shared.includes(l) ? 'tag shared' : 'tag'}>{l}</span>)}
              </span>
            </li>
          ))}
          {nbrs.results.length === 0 && <li className="muted small">No papers found.</li>}
        </ol>
      )}
    </section>
  )
}
