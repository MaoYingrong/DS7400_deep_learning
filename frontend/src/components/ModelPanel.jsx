import { useEffect, useState } from 'react'
import { fetchModel } from '../api'

/** Minimal SVG line chart: `series` = [{name, color, values}], x = epoch number. */
function LineChart({ title, series, yLabel }) {
  const W = 330, H = 170, m = { l: 44, r: 10, t: 22, b: 26 }
  const n = Math.max(1, ...series.map((s) => s.values.length))
  const all = series.flatMap((s) => s.values)
  const lo = Math.min(...all), hi = Math.max(...all, lo + 1e-6)
  const x = (i) => m.l + (n <= 1 ? 0 : (i / (n - 1)) * (W - m.l - m.r))
  const y = (v) => H - m.b - ((v - lo) / (hi - lo)) * (H - m.t - m.b)
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="chart" role="img" aria-label={title}>
      <text x={m.l} y={13} className="chart-title">{title}</text>
      {[0, 0.5, 1].map((t) => {
        const v = lo + t * (hi - lo)
        return <g key={t}><line x1={m.l} x2={W - m.r} y1={y(v)} y2={y(v)} stroke="#e6e4dc" /><text x={m.l - 4} y={y(v) + 3} textAnchor="end" className="chart-tick">{v.toFixed(3)}</text></g>
      })}
      <text x={(m.l + W - m.r) / 2} y={H - 4} textAnchor="middle" className="chart-tick">epoch (1–{n}) · {yLabel}</text>
      {series.map((s) => (
        <polyline key={s.name} fill="none" stroke={s.color} strokeWidth="2" points={s.values.map((v, i) => `${x(i)},${y(v)}`).join(' ')} />
      ))}
      {series.map((s, i) => (
        <g key={s.name} transform={`translate(${W - 130 + i * 42}, 13)`}><rect width="10" height="3" y="-2" fill={s.color} /><text x="14" y="2" className="chart-tick">{s.name}</text></g>
      ))}
    </svg>
  )
}

const LEVELS = [
  { key: 'level0', name: 'L0', color: '#8a8985', input: 'TF-IDF of title + abstract (20,000 terms)', hidden: 'one shared layer, 255 units', note: 'HW2 architecture, baseline' },
  { key: 'level1', name: 'L1', color: '#2a78d6', input: 'SPECTER2 embedding (768-d, frozen)', hidden: 'one shared layer, 255 units', note: 'only the input changes' },
  { key: 'level2', name: 'L2', color: '#eb6834', input: 'SPECTER2 embedding (768-d, frozen)', hidden: '3 × 85 units: problem | object | method', note: 'only the hidden layer is split (used in the app)' },
]
const E1_ROWS = [['L0 TF-IDF MLP: hidden vector', 'L0 (baseline)'], ['L1 SPECTER2 MLP: hidden vector', 'L1'], ['L2 split SPECTER2: category sub-vector', 'L2']]
const RET_ROWS = [
  ['SPECTER2 (untrained)', 'SPECTER2, untrained (baseline)'],
  ['L0 TF-IDF MLP: hidden vector', 'L0 shared vector'],
  ['L1 SPECTER2 MLP: hidden vector', 'L1 shared vector'],
  ['L2 split SPECTER2: category sub-vector', 'L2 aspect sub-vector'],
]
const ASP = ['problem', 'object', 'method']
const f3 = (v) => v.toFixed(3)

/** Best value per column gets bold. */
function bestOf(rows, get) {
  const vals = rows.map(get)
  return Math.max(...vals)
}

/** Overlay: what the model does, how the three levels compare, training curves and test results. */
export default function ModelPanel({ onClose }) {
  const [info, setInfo] = useState(null)
  const [error, setError] = useState(null)
  useEffect(() => { fetchModel().then(setInfo).catch((e) => setError(e.message)) }, [])

  if (!info) return <div className="overlay" onClick={onClose}><div className="modal">{error ? `Error: ${error}` : 'Loading model…'} <button onClick={onClose}>Close</button></div></div>

  const tm = info.test_metrics
  const e1 = (key, a, metric) => tm[key].E1[a][metric]
  const curve = (k) => LEVELS.map((l) => ({ name: l.name, color: l.color, values: info.levels[l.key].history.map((h) => h[k]) }))
  const retCols = [...ASP.map((a) => [`E2_${a}`, a]), ['E3_method_nDCG10', 'nDCG@10'], ['E3_method_Recall10', 'Recall@10']]

  return (
    <div className="overlay" onClick={onClose}>
      <div className="modal wide" onClick={(e) => e.stopPropagation()} role="dialog" aria-label="Model and results">
        <div className="modal-head">
          <h2>Neural network · problem, object, method</h2>
          <button className="toast-x" onClick={onClose} aria-label="Close">×</button>
        </div>
        <p className="small">
          The network predicts a paper's PhySH labels in three aspects – <b>problem</b> (Research Areas, {info.n_labels.problem} labels),
          <b> object</b> (Physical Systems, {info.n_labels.object}) and <b>method</b> (Techniques, {info.n_labels.method}) – from its title and abstract.
          Its hidden layer doubles as a paper embedding: in L2 it is split into one sub-vector per aspect, so papers can be searched by one aspect at a time
          (e.g. the same method in another field). Trained on 20,930 APS papers (2016–2022), tested on 3,000 others; none of the 2,000 papers on the map was used for training.
          Neighbours are searched among {info.corpus_size.toLocaleString()} papers.
        </p>

        <div className="modal-grid">
          <div>
            <h3>Three levels – each changes one thing</h3>
            <table className="metrics left">
              <thead><tr><th></th><th>input</th><th>hidden layer</th><th>parameters</th></tr></thead>
              <tbody>
                {LEVELS.map((l) => (
                  <tr key={l.key}><td><i className="swatch" style={{ background: l.color }} />{l.name}</td><td>{l.input}</td><td>{l.hidden}<br /><span className="muted small">{l.note}</span></td><td>{info.levels[l.key].n_params.toLocaleString()}</td></tr>
                ))}
              </tbody>
            </table>
            <p className="small muted">All: binary cross-entropy summed over the three label sets, ReLU, dropout 0.3, Adam (lr 0.001), batch 128,
              weights of the epoch with the lowest validation loss (early stopping, patience 8).</p>
            <LineChart title="Validation loss" yLabel="BCE" series={curve('val_loss')} />
            <LineChart title="Training loss" yLabel="BCE" series={curve('train_loss')} />
          </div>

          <div>
            <h3>Label prediction (test, baseline L0)</h3>
            <table className="metrics">
              <thead><tr><th></th>{ASP.map((a) => <th key={a} colSpan={2}>{a}</th>)}</tr>
                <tr><th></th>{ASP.map((a) => [<th key={a + 'm'}>mAP</th>, <th key={a + 'f'}>micro-F1</th>])}</tr></thead>
              <tbody>
                {E1_ROWS.map(([key, name]) => (
                  <tr key={key}><td>{name}</td>{ASP.map((a) => ['mAP', 'micro_F1'].map((m) => {
                    const v = e1(key, a, m)
                    return <td key={a + m} className={v === bestOf(E1_ROWS, ([k]) => e1(k, a, m)) ? 'best' : ''}>{f3(v)}</td>
                  }))}</tr>
                ))}
              </tbody>
            </table>

            <h3>Finding similar papers (test, baseline: untrained SPECTER2)</h3>
            <table className="metrics">
              <thead><tr><th></th><th colSpan={3}>nDCG@10 by aspect</th><th colSpan={2}>same method, other disciplines</th></tr>
                <tr><th></th>{retCols.map(([k, t]) => <th key={k}>{t}</th>)}</tr></thead>
              <tbody>
                {RET_ROWS.map(([key, name]) => (
                  <tr key={key}><td>{name}</td>{retCols.map(([k]) => {
                    const v = tm[key][k]
                    return <td key={k} className={v === bestOf(RET_ROWS, ([kk]) => tm[kk][k]) ? 'best' : ''}>{f3(v)}</td>
                  })}</tr>
                ))}
              </tbody>
            </table>
            <p className="small muted">A retrieved paper counts as relevant if it shares at least one concept of that aspect with the query. Mean of 3 seeds; bold = best.</p>

            <h3>What the comparison shows</h3>
            <ul className="small findings">
              <li>Training on PhySH labels helps: every trained model finds more relevant papers than the untrained SPECTER2 embedding.</li>
              <li>Splitting the hidden layer (L2) beats L1's shared vector on every aspect, most for methods across disciplines
                ({f3(tm['L1 SPECTER2 MLP: hidden vector'].E3_method_nDCG10)} → {f3(tm['L2 split SPECTER2: category sub-vector'].E3_method_nDCG10)}),
                but predicts labels slightly worse.</li>
              <li>The frozen SPECTER2 input is weaker than TF-IDF throughout: many PhySH concepts appear in the abstract almost word for word.</li>
              <li>Ablation: ranking by L1's predicted probabilities for the aspect gives an even better per-aspect vector
                ({f3(tm['L1 SPECTER2 MLP: predicted probs (control)'].E3_method_nDCG10)} across disciplines), so L2's gain comes from having one vector per aspect, not from the split itself.</li>
            </ul>
          </div>
        </div>
      </div>
    </div>
  )
}
