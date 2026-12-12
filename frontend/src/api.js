// Thin wrappers around the backend's REST API (backend/app/main.py).
const path = (doi) => doi.split('/').map(encodeURIComponent).join('/') // DOIs contain "/"

async function check(res) {
  if (!res.ok) throw new Error(`Backend error (HTTP ${res.status})`)
  return res
}

/** DOIs of every hidden paper. */
export const fetchHidden = () =>
  fetch('/api/hidden').then(check).then((r) => r.json()).then((rows) => rows.map((row) => row.doi))

export const hidePaperApi = (doi) => fetch(`/api/hidden/${path(doi)}`, { method: 'PUT' }).then(check)
export const restorePaperApi = (doi) => fetch(`/api/hidden/${path(doi)}`, { method: 'DELETE' }).then(check)
export const restoreAllApi = () => fetch('/api/hidden', { method: 'DELETE' }).then(check)

// ---- neural network, HW4 (backend/app/ml.py) ----
const json = (r) => r.json()
const qs = (params) => new URLSearchParams(params).toString()

/** Shipped models: descriptions, parameter counts, training curves, test metrics of all levels. */
export const fetchModel = () => fetch('/api/model').then(check).then(json)
/** Top predicted problem / object / method labels for one viewer paper. model = 'level2' | 'level1'. */
export const fetchPrediction = (doi, model) => fetch(`/api/predict/${path(doi)}?${qs({ model })}`).then(check).then(json)
/** Most similar papers along one aspect ('problem' | 'object' | 'method'). */
export const fetchNeighbours = (doi, { aspect, model, k = 10, otherDisciplines = false }) =>
  fetch(`/api/neighbours/${path(doi)}?${qs({ aspect, model, k, other_disciplines: otherDisciplines })}`).then(check).then(json)
