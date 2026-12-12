import { useEffect, useMemo, useState } from 'react'
import { loadGraph } from './data'
import { fetchHidden, hidePaperApi, restorePaperApi, restoreAllApi } from './api'
import { buildColorMap } from './colors'
import GraphMap from './components/GraphMap'
import Sidebar from './components/Sidebar'
import DetailPanel from './components/DetailPanel'
import ModelPanel from './components/ModelPanel'

const DEFAULT_FILTERS = { journal: 'all', yearFrom: 2016, yearTo: 2022, minCited: 0, hiddenDisciplines: new Set(), showAllEdges: false }

export default function App() {
  const [graph, setGraph] = useState(null)
  const [error, setError] = useState(null)
  const [selectedId, setSelectedId] = useState(null)
  const [focus, setFocus] = useState(null) // {id} - tells the map to fly to a paper
  const [query, setQuery] = useState('')
  const [filters, setFilters] = useState(DEFAULT_FILTERS)
  const [hiddenDois, setHiddenDois] = useState(new Set()) // papers the user hid; mirrored from the backend database
  const [backendOnline, setBackendOnline] = useState(null) // null = still checking
  const [showModel, setShowModel] = useState(false)
  // HW4 model controls, kept here so they stay the same when another paper is selected
  const [facetSettings, setFacetSettings] = useState({ model: 'level2', aspect: 'method', otherDisciplines: false })
  const [neighbourIds, setNeighbourIds] = useState([]) // sample papers among the selected paper's neighbours (highlighted on the map)
  const [toast, setToast] = useState(null) // {message, undoDoi?} shown briefly at the bottom

  useEffect(() => {
    loadGraph().then(setGraph).catch((e) => setError(e.message))
    fetchHidden()
      .then((dois) => { setHiddenDois(new Set(dois)); setBackendOnline(true) })
      .catch(() => setBackendOnline(false))
  }, [])

  // Deep links (handy for sharing and screenshots): ?paper=<doi> opens a paper, ?panel=model opens the model panel,
  // ?aspect=problem|object|method, ?model=level1|level2 and ?other=1 preset the similar-papers controls.
  useEffect(() => {
    if (!graph) return
    const params = new URLSearchParams(window.location.search)
    const doi = params.get('paper')
    if (doi) {
      const n = graph.nodes.find((x) => x.doi.toLowerCase() === doi.toLowerCase())
      if (n) { setSelectedId(n.id); setFocus({ id: n.id }) } else setToast({ message: `Paper not in the sample: ${doi}` })
    }
    if (params.get('panel') === 'model') setShowModel(true)
    const aspect = params.get('aspect'), model = params.get('model')
    setFacetSettings((f) => ({
      model: ['level1', 'level2'].includes(model) ? model : f.model,
      aspect: ['problem', 'object', 'method'].includes(aspect) ? aspect : f.aspect,
      otherDisciplines: params.get('other') === '1' || f.otherDisciplines,
    }))
  }, [graph])

  useEffect(() => {
    if (!toast) return
    const t = setTimeout(() => setToast(null), 7000)
    return () => clearTimeout(t)
  }, [toast])

  // Hide / restore: update the screen immediately, then save to the backend (undo the change if saving fails).
  const changeHidden = async (dois, hide, apiCall) => {
    const before = hiddenDois
    setHiddenDois((prev) => {
      const next = new Set(prev)
      dois.forEach((d) => (hide ? next.add(d) : next.delete(d)))
      return next
    })
    try {
      await apiCall()
    } catch (e) {
      setHiddenDois(before)
      setToast({ message: `Couldn't save: ${e.message}` })
      return false
    }
    return true
  }
  const hidePaper = async (id) => {
    const n = graph.nodes[id]
    setSelectedId(null)
    if (await changeHidden([n.doi], true, () => hidePaperApi(n.doi))) {
      setToast({ message: `Hidden: ${n.title}`, undoDoi: n.doi })
    }
  }
  const restorePaper = (doi) => changeHidden([doi], false, () => restorePaperApi(doi))
  const restoreAll = () => changeHidden([...hiddenDois], false, restoreAllApi)

  const colorMap = useMemo(() => (graph ? buildColorMap(graph.disciplines) : {}), [graph])
  const journals = useMemo(() => (graph ? [...new Set(graph.nodes.map((n) => n.abbr))].sort() : []), [graph])
  const years = [2016, 2017, 2018, 2019, 2020, 2021, 2022]
  const hiddenNodes = useMemo(() => (graph ? graph.nodes.filter((n) => hiddenDois.has(n.doi)) : []), [graph, hiddenDois])

  // visible[i] is true when paper i is not hidden and passes every filter.
  const visible = useMemo(() => {
    if (!graph) return []
    const f = filters
    return graph.nodes.map(
      (n) =>
        !hiddenDois.has(n.doi) && !f.hiddenDisciplines.has(n.discipline) && (f.journal === 'all' || n.abbr === f.journal) &&
        n.year >= f.yearFrom && n.year <= f.yearTo && n.cited >= f.minCited,
    )
  }, [graph, filters, hiddenDois])
  const shown = useMemo(() => visible.filter(Boolean).length, [visible])

  // Search: every word must appear in the title, an author name, or the DOI. Hidden papers are skipped.
  const results = useMemo(() => {
    const words = query.toLowerCase().split(/\s+/).filter(Boolean)
    if (!graph || words.length === 0) return []
    return graph.nodes
      .filter((n) => !hiddenDois.has(n.doi) && words.every((w) => n.searchText.includes(w)))
      .sort((a, b) => b.cited - a.cited)
      .slice(0, 30)
  }, [graph, query, hiddenDois])

  // Select a paper; `fly` also moves the map to it (used for search results and list clicks).
  const select = (id, fly = false) => {
    setSelectedId(id)
    setNeighbourIds([])
    if (fly && id != null) {
      // Make sure the paper isn't hidden by a filter, otherwise there'd be nothing to fly to.
      if (!visible[id]) setFilters(DEFAULT_FILTERS)
      setFocus({ id })
    }
  }

  if (error) return <div className="status error">Failed to load data: {error}<br />Run <code>python pipeline/build_data.py</code> first.</div>
  if (!graph) return <div className="status">Loading papers…</div>

  return (
    <div className="app">
      <header>
        <h1>APS Paper Explorer · problem, object, method</h1>
        <span className="muted">
          {graph.nodes.length.toLocaleString()} sampled Physical Review papers (2016–2022) · {graph.edges.length.toLocaleString()} citation links
        </span>
        <button className="primary" disabled={backendOnline !== true} onClick={() => setShowModel(true)}>Model &amp; results</button>
        <span className={`backend-pill ${backendOnline === false ? 'off' : backendOnline ? 'on' : ''}`}>
          {backendOnline === null ? 'Checking backend…' : backendOnline ? `Backend connected · ${hiddenDois.size} hidden` : 'Backend offline'}
        </span>
      </header>
      <main>
        <Sidebar
          graph={graph} colorMap={colorMap} query={query} setQuery={setQuery} results={results}
          onSelect={select} filters={filters} setFilters={setFilters} journals={journals} years={years} shown={shown}
          hiddenNodes={hiddenNodes} onRestore={restorePaper} onRestoreAll={restoreAll}
        />
        <GraphMap
          graph={graph} visible={visible} colorMap={colorMap} selectedId={selectedId}
          focus={focus} showAllEdges={filters.showAllEdges} onSelect={select}
          neighbourIds={neighbourIds}
        />
        <DetailPanel
          key={`${selectedId}`} graph={graph} node={selectedId == null ? null : graph.nodes[selectedId]}
          colorMap={colorMap} onSelect={select} hiddenDois={hiddenDois} onHide={hidePaper} backendOnline={backendOnline === true}
          facetSettings={facetSettings} setFacetSettings={setFacetSettings} onNeighbours={setNeighbourIds}
        />
      </main>
      {showModel && <ModelPanel onClose={() => setShowModel(false)} />}
      {toast && (
        <div className="toast" role="status">
          <span>{toast.message}</span>
          {toast.undoDoi && <button onClick={() => { restorePaper(toast.undoDoi); setToast(null) }}>Undo</button>}
          <button className="toast-x" aria-label="Dismiss" onClick={() => setToast(null)}>×</button>
        </div>
      )}
    </div>
  )
}
