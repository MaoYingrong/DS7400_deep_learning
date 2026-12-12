import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

// https://vite.dev/config/
// Requests to /api are forwarded to the FastAPI backend (see ../backend), so the browser sees one origin.
// Set BACKEND_URL to use another backend address (default http://localhost:8000).
const api = { '/api': process.env.BACKEND_URL || 'http://localhost:8000' }
export default defineConfig({
  plugins: [react()],
  server: { proxy: api },
  preview: { proxy: api },
})
