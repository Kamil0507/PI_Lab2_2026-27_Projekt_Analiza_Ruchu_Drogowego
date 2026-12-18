import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

// Backend FastAPI działa na :8000 – w trybie dev przekierowujemy do niego /api i /ws.
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      '/api': 'http://localhost:8000',
      '/ws': { target: 'ws://localhost:8000', ws: true },
    },
  },
  build: {
    rolldownOptions: {
      output: {
        // biblioteki w osobnych plikach – lepsze cache'owanie i mniejszy główny pakiet
        codeSplitting: {
          groups: [
            { name: 'react', test: /node_modules[\\/](react|react-dom|scheduler)[\\/]/ },
            // Leaflet tylko w leniwie ładowanych widokach mapy i kalibracji
            { name: 'leaflet', test: /node_modules[\\/](leaflet|react-leaflet|@react-leaflet)[\\/]/ },
            { name: 'mui', test: /node_modules[\\/](@mui|@emotion|@popperjs|react-transition-group|stylis)[\\/]/ },
          ],
        },
      },
    },
  },
})
