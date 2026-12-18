import { alpha, createTheme } from '@mui/material/styles'

// Ciemny motyw Material Design dla panelu monitoringu ruchu.
// Akcent = bursztyn sygnalizatora, drugi kolor = cyjan (trajektorie, pozycje na mapie).
export const COLORS = {
  bg: '#0b0f14',
  paper: '#121820',
  paper2: '#18202a',
  line: '#243040',
  text: '#e6edf3',
  muted: '#8b98a8',
  accent: '#f5b301',
  cyan: '#22d3ee',
  green: '#22c55e',
  amber: '#f59e0b',
  red: '#ef4444',
  blue: '#38bdf8',
  violet: '#a78bfa',
}

export const MONO = "'Roboto Mono', ui-monospace, 'Cascadia Mono', Consolas, monospace"

const theme = createTheme({
  palette: {
    mode: 'dark',
    primary: { main: COLORS.accent, contrastText: '#111' },
    secondary: { main: COLORS.cyan, contrastText: '#06202a' },
    success: { main: COLORS.green },
    warning: { main: COLORS.amber },
    error: { main: COLORS.red },
    info: { main: COLORS.blue },
    background: { default: COLORS.bg, paper: COLORS.paper },
    text: { primary: COLORS.text, secondary: COLORS.muted },
    divider: COLORS.line,
  },
  shape: { borderRadius: 10 },
  typography: {
    fontFamily: "Roboto, 'Segoe UI', system-ui, -apple-system, sans-serif",
    fontSize: 14,
    h6: { fontWeight: 600, letterSpacing: 0.2 },
    overline: { fontWeight: 600, letterSpacing: 1, lineHeight: 1.6 },
    button: { textTransform: 'none', fontWeight: 600 },
  },
  components: {
    MuiCssBaseline: {
      styleOverrides: {
        'html, body, #root': { height: '100%' },
        body: { backgroundColor: COLORS.bg },
        '*::-webkit-scrollbar': { width: 10, height: 10 },
        '*::-webkit-scrollbar-thumb': { background: COLORS.line, borderRadius: 8 },
      },
    },
    MuiPaper: {
      styleOverrides: {
        root: { backgroundImage: 'none' },
        outlined: { borderColor: COLORS.line },
      },
    },
    MuiCard: {
      defaultProps: { elevation: 3 },
      styleOverrides: { root: { border: `1px solid ${COLORS.line}`, minWidth: 0 } },
    },
    MuiCardHeader: {
      defaultProps: { slotProps: { title: { variant: 'overline', color: 'text.secondary', component: 'h2' } } },
      styleOverrides: { root: { padding: '12px 16px 4px' }, action: { margin: 0, alignSelf: 'center' } },
    },
    MuiCardContent: {
      styleOverrides: { root: { padding: '8px 16px 16px', '&:last-child': { paddingBottom: 16 } } },
    },
    MuiAppBar: {
      styleOverrides: { root: { backgroundColor: COLORS.paper, borderBottom: `1px solid ${COLORS.line}` } },
    },
    MuiTab: {
      styleOverrides: { root: { minHeight: 56, textTransform: 'none', fontWeight: 600 } },
    },
    MuiButton: {
      defaultProps: { disableElevation: true },
    },
    MuiToggleButton: {
      styleOverrides: {
        root: {
          textTransform: 'none',
          fontWeight: 600,
          '&.Mui-selected': { color: COLORS.accent, backgroundColor: alpha(COLORS.accent, 0.12) },
        },
      },
    },
    MuiTooltip: {
      defaultProps: { arrow: true },
      styleOverrides: { tooltip: { fontSize: 12, backgroundColor: '#1f2a37' }, arrow: { color: '#1f2a37' } },
    },
    MuiLinearProgress: {
      styleOverrides: { root: { height: 8, borderRadius: 4, backgroundColor: COLORS.bg }, bar: { borderRadius: 4 } },
    },
    MuiChip: {
      styleOverrides: { root: { fontWeight: 600 } },
    },
  },
})

export default theme
