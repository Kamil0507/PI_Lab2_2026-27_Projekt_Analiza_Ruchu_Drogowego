// Wloty i wyloty kamery wg ról pasów (jak w backendzie: …_IN → wlot, …_OUT → wylot, inne – oba).
export function odLanes(camera) {
  const lanes = camera.zones.filter((z) => z.type === 'lane')
  const role = (z) => z.role || (/_IN(_?\d+)?$/i.test(z.id) ? 'in' : /_OUT(_?\d+)?$/i.test(z.id) ? 'out' : 'both')
  return {
    origins: lanes.filter((z) => role(z) !== 'out').map((z) => z.id),
    destinations: lanes.filter((z) => role(z) !== 'in').map((z) => z.id),
  }
}
