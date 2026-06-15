const API_BASE = '/api'

async function request(path, options = {}) {
  const response = await fetch(`${API_BASE}${path}`, {
    headers: {
      'Content-Type': 'application/json',
      ...(options.headers || {}),
    },
    ...options,
  })
  if (!response.ok) {
    let message = response.statusText
    try {
      const data = await response.json()
      message = data.detail || message
    } catch {
      // 响应不是 JSON 时保留 HTTP 状态文本。
    }
    throw new Error(message)
  }
  return response.json()
}

export function getHealth() {
  return request('/health')
}

export function startRun(payload) {
  return request('/runs', {
    method: 'POST',
    body: JSON.stringify(payload),
  })
}

export function listRuns() {
  return request('/runs')
}

export function getRun(id) {
  return request(`/runs/${id}`)
}

export function getTrace(id) {
  return request(`/runs/${id}/trace`)
}

export function saveCorrection(payload) {
  return request('/corrections', {
    method: 'POST',
    body: JSON.stringify(payload),
  })
}

export function closeRunBrowser(id) {
  return request(`/runs/${id}/close-browser`, {
    method: 'POST',
  })
}

export function submitAndContinueRun(id) {
  return request(`/runs/${id}/submit-and-continue`, {
    method: 'POST',
  })
}

export function restartBackend() {
  return request('/system/restart', {
    method: 'POST',
  })
}
