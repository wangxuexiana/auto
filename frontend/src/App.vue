<template>
  <div class="app-shell">
    <aside class="side-panel">
      <div class="brand-row">
        <div>
          <h1>Auto Annotation Agent</h1>
          <p>数据标注浏览器 agent 控制台</p>
        </div>
        <span :class="['status-dot', health?.ok ? 'ok' : 'bad']"></span>
      </div>

      <section class="section">
        <div class="section-title">
          <PlayCircle :size="18" />
          <span>启动任务</span>
        </div>
        <label>
          标注页面 URL
          <textarea v-model="form.url" rows="4" placeholder="https://aidp.juejin.cn/..." />
        </label>
        <label>
          任务说明
          <textarea v-model="form.task" rows="3" />
        </label>

        <div class="settings-grid">
          <label>
            最大步数
            <input v-model.number="form.max_steps" type="number" min="1" max="80" />
          </label>
          <label>
            浏览器
            <select v-model="form.browser">
              <option value="chromium">Chromium</option>
              <option value="firefox">Firefox</option>
              <option value="webkit">WebKit</option>
            </select>
          </label>
          <label>
            宽度
            <input v-model.number="form.viewport_width" type="number" min="640" max="3840" />
          </label>
          <label>
            高度
            <input v-model.number="form.viewport_height" type="number" min="480" max="2160" />
          </label>
        </div>

        <div class="toggle-list">
          <label><input v-model="form.headed" type="checkbox" /> 显示浏览器</label>
          <label><input v-model="form.wait_for_login" type="checkbox" /> 登录页等待人工登录</label>
          <label><input v-model="form.use_workflow_memory" type="checkbox" /> 使用队列记忆</label>
          <label><input v-model="form.reset_workflow_memory" type="checkbox" /> 本次重置队列记忆</label>
          <label><input v-model="form.no_vision" type="checkbox" /> 不发送截图给模型</label>
          <label><input v-model="form.allow_submit" type="checkbox" /> 允许自动提交</label>
          <label><input v-model="form.skip_llm_check" type="checkbox" /> 跳过 LLM 连通性检查</label>
        </div>

        <button class="primary-button" :disabled="starting || !form.url.trim()" @click="handleStart">
          <Rocket :size="18" />
          {{ starting ? '启动中' : '启动' }}
        </button>
        <p v-if="error" class="error-text">{{ error }}</p>
      </section>

      <section class="section">
        <div class="section-title">
          <BookOpen :size="18" />
          <span>当前队列</span>
        </div>
        <div class="workflow-list">
          <div v-for="workflow in health?.workflows || []" :key="workflow.path" class="workflow-row">
            <span>{{ workflow.task_type }}</span>
            <small>{{ workflow.name }}</small>
          </div>
        </div>
        <div class="auth-line">
          <KeyRound :size="16" />
          <span>{{ health?.auth_state_exists ? '已发现登录态 auth/state.json' : '未发现默认登录态' }}</span>
        </div>
      </section>
    </aside>

    <main class="main-panel">
      <header class="topbar">
        <div>
          <h2>运行状态</h2>
          <p>{{ currentRun ? `Run ${currentRun.id}` : '暂无运行任务' }}</p>
        </div>
        <div class="topbar-actions">
          <button class="toolbar-button" :disabled="restartingService" title="重启后端服务" @click="handleRestartService">
            <RotateCcw :size="16" />
            {{ restartingService ? '重启中' : '重启服务' }}
          </button>
          <button class="icon-button" title="刷新" @click="refreshAll">
            <RefreshCw :size="18" />
          </button>
        </div>
      </header>
      <p v-if="serviceMessage" class="service-message">{{ serviceMessage }}</p>

      <section class="status-band">
        <div>
          <span class="metric-label">状态</span>
          <strong :class="['run-status', currentRun?.status || 'idle']">{{ statusText }}</strong>
        </div>
        <div>
          <span class="metric-label">执行步数</span>
          <strong>{{ currentRun?.step_count || 0 }}</strong>
        </div>
        <div>
          <span class="metric-label">最后更新</span>
          <strong>{{ formatTime(currentRun?.updated_at) }}</strong>
        </div>
        <div>
          <span class="metric-label">浏览器页面</span>
          <strong>{{ currentRun?.browser_open ? '已保留' : '未保留' }}</strong>
        </div>
      </section>

      <section class="workspace-grid">
        <div class="preview-panel">
          <div class="panel-header">
            <MonitorUp :size="18" />
            <span>最后截图</span>
          </div>
          <div class="screenshot-box">
            <img v-if="currentRun?.latest_screenshot_url" :src="cacheBust(currentRun.latest_screenshot_url)" alt="最后截图" />
            <div v-else class="empty-state">等待运行后显示截图</div>
          </div>
        </div>

        <div class="detail-panel">
          <div class="panel-header">
            <ClipboardList :size="18" />
            <span>结果与日志</span>
          </div>
          <div class="final-answer">
            <span>最终状态</span>
            <p>{{ currentRun?.final_answer || currentRun?.error || '运行结束后显示结果' }}</p>
          </div>
          <div v-if="currentRun?.browser_open" class="browser-action-row">
            <span>当前标注页仍在浏览器中保留，可用于人工复核和纠偏返工。</span>
            <div class="browser-buttons">
              <button
                class="small-button continue"
                :disabled="continuingRun || currentRun?.status !== 'completed'"
                @click="handleSubmitAndContinue"
              >
                <Send :size="14" />
                {{ continuingRun ? '续跑中' : '提交并继续下一题' }}
              </button>
              <button class="small-button" :disabled="closingBrowser" @click="handleCloseBrowser">
                {{ closingBrowser ? '关闭中' : '关闭浏览器' }}
              </button>
            </div>
          </div>
          <div class="log-list">
            <div v-for="(log, index) in currentRun?.logs || []" :key="index" class="log-row">{{ log }}</div>
          </div>
        </div>
      </section>

      <section class="bottom-grid">
        <div class="trace-panel">
          <div class="panel-header">
            <ListTree :size="18" />
            <span>ReAct 轨迹</span>
          </div>
          <div class="trace-list">
            <article v-for="step in trace" :key="`${step.step}-${step.event || step.thought}`" class="trace-row">
              <div class="trace-meta">
                <span>#{{ step.step ?? '-' }}</span>
                <span>{{ step.event || step.action?.tool || 'action' }}</span>
              </div>
              <p v-if="step.thought">{{ step.thought }}</p>
              <code v-if="step.action">{{ JSON.stringify(step.action) }}</code>
              <small v-if="step.tool_result">{{ step.tool_result }}</small>
            </article>
            <div v-if="!trace.length" class="empty-state">暂无轨迹</div>
          </div>
        </div>

        <div class="correction-panel">
          <div class="panel-header">
            <MessageSquareText :size="18" />
            <span>用户纠偏</span>
          </div>
          <label>
            不合理之处
            <textarea v-model="correction.feedback" rows="4" placeholder="例如：这里最重要的是 B 主体区域太小，原因里没有写出来" />
          </label>
          <label>
            可复用经验
            <textarea v-model="correction.learned_rule" rows="4" placeholder="留空时会直接保存上面的纠偏文字" />
          </label>
          <label>
            修正后的答案
            <textarea v-model="correction.revised_answer" rows="3" placeholder="可选，记录本题人工修正结果" />
          </label>
          <div class="correction-footer">
            <label><input v-model="correctionReusable" type="checkbox" /> 保存为长期经验</label>
            <label><input v-model="correctionApplyToPage" type="checkbox" :disabled="!currentRun?.browser_open" /> 应用到当前页面</label>
            <button class="secondary-button" :disabled="savingCorrection || !correction.feedback.trim()" @click="handleSaveCorrection">
              <Save :size="18" />
              {{ savingCorrection ? '处理中' : '保存纠偏' }}
            </button>
          </div>
          <p v-if="correctionMessage" class="success-text">{{ correctionMessage }}</p>
        </div>
      </section>
    </main>
  </div>
</template>

<script setup>
import { computed, onBeforeUnmount, onMounted, reactive, ref } from 'vue'
import {
  BookOpen,
  ClipboardList,
  KeyRound,
  ListTree,
  MessageSquareText,
  MonitorUp,
  PlayCircle,
  RefreshCw,
  RotateCcw,
  Rocket,
  Save,
  Send,
} from '@lucide/vue'
import {
  closeRunBrowser,
  getHealth,
  getRun,
  getTrace,
  listRuns,
  restartBackend,
  saveCorrection,
  startRun,
  submitAndContinueRun,
} from './api'

const health = ref(null)
const currentRun = ref(null)
const trace = ref([])
const error = ref('')
const starting = ref(false)
const savingCorrection = ref(false)
const closingBrowser = ref(false)
const continuingRun = ref(false)
const restartingService = ref(false)
const serviceMessage = ref('')
const correctionMessage = ref('')
const correctionReusable = ref(true)
const correctionApplyToPage = ref(true)
let timer = null

const defaultViewport = detectFullscreenViewport()

const form = reactive({
  url: '',
  task: '根据页面说明完成当前数据标注',
  max_steps: 50,
  browser: 'chromium',
  headed: true,
  slow_mo: 0,
  viewport_width: defaultViewport.width,
  viewport_height: defaultViewport.height,
  no_vision: false,
  allow_submit: false,
  wait_for_login: true,
  login_timeout: 600,
  login_check_interval: 2,
  skip_llm_check: false,
  reset_workflow_memory: false,
  use_workflow_memory: true,
  keep_browser_open: true,
})

const correction = reactive({
  task_type: 'coding_aesthetic_pairwise_singleimage',
  feedback: '',
  original_answer: '',
  revised_answer: '',
  learned_rule: '',
})

function detectFullscreenViewport() {
  const fallback = { width: 1920, height: 1080 }
  if (typeof window === 'undefined') return fallback

  const width = Math.floor(window.screen?.availWidth || window.innerWidth || fallback.width)
  const height = Math.floor(window.screen?.availHeight || window.innerHeight || fallback.height)
  return {
    width: clampNumber(width, 640, 3840),
    height: clampNumber(height, 480, 2160),
  }
}

function clampNumber(value, min, max) {
  return Math.min(max, Math.max(min, value))
}

const statusText = computed(() => {
  const status = currentRun.value?.status
  if (status === 'queued') return '排队中'
  if (status === 'running') return '运行中'
  if (status === 'submitting') return '提交并续跑中'
  if (status === 'correcting') return '纠偏中'
  if (status === 'completed') return '已完成'
  if (status === 'failed') return '失败'
  return '未启动'
})

async function refreshAll() {
  try {
    health.value = await getHealth()
    const runs = await listRuns()
    if (!currentRun.value && runs.length) {
      currentRun.value = runs[0]
    } else if (currentRun.value) {
      currentRun.value = await getRun(currentRun.value.id)
    }
    if (currentRun.value) {
      trace.value = await getTrace(currentRun.value.id)
      correction.original_answer = currentRun.value.final_answer || ''
    }
  } catch (err) {
    error.value = err.message
  }
}

async function handleStart() {
  starting.value = true
  error.value = ''
  try {
    currentRun.value = await startRun({ ...form })
    trace.value = []
    startPolling()
  } catch (err) {
    error.value = err.message
  } finally {
    starting.value = false
  }
}

async function handleSaveCorrection() {
  savingCorrection.value = true
  correctionMessage.value = ''
  error.value = ''
  try {
    const payload = {
      ...correction,
      scope: correctionReusable.value ? 'reusable' : 'one_off',
      original_answer: correction.original_answer || currentRun.value?.final_answer || '',
      run_id: currentRun.value?.id || null,
      apply_to_current_page: Boolean(correctionApplyToPage.value && currentRun.value?.browser_open),
      correction_max_steps: 6,
    }
    const record = await saveCorrection(payload)
    if (record.applied_to_run_id) {
      correctionMessage.value = '已保存纠偏，并已让 LLM 回到当前页面调整答案'
    } else {
      correctionMessage.value = record.scope === 'reusable'
        ? `已保存长期经验：${record.learned_patterns_path}`
        : '已保存为本题纠偏记录'
    }
    correction.feedback = ''
    correction.learned_rule = ''
    correction.revised_answer = ''
    await refreshAll()
  } catch (err) {
    error.value = err.message
  } finally {
    savingCorrection.value = false
  }
}

async function handleCloseBrowser() {
  if (!currentRun.value?.id) return
  closingBrowser.value = true
  error.value = ''
  try {
    await closeRunBrowser(currentRun.value.id)
    await refreshAll()
  } catch (err) {
    error.value = err.message
  } finally {
    closingBrowser.value = false
  }
}

async function handleSubmitAndContinue() {
  if (!currentRun.value?.id) return
  continuingRun.value = true
  error.value = ''
  try {
    currentRun.value = await submitAndContinueRun(currentRun.value.id)
    startPolling()
  } catch (err) {
    error.value = err.message
  } finally {
    continuingRun.value = false
  }
}

async function handleRestartService() {
  if (!window.confirm('确认重启后端服务？正在运行的任务或保留的浏览器页面会阻止重启。')) return
  restartingService.value = true
  serviceMessage.value = '正在请求后端重启...'
  error.value = ''
  try {
    await restartBackend()
    serviceMessage.value = '后端正在重启，等待恢复...'
    await waitForBackendReady()
    serviceMessage.value = '后端已重启，可以继续使用。'
    await refreshAll()
  } catch (err) {
    error.value = err.message
    serviceMessage.value = ''
  } finally {
    restartingService.value = false
  }
}

async function waitForBackendReady() {
  await sleep(1200)
  for (let index = 0; index < 30; index += 1) {
    try {
      health.value = await getHealth()
      return
    } catch {
      serviceMessage.value = `后端重启中，等待恢复 ${index + 1}/30`
      await sleep(1000)
    }
  }
  throw new Error('后端重启后长时间未恢复，请到终端检查服务日志。')
}

function sleep(ms) {
  return new Promise((resolve) => window.setTimeout(resolve, ms))
}

function startPolling() {
  if (timer) clearInterval(timer)
  timer = setInterval(async () => {
    await refreshAll()
    if (currentRun.value && ['completed', 'failed'].includes(currentRun.value.status)) {
      clearInterval(timer)
      timer = null
    }
  }, 1800)
}

function formatTime(value) {
  if (!value) return '-'
  return new Date(value).toLocaleTimeString()
}

function cacheBust(url) {
  return `${url}?t=${currentRun.value?.updated_at || Date.now()}`
}

onMounted(async () => {
  await refreshAll()
  if (currentRun.value && ['queued', 'running', 'submitting', 'correcting'].includes(currentRun.value.status)) {
    startPolling()
  }
})

onBeforeUnmount(() => {
  if (timer) clearInterval(timer)
})
</script>
