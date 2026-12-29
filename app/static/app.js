const $ = (selector, root = document) => root.querySelector(selector)
const STEMS = ["vocals", "drums", "bass", "other"]
const STAGES = {
  uploading: "Reading the file", preparing: "Preparing the song", downloading: "Downloading the Best model (one time, about 4 GB)",
  loading: "Loading the model", separating: "Separating", saving: "Saving the stems",
}
const MEASURED = ["downloading", "separating", "saving"]
const BINS = 6000 // waveform resolution
let shown = null, player = null, polling = 0
let stage = "", source = null, swept = 0 // waveform of the dropped song, and how much of it is separated

async function api(path, options) {
  const response = await fetch(path, options)
  const body = await response.json().catch(() => null)
  if (!response.ok) throw new Error(typeof body?.detail === "string" ? body.detail : "The app did not respond as expected.")
  return body
}

function show(view) {
  if (document.body.dataset.view === view) return
  document.body.dataset.view = view
  paint()
}

function fail(message) {
  source = null
  show("start")
  $("#error").textContent = message
  $("#error").hidden = !message
}

function clock(seconds, tenths = true) {
  const total = Math.floor(seconds * 10 + 1e-6)
  const text = `${Math.floor(total / 600)}:${String(Math.floor(total / 10) % 60).padStart(2, "0")}`
  return tenths ? `${text}.${total % 10}` : text
}

async function refreshInfo() {
  const info = await api("/api/info")
  const cpu = info.device === "CPU"
  $("#device").textContent = cpu ? "Running on CPU (slow)" : `Running on ${info.device}`
  $("[value=best]").disabled = cpu
  $("#best-note").textContent = cpu ? "Needs a GPU" : "Cleanest separation, much slower" + (info.downloaded.best ? "" : ". 4 GB download on first use")
}

// Tracks

const lanes = STEMS.map(stem => {
  const root = $("#lane").content.cloneNode(true).firstElementChild
  const lane = { stem, root, canvas: $(".wave", root), meter: $(".meter i", root), mute: false, solo: false, volume: 0, level: 0 }
  $("h3", root).textContent = stem
  for (const kind of ["mute", "solo"]) {
    const button = $("." + kind, root)
    button.setAttribute("aria-label", `${kind} ${stem}`)
    button.onclick = () => { lane[kind] = !lane[kind]; mix() }
  }
  const volume = $(".volume", root)
  volume.setAttribute("aria-label", `${stem} volume in decibels`)
  volume.oninput = () => { lane.volume = +volume.value; mix() }
  volume.ondblclick = () => { lane.volume = 0; mix() }
  $("#lanes").append(root)
  return lane
})

function mix() {
  const solo = lanes.some(lane => lane.solo)
  for (const lane of lanes) {
    const silent = lane.mute || (solo && !lane.solo), off = lane.volume <= -48
    lane.root.classList.toggle("silent", silent)
    for (const kind of ["mute", "solo"]) $("." + kind, lane.root).setAttribute("aria-pressed", lane[kind])
    const label = off ? "Off" : `${lane.volume > 0 ? "+" : lane.volume < 0 ? "\u2212" : ""}${Math.abs(lane.volume).toFixed(1)} dB`
    $(".volume", lane.root).value = lane.volume
    $(".volume", lane.root).setAttribute("aria-valuetext", label)
    $(".level output", lane.root).textContent = label
    if (player) lane.gain.gain.setTargetAtTime(silent || off ? 0 : 10 ** (lane.volume / 20), player.context.currentTime, 0.01)
  }
}

function analyse(buffer) {
  // Peak and average level of each bin, over both channels
  const channels = Array.from({ length: buffer.numberOfChannels }, (_, i) => buffer.getChannelData(i))
  const peak = new Float32Array(BINS), body = new Float32Array(BINS), size = buffer.length / BINS
  for (let i = 0; i < BINS; i++) {
    const end = Math.min(buffer.length, Math.floor((i + 1) * size))
    let top = 0, sum = 0, count = 0
    for (let j = Math.floor(i * size); j < end; j += 3) {
      for (const data of channels) {
        const value = Math.abs(data[j])
        if (value > top) top = value
        sum += value * value
        count++
      }
    }
    peak[i] = top
    body[i] = Math.sqrt(sum / (count || 1))
  }
  return { peak, body, top: peak.reduce((a, b) => Math.max(a, b), 0.01) }
}

function fit(canvas) {
  const scale = devicePixelRatio, width = Math.round(canvas.clientWidth * scale), height = Math.round(canvas.clientHeight * scale)
  if (canvas.width !== width || canvas.height !== height) { canvas.width = width; canvas.height = height }
  const g = canvas.getContext("2d")
  g.clearRect(0, 0, width, height)
  return { g, width, height, scale }
}

function drawWave(canvas, wave, top, peakColor, bodyColor, from = 0, to = 1) {
  const { g, width, height, scale } = canvas
  const middle = height / 2, reach = middle * 0.88 / top
  for (const [values, color] of [[wave.peak, peakColor], [wave.body, bodyColor]]) {
    g.fillStyle = color
    for (let x = Math.floor(from * width); x < to * width; x++) {
      let value = 0
      const last = Math.max(Math.floor(x / width * BINS) + 1, Math.floor((x + 1) / width * BINS))
      for (let i = Math.floor(x / width * BINS); i < last && i < BINS; i++) if (values[i] > value) value = values[i]
      const size = Math.max(scale / 2, value * reach)
      g.fillRect(x, middle - size, 1, size * 2)
    }
  }
}

function drawLine({ g, width, height, scale }, color) {
  g.fillStyle = color
  g.fillRect(0, Math.round(height / 2), width, scale)
}

function paint() {
  const view = document.body.dataset.view, style = getComputedStyle(document.documentElement)
  const color = name => style.getPropertyValue(name).trim()
  const top = player?.ready ? Math.max(...lanes.map(lane => lane.data.top)) : 1
  for (const lane of lanes) {
    const canvas = fit(lane.canvas)
    if (view === "result" && player?.ready) drawWave(canvas, lane.data, top, color("--wave-peak"), color("--wave"))
    else if (view === "result") drawLine(canvas, color("--idle"))
  }
  if (view === "working" && source) {
    const canvas = fit($("#mixture"))
    drawWave(canvas, source, source.top, color("--wave-peak"), color("--wave"), 0, swept)
    drawWave(canvas, source, source.top, color("--idle"), color("--idle"), swept, 1)
  }
  const { g, width, height, scale } = fit($("#ruler canvas"))
  const duration = view === "result" && player?.ready ? player.duration : 0
  if (!duration) return
  const step = [1, 2, 5, 10, 15, 30, 60, 120, 300].find(value => value / duration * width > 76 * scale) ?? 600
  g.font = `${12 * scale}px Archivo, system-ui, sans-serif`
  for (let i = 0; i * step / 5 < duration; i++) {
    const x = Math.round(i * step / 5 / duration * width), major = i % 5 === 0
    g.fillStyle = color(major ? "--muted" : "--line")
    g.fillRect(x, height - (major ? 10 : 5) * scale, scale, 10 * scale)
    if (major && x < width - 34 * scale) g.fillText(clock(i / 5 * step, false), x + 5 * scale, height - 10 * scale)
  }
}

// Starting and following a job

async function separate(file) {
  if (!file || document.body.dataset.view === "working") return
  closePlayer()
  source = null
  render({ name: file.name.replace(/\.[^.]+$/, ""), status: "uploading", progress: 0 })
  preview(file)
  const query = new URLSearchParams({ name: file.name, quality: $("[name=quality]:checked").value })
  try {
    render(await api("/api/separate?" + query, { method: "POST", body: file }))
    poll()
  } catch (error) { fail(error.message) }
}

async function preview(file) {
  if (file.size > 150e6) return
  try {
    const buffer = await new OfflineAudioContext(1, 1, 44100).decodeAudioData(await file.arrayBuffer())
    if (document.body.dataset.view !== "working") return
    source = analyse(buffer)
    progressView()
    paint()
  } catch {} // some formats only decode on the server; the tracks then show a plain line
}

async function poll() {
  clearTimeout(polling)
  try {
    const job = await api("/api/job")
    if (job) render(job)
    if (!job || ["done", "error", "cancelled"].includes(job.status)) return
  } catch { $("#stage").textContent = "Lost contact with the app. Retrying…" }
  polling = setTimeout(poll, 700)
}

function render(job) {
  if (job.status === "error" || job.status === "cancelled") {
    refreshInfo().catch(() => {})
    return fail(job.error ?? "")
  }
  for (const title of [$("#title"), $(".job h2")]) title.textContent = title.title = job.name
  if (job.status === "done") {
    source = null
    refreshInfo().catch(() => {})
    show("result")
    if (shown !== job.id) openPlayer(job)
    return
  }
  $("#detail").textContent = ""
  swept = job.status === "separating" ? job.progress : job.status === "saving" ? 1 : 0
  stage = job.status
  show("working")
  progressView()
  paint()
  const bar = $("#progress"), measured = MEASURED.includes(job.status)
  if (measured) bar.value = job.progress
  else bar.removeAttribute("value")
  let text = STAGES[job.status]
  if (measured) text += ` ${Math.round(job.progress * 100)}%`
  if (job.eta) text += job.eta < 60 ? ", less than a minute left" : `, about ${Math.round(job.eta / 60)} min left`
  $("#stage").textContent = text
}

function progressView() {
  // The waveform shows separation progress; other cases need a plain bar
  $("#mixture").hidden = !source
  $("#progress").hidden = !!source && stage !== "downloading"
}

// Playback: the decoded stems start on the same audio clock, so they stay in sync

function closePlayer() {
  if (player) { player.closed = true; player.context.close() }
  player = shown = null
  setReady(false)
  $("#play").classList.remove("on")
  $("#time b").textContent = clock(0)
  $("#time span").textContent = ""
  $("#playhead").style.transform = ""
}

function setReady(ready) {
  $("#play").disabled = $("#rewind").disabled = !ready
}

async function openPlayer(job) {
  closePlayer()
  shown = job.id
  const context = new AudioContext()
  const self = player = { context, id: job.id, offset: 0, startedAt: 0, playing: false, duration: 0, ready: false }
  for (const lane of lanes) {
    Object.assign(lane, { mute: false, solo: false, volume: 0, level: 0, source: null, gain: context.createGain(), analyser: context.createAnalyser() })
    lane.analyser.fftSize = 1024
    lane.gain.connect(lane.analyser).connect(context.destination)
    $(".save", lane.root).setAttribute("aria-label", `Download ${lane.stem}`)
  }
  mix()
  setLinks()
  $("#time b").textContent = clock(0)
  $("#time span").textContent = "Loading stems…"
  paint()
  try {
    await Promise.all(lanes.map(async lane => {
      const response = await fetch(`/api/stems/${job.id}/${lane.stem}.mp3`)
      if (!response.ok) throw new Error()
      const buffer = await context.decodeAudioData(await response.arrayBuffer())
      if (self.closed) return
      lane.buffer = buffer
      lane.data = analyse(buffer)
    }))
  } catch {
    if (!self.closed) $("#time span").textContent = "Playback is unavailable, but downloads still work."
    return
  }
  if (self.closed) return
  self.duration = Math.max(...lanes.map(lane => lane.buffer.duration))
  self.ready = true
  $("#detail").textContent = `${job.quality === "best" ? "Best" : "Fast"} quality`
  setReady(true)
  paint()
  place()
}

function position() {
  return Math.min(player.duration, player.playing ? player.offset + Math.max(0, player.context.currentTime - player.startedAt) : player.offset)
}

function halt() {
  player.offset = position()
  player.playing = false
  for (const lane of lanes) { lane.source?.stop(); lane.source = null }
}

async function play(from) {
  const self = player
  await self.context.resume()
  if (self.closed) return
  if (self.playing) halt()
  self.offset = from >= self.duration - 0.05 ? 0 : from
  self.startedAt = self.context.currentTime + 0.05
  for (const lane of lanes) {
    lane.source = self.context.createBufferSource()
    lane.source.buffer = lane.buffer
    lane.source.connect(lane.gain)
    lane.source.start(self.startedAt, self.offset)
  }
  self.playing = true
  cancelAnimationFrame(self.frame)
  tick()
}

function toggle() {
  if (!player?.ready) return
  if (player.playing) halt()
  else play(player.offset)
  place()
}

function seek(seconds) {
  if (!player?.ready) return
  const target = Math.min(player.duration, Math.max(0, seconds))
  if (player.playing) play(target)
  else { player.offset = target; place() }
}

function tick() {
  if (!player) return
  if (player.playing && position() >= player.duration) { halt(); player.offset = 0 }
  place()
  const settling = meters()
  if (player.playing || settling) player.frame = requestAnimationFrame(tick)
}

const samples = new Float32Array(1024)
function meters() {
  let moving = false
  for (const lane of lanes) {
    let peak = 0
    if (player.playing) {
      lane.analyser.getFloatTimeDomainData(samples)
      for (const value of samples) peak = Math.max(peak, Math.abs(value))
    }
    lane.level = Math.max(peak, lane.level * 0.9) // falls back gradually
    const shown = lane.level > 0.001 ? Math.min(1, 1 + Math.log10(lane.level) * 20 / 60) : 0 // 60 dB range
    lane.meter.style.transform = `scaleX(${Math.max(0, shown)})`
    moving ||= shown > 0
  }
  return moving
}

function place() {
  if (!player?.ready) return
  const now = position()
  $("#play").classList.toggle("on", player.playing)
  $("#play").setAttribute("aria-label", player.playing ? "Pause" : "Play")
  $("#time b").textContent = clock(now)
  $("#time span").textContent = `of ${clock(player.duration)}`
  $("#playhead").style.transform = `translateX(${now / player.duration * lanes[0].canvas.clientWidth}px)`
}

function setLinks() {
  if (!player) return
  const format = $("[name=format]:checked").value
  $("#all").href = `/api/stems/${player.id}/all.zip?format=${format}`
  for (const lane of lanes) {
    const link = $(".save", lane.root)
    link.href = `/api/stems/${player.id}/${lane.stem}.${format}`
    link.title = `Download ${lane.stem} as ${format.toUpperCase()}`
  }
}

// Page events

function timeAt(event) {
  const box = lanes[0].canvas.getBoundingClientRect()
  return Math.min(1, Math.max(0, (event.clientX - box.left) / box.width)) * player.duration
}

for (const target of [$("#ruler"), ...lanes.map(lane => lane.canvas)]) {
  target.onpointerdown = event => { if (player?.ready) { target.setPointerCapture(event.pointerId); seek(timeAt(event)) } }
  target.onpointermove = event => {
    if (!player?.ready) return
    if (event.buttons) seek(timeAt(event))
    const time = timeAt(event), width = lanes[0].canvas.clientWidth, x = time / player.duration * width
    $("#hover").classList.add("on")
    $("#hover").classList.toggle("flip", x > width - 64)
    $("#hover").style.transform = `translateX(${x}px)`
    $("#hover span").textContent = clock(time)
  }
  target.onpointerleave = () => $("#hover").classList.remove("on")
}

$("#file").onchange = event => { separate(event.target.files[0]); event.target.value = "" }
for (const type of ["dragover", "dragleave", "drop"]) {
  addEventListener(type, event => {
    event.preventDefault()
    document.body.classList.toggle("over", type === "dragover")
    if (type === "drop" && document.body.dataset.view === "start") separate(event.dataTransfer.files[0])
  })
}
$("#cancel").onclick = async () => {
  $("#stage").textContent = "Stopping…"
  await api("/api/cancel", { method: "POST" }).catch(() => {})
}
function setTheme(theme) {
  document.documentElement.dataset.theme = theme
  const label = `Switch to ${theme === "dark" ? "light" : "dark"} theme`
  $("#theme").title = label
  $("#theme").setAttribute("aria-label", label)
}
$("#theme").onclick = () => {
  const theme = document.documentElement.dataset.theme === "dark" ? "light" : "dark"
  setTheme(theme)
  paint()
  api(`/api/theme?value=${theme}`, { method: "POST" }).catch(() => {})
}
setTheme(document.documentElement.dataset.theme)
$("#again").onclick = () => { closePlayer(); fail("") }
$("#play").onclick = toggle
$("#rewind").onclick = () => seek(0)
for (const input of document.querySelectorAll("[name=format]")) input.onchange = setLinks
addEventListener("keydown", event => {
  if (document.body.dataset.view !== "result" || event.metaKey || event.ctrlKey || event.altKey) return
  if (event.target.closest("input") || (event.code === "Space" && event.target.closest("button, a"))) return
  const action = {
    Space: toggle, Home: () => seek(0),
    ArrowLeft: () => seek(position() - 5), ArrowRight: () => seek(position() + 5),
  }[event.code]
  if (!action || !player?.ready) return
  event.preventDefault()
  action()
})
new ResizeObserver(() => { paint(); place() }).observe($("#tracks"))
document.fonts.ready.then(paint)

refreshInfo().catch(() => {})
poll()
