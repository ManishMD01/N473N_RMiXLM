<?php
require_once __DIR__ . '/lib.php';

$cfg = vr_config();
$checkpoints = vr_checkpoints();
$pythonBin = vr_python_bin();
$hasVenvPython = is_executable(vr_root() . '/venv/bin/python');

// Recent generations (newest first) for the history section.
$history = [];
$jobsDir = vr_jobs_dir();
if (is_dir($jobsDir)) {
    $dirs = glob($jobsDir . '/*', GLOB_ONLYDIR) ?: [];
    usort($dirs, static fn($a, $b) => filemtime($b) <=> filemtime($a));
    foreach (array_slice($dirs, 0, 20) as $dir) {
        $jobId = basename($dir);
        $wav = is_file($dir . '/remix.wav') ? 'api/download.php?job=' . urlencode($jobId) . '&file=remix.wav' : null;
        $mp3 = is_file($dir . '/remix.mp3') ? 'api/download.php?job=' . urlencode($jobId) . '&file=remix.mp3' : null;
        if (!$wav && !$mp3) {
            continue;
        }
        $meta = [];
        if (is_file($dir . '/meta.json')) {
            $meta = (array) json_decode((string) file_get_contents($dir . '/meta.json'), true);
        }
        $history[] = ['id' => $jobId, 'wav' => $wav, 'mp3' => $mp3, 'meta' => $meta,
                      'when' => date('Y-m-d H:i', (int) filemtime($dir))];
    }
}
?>
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Vocal-to-Remix</title>
<style>
  :root { --bg:#0f1115; --card:#1a1e27; --line:#2a3040; --text:#e8eaf0; --muted:#9aa3b5;
          --accent:#4f7cff; --accent2:#22c55e; --danger:#ef4444; }
  * { box-sizing: border-box; }
  body { margin:0; font-family: system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
         background:var(--bg); color:var(--text); }
  .wrap { max-width: 960px; margin: 0 auto; padding: 24px 16px 64px; }
  h1 { font-size: 26px; margin: 8px 0 4px; }
  .sub { color: var(--muted); margin: 0 0 20px; font-size: 14px; }
  .card { background:var(--card); border:1px solid var(--line); border-radius:14px;
          padding:20px; margin-bottom:20px; }
  label { display:block; font-size:13px; font-weight:600; color:var(--muted);
          text-transform:uppercase; letter-spacing:.04em; margin:18px 0 6px; }
  label:first-child { margin-top:0; }
  input[type=file], input[type=text], textarea, select {
    width:100%; background:#12151d; color:var(--text); border:1px solid var(--line);
    border-radius:10px; padding:11px 12px; font-size:15px; }
  textarea { min-height:64px; resize:vertical; }
  .row { display:grid; grid-template-columns:1fr 1fr; gap:16px; }
  @media (max-width:640px) { .row { grid-template-columns:1fr; } }
  input[type=range] { width:100%; accent-color:var(--accent); }
  .slider-row { display:flex; align-items:center; gap:12px; }
  .slider-row output { min-width:52px; text-align:right; font-variant-numeric:tabular-nums; }
  .radios label { display:inline-flex; align-items:center; gap:6px; text-transform:none;
                  letter-spacing:0; font-size:15px; color:var(--text); margin:6px 14px 0 0; }
  button#generate { width:100%; margin-top:22px; padding:14px; font-size:17px; font-weight:700;
    color:#fff; background:var(--accent); border:0; border-radius:12px; cursor:pointer; }
  button#generate:disabled { opacity:.55; cursor:wait; }
  .hint { color:var(--muted); font-size:13px; margin-top:8px; }
  .warn { color:#f59e0b; font-size:13px; margin-top:8px; }
  #progressWrap { display:none; margin-top:18px; }
  .bar { height:10px; background:#12151d; border:1px solid var(--line); border-radius:99px; overflow:hidden; }
  .bar > div { height:100%; width:35%; background:linear-gradient(90deg,var(--accent),var(--accent2));
               border-radius:99px; animation:slide 1.2s ease-in-out infinite alternate; }
  @keyframes slide { from { transform:translateX(-60%);} to { transform:translateX(220%);} }
  #log { display:none; margin-top:14px; background:#0b0e14; border:1px solid var(--line);
         border-radius:10px; padding:12px; font-size:12px; max-height:220px; overflow:auto;
         white-space:pre-wrap; word-break:break-all; }
  #log.failed { border-color:var(--danger); color:#fca5a5; }
  #result { display:none; margin-top:18px; }
  #result audio { width:100%; }
  .dl { display:inline-block; margin-top:10px; margin-right:10px; padding:9px 16px; border-radius:10px;
        background:var(--accent2); color:#06130a; font-weight:700; text-decoration:none; font-size:14px; }
  .hist-item { border-top:1px solid var(--line); padding:14px 0; }
  .hist-item:first-child { border-top:0; }
  .hist-item audio { width:100%; margin-top:8px; }
  .hist-meta { color:var(--muted); font-size:13px; }
  .hist-meta b { color:var(--text); }
  code { background:#12151d; padding:1px 6px; border-radius:6px; }
</style>
</head>
<body>
<div class="wrap">
  <h1>🎛️ Vocal-to-Remix</h1>
  <p class="sub">Upload an isolated vocal, describe the remix style, generate a full track.
     Generation runs the Python model (<code>src/4_inference.py</code>) on this server and can take
     a while — especially the first run, which downloads the pretrained MusicGen weights.</p>

  <div class="card">
    <form id="genForm">
      <label for="vocal">Input vocal (.wav / .mp3 / .flac / .ogg)</label>
      <input type="file" id="vocal" name="vocal_file" accept=".wav,.mp3,.flac,.ogg,.m4a,audio/*" required>
      <p class="hint" id="fileInfo"></p>

      <label for="preset">Style preset</label>
      <select id="preset">
        <option value="">Custom…</option>
        <option value="energetic house remix, 128 bpm, driving bassline, punchy kick and crisp hi-hats">Energetic house</option>
        <option value="melodic techno, 125 bpm, atmospheric pads, rolling bassline">Melodic techno</option>
        <option value="aggressive dubstep, 140 bpm, half-time drums, heavy growl bass">Dubstep drop</option>
        <option value="chill lo-fi hip hop beat, 90 bpm, dusty drums, jazz chords, vinyl crackle">Chill lo-fi</option>
        <option value="uplifting trance, 138 bpm, euphoric supersaw lead, emotional breakdown">Uplifting trance</option>
        <option value="minimal deep house, 122 bpm, subtle percussion, warm chords">Deep house</option>
        <option value="polished pop remix, 105 bpm, bright synths, catchy hooks">Pop remix</option>
      </select>

      <label for="prompt">Style prompt</label>
      <textarea id="prompt" name="prompt" required>energetic house remix, 128 bpm, driving bassline</textarea>

      <div class="row">
        <div>
          <label for="checkpoint">Model checkpoint</label>
          <select id="checkpoint" name="checkpoint">
            <option value="pretrained">Base pretrained model (untrained)</option>
            <?php foreach ($checkpoints as $c): ?>
              <option value="<?= htmlspecialchars($c['value']) ?>"><?= htmlspecialchars($c['label']) ?></option>
            <?php endforeach; ?>
          </select>
          <?php if (!$checkpoints): ?>
            <p class="hint">No fine-tuned checkpoints in <code>checkpoints/</code> yet — train with
               <code>python src/3_train.py</code>, or test with the base model.</p>
          <?php endif; ?>
        </div>
        <div>
          <label for="device">Device</label>
          <select id="device" name="device">
            <option value="auto">Auto (CUDA if available)</option>
            <option value="cuda">CUDA GPU</option>
            <option value="cpu">CPU (slow)</option>
          </select>
        </div>
      </div>

      <label>Output format</label>
      <div class="radios">
        <label><input type="radio" name="format" value="wav" checked> WAV</label>
        <label><input type="radio" name="format" value="mp3"> MP3</label>
        <label><input type="radio" name="format" value="both"> WAV + MP3</label>
      </div>

      <div class="row">
        <div>
          <label for="temperature">Temperature (creativity)</label>
          <div class="slider-row"><input type="range" id="temperature" name="temperature" min="0.5" max="1.5" step="0.05" value="1.0"><output id="temperature_out">1.0</output></div>
          <label for="top_k">Top-k</label>
          <div class="slider-row"><input type="range" id="top_k" name="top_k" min="50" max="500" step="10" value="250"><output id="top_k_out">250</output></div>
          <label for="cfg_coef">CFG (prompt adherence)</label>
          <div class="slider-row"><input type="range" id="cfg_coef" name="cfg_coef" min="1" max="8" step="0.5" value="3"><output id="cfg_coef_out">3.0</output></div>
        </div>
        <div>
          <label for="top_p">Top-p (0 = disabled)</label>
          <div class="slider-row"><input type="range" id="top_p" name="top_p" min="0" max="1" step="0.05" value="0"><output id="top_p_out">0</output></div>
          <label for="max_new_tokens">Max tokens (~50/sec; 1500 ≈ 30s)</label>
          <div class="slider-row"><input type="range" id="max_new_tokens" name="max_new_tokens" min="250" max="3000" step="50" value="1500"><output id="max_new_tokens_out">1500</output></div>
        </div>
      </div>

      <button type="submit" id="generate">🎵 Generate remix</button>
      <?php if (!$hasVenvPython): ?>
        <p class="warn">⚠ Project venv not found — the server will fall back to <code><?= htmlspecialchars($pythonBin) ?></code>.
           For GPU generation run <code>./setup.sh</code> once so <code>venv/bin/python</code> is used.</p>
      <?php endif; ?>
    </form>

    <div id="progressWrap">
      <div class="bar"><div></div></div>
      <p class="hint" id="statusText">Starting…</p>
    </div>
    <pre id="log"></pre>

    <div id="result">
      <label>Generated remix</label>
      <audio id="player" controls preload="metadata"></audio>
      <div>
        <a class="dl" id="dlWav" href="#" download style="display:none">⬇ WAV</a>
        <a class="dl" id="dlMp3" href="#" download style="display:none">⬇ MP3</a>
      </div>
    </div>
  </div>

  <?php if ($history): ?>
  <div class="card">
    <h2 style="margin-top:0">Recent generations</h2>
    <?php foreach ($history as $h): ?>
      <div class="hist-item">
        <div class="hist-meta">
          <b><?= htmlspecialchars((string) ($h['meta']['prompt'] ?? 'remix')) ?></b> ·
          <?= htmlspecialchars($h['when']) ?> ·
          <?= htmlspecialchars((string) ($h['meta']['checkpoint'] ?? '')) ?>
        </div>
        <audio controls preload="none" src="<?= htmlspecialchars($h['wav'] ?: $h['mp3']) ?>"></audio>
        <div>
          <?php if ($h['wav']): ?><a class="dl" href="<?= htmlspecialchars($h['wav']) ?>&amp;download=1">⬇ WAV</a><?php endif; ?>
          <?php if ($h['mp3']): ?><a class="dl" href="<?= htmlspecialchars($h['mp3']) ?>&amp;download=1">⬇ MP3</a><?php endif; ?>
        </div>
      </div>
    <?php endforeach; ?>
  </div>
  <?php endif; ?>

  <p class="hint">Vocals longer than 30s are generated in crossfaded chunks. Files are saved under
     <code>outputs/jobs/</code> on the server. Max upload <?= (int) $cfg['max_upload_mb'] ?> MB.</p>
</div>

<script>
const $ = id => document.getElementById(id);
const form = $('genForm'), btn = $('generate'), logEl = $('log'),
      progressWrap = $('progressWrap'), statusText = $('statusText');

document.querySelectorAll('input[type=range]').forEach(r => {
  const out = $(r.id + '_out');
  r.addEventListener('input', () => { out.textContent = r.value; });
});
$('preset').addEventListener('change', e => {
  if (e.target.value) $('prompt').value = e.target.value;
});
$('vocal').addEventListener('change', e => {
  const f = e.target.files[0];
  $('fileInfo').textContent = f ? `${f.name} · ${(f.size/1048576).toFixed(1)} MB` : '';
});

function setStatus(text) { statusText.textContent = text; }
function showLog(text, failed) {
  logEl.style.display = 'block';
  logEl.classList.toggle('failed', !!failed);
  logEl.textContent = text || '';
  logEl.scrollTop = logEl.scrollHeight;
}

form.addEventListener('submit', async ev => {
  ev.preventDefault();
  if (!$('vocal').files.length) { alert('Please choose a vocal file first.'); return; }
  btn.disabled = true;
  $('result').style.display = 'none';
  progressWrap.style.display = 'block';
  showLog('', false);
  const started = Date.now();
  const ticker = setInterval(() => {
    setStatus(`Generating… ${Math.round((Date.now()-started)/1000)}s elapsed (first run downloads the model)`);
  }, 500);

  try {
    const resp = await fetch('api/generate.php', { method: 'POST', body: new FormData(form) });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.error || ('HTTP ' + resp.status));
    const job = data.job_id;

    // Poll until the Python job finishes.
    for (;;) {
      await new Promise(r => setTimeout(r, 2000));
      const sResp = await fetch('api/status.php?job=' + encodeURIComponent(job));
      const s = await sResp.json();
      if (!sResp.ok) throw new Error(s.error || 'Status check failed');
      if (s.log_tail) showLog(s.log_tail, s.state === 'failed');
      if (s.state === 'done') {
        clearInterval(ticker);
        progressWrap.style.display = 'none';
        btn.disabled = false;
        const bust = '?v=' + Date.now();
        const primary = s.files.wav || s.files.mp3;
        $('player').src = primary + bust;
        $('result').style.display = 'block';
        const wav = $('dlWav'), mp3 = $('dlMp3');
        wav.style.display = s.files.wav ? '' : 'none';
        if (s.files.wav) wav.href = s.files.wav + '&download=1';
        mp3.style.display = s.files.mp3 ? '' : 'none';
        if (s.files.mp3) mp3.href = s.files.mp3 + '&download=1';
        setStatus('Done. Reload the page to see it in Recent generations.');
        return;
      }
      if (s.state === 'failed') {
        clearInterval(ticker);
        progressWrap.style.display = 'none';
        btn.disabled = false;
        showLog(s.log_tail || 'Generation failed (see log).', true);
        setStatus('Generation failed — see the log for the Python error.');
        return;
      }
    }
  } catch (err) {
    clearInterval(ticker);
    progressWrap.style.display = 'none';
    btn.disabled = false;
    showLog(String(err), true);
  }
});
</script>
</body>
</html>
