<?php
// POST voice upload + generation params -> launches Python inference as a
// background job (outputs/jobs/<job_id>/job.sh) and returns its id.
// Poll api/status.php?job=<id> for progress. The heavy work is 100%
// src/4_inference.py - this file only validates input and builds the command.

require_once dirname(__DIR__) . '/lib.php';

if ($_SERVER['REQUEST_METHOD'] !== 'POST') {
    vr_json_exit(['error' => 'POST required'], 405);
}

$cfg = vr_config();
$root = vr_root();

// ---- validate upload -------------------------------------------------------
if (!isset($_FILES['vocal_file']) || !is_array($_FILES['vocal_file'])) {
    vr_json_exit(['error' => 'No vocal file uploaded (field: vocal_file)'], 400);
}
$upload = $_FILES['vocal_file'];
if ($upload['error'] !== UPLOAD_ERR_OK) {
    vr_json_exit(['error' => 'Upload failed with PHP error code ' . $upload['error']], 400);
}
$maxBytes = (int) $cfg['max_upload_mb'] * 1024 * 1024;
if ($upload['size'] > $maxBytes) {
    vr_json_exit(['error' => 'File too large (max ' . $cfg['max_upload_mb'] . ' MB)'], 400);
}
$ext = strtolower(pathinfo((string) $upload['name'], PATHINFO_EXTENSION));
$allowedExts = ['wav', 'mp3', 'flac', 'ogg', 'm4a'];
if (!in_array($ext, $allowedExts, true)) {
    vr_json_exit(['error' => 'Unsupported file type .' . $ext . ' (allowed: ' . implode(', ', $allowedExts) . ')'], 400);
}

// ---- validate/clamp params -------------------------------------------------
$prompt = trim((string) ($_POST['prompt'] ?? ''));
if ($prompt === '') {
    vr_json_exit(['error' => 'Style prompt is required'], 400);
}
if (mb_strlen($prompt) > 500) {
    $prompt = mb_substr($prompt, 0, 500);
}
$format = (string) ($_POST['format'] ?? 'wav');
if (!in_array($format, ['wav', 'mp3', 'both'], true)) {
    $format = 'wav';
}
$device = (string) ($_POST['device'] ?? 'auto');
if (!in_array($device, ['auto', 'cuda', 'cpu'], true)) {
    $device = 'auto';
}
$temperature = max(0.5, min(1.5, (float) ($_POST['temperature'] ?? 1.0)));
$topK = (int) max(50, min(500, (float) ($_POST['top_k'] ?? 250)));
$topP = max(0.0, min(1.0, (float) ($_POST['top_p'] ?? 0.0)));
$cfgCoef = max(1.0, min(8.0, (float) ($_POST['cfg_coef'] ?? 3.0)));
$maxTokens = (int) max(250, min(3000, (float) ($_POST['max_new_tokens'] ?? 1500)));

// Checkpoint: 'pretrained' (base model) or a basename from checkpoints/
$checkpoint = (string) ($_POST['checkpoint'] ?? 'pretrained');
$checkpointPath = 'pretrained';
if ($checkpoint !== 'pretrained') {
    $known = array_column(vr_checkpoints(), 'value');
    if (!in_array($checkpoint, $known, true)) {
        vr_json_exit(['error' => 'Unknown checkpoint (pick one from the list, or the base pretrained model)'], 400);
    }
    $checkpointPath = $root . '/checkpoints/' . $checkpoint;
}

// ---- create job ------------------------------------------------------------
$jobId = date('Ymd_His') . '_' . bin2hex(random_bytes(4));
$jobDir = vr_job_dir($jobId);
if ($jobDir === null || !mkdir($jobDir, 0775, true)) {
    vr_json_exit(['error' => 'Could not create job directory'], 500);
}
$inputPath = $jobDir . '/input.' . $ext;
if (!move_uploaded_file($upload['tmp_name'], $inputPath)) {
    vr_json_exit(['error' => 'Could not save uploaded file'], 500);
}

$primaryFile = $format === 'mp3' ? 'remix.mp3' : 'remix.wav';
$args = [
    vr_python_bin(),
    $root . '/src/4_inference.py',
    '--vocal_path', $inputPath,
    '--prompt', $prompt,
    '--output_path', $jobDir . '/' . $primaryFile,
    '--format', $format === 'mp3' ? 'mp3' : 'wav',
    '--checkpoint', $checkpointPath,
    '--config', $root . '/configs/train_config.yaml',
    '--temperature', (string) $temperature,
    '--top_k', (string) $topK,
    '--top_p', (string) $topP,
    '--cfg_coef', (string) $cfgCoef,
    '--max_new_tokens', (string) $maxTokens,
];
if ($device !== 'auto') {
    $args[] = '--device';
    $args[] = $device;
}
$cmd = implode(' ', array_map('escapeshellarg', $args));

// Job shell script: run generation, remember its exit code, optionally make MP3.
$lines = ['#!/usr/bin/env bash', 'cd ' . escapeshellarg($root), $cmd, 'py_exit=$?'];
if ($format === 'both') {
    $lines[] = 'if [ "$py_exit" -eq 0 ]; then ffmpeg -y -i ' . escapeshellarg($jobDir . '/remix.wav')
        . ' -codec:a libmp3lame -b:a 320k ' . escapeshellarg($jobDir . '/remix.mp3') . ' || true; fi';
}
$lines[] = 'echo "$py_exit" > ' . escapeshellarg($jobDir . '/exit_code.txt');
$script = implode("\n", $lines) . "\n";
file_put_contents($jobDir . '/job.sh', $script);
chmod($jobDir . '/job.sh', 0755);

// Launch detached; record pid for status checks.
$launch = 'nohup bash ' . escapeshellarg($jobDir . '/job.sh')
    . ' > ' . escapeshellarg($jobDir . '/log.txt') . ' 2>&1 & echo $!';
$pid = (int) trim((string) shell_exec($launch));
file_put_contents($jobDir . '/pid.txt', $pid . "\n");
file_put_contents($jobDir . '/meta.json', json_encode([
    'job_id' => $jobId,
    'created' => date('c'),
    'prompt' => $prompt,
    'checkpoint' => $checkpoint,
    'device' => $device,
    'format' => $format,
    'temperature' => $temperature,
    'top_k' => $topK,
    'top_p' => $topP,
    'cfg_coef' => $cfgCoef,
    'max_new_tokens' => $maxTokens,
    'input_name' => (string) $upload['name'],
], JSON_PRETTY_PRINT));

vr_json_exit(['job_id' => $jobId, 'state' => 'running']);
