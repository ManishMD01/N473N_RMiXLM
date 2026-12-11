<?php
// GET ?job=<id> -> {state: running|done|failed, log_tail, files:{wav,mp3}, ...}

require_once dirname(__DIR__) . '/lib.php';

$jobId = vr_valid_job_id((string) ($_GET['job'] ?? ''));
if ($jobId === null) {
    vr_json_exit(['error' => 'Missing/invalid job id'], 400);
}
$jobDir = vr_job_dir($jobId);
if ($jobDir === null || !is_dir($jobDir)) {
    vr_json_exit(['error' => 'Job not found'], 404);
}

$state = vr_job_state($jobDir);

$files = ['wav' => null, 'mp3' => null];
if (is_file($jobDir . '/remix.wav')) {
    $files['wav'] = 'api/download.php?job=' . urlencode($jobId) . '&file=remix.wav';
}
if (is_file($jobDir . '/remix.mp3')) {
    $files['mp3'] = 'api/download.php?job=' . urlencode($jobId) . '&file=remix.mp3';
}

$created = filemtime($jobDir) ?: time();
$meta = [];
if (is_file($jobDir . '/meta.json')) {
    $meta = (array) json_decode((string) file_get_contents($jobDir . '/meta.json'), true);
    if (!empty($meta['created'])) {
        $ts = strtotime((string) $meta['created']);
        if ($ts !== false) {
            $created = $ts;
        }
    }
}

vr_json_exit([
    'job_id' => $jobId,
    'state' => $state['state'],
    'exit_code' => $state['exit_code'],
    'elapsed_sec' => max(0, time() - $created),
    'log_tail' => vr_log_tail($jobDir),
    'files' => $files,
    'meta' => $meta,
]);
