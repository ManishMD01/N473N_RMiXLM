<?php
// Vocal-to-Remix PHP GUI - shared helpers.
// Layout: vocal_to_remix/ (project root) / php_gui/ / api/

function vr_root(): string
{
    return dirname(__DIR__); // php_gui/.. = project root
}

function vr_config(): array
{
    static $cfg = null;
    if ($cfg !== null) {
        return $cfg;
    }
    $defaults = [
        'python_bin'   => null,  // null = auto-detect (see vr_python_bin)
        'max_upload_mb' => 200,
    ];
    $file = __DIR__ . '/config.php';
    $user = file_exists($file) ? (array) require $file : [];
    $cfg = array_merge($defaults, $user);
    return $cfg;
}

function vr_python_bin(): string
{
    $env = getenv('VOCAL_PY') ?: getenv('PYTHON_BIN');
    if ($env) {
        return $env;
    }
    $cfg = vr_config();
    if (!empty($cfg['python_bin'])) {
        return $cfg['python_bin'];
    }
    $root = vr_root();
    foreach (['/venv/bin/python', '/venv/Scripts/python.exe'] as $candidate) {
        if (is_executable($root . $candidate)) {
            return $root . $candidate;
        }
    }
    return 'python3';
}

function vr_jobs_dir(): string
{
    return vr_root() . '/outputs/jobs';
}

/** @return array<int, array{value:string,label:string}> basename => checkpoint */
function vr_checkpoints(): array
{
    $dir = vr_root() . '/checkpoints';
    $list = [];
    if (is_dir($dir)) {
        $files = glob($dir . '/*.pt') ?: [];
        sort($files);
        foreach ($files as $f) {
            $list[] = ['value' => basename($f), 'label' => basename($f)];
        }
    }
    return $list;
}

function vr_valid_job_id(string $id): ?string
{
    return preg_match('/^[A-Za-z0-9_-]{1,64}$/', $id) ? $id : null;
}

function vr_job_dir(string $jobId): ?string
{
    if (vr_valid_job_id($jobId) === null) {
        return null;
    }
    return vr_jobs_dir() . '/' . $jobId;
}

function vr_pid_running(int $pid): bool
{
    if ($pid <= 0) {
        return false;
    }
    if (is_dir("/proc/{$pid}")) {
        return true;
    }
    if (function_exists('posix_kill')) {
        return @posix_kill($pid, 0);
    }
    return false;
}

/**
 * Job state from pid.txt / exit_code.txt / output files in the job dir.
 * @return array{state:string, exit_code:?int, pid:int}
 */
function vr_job_state(string $jobDir): array
{
    $pid = 0;
    $pidFile = $jobDir . '/pid.txt';
    if (is_file($pidFile)) {
        $pid = (int) trim((string) file_get_contents($pidFile));
    }

    $exitCode = null;
    $exitFile = $jobDir . '/exit_code.txt';
    if (is_file($exitFile)) {
        $exitCode = (int) trim((string) file_get_contents($exitFile));
        return ['state' => $exitCode === 0 ? 'done' : 'failed', 'exit_code' => $exitCode, 'pid' => $pid];
    }

    if ($pid > 0 && !vr_pid_running($pid)) {
        return ['state' => 'failed', 'exit_code' => null, 'pid' => $pid]; // killed / crashed
    }

    return ['state' => 'running', 'exit_code' => null, 'pid' => $pid];
}

function vr_log_tail(string $jobDir, int $maxBytes = 6000): string
{
    $log = $jobDir . '/log.txt';
    if (!is_file($log)) {
        return '';
    }
    $size = filesize($log);
    if ($size === false) {
        return '';
    }
    $fh = fopen($log, 'r');
    if ($fh === false) {
        return '';
    }
    if ($size > $maxBytes) {
        fseek($fh, $size - $maxBytes);
    }
    $data = stream_get_contents($fh);
    fclose($fh);
    return $data === false ? '' : $data;
}

function vr_json_exit(array $payload, int $code = 200): void
{
    http_response_code($code);
    header('Content-Type: application/json; charset=utf-8');
    echo json_encode($payload);
    exit;
}
