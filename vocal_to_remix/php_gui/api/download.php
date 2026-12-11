<?php
// GET ?job=<id>&file=remix.wav|remix.mp3[&download=1]
// Streams a generated file from outputs/jobs/<id>/ with HTTP Range support
// (so the browser audio player can seek). Inline by default, attachment
// when download=1.

require_once dirname(__DIR__) . '/lib.php';

$jobId = vr_valid_job_id((string) ($_GET['job'] ?? ''));
$file = (string) ($_GET['file'] ?? '');
if ($jobId === null || !in_array($file, ['remix.wav', 'remix.mp3'], true)) {
    http_response_code(400);
    exit('Bad job/file');
}
$path = vr_job_dir($jobId) . '/' . $file;
if (!is_file($path)) {
    http_response_code(404);
    exit('Not found');
}

$mime = $file === 'remix.mp3' ? 'audio/mpeg' : 'audio/wav';
$size = filesize($path);
$disposition = !empty($_GET['download']) ? 'attachment' : 'inline';

$start = 0;
$end = $size - 1;
if (isset($_SERVER['HTTP_RANGE']) && preg_match('/bytes=(\d*)-(\d*)/', $_SERVER['HTTP_RANGE'], $m)) {
    if ($m[1] !== '') {
        $start = (int) $m[1];
    }
    if ($m[2] !== '') {
        $end = min($end, (int) $m[2]);
    }
    if ($start > $end || $start >= $size) {
        http_response_code(416);
        header("Content-Range: bytes */{$size}");
        exit;
    }
    http_response_code(206);
    header("Content-Range: bytes {$start}-{$end}/{$size}");
}

header('Content-Type: ' . $mime);
header("Content-Disposition: {$disposition}; filename=\"{$file}\"");
header('Accept-Ranges: bytes');
header('Content-Length: ' . ($end - $start + 1));

$fh = fopen($path, 'rb');
if ($fh === false) {
    http_response_code(500);
    exit('Read error');
}
fseek($fh, $start);
$remaining = $end - $start + 1;
while ($remaining > 0 && !feof($fh)) {
    $chunk = fread($fh, min(8192, $remaining));
    if ($chunk === false || $chunk === '') {
        break;
    }
    echo $chunk;
    $remaining -= strlen($chunk);
    flush();
}
fclose($fh);
