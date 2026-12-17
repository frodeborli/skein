<?php // SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * A small completion server on fibers: one Generator with slot pools serves every connection; concurrent requests coalesce into batches.
 *
 *   php server.php <model dir | file.gguf> [port 8080] [slots 8] [device: ggml-cuda:0 | ggml-vulkan:0] [max context 1024]
 *
 * GET /stats: the generator's batching counters. POST /v1/completions with {"prompt": "text" (or a list of token ids), "max_tokens": n, "temperature": t} (OpenAI's shape, enough of it for
 * load.php): {"choices": [{"text": ...}], "usage": {"prompt_tokens": p, "completion_tokens": n}}. It generates max_tokens tokens (no stop token: as
 * the load test's ignore_eos). Each connection is a Fiber; a Fiber waits by suspending with the stream it waits for (a socket to read, or a
 * computation's stream through Skein\setup_async()), and the loop below resumes it when the stream is readable.
 */
require (getenv('SKEIN_STD') ?: __DIR__ . '/../../skein-std') . '/vendor/autoload.php';
use Buffers\DType;

[, $path, $port, $slots, $device, $ctx] = $argv + [2 => 8080, 3 => 8, 4 => 'ggml-cuda:0', 5 => 1024];
$project = new Skein\Project("ggml:$device");   // the runtime, made once at startup: the device it serves from (every request's runs take turns there)
$model = $project->load($path, name: 'chat', rank: 'interactive', options: [   // the model and its settings: every request's generate() shares them
    'dtype' => str_ends_with(strtolower($path), '.gguf') ? DType::Float32 : DType::Float16,   // (a model directory: Float16, its dense weights as they are)
    'slots' => (int)$slots, 'settings' => ['maxBatch' => max(8, (int)$slots)]]);
$tok = $model->weights instanceof Skein\gguf\Weights ? $model->weights->tokenizer() : Skein\tokenizers\load($path);
$gen = new Skein\models\Generator($model, (int)$ctx, ['backend' => 'ggml', 'device' => $device, 'embedInGraph' => false]);
Skein\setup_async(fn($stream) => Fiber::suspend($stream));

/** one connection: the request, the completion, the response */
$handle = function ($conn) use ($gen, $tok) {
    stream_set_blocking($conn, false);
    $buf = '';
    while (!preg_match("/\r\n\r\n/", $buf) || strlen($buf) < strpos($buf, "\r\n\r\n") + 4 + (preg_match('/content-length:\s*(\d+)/i', $buf, $m) ? (int)$m[1] : 0)) {
        $d = fread($conn, 65536);
        if ($d === '' || $d === false) {
            if (feof($conn)) return;
            Fiber::suspend($conn);   // (wait until readable)
            continue;
        }
        $buf .= $d;
    }
    if (str_starts_with($buf, 'GET /stats')) {   // the generator's counters: coalesced runs and calls, slots taken
        $st = $gen->stats();
        $body = json_encode(['batching' => $st['batching'] ?? null, 'slots' => $gen->slots, 'admitted' => $gen->admitted]);
        stream_set_blocking($conn, true);
        fwrite($conn, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: " . strlen($body) . "\r\nConnection: close\r\n\r\n$body");
        fclose($conn);
        return;
    }
    $req = json_decode(substr($buf, strpos($buf, "\r\n\r\n") + 4), true) ?: [];
    $ids = is_array($req['prompt'] ?? null) ? array_map('intval', $req['prompt']) : $tok->encode((string)($req['prompt'] ?? ''));
    $out = [];
    try {
        foreach ($gen->generate($ids, max(1, (int)($req['max_tokens'] ?? 16)), ['temperature' => (float)($req['temperature'] ?? 0)]) as $t) $out[] = $t;
        $body = json_encode(['object' => 'text_completion', 'choices' => [['index' => 0, 'text' => $tok->decode($out), 'finish_reason' => 'length']],
            'usage' => ['prompt_tokens' => count($ids), 'completion_tokens' => count($out), 'total_tokens' => count($ids) + count($out)]]);
        $status = '200 OK';
    } catch (Throwable $e) {
        $body = json_encode(['error' => ['message' => $e->getMessage()]]);
        $status = '400 Bad Request';
    }
    stream_set_blocking($conn, true);
    fwrite($conn, "HTTP/1.1 $status\r\nContent-Type: application/json\r\nContent-Length: " . strlen($body) . "\r\nConnection: close\r\n\r\n$body");
    fclose($conn);
};

$server = stream_socket_server("tcp://127.0.0.1:$port", $errno, $errstr) ?: exit("listen: $errstr\n");
stream_set_blocking($server, false);
fwrite(STDERR, "listening on http://127.0.0.1:$port ($slots slots, $device)\n");
$waiting = [];   // fiber id => [Fiber, the stream it waits for]
$run = function (Fiber $f, $value = null) use (&$waiting) {
    $s = $f->isStarted() ? $f->resume($value) : $f->start();
    unset($waiting[spl_object_id($f)]);
    if (!$f->isTerminated()) $waiting[spl_object_id($f)] = [$f, $s];
};
$run(new Fiber(fn() => $gen->prewarm()));   // the plans of the prompt pieces, prepared while no request is here (it waits for idle when one comes)
while (true) {
    $r = [$server];
    foreach ($waiting as [$f, $s]) $r[] = $s;
    $w = $e = null;
    if (stream_select($r, $w, $e, 1) === false) break;
    foreach ($r as $s) {
        if ($s === $server) {
            while ($c = @stream_socket_accept($server, 0)) $run(new Fiber(fn() => $handle($c)));
            continue;
        }
        foreach ($waiting as [$f, $ws]) if ($ws === $s) { $run($f); break; }
    }
}
