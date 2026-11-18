<?php // SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * Load test of an OpenAI-style completion server: <users> concurrent users, each sending <requests> requests one after another (a prompt of about 128
 * tokens, max_tokens 128, temperature 0, ignore_eos). Prints the aggregate completion tokens/s, the mean latency of a request and the tokens per user.
 *
 *   php load.php <url, e.g. http://127.0.0.1:8080> <users> [requests per user 2] [max_tokens 128] [model name for vLLM]
 */
[, $url, $users, $reqs, $max, $name] = $argv + [3 => 2, 4 => 128, 5 => ''];
$u = parse_url($url);
$prompt = str_repeat('The quick brown fox jumps over the lazy dog while the sky stays blue and the river runs to the sea. ', 6);
$send = function (int $k) use ($u, $prompt, $max, $name) {
    $body = json_encode(['prompt' => "Story $k: $prompt", 'max_tokens' => (int)$max, 'temperature' => 0, 'ignore_eos' => true] + ($name !== '' ? ['model' => $name] : []));
    $c = stream_socket_client("tcp://{$u['host']}:{$u['port']}", $en, $es, 600);
    fwrite($c, "POST /v1/completions HTTP/1.1\r\nHost: {$u['host']}\r\nContent-Type: application/json\r\nContent-Length: " . strlen($body) . "\r\nConnection: close\r\n\r\n$body");
    stream_set_blocking($c, false);
    return $c;
};
$active = [];   // user => [socket, started, buffer, requests left]
$t0 = microtime(true);
$tokens = 0; $lat = []; $seq = 0;
for ($i = 0; $i < (int)$users; $i++) $active[$i] = [$send($seq++), microtime(true), '', (int)$reqs - 1];
while ($active) {
    $r = array_map(fn($a) => $a[0], $active); $w = $e = null;
    if (!stream_select($r, $w, $e, 600)) exit("timeout\n");
    foreach ($active as $i => &$a) {
        if (!in_array($a[0], $r, true)) continue;
        $a[2] .= (string)fread($a[0], 1 << 20);
        if (!feof($a[0])) continue;
        fclose($a[0]);
        $j = json_decode(substr($a[2], strpos($a[2], "\r\n\r\n") + 4), true);
        $n = $j['usage']['completion_tokens'] ?? 0;
        if (!$n) exit('bad response: ' . substr($a[2], 0, 300) . "\n");
        $tokens += $n; $lat[] = microtime(true) - $a[1];
        if ($a[3]-- > 0) $a = [$send($seq++), microtime(true), '', $a[3]]; else unset($active[$i]);
    }
    unset($a);
}
$dt = microtime(true) - $t0;
echo json_encode(['users' => (int)$users, 'requests' => count($lat), 'completion_tokens' => $tokens, 'aggregate_tok_s' => round($tokens / $dt, 1),
    'mean_latency_s' => round(array_sum($lat) / count($lat), 2), 'per_user_tok_s' => round($tokens / $dt / (int)$users, 1)]), "\n";
