<?php
use Buffers\DType;
use Skein\{Graph, Input};
use Skein\data\{Loader, Tokens, Prefetch};

/** random documents of random lengths (vocabulary 1 .. 120): token ids, as a tokenizer would make them */
function data_docs(int $n, int $seed = 1, int $max = 90): array
{
    $r = new Random\Randomizer(new Random\Engine\PcgOneseq128XslRr64($seed));
    $docs = [];
    for ($i = 0; $i < $n; $i++) { $l = $r->getInt(1, $max); $d = []; for ($k = 0; $k < $l; $k++) $d[] = $r->getInt(1, 120); $docs[] = $d; }
    return $docs;
}

function data_rows(Batch|Skein\data\Batch $b): array
{
    return [flat($b->inputs['tokens']), flat($b->inputs['targets']), isset($b->inputs['segments']) ? flat($b->inputs['segments']) : null, isset($b->inputs['positions']) ? flat($b->inputs['positions']) : null];
}

t('data: a Loader gives the same batches for the same seed (another seed: another order), and a run resumed from state() in the middle of an epoch, or across epochs, continues identically', function () {
    $tok = Tokens::fromIds(data_docs(60));
    foreach ([[true, false], [true, true], [false, false]] as [$pack, $docs]) {
        $mk = fn(int $seed) => new Loader($tok, 16, 3, $seed, true, $pack, $docs);
        $a = $mk(7); $b = $mk(7); $c = $mk(8);
        $ra = $rb = $rc = [];
        for ($i = 0; $i < 90; $i++) { $ra[] = data_rows($a->next()); $rb[] = data_rows($b->next()); $rc[] = data_rows($c->next()); }
        check($ra === $rb && $ra !== $rc && $a->epoch() >= 1, "pack $pack documents $docs: deterministic, epochs " . $a->epoch());
        foreach ([5, $a->batchesPerEpoch() - 1, $a->batchesPerEpoch() + 3] as $at) {
            $x = $mk(7);
            for ($i = 0; $i < $at; $i++) $x->next();
            $s = json_decode(json_encode($x->state()), true);   /* (through JSON, as a checkpoint keeps it) */
            $y = $mk(7);
            $y->restore($s);
            $same = true;
            for ($i = $at; $i < 90; $i++) if (data_rows($y->next()) !== $ra[$i]) $same = false;
            check($same, "pack $pack: resumed after $at batches");
        }
    }
});

t('data: packing gives the tokens of the documents concatenated in the epoch\'s order; with documents the segments, positions and ignored targets mark the boundaries; without packing each document is a padded row', function () {
    $docs = data_docs(30, 3);
    $tok = Tokens::fromIds($docs);
    $l = new Loader($tok, 12, 2, 5, true, true, true);
    $order = (new Random\Randomizer(new Random\Engine\PcgOneseq128XslRr64(5 * 1000003)))->shuffleArray(range(0, 29));
    $stream = []; $seg = []; $pos = [];
    foreach ($order as $d) { array_push($stream, ...$docs[$d]); array_push($seg, ...array_fill(0, count($docs[$d]), $d)); array_push($pos, ...range(0, count($docs[$d]) - 1)); }
    $got = []; $gseg = []; $gpos = []; $tg = [];
    for ($k = 0; $k < $l->batchesPerEpoch(); $k++) {
        [$t, $g, $s, $p] = data_rows($l->next());
        array_push($got, ...$t); array_push($gseg, ...$s); array_push($gpos, ...$p); array_push($tg, ...$g);
    }
    $n = count($got);
    check($got === array_slice($stream, 0, $n) && $gseg === array_slice($seg, 0, $n) && $gpos === array_slice($pos, 0, $n), 'packed = concatenated');
    $okT = true;
    for ($i = 0; $i < $n; $i++) $okT = $okT && $tg[$i] === ($seg[$i + 1] !== $seg[$i] ? Loader::IGNORE : $stream[$i + 1]);
    check($okT, 'targets: the next token, ignored where the next document starts');
    check($l->epoch() === 0 && $l->rowsPerEpoch() === intdiv(count($stream) - 1, 12), 'one epoch');
    $u = new Loader($tok, 12, 0, 0, false, false, false, 0);
    [$t, $g] = data_rows($u->next());
    $d0 = $docs[0];
    $m = min(13, count($d0));
    $wantT = array_pad(array_slice($d0, 0, min(12, $m)), 12, 0);
    $wantG = array_pad(array_slice($d0, 1, $m - 1), 12, Loader::IGNORE);
    check($t === $wantT && $g === $wantG, 'unpacked: padded, the padding ignored');
});

t('data: sources (text files by paragraph, JSONL with a template, Parquet) and a seeded split by documents', function () {
    $d = sys_get_temp_dir() . '/skein-data-' . getmypid(); @mkdir($d);
    file_put_contents("$d/a.txt", "one\ntwo\n\n\nthree\n");
    file_put_contents("$d/b.jsonl", json_encode(['q' => 'x', 'a' => 'y']) . "\n\n" . json_encode(['q' => 'z', 'a' => 'w']) . "\n");
    check(Skein\data\text_files("$d/*.txt", 'paragraph') === ["one\ntwo", "three\n"], 'paragraphs');
    check(Skein\data\jsonl("$d/b.jsonl", fn($r) => "Q: {$r['q']} A: {$r['a']}") === ['Q: x A: y', 'Q: z A: w'], 'jsonl');
    $pq = Skein\data\parquet(__DIR__ . '/data/parquet/snappy-dict-v2.parquet', 'label');
    check(count($pq) === 3000 && $pq[1] === 'beta', 'parquet');
    array_map('unlink', glob("$d/*")); rmdir($d);
    $docs = array_map(fn($i) => "doc $i", range(0, 99));
    [$a, $b] = Skein\data\split($docs, 0.1, 4);
    [$a2, $b2] = Skein\data\split($docs, 0.1, 4);
    check(count($b) === 10 && count($a) === 90 && $a === $a2 && $b === $b2 && !array_intersect($a, $b) && Skein\data\split($docs, 0.1, 5)[1] !== $b, 'split');
});

t('data: documentMask (packed documents in one row): the logits of a document equal those of the document alone (positions restart, no attention across documents)', function () {
    $dir = __DIR__ . '/data/llama-tiny';
    $docs = [[3, 17, 5, 9, 22], [8, 1, 44, 2], [60, 7, 7]];
    $l = new Loader(Tokens::fromIds($docs), 11, 0, 0, false, true, true);
    $b = $l->next();
    $m = Skein\models\load($dir);
    $m->documentMask = true;
    $g = $m->forward(11)->withBackend('reference');
    $packed = flat($g->compute(array_intersect_key($b->inputs, $g->inputs))[0]);
    $m2 = Skein\models\load($dir);
    $V = 128; $off = 0; $worst = 0.0;
    foreach ($docs as $doc) {
        $len = min(count($doc), 11 - $off);
        if ($len <= 0) break;
        $alone = flat($m2->forward($len)->withBackend('reference')->compute(['tokens' => Buffers\Buffer::fromString(pack('q*', ...array_slice($doc, 0, $len)))->view(DType::Int64, [$len])])[0]);
        foreach ($alone as $i => $v) $worst = max($worst, abs($v - $packed[$off * $V + $i]));
        $off += $len;
    }
    check($worst < 1e-5, "worst $worst");
});

t('data: evaluate() is the mean loss per counted target over an epoch (padding ignored) and its perplexity; Metrics writes JSON Lines and a TensorBoard event file', function () {
    $V = 32;
    $tok = Tokens::fromIds(array_map(fn($d) => array_map(fn($x) => $x % $V, $d), data_docs(9, 5, 20)));
    $l = new Loader($tok, 8, 2, 0, false, false);
    $w = new Input('w', DType::Float32, [$V, $V]);
    $x = new Input('tokens', DType::Int64, [2, 8]); $y = new Input('targets', DType::Int64, [2, 8]);
    $logits = Skein\take($w, $x, 0);
    $g = (new Graph(['loss' => Skein\cross_entropy($logits, $y, 'sum', Loader::IGNORE)]))->withBackend('reference');
    $wv = Buffers\Buffer::fromString(pack('g*', ...array_map(fn($i) => sin($i) * 2, range(1, $V * $V))))->view(DType::Float32, [$V, $V]);
    $e = Skein\train\evaluate($g, $l, ['w' => $wv]);
    $W = flat($wv); $sum = 0.0; $n = 0;
    foreach ($l->epochBatches() as $b) {
        [$t, $tg] = data_rows($b);
        foreach ($t as $i => $a) { if ($tg[$i] === Loader::IGNORE) continue; $row = array_slice($W, $a * $V, $V); $mx = max($row); $lse = $mx + log(array_sum(array_map(fn($v) => exp($v - $mx), $row))); $sum += $lse - $row[$tg[$i]]; $n++; }
    }
    close([$e['loss'], $e['perplexity']], [$sum / $n, exp($sum / $n)], 1e-5, 'evaluate');
    check($e['targets'] === $n && $e['batches'] === 4, json_encode($e));
    $d = sys_get_temp_dir() . '/skein-metrics-' . getmypid();
    $mt = new Skein\train\Metrics("$d/log.jsonl", "$d/tb");
    $mt->log(1, ['loss' => 2.5]); $mt->log(2, ['loss' => 2.25, 'lr' => 1e-4]);
    unset($mt);
    $lines = array_map(fn($s) => json_decode($s, true), file("$d/log.jsonl"));
    check(count($lines) === 2 && $lines[1]['lr'] === 1e-4 && $lines[1]['step'] === 2, 'jsonl');
    $ev = file_get_contents(glob("$d/tb/events.out.tfevents.*")[0]);   /* the TFRecord framing: lengths and masked CRC-32C */
    $p = 0; $records = 0; $ok = true;
    $masked = fn(string $s) => (((($c = hexdec(hash('crc32c', $s))) >> 15) | ($c << 17)) + 0xa282ead8) & 0xffffffff;
    while ($p < strlen($ev)) {
        $len = unpack('P', $ev, $p)[1];
        $ok = $ok && unpack('V', $ev, $p + 8)[1] === $masked(substr($ev, $p, 8)) && unpack('V', $ev, $p + 12 + $len)[1] === $masked(substr($ev, $p + 12, $len));
        $p += 16 + $len; $records++;
    }
    check($ok && $records === 3, "tfrecord: $records records");
    array_map('unlink', glob("$d/tb/*")); rmdir("$d/tb"); unlink("$d/log.jsonl"); rmdir($d);
});
