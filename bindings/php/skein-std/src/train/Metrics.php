<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\train;

/**
 * Training metrics as JSON Lines (one object per log() call: {"step", "time", name => value ...}, appended and flushed), and optionally as a
 * TensorBoard event file (scalars: `tensorboard --logdir <dir>` reads it; TFRecord framing with masked CRC-32C around Event protocol buffers,
 * written here without TensorFlow).
 */
final class Metrics
{
    private $jsonl;
    private $tb = null;

    public function __construct(public readonly string $path, ?string $tensorboardDir = null)
    {
        if (!is_dir(dirname($path))) mkdir(dirname($path), 0777, true);
        $this->jsonl = fopen($path, 'ab') ?: throw new \RuntimeException("Cannot write $path");
        if ($tensorboardDir !== null) {
            if (!is_dir($tensorboardDir)) mkdir($tensorboardDir, 0777, true);
            $this->tb = fopen(sprintf('%s/events.out.tfevents.%d.%s', $tensorboardDir, time(), gethostname() ?: 'skein'), 'ab');
            $this->record(self::fixed64(1, microtime(true)) . self::bytes(3, 'brain.Event:2'));   /* (wall_time, file_version) */
        }
    }

    /** @param array<string, float|int> $values */
    public function log(int $step, array $values): void
    {
        fwrite($this->jsonl, json_encode(['step' => $step, 'time' => round(microtime(true), 3)] + $values, JSON_PRESERVE_ZERO_FRACTION) . "\n");
        fflush($this->jsonl);
        if ($this->tb) {
            $summary = '';
            foreach ($values as $tag => $v) $summary .= self::bytes(1, self::bytes(1, (string)$tag) . "\x15" . pack('g', (float)$v));   /* Summary.value { tag, simple_value } */
            $this->record(self::fixed64(1, microtime(true)) . "\x10" . self::varint($step) . self::bytes(5, $summary));   /* Event { wall_time, step, summary } */
            fflush($this->tb);
        }
    }

    public function __destruct()
    {
        if ($this->jsonl) fclose($this->jsonl);
        if ($this->tb) fclose($this->tb);
    }

    /* ---- TFRecord and protocol buffers ---- */

    private function record(string $data): void
    {
        $len = pack('P', strlen($data));
        fwrite($this->tb, $len . pack('V', self::masked($len)) . $data . pack('V', self::masked($data)));
    }

    private static function masked(string $s): int
    {
        $c = hexdec(hash('crc32c', $s));
        return ((($c >> 15) | ($c << 17)) + 0xa282ead8) & 0xffffffff;
    }

    private static function varint(int $v): string
    {
        $s = '';
        do { $b = $v & 0x7f; $v = ($v >> 7) & (PHP_INT_MAX >> 6); $s .= chr($v ? $b | 0x80 : $b); } while ($v);
        return $s;
    }

    private static function bytes(int $field, string $b): string { return chr($field << 3 | 2) . self::varint(strlen($b)) . $b; }
    private static function fixed64(int $field, float $v): string { return chr($field << 3 | 1) . pack('e', $v); }
}
