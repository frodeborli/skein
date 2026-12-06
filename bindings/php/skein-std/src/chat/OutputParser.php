<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\chat;

/**
 * Splits a model's output into its answer, its reasoning (thinking) and its tool calls, as text arrives (push(): the decoded text of new tokens)
 * or at once (parse()). The tool calls come out as the chat templates take them back: ['id' => ..., 'type' => 'function', 'function' =>
 * ['name' => ..., 'arguments' => array]].
 *
 * Formats, chosen from the model's template (forTemplate()) or named:
 * - tool calls: 'tags' (<tool_call>...</tool_call> holding Hermes' JSON {"name", "arguments"} (Qwen2.5, Qwen3) or Qwen's XML
 *   <function=name><parameter=p>value</parameter></function> (Qwen3.5/3.6/3.8, Qwen3-Coder, and models with their template); a bare
 *   <function=...> block too), 'gemma4' (<|tool_call>call:name{key:value,...}<tool_call|>, strings between <|"|>), 'deepseek'
 *   (<｜tool▁calls▁begin｜> ... <｜tool▁sep｜>name ```json ...``` ...), 'mistral' ([TOOL_CALLS] [{"name", "arguments"}] or
 *   [TOOL_CALLS]name[ARGS]{...}), 'llama3' (<|python_tag|> or an answer that is only {"name", "parameters"}), 'none'.
 * - reasoning: 'think' (<think>...</think>), 'gemma4' (<|channel>thought ... <channel|>), 'none'. A prompt that ends inside an open
 *   reasoning block (Qwen3.5's "<think>\n", DeepSeek-R1's) makes the output start in it: forTemplate()'s $prompt.
 *
 * Qwen's XML gives every parameter as text: with the tools' JSON schemas ($tools) a value becomes the type its schema says (string as it is;
 * number, integer, boolean, object, array decoded from JSON); without, a value that is valid JSON other than a string is decoded. A block that
 * does not parse stays in the answer as text.
 */
final class OutputParser
{
    private const OPEN_TOOL = ['tags' => ['<tool_call>', '<function='], 'gemma4' => ['<|tool_call>'], 'deepseek' => ['<｜tool▁calls▁begin｜>'], 'mistral' => ['[TOOL_CALLS]'], 'llama3' => ['<|python_tag|>'], 'none' => []];
    private const CLOSE_TOOL = ['<tool_call>' => '</tool_call>', '<function=' => '</function>', '<|tool_call>' => '<tool_call|>', '<｜tool▁calls▁begin｜>' => '<｜tool▁calls▁end｜>', '[TOOL_CALLS]' => null, '<|python_tag|>' => null];
    private const REASON = ['think' => ['<think>', '</think>'], 'gemma4' => ['<|channel>thought', '<channel|>'], 'none' => null];

    private string $buf = '';
    private string $state;           // 'content', 'reasoning', 'tool' (inside a block opened by $opener)
    private string $opener = '';
    private int $calls = 0;
    private bool $started = false;   // (llama3: whether any answer text went out: a bare JSON call is only a whole answer)

    public function __construct(public readonly string $tools = 'tags', public readonly string $reasoning = 'think', bool $startInReasoning = false,
        private readonly ?array $toolSchemas = null)
    {
        if (!isset(self::OPEN_TOOL[$tools])) throw new \ValueError("Tool call formats: " . implode(', ', array_keys(self::OPEN_TOOL)) . "; not '$tools'");
        if (!array_key_exists($reasoning, self::REASON)) throw new \ValueError("Reasoning formats: think, gemma4, none; not '$reasoning'");
        $this->state = $startInReasoning && $reasoning !== 'none' ? 'reasoning' : 'content';
    }

    /**
     * The parser for a model's template: the formats from the markers its source writes; $prompt (the rendered prompt the output continues)
     * says whether the output starts inside a reasoning block.
     */
    public static function forTemplate(Template|string $template, ?string $prompt = null, ?array $tools = null): self
    {
        $s = $template instanceof Template ? $template->source : $template;
        $t = match (true) {
            str_contains($s, '<|tool_call>') => 'gemma4',
            str_contains($s, 'tool▁calls▁begin') => 'deepseek',
            str_contains($s, '[TOOL_CALLS]') => 'mistral',
            str_contains($s, '<tool_call>') || str_contains($s, '<function=') => 'tags',
            str_contains($s, '<|python_tag|>') || (str_contains($s, '"parameters"') && str_contains($s, '<|start_header_id|>')) => 'llama3',
            default => 'none',
        };
        $r = str_contains($s, '<|channel>') ? 'gemma4' : (str_contains($s, '<think>') || str_contains($s, '</think>') ? 'think' : 'none');
        $in = false;
        if ($prompt !== null && $r !== 'none') {
            [$open, $close] = self::REASON[$r];
            $o = strrpos($prompt, $open);
            $in = $o !== false && strpos($prompt, $close, $o) === false;
        }
        return new self($t, $r, $in, $tools);
    }

    /** the whole output at once: ['content' => string, 'reasoning' => string, 'tool_calls' => list] */
    public function parse(string $text): array
    {
        $r = ['content' => '', 'reasoning' => '', 'tool_calls' => []];
        foreach ([...$this->push($text), ...$this->finish()] as $e) {
            if ($e['type'] === 'tool_call') $r['tool_calls'][] = $e['call'];
            else $r[$e['type']] .= $e['text'];
        }
        $r['content'] = trim($r['content']);
        $r['reasoning'] = trim($r['reasoning']);
        return $r;
    }

    /**
     * More of the output. @return list<array{type: string, text?: string, call?: array}> events: ['type' => 'content'|'reasoning', 'text' => ...]
     * and ['type' => 'tool_call', 'call' => ...] (a call once its block is complete). Text that may be the start of a marker is held until it is not.
     */
    public function push(string $text): array
    {
        $this->buf .= $text;
        $out = [];
        while (true) {
            if ($this->state === 'reasoning') {
                $close = self::REASON[$this->reasoning][1];
                $p = strpos($this->buf, $close);
                if ($p === false) { $this->emitSafe($out, 'reasoning', [$close]); return $out; }
                $this->emit($out, 'reasoning', substr($this->buf, 0, $p));
                $this->buf = substr($this->buf, $p + strlen($close));
                $this->state = 'content';
                continue;
            }
            if ($this->state === 'tool') {
                $close = self::CLOSE_TOOL[$this->opener];
                if ($close === null) return $out;   // (to the end of the output: finish())
                $p = strpos($this->buf, $close);
                if ($p === false) return $out;
                $block = substr($this->buf, 0, $p);
                $this->buf = substr($this->buf, $p + strlen($close));
                $this->block($out, $this->opener, $block, $this->opener . $block . $close);
                $this->state = 'content';
                continue;
            }
            if ($this->tools === 'llama3' && !$this->started) {   // (an answer that starts with "{" may be a bare call: held to the end)
                $l = ltrim($this->buf);
                if ($l === '' || $l[0] === '{') return $out;
                $this->started = true;
            }
            $markers = self::OPEN_TOOL[$this->tools];
            if ($this->reasoning !== 'none') $markers[] = self::REASON[$this->reasoning][0];
            $best = null;
            foreach ($markers as $m) if (($p = strpos($this->buf, $m)) !== false && ($best === null || $p < $best[0])) $best = [$p, $m];
            if ($best === null) { $this->emitSafe($out, 'content', $markers); return $out; }
            [$p, $m] = $best;
            $this->emit($out, 'content', substr($this->buf, 0, $p));
            $this->buf = substr($this->buf, $p + strlen($m));
            if ($this->reasoning !== 'none' && $m === self::REASON[$this->reasoning][0]) { $this->state = 'reasoning'; continue; }
            $this->state = 'tool';
            $this->opener = $m;
        }
    }

    /** the end of the output: what is held goes out; an unclosed block is parsed as it is (a call cut by the token limit stays text) */
    public function finish(): array
    {
        $out = [];
        $rest = $this->buf;
        $this->buf = '';
        if ($this->state === 'tool') {
            if (self::CLOSE_TOOL[$this->opener] === null) $this->block($out, $this->opener, $rest, $this->opener . $rest);
            else $this->emit($out, 'content', $this->opener . $rest);
        } else {
            $this->emit($out, $this->state, $rest);
        }
        $this->state = 'content';
        if ($this->tools === 'llama3' && !$this->started && count($out) === 1 && $out[0]['type'] === 'content' && $this->calls === 0) {   // an answer that is only {"name": ..., "parameters": ...}: a call
            $calls = self::jsonCalls(self::untilEnd($out[0]['text']), 'parameters');
            if ($calls) $out = array_map(fn($c) => $this->call($c[0], $c[1]), $calls);
        }
        return $out;
    }

    private function emit(array &$out, string $type, string $text): void
    {
        if ($text === '') return;
        $n = count($out);
        if ($n && $out[$n - 1]['type'] === $type) $out[$n - 1]['text'] .= $text;
        else $out[] = ['type' => $type, 'text' => $text];
    }

    /** what of the buffer cannot be the start of one of $markers goes out; the rest is held for the next push */
    private function emitSafe(array &$out, string $type, array $markers): void
    {
        $hold = 0;
        foreach ($markers as $m) for ($k = min(strlen($m) - 1, strlen($this->buf)); $k > $hold; $k--) if (str_ends_with($this->buf, substr($m, 0, $k))) { $hold = $k; break; }
        $this->emit($out, $type, substr($this->buf, 0, strlen($this->buf) - $hold));
        $this->buf = substr($this->buf, strlen($this->buf) - $hold);
    }

    private function call(string $name, array $args): array
    {
        return ['type' => 'tool_call', 'call' => ['id' => 'call_' . $this->calls++, 'type' => 'function', 'function' => ['name' => $name, 'arguments' => $args]]];
    }

    /** a complete block: its calls, or its text as content when it does not parse */
    private function block(array &$out, string $opener, string $block, string $raw): void
    {
        $calls = match ($opener) {
            '<tool_call>' => str_contains($block, '<function=') ? $this->xmlCalls($block) : (str_contains($block, '<arg_key>') || preg_match('/^\s*[\w.\-]+\s*$/', $block) ? $this->glmCalls($block) : self::jsonCalls(trim($block), 'arguments')),
            '<function=' => $this->xmlCalls('<function=' . $block . '</function>'),
            '<|tool_call>' => self::gemmaCalls($block),
            '<｜tool▁calls▁begin｜>' => self::deepseekCalls($block),
            '[TOOL_CALLS]' => self::mistralCalls(self::untilEnd($block)),
            '<|python_tag|>' => self::jsonCalls(self::untilEnd($block), 'parameters'),
        };
        if ($calls === null || $calls === []) {
            $this->emit($out, 'content', $raw);
            return;
        }
        foreach ($calls as [$name, $args]) $out[] = $this->call($name, $args);
    }

    /** a block that runs to the end of the output, without an end-of-turn text a decoder kept (</s>, <|eot_id|>, <|eom_id|>, <|im_end|>) */
    private static function untilEnd(string $s): string
    {
        return trim(preg_replace('/(<\/s>|<\|eot_id\|>|<\|eom_id\|>|<\|im_end\|>|<\|end\|>)\s*$/', '', trim($s)));
    }

    /** GLM-style: name<arg_key>k</arg_key><arg_value>v</arg_value>... (one call per block) */
    private function glmCalls(string $s): ?array
    {
        if (!preg_match('/^\s*([^<\n]+?)\s*(<arg_key>.*)?$/s', $s, $m)) return null;
        $name = $m[1];
        $args = [];
        preg_match_all('/<arg_key>(.*?)<\/arg_key>\s*<arg_value>(.*?)<\/arg_value>/s', $m[2] ?? '', $pm, PREG_SET_ORDER);
        foreach ($pm as [, $k, $v]) $args[trim($k)] = $this->typed($name, trim($k), $v);
        return [[$name, $args]];
    }

    /** {"name": ..., "arguments"|"parameters": {...}} or a list of them; arguments given as a JSON string decoded */
    private static function jsonCalls(string $s, string $argKey): ?array
    {
        $j = json_decode($s, true);
        if (!is_array($j)) return null;
        $list = array_is_list($j) ? $j : [$j];
        $calls = [];
        foreach ($list as $c) {
            if (!is_array($c) || !is_string($c['name'] ?? null)) return null;
            $a = $c[$argKey] ?? $c['arguments'] ?? $c['parameters'] ?? [];
            if (is_string($a)) $a = json_decode($a, true);
            if (!is_array($a)) return null;
            $calls[] = [$c['name'], $a];
        }
        return $calls;
    }

    /** Qwen's <function=name><parameter=p>value</parameter></function>, as many as the block holds */
    private function xmlCalls(string $s): ?array
    {
        if (!preg_match_all('/<function=([^>\n]+)>(.*?)<\/function>/s', $s, $fm, PREG_SET_ORDER)) return null;
        $calls = [];
        foreach ($fm as [, $name, $body]) {
            $name = trim($name);
            $args = [];
            preg_match_all('/<parameter=([^>\n]+)>(.*?)<\/parameter>/s', $body, $pm, PREG_SET_ORDER);
            foreach ($pm as [, $k, $v]) {
                $k = trim($k);
                if (str_starts_with($v, "\n")) $v = substr($v, 1);
                if (str_ends_with($v, "\n")) $v = substr($v, 0, -1);
                $args[$k] = $this->typed($name, $k, $v);
            }
            $calls[] = [$name, $args];
        }
        return $calls;
    }

    /** a parameter's text as its schema's type */
    private function typed(string $fn, string $param, string $v): mixed
    {
        $type = null;
        foreach ($this->toolSchemas ?? [] as $t) {
            $f = $t['function'] ?? $t;
            if (($f['name'] ?? null) === $fn) $type = $f['parameters']['properties'][$param]['type'] ?? null;
        }
        if (is_array($type)) $type = array_values(array_diff($type, ['null']))[0] ?? null;
        if ($type === 'string') return $v;
        if ($type === 'integer' && preg_match('/^\s*-?\d+\s*$/', $v)) return (int)$v;
        if ($type === 'number' && is_numeric(trim($v))) return (float)$v + 0;
        if ($type === 'boolean' && in_array(strtolower(trim($v)), ['true', 'false'], true)) return strtolower(trim($v)) === 'true';
        if ($type !== null && !in_array($type, ['object', 'array', 'integer', 'number', 'boolean', 'null'], true)) return $v;
        $j = json_decode($v, true);
        if (json_last_error() === JSON_ERROR_NONE && !is_string($j)) return $j;
        if (in_array($type, ['object', 'array', 'boolean', 'null'], true)) {   // a Python literal ({'k': 'v'}, True, None: templates that print values with str())
            try { $p = self::pyLiteral(trim($v)); if (!is_string($p)) return $p; } catch (\RuntimeException|\ValueError) {}   // (not a literal: TemplateError, ValueError; a missing class is an Error, not swallowed)
        }
        return $v;
    }

    /** a Python literal (dicts, lists, strings, numbers, True, False, None) read by the template engine's expression parser */
    private static function pyLiteral(string $v): mixed
    {
        $e = (new JinjaExpr($v))->whole();
        $lit = static function (array $e) use (&$lit): mixed {
            return match ($e[0]) {
                'lit' => $e[1],
                'neg' => -$lit($e[1]),
                'list' => array_map($lit, $e[1]),
                'dict' => (function () use ($e, $lit) { $d = []; foreach ($e[1] as [$k, $v]) $d[(string)$lit($k)] = $lit($v); return $d; })(),
                default => throw new \ValueError('not a literal'),
            };
        };
        return $lit($e);
    }

    /** Gemma 4: call:name{key:value,...} (strings between <|"|>, numbers, true/false/null, {...}, [...]), several calls one after another */
    private static function gemmaCalls(string $s): ?array
    {
        $calls = [];
        foreach (preg_split('/<tool_call\|>\s*<\|tool_call>/', $s) as $one) {
            if (!preg_match('/^\s*call:([\w.\-]+)\{/s', $one, $m)) return null;
            $i = strlen($m[0]) - 1;
            $v = self::gemmaValue($one, $i);
            if (!is_array($v)) return null;
            $calls[] = [$m[1], $v];
        }
        return $calls;
    }

    private static function gemmaValue(string $s, int &$i): mixed
    {
        $q = '<|"|>';
        $i += strspn($s, " \t\n\r", $i);
        if (substr_compare($s, $q, $i, strlen($q)) === 0) {
            $e = strpos($s, $q, $i + strlen($q));
            if ($e === false) return null;
            $v = substr($s, $i + strlen($q), $e - $i - strlen($q));
            $i = $e + strlen($q);
            return $v;
        }
        $c = $s[$i] ?? '';
        if ($c === '{' || $c === '[') {
            $obj = $c === '{';
            $i++;
            $r = [];
            while (true) {
                if (($s[$i] ?? '') === ($obj ? '}' : ']')) { $i++; return $r; }
                if ($obj) {
                    if (substr_compare($s, $q, $i, strlen($q)) === 0) { $k = self::gemmaValue($s, $i); }
                    else { if (!preg_match('/\G([^:{}\[\],]+):/', $s, $m, 0, $i)) return null; $k = $m[1]; $i += strlen($m[1]); }
                    if (($s[$i] ?? '') !== ':') return null;
                    $i++;
                    $r[$k] = self::gemmaValue($s, $i);
                } else {
                    $r[] = self::gemmaValue($s, $i);
                }
                if (($s[$i] ?? '') === ',') $i++;
                elseif (($s[$i] ?? '') !== ($obj ? '}' : ']')) return null;
            }
        }
        if (!preg_match('/\G[^,}\]]+/', $s, $m, 0, $i)) return null;
        $i += strlen($m[0]);
        $t = trim($m[0]);
        return match (true) { $t === 'true' => true, $t === 'false' => false, $t === 'null' => null, is_numeric($t) => $t + 0, default => $t };
    }

    /** DeepSeek V3/R1: <｜tool▁call▁begin｜>function<｜tool▁sep｜>name\n```json\n{...}\n```<｜tool▁call▁end｜>, repeated */
    private static function deepseekCalls(string $s): ?array
    {
        if (!preg_match_all('/<｜tool▁call▁begin｜>\s*\w*\s*<｜tool▁sep｜>\s*([^\n]+?)\s*\n```(?:json)?\s*(.*?)\s*```\s*<｜tool▁call▁end｜>/su', $s, $m, PREG_SET_ORDER)) return null;
        $calls = [];
        foreach ($m as [, $name, $json]) {
            $a = json_decode($json, true);
            if (!is_array($a)) return null;
            $calls[] = [$name, $a];
        }
        return $calls;
    }

    /** Mistral: a JSON list of {"name", "arguments"} (v0.3), or name[ARGS]{...} (later tokenizers), maybe several */
    private static function mistralCalls(string $s): ?array
    {
        if (str_starts_with($s, '[') || str_starts_with($s, '{')) return self::jsonCalls($s, 'arguments');
        $calls = [];
        foreach (preg_split('/\[TOOL_CALLS\]/', $s) as $one) {
            if (!preg_match('/^\s*([\w.\-]+)(?:\[CALL_ID\][^\[]*)?\[ARGS\](.*)$/s', $one, $m)) return null;
            $a = json_decode(trim($m[2]), true);
            if (!is_array($a)) return null;
            $calls[] = [$m[1], $a];
        }
        return $calls;
    }
}
