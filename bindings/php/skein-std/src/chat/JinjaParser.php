<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\chat;

/** @internal the template's tokens and syntax tree */
final class JinjaParser
{
    private array $toks = [];   // [type, value]: text, var (expression source), stmt (statement source)
    private int $at = 0;

    public function __construct(private readonly string $src) {}

    public function parse(): array
    {
        $this->lex();
        $nodes = $this->block([]);
        if ($this->at < count($this->toks)) throw new TemplateError('Unexpected {% ' . $this->toks[$this->at][1] . ' %}');
        return $nodes;
    }

    /** the template cut into text and tags, with jinja2's whitespace rules (trim_blocks, lstrip_blocks, - and +) applied */
    private function lex(): void
    {
        $s = $this->src;
        $n = strlen($s);
        $i = 0;
        $raw = [];   // [type, value, stripLeft ('-', '+', ''), stripRight]
        while ($i < $n) {
            $j = $i;
            $found = false;
            while (($j = strpos($s, '{', $j)) !== false && $j + 1 < $n) {
                $c = $s[$j + 1];
                if ($c === '{' || $c === '%' || $c === '#') { $found = true; break; }
                $j++;
            }
            if (!$found) { $raw[] = ['text', substr($s, $i)]; break; }
            if ($j > $i) $raw[] = ['text', substr($s, $i, $j - $i)];
            $kind = $s[$j + 1];
            $close = $kind === '{' ? '}}' : ($kind === '%' ? '%}' : '#}');
            $k = $j + 2;
            $left = ($k < $n && ($s[$k] === '-' || $s[$k] === '+')) ? $s[$k++] : '';
            if ($kind === '#') {
                $e = strpos($s, '#}', $k);
                if ($e === false) throw new TemplateError('Unclosed comment');
                $right = $s[$e - 1] === '-' ? '-' : '';
                $raw[] = ['comment', '', $left, $right];
                $i = $e + 2;
                continue;
            }
            // the end of the tag, outside string literals
            $q = null;
            for ($e = $k; $e < $n; $e++) {
                $c = $s[$e];
                if ($q !== null) { if ($c === '\\') $e++; elseif ($c === $q) $q = null; continue; }
                if ($c === '"' || $c === "'") { $q = $c; continue; }
                if (substr_compare($s, $close, $e, 2) === 0) break;
                if (($c === '-' || $c === '+') && $e + 2 < $n && substr_compare($s, $close, $e + 1, 2) === 0) break;
            }
            if ($e >= $n) throw new TemplateError("Unclosed tag at byte $j");
            $right = '';
            if ($s[$e] === '-' || $s[$e] === '+') { $right = $s[$e]; $inner = substr($s, $k, $e - $k); $e++; }
            else $inner = substr($s, $k, $e - $k);
            $raw[] = [$kind === '{' ? 'var' : 'stmt', trim($inner), $left, $right];
            $i = $e + 2;
        }
        // whitespace: '-' strips all whitespace on that side; lstrip_blocks the spaces before a block tag or comment on its own line (not with '+');
        // trim_blocks the first newline after one
        $m = count($raw);
        for ($t = 1; $t < $m; $t++) {   // lstrip_blocks first, on the source's text (the spaces between a line's start and the tag)
            [$type, , $left] = $raw[$t] + [2 => ''];
            if ($type === 'text' || $type === 'var' || $left !== '' || $raw[$t - 1][0] !== 'text') continue;
            $p = $raw[$t - 1][1];
            $nl = strrpos($p, "\n");
            $tail = $nl === false ? $p : substr($p, $nl + 1);
            if (strspn($tail, " \t") === strlen($tail) && ($nl !== false || $t - 1 === 0)) $raw[$t - 1][1] = substr($p, 0, $nl === false ? 0 : $nl + 1);
        }
        for ($t = 0; $t < $m; $t++) {
            if ($raw[$t][0] === 'text') continue;
            [$type, , $left, $right] = $raw[$t];
            if ($left === '-' && $t > 0 && $raw[$t - 1][0] === 'text') $raw[$t - 1][1] = rtrim($raw[$t - 1][1], " \t\n\r\x0B\f");
            if ($t + 1 < $m && $raw[$t + 1][0] === 'text') {
                $q = &$raw[$t + 1][1];
                if ($right === '-') $q = ltrim($q, " \t\n\r\x0B\f");
                elseif ($type !== 'var' && $right !== '+') {
                    if (str_starts_with($q, "\r\n")) $q = substr($q, 2); elseif (str_starts_with($q, "\n")) $q = substr($q, 1);
                }
                unset($q);
            }
        }
        foreach ($raw as $r) if ($r[0] !== 'comment' && !($r[0] === 'text' && $r[1] === '')) $this->toks[] = [$r[0], $r[1]];
    }

    /** nodes until a statement whose keyword is in $ends (left unconsumed) */
    private function block(array $ends): array
    {
        $out = [];
        while ($this->at < count($this->toks)) {
            [$type, $v] = $this->toks[$this->at];
            if ($type === 'text') { $out[] = ['text', $v]; $this->at++; continue; }
            if ($type === 'var') { $out[] = ['print', (new JinjaExpr($v))->whole()]; $this->at++; continue; }
            $kw = preg_match('/^([a-z_]+)/', $v, $m) ? $m[1] : '';
            if (in_array($kw, $ends, true)) return $out;
            $this->at++;
            $rest = trim(substr($v, strlen($kw)));
            switch ($kw) {
                case 'if':
                    $branches = [[(new JinjaExpr($rest))->whole(), $this->block(['elif', 'else', 'endif'])]];
                    $else = [];
                    while (true) {
                        [, $sv] = $this->toks[$this->at] ?? throw new TemplateError('{% if %} without {% endif %}');
                        $this->at++;
                        if (str_starts_with($sv, 'elif')) { $branches[] = [(new JinjaExpr(trim(substr($sv, 4))))->whole(), $this->block(['elif', 'else', 'endif'])]; continue; }
                        if (str_starts_with($sv, 'else')) { $else = $this->block(['endif']); $this->at++; }
                        break;
                    }
                    $out[] = ['if', $branches, $else];
                    break;
                case 'for':
                    if (!preg_match('/^(.+?)\s+in\s+(.+)$/s', $rest, $m)) throw new TemplateError("Bad {% for $rest %}");
                    $targets = array_map('trim', explode(',', trim($m[1], '() ')));
                    $e = new JinjaExpr($m[2]);
                    $iter = $e->expr(false);
                    $cond = $e->accept('name', 'if') ? $e->expr() : null;
                    $e->end();
                    $body = $this->block(['else', 'endfor']);
                    $else = [];
                    if (str_starts_with($this->toks[$this->at][1] ?? '', 'else')) { $this->at++; $else = $this->block(['endfor']); }
                    $this->at++;
                    $out[] = ['for', $targets, $iter, $cond, $body, $else];
                    break;
                case 'set':
                    if (preg_match('/^([A-Za-z_][\w.]*(?:\s*,\s*[A-Za-z_]\w*)*)\s*=(?!=)(.*)$/s', $rest, $m)) {
                        $out[] = ['set', array_map('trim', explode(',', $m[1])), (new JinjaExpr($m[2]))->whole()];
                    } else {   // a block set
                        $name = trim($rest);
                        $body = $this->block(['endset']);
                        $this->at++;
                        $out[] = ['setblock', $name, $body];
                    }
                    break;
                case 'macro':
                    if (!preg_match('/^(\w+)\s*\((.*)\)\s*$/s', $rest, $m)) throw new TemplateError("Bad {% macro $rest %}");
                    $params = [];
                    if (trim($m[2]) !== '') {
                        $e = new JinjaExpr($m[2]);
                        do {
                            $p = $e->need('name')[1];
                            $params[] = [$p, $e->accept('op', '=') ? $e->expr() : null];
                        } while ($e->accept('op', ','));
                        $e->end();
                    }
                    $body = $this->block(['endmacro']);
                    $this->at++;
                    $out[] = ['macro', $m[1], $params, $body];
                    break;
                case 'generation':   // (transformers' assistant mask marker: its content as it is)
                    $out[] = ['group', $this->block(['endgeneration'])];
                    $this->at++;
                    break;
                case 'break': case 'continue':
                    $out[] = [$kw];
                    break;
                case 'do':
                    $out[] = ['do', (new JinjaExpr($rest))->whole()];
                    break;
                default:
                    throw new TemplateError("Unsupported tag {% $v %}");
            }
        }
        if ($ends) throw new TemplateError('Missing {% ' . $ends[count($ends) - 1] . ' %}');
        return $out;
    }
}
