<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\chat;

/**
 * A model's chat template (the Jinja template of tokenizer_config.json, chat_template.jinja or a GGUF's tokenizer.chat_template) rendered as
 * transformers' apply_chat_template() renders it: jinja2 with trim_blocks and lstrip_blocks, the loop controls (break, continue), its tojson
 * (json.dumps: ", " and ": " separators, non-ASCII kept), raise_exception() and strftime_now(). Values print as Python's str() prints them
 * (None, True, ['a', 1], {'k': 'v'}). An error of the template (raise_exception(), an undefined value's attribute, a type error) is a
 * TemplateError.
 *
 * The Jinja subset is what chat templates use: {{ }}, {% if/elif/else %}, {% for x[, y] in ... [if ...] %} with loop.* and else, {% set %}
 * (names, namespace attributes, tuples, blocks), {% macro %} (positional and keyword arguments, defaults), {% generation %} (ignored), comments,
 * whitespace control (- and +); expressions with Python's operators, literals (lists, dicts, tuples), slices, attribute and item access, the
 * methods of strings, lists and dicts that templates call, filters (trim, tojson, length, string, default, items, replace, join, upper, lower,
 * first, last, list, map, select, reject, selectattr, rejectattr, sort, dictsort, unique, reverse, sum, min, max, int, float, abs, round,
 * capitalize, title, indent, format, safe, wordcount, batch) and tests (defined, undefined, none, string, number, integer, float, boolean,
 * true, false, mapping, iterable, sequence, callable, odd, even, divisibleby, in, eq/ne/lt/gt..., startingwith). Not: template inheritance,
 * include, import, autoescaping.
 *
 * $vars: values every render sees (bos_token, eos_token: fromModel() sets them from the model's tokenizer); render()'s $vars add to them.
 */
final class Template
{
    private array $nodes;
    /** the time strftime_now() formats (null: now) */
    public ?\DateTimeImmutable $now = null;

    public function __construct(public readonly string $source, private array $vars = [])
    {
        $this->nodes = (new JinjaParser($source))->parse();
    }

    /**
     * The template of a model: a GGUF file (tokenizer.chat_template; $name: one of its named templates, tokenizer.chat_template.<name>), or a
     * model directory (chat_template.jinja, chat_template.json, or tokenizer_config.json's chat_template: a string, or a list of named ones,
     * 'default' unless $name says), with bos_token and eos_token from it.
     */
    public static function fromModel(string $path, ?string $name = null): self
    {
        if (is_file($path) && str_ends_with(strtolower($path), '.gguf')) {
            $md = (new \Skein\gguf\GgufFile($path))->metadata;
            $key = $name === null ? 'tokenizer.chat_template' : "tokenizer.chat_template.$name";
            $src = $md[$key] ?? throw new \RuntimeException("$path has no $key");
            $tok = $md['tokenizer.ggml.tokens'] ?? [];
            $vars = [];
            foreach (['bos' => 'tokenizer.ggml.bos_token_id', 'eos' => 'tokenizer.ggml.eos_token_id'] as $k => $id) if (isset($md[$id], $tok[$md[$id]])) $vars["{$k}_token"] = $tok[$md[$id]];
            return new self($src, $vars);
        }
        $cfg = is_file("$path/tokenizer_config.json") ? json_decode(file_get_contents("$path/tokenizer_config.json"), true) : [];
        $tokenStr = fn($t) => is_array($t) ? ($t['content'] ?? '') : (string)$t;
        $vars = [];
        foreach (['bos_token', 'eos_token', 'unk_token', 'pad_token'] as $k) if (isset($cfg[$k])) $vars[$k] = $tokenStr($cfg[$k]);
        if (is_file("$path/chat_template.jinja") && $name === null) return new self(file_get_contents("$path/chat_template.jinja"), $vars);
        $t = is_file("$path/chat_template.json") ? (json_decode(file_get_contents("$path/chat_template.json"), true)['chat_template'] ?? null) : ($cfg['chat_template'] ?? null);
        if (is_array($t)) {
            $byName = array_column($t, 'template', 'name');
            $t = $byName[$name ?? 'default'] ?? throw new \RuntimeException("$path: no chat template named '" . ($name ?? 'default') . "' (" . implode(', ', array_keys($byName)) . ')');
        }
        if (!is_string($t)) throw new \RuntimeException("$path: no chat template (chat_template.jinja, chat_template.json or tokenizer_config.json's chat_template)");
        return new self($t, $vars);
    }

    /**
     * The prompt of a conversation.
     * @param list<array> $messages ['role' => ..., 'content' => string or a list of parts, 'tool_calls' => ..., 'reasoning_content' => ...]
     * @param ?list<array> $tools JSON schemas of the tools (['type' => 'function', 'function' => ['name' => ..., 'parameters' => ...]])
     * @param array<string, mixed> $vars more variables (enable_thinking, documents, date_string ...)
     */
    public function render(array $messages, ?array $tools = null, bool $addGenerationPrompt = true, array $vars = []): string
    {
        $g = ['messages' => $messages, 'tools' => $tools, 'documents' => null, 'add_generation_prompt' => $addGenerationPrompt] + $vars + $this->vars;
        return (new JinjaRuntime($this->now))->render($this->nodes, array_map([JinjaRuntime::class, 'import'], $g));
    }
}
