<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Skein\chat\{OutputParser, Template, TemplateError};

/* (widen round 2) tests/data/chat: chat templates of Apache-2.0/MIT models and transformers' renderings of them (tests/tools/make_chat_cases.py) */
function chat_expected(): array
{
    static $e;
    return $e ??= json_decode(file_get_contents(__DIR__ . '/data/chat/expected.json'), true);
}

function chat_render(string $src, array $conv): array
{
    $t = new Template($src, ['bos_token' => '<s>', 'eos_token' => '</s>']);
    $t->now = new DateTimeImmutable('2026-12-05 12:00:00');
    try { return ['output' => $t->render($conv['messages'], $conv['tools'] ?? null, $conv['add_generation_prompt'] ?? true, $conv['kwargs'] ?? [])]; }
    catch (TemplateError $e) { return ['error' => $e->getMessage()]; }
}

t('chat: Template renders the chat templates of Qwen3.5, Qwen3, Qwen2.5, Qwen3-Coder, SmolLM2, Mistral v0.3, Granite, Phi-3.5, DeepSeek-R1/V3, OLMo 2 as transformers does (system, turns, tools, tool calls and results, reasoning, parts; errors where it raises)', function () {
    $convs = array_column(json_decode(file_get_contents(__DIR__ . '/data/chat/conversations.json'), true), null, 'id');
    $n = 0;
    foreach (chat_expected()['templates'] as $file => $cases) {
        $src = file_get_contents(__DIR__ . "/data/chat/$file");
        foreach ($cases as $id => $want) {
            $got = chat_render($src, $convs[$id]);
            if (isset($want['error'])) { check(isset($got['error']), "$file / $id: transformers raises ({$want['error']}), Skein rendered"); continue; }
            check(isset($got['output']), "$file / $id: " . ($got['error'] ?? ''));
            if ($got['output'] !== $want['output']) {
                $i = 0; while ($i < min(strlen($got['output']), strlen($want['output'])) && $got['output'][$i] === $want['output'][$i]) $i++;
                throw new RuntimeException("$file / $id: differs at byte $i: " . json_encode(substr($got['output'], max(0, $i - 40), 80)) . ' instead of ' . json_encode(substr($want['output'], max(0, $i - 40), 80)));
            }
            $n++;
        }
    }
    check($n > 100, "$n renderings compared");
});

t('chat: the Jinja features of chat templates (whitespace control, trim/lstrip_blocks, loops, scoping, macros, filters, tests, methods, operators, str() and tojson) as jinja2', function () {
    foreach (chat_expected()['snippets'] as $s) {
        $got = chat_render($s['template'], ['messages' => [['role' => 'user', 'content' => 'Hi']], 'kwargs' => $s['vars']]);
        if (isset($s['error'])) { check(isset($got['error']), "{$s['name']}: jinja2 raises ({$s['error']}), Skein gave " . json_encode($got['output'] ?? null)); continue; }
        check(($got['output'] ?? null) === $s['output'], "{$s['name']}: " . json_encode($got['output'] ?? $got['error']) . ' instead of ' . json_encode($s['output']));
    }
});

t('chat: Template::fromModel() reads a GGUF\'s tokenizer.chat_template (and its bos/eos tokens) and a model directory\'s template', function () {
    $d = sys_get_temp_dir() . '/chat-tpl-' . getmypid();
    @mkdir($d);
    file_put_contents("$d/tokenizer_config.json", json_encode(['bos_token' => ['content' => '<B>'], 'eos_token' => '<E>', 'chat_template' => [['name' => 'default', 'template' => '{{ bos_token }}{% for m in messages %}{{ m.content }}{% endfor %}{{ eos_token }}'], ['name' => 'tool_use', 'template' => 'T']]]));
    try {
        check(Template::fromModel($d)->render([['role' => 'user', 'content' => 'x']]) === '<B>x<E>', 'tokenizer_config.json, the default of a list');
        check(Template::fromModel($d, 'tool_use')->render([]) === 'T', 'a named template');
        file_put_contents("$d/chat_template.jinja", '{{ messages | length }}');
        check(Template::fromModel($d)->render([['role' => 'user', 'content' => 'x']]) === '1', 'chat_template.jinja first');
    } finally { array_map('unlink', glob("$d/*")); rmdir($d); }
    $gguf = getenv('HOME') . '/models/qwen35-0.8b-gguf/Qwen3.5-0.8B-F16.gguf';
    if (!is_file($gguf)) { echo "     (GGUF part skipped: no $gguf)\n"; return; }
    $t = Template::fromModel($gguf);
    check(str_ends_with($t->render([['role' => 'user', 'content' => 'Hi']], null, true, ['enable_thinking' => false]), "<|im_start|>assistant\n<think>\n\n</think>\n\n"), 'the GGUF\'s template');
});

/* the parser against each template's own rendering of an assistant turn (what the model was trained to emit), streamed 1 and 7 bytes at a time */
t('chat: OutputParser gives back the reasoning, text and tool calls of an assistant turn as each template writes it (Qwen3.5 XML, Qwen3 Hermes JSON, Qwen3-Coder, Mistral, DeepSeek), streamed in pieces or at once', function () {
    $tools = [['type' => 'function', 'function' => ['name' => 'get_weather', 'parameters' => ['type' => 'object',
        'properties' => ['city' => ['type' => 'string'], 'days' => ['type' => 'integer'], 'detail' => ['type' => 'boolean'], 'units' => ['type' => 'object']]]]]];
    $calls = [['id' => 'call0abcd', 'type' => 'function', 'function' => ['name' => 'get_weather', 'arguments' => ['city' => 'Oslo, "N" <x>', 'days' => 3, 'detail' => true, 'units' => ['temp' => 'C']]]],
              ['id' => 'call1abcd', 'type' => 'function', 'function' => ['name' => 'get_weather', 'arguments' => ['city' => "Bergen\nline 2"]]]];
    $base = [['role' => 'user', 'content' => 'Weather?']];
    foreach (['qwen3_5' => ['tags', 'think'], 'qwen3' => ['tags', 'think'], 'qwen3-coder' => ['tags', 'none'], 'qwen2_5' => ['tags', 'none'], 'mistral-v0_3' => ['mistral', 'none'], 'deepseek-v3' => ['deepseek', 'none']] as $f => [$tf, $rf]) {
        $t = new Template(file_get_contents(__DIR__ . "/data/chat/$f.jinja"), ['bos_token' => '<s>', 'eos_token' => '</s>']);
        $probe = OutputParser::forTemplate($t);
        check([$probe->tools, $probe->reasoning] === [$tf, $rf], "$f: formats " . json_encode([$probe->tools, $probe->reasoning]));
        $msg = ['role' => 'assistant', 'content' => 'Let me check.', 'tool_calls' => $calls, 'reasoning_content' => 'Two calls.'];
        if ($f === 'deepseek-v3') $msg = ['content' => null, 'tool_calls' => array_map(fn($c) => ['function' => ['name' => 'get_weather', 'arguments' => json_encode($c['function']['arguments'])]] + $c, $calls)] + $msg;
        $vars = ['enable_thinking' => true];
        $prefix = $t->render($base, $tools, true, $vars);
        $full = $t->render([...$base, $msg], $tools, false, $vars);
        $i = 0; while ($i < min(strlen($full), strlen($prefix)) && $full[$i] === $prefix[$i]) $i++;
        $out = substr($full, $i);
        if ($f === 'mistral-v0_3') $out = substr($out, strpos($out, '[TOOL_CALLS]'));   // (Mistral writes the tools before the last user turn)
        foreach ([1, 7, 0] as $piece) {
            $p = OutputParser::forTemplate($t, $prefix, $tools);
            if ($piece === 0) $r = $p->parse($out);
            else {
                $r = ['content' => '', 'reasoning' => '', 'tool_calls' => []];
                foreach ([...array_merge(...array_map(fn($x) => $p->push($x), str_split($out, $piece))), ...$p->finish()] as $e) if ($e['type'] === 'tool_call') $r['tool_calls'][] = $e['call']; else $r[$e['type']] .= $e['text'];
            }
            $got = array_map(fn($c) => [$c['function']['name'], $c['function']['arguments']], $r['tool_calls']);
            check($got == array_map(fn($c) => [$c['function']['name'], json_decode(json_encode($c['function']['arguments']), true)], $calls), "$f ($piece): calls " . json_encode($got) . ' from ' . json_encode($out));
            if ($rf !== 'none') check(trim($r['reasoning']) === 'Two calls.', "$f ($piece): reasoning " . json_encode($r['reasoning']));
            if (str_contains($out, 'Let me check.')) check(str_contains($r['content'], 'Let me check.') && !str_contains($r['content'], 'tool_call'), "$f ($piece): content " . json_encode($r['content']));
        }
    }
});

t('chat: OutputParser formats from samples: Gemma 4 calls and thought channel, GLM-style <arg_key>, Llama 3 bare JSON and python_tag, Mistral [ARGS], Qwen XML values typed by the schema or as Python literals, a cut call kept as text, a reasoning start in the prompt', function () {
    $g = (new OutputParser('gemma4', 'gemma4'))->parse("<|channel>thought\nhmm<channel|>Sure.<|tool_call>call:get_weather{city:<|\"|>Oslo, N<|\"|>,days:3,flags:[true,null],opt:{a:<|\"|>x<|\"|>}}<tool_call|><|tool_call>call:noop{}<tool_call|>");
    check($g['reasoning'] === 'hmm' && $g['content'] === 'Sure.', 'gemma4 text ' . json_encode($g));
    check(array_map(fn($c) => [$c['function']['name'], $c['function']['arguments']], $g['tool_calls']) === [['get_weather', ['city' => 'Oslo, N', 'days' => 3, 'flags' => [true, null], 'opt' => ['a' => 'x']]], ['noop', []]], 'gemma4 calls ' . json_encode($g['tool_calls']));
    $glm = (new OutputParser('tags', 'think'))->parse('<think>r</think>A<tool_call>f<arg_key>x</arg_key><arg_value>1</arg_value><arg_key>s</arg_key><arg_value>t</arg_value></tool_call>');
    check($glm['tool_calls'][0]['function'] === ['name' => 'f', 'arguments' => ['x' => 1, 's' => 't']] && $glm['content'] === 'A' && $glm['reasoning'] === 'r', 'glm ' . json_encode($glm));
    $l = (new OutputParser('llama3', 'none'))->parse('{"name": "f", "parameters": {"a": 1}}<|eot_id|>');
    check($l['content'] === '' && $l['tool_calls'][0]['function'] === ['name' => 'f', 'arguments' => ['a' => 1]], 'llama3 bare ' . json_encode($l));
    $l = (new OutputParser('llama3', 'none'))->parse('{"a": 1} is JSON');
    check($l['tool_calls'] === [] && $l['content'] === '{"a": 1} is JSON', 'llama3: a JSON-looking answer stays text ' . json_encode($l));
    $l = (new OutputParser('llama3', 'none'))->parse('<|python_tag|>{"name": "f", "parameters": {}}<|eom_id|>');
    check($l['tool_calls'][0]['function']['name'] === 'f', 'python_tag ' . json_encode($l));
    $m = (new OutputParser('mistral', 'none'))->parse('[TOOL_CALLS]f[ARGS]{"a": 2}');
    check($m['tool_calls'][0]['function'] === ['name' => 'f', 'arguments' => ['a' => 2]], 'mistral [ARGS] ' . json_encode($m));
    $schema = [['type' => 'function', 'function' => ['name' => 'f', 'parameters' => ['properties' => ['s' => ['type' => 'string'], 'n' => ['type' => 'number'], 'o' => ['type' => 'object']]]]]];
    $q = (new OutputParser('tags', 'none', false, $schema))->parse("<tool_call>\n<function=f>\n<parameter=s>\n123\n</parameter>\n<parameter=n>\n2.5\n</parameter>\n<parameter=o>\n{'k': True, 'l': [1, None]}\n</parameter>\n<parameter=x>\n[1, 2]\n</parameter>\n</function>\n</tool_call>");
    check($q['tool_calls'][0]['function']['arguments'] === ['s' => '123', 'n' => 2.5, 'o' => ['k' => true, 'l' => [1, null]], 'x' => [1, 2]], 'qwen xml typed ' . json_encode($q));
    $cut = (new OutputParser('tags', 'none'))->parse("ok <tool_call>\n{\"name\": \"f\", \"argu");
    check($cut['tool_calls'] === [] && str_contains($cut['content'], '<tool_call>'), 'a cut call stays text ' . json_encode($cut));
    $t = new Template(file_get_contents(__DIR__ . '/data/chat/qwen3_5.jinja'));
    $prompt = $t->render([['role' => 'user', 'content' => 'Hi']], null, true, ['enable_thinking' => true]);
    $r = OutputParser::forTemplate($t, $prompt)->parse("thinking...\n</think>\n\nHello!");
    check($r['reasoning'] === 'thinking...' && $r['content'] === 'Hello!', 'reasoning open in the prompt ' . json_encode($r));
    $r = OutputParser::forTemplate($t, $t->render([['role' => 'user', 'content' => 'Hi']], null, true, ['enable_thinking' => false]))->parse('Hello!');
    check($r['reasoning'] === '' && $r['content'] === 'Hello!', 'reasoning closed in the prompt ' . json_encode($r));
});
