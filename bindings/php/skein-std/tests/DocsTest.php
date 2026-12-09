<?php // SPDX-License-Identifier: MIT OR Apache-2.0
/*
 * The documentation runs: every ```php block of README-PHP.md and skein-std's README.md, and every program in skein-std/examples, each in a
 * process of its own in a scratch directory. A README block is a fragment: docs_fixtures() gives each its variables (a small model of
 * tests/data for a model path, a tensor for $input ...) and the replacements that make it run on this machine (the devices it has, scratch
 * paths); a block without one fails, so a new example gets one. Blocks and programs that need a large model run when it is in SKEIN_MODELS
 * (default ~/models), else they are skipped and say so.
 */

/** the arguments of this process's PHP (its -n, -d extension=...), for the children */
function docs_php(): array
{
    $cmd = is_readable('/proc/self/cmdline') ? explode("\0", rtrim((string)file_get_contents('/proc/self/cmdline'), "\0"))
        : preg_split('/\s+/', trim((string)shell_exec('ps -o args= -p ' . getmypid())));   // (no /proc: macOS; paths without spaces)
    $args = [];
    for ($i = 1; $i < count($cmd) && !str_ends_with($cmd[$i], '.php'); $i++) $args[] = $cmd[$i];
    return [PHP_BINARY, ...$args, '-d', 'memory_limit=-1'];   // (as README-PHP.md's Setup says for model work)
}

/** runs $file (with $argv) in $cwd: [exit code, stdout + stderr] */
function docs_run(string $file, array $argv, string $cwd, int $timeout = 900, ?array $env = null): array
{
    /* (the time limit kept here: macOS has no timeout(1)) */
    $p = proc_open([...docs_php(), $file, ...$argv], [1 => ['pipe', 'w'], 2 => ['redirect', 1]], $pipes, $cwd, $env);
    if (!is_resource($p)) throw new RuntimeException("cannot run $file");
    stream_set_blocking($pipes[1], false);
    $out = '';
    $end = microtime(true) + $timeout;
    while (true) {
        $r = [$pipes[1]]; $w = $x = null;
        if (stream_select($r, $w, $x, 1) > 0) { $chunk = fread($pipes[1], 65536); if ($chunk !== false) $out .= $chunk; }
        if (feof($pipes[1])) break;
        if (microtime(true) > $end) { proc_terminate($p, 9); $out .= "\n(killed after $timeout s)"; break; }
    }
    fclose($pipes[1]);
    $rc = proc_close($p);
    return [$rc, $out];
}

function docs_scratch(): string
{
    $d = sys_get_temp_dir() . '/skein-docs-' . getmypid() . '-' . bin2hex(random_bytes(4));
    mkdir($d, 0777, true);
    return $d;
}

function docs_rm(string $d): void
{
    if (!is_dir($d)) { @unlink($d); return; }
    foreach (new RecursiveIteratorIterator(new RecursiveDirectoryIterator($d, FilesystemIterator::SKIP_DOTS), RecursiveIteratorIterator::CHILD_FIRST) as $f) $f->isDir() ? rmdir($f->getPathname()) : unlink($f->getPathname());
    rmdir($d);
}

function docs_models(): string { return rtrim(getenv('SKEIN_MODELS') ?: getenv('HOME') . '/models', '/'); }

/** the ```php blocks of a markdown file: [first line => code] */
function docs_blocks(string $md): array
{
    preg_match_all('/^```php\n(.*?)^```/sm', file_get_contents($md), $m);
    $out = [];
    foreach ($m[1] as $code) $out[strtok($code, "\n")] = $code;
    return $out;
}

/** per README block (by its first line): [prelude, replacements, a model it needs (a path) or null] */
function docs_fixtures(): array
{
    $data = dirname(__DIR__) . '/tests/data';
    $tiny = var_export("$data/llama-tiny", true);
    $qwen = var_export("$data/qwen3_5-tiny", true);
    $graph = '$graph = $g = new Skein\Graph(["y" => new Skein\MatMul(new Skein\Input("x", Buffers\DType::Float32, [2, 3]), Buffers\Tensor::fromArray([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], Buffers\DType::Float32))]);'
        . ' $input = $in = ["x" => Buffers\Tensor::fromArray([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], Buffers\DType::Float32)];';
    $models = docs_models();
    return [
        'use Buffers\{Tensor, DType};' => ['$input = Buffers\Tensor::fromArray([[1, 2, 3], [4, 5, 6]], Buffers\DType::Float32); $existing = (new Buffers\Buffer(16))->view(Buffers\DType::Float32, [2, 2]);', [], null],
        "\$p = new Skein\\Project('ggml:ggml-cuda:0', prefer: 'speed', maxBatch: 8);     // the settings of everything it runs" => [$graph . " \$dir = $tiny;", [], null],
        "\$p = new Skein\\Project(prefer: 'accuracy');              // 'highest' products, no fused kernels, deterministic" => [$graph, [], null],
        "\$p = new Skein\\Project('ggml:ggml-cuda:0, ggml:ggml-cpu:0', deterministic: true);" => [$graph, [], null],
        "\$x = new Skein\\Input('x', DType::Float32, [4, 8]);" => ['', ['$x = new' => "use Buffers\\DType;\n\$x = new"], null],
        'use Skein\Relu;' => ['$data = Buffers\Tensor::fromArray(array_map(fn($i) => array_map(fn($j) => sin($i + $j), range(0, 7)), range(0, 31)), Buffers\DType::Float32);'
            . ' $target = Buffers\Tensor::fromArray(array_map(fn($i) => array_map(fn($j) => cos($i * $j), range(0, 3)), range(0, 31)), Buffers\DType::Float32);', [], null],
        'use Skein\{CrossEntropy, Expression, Input, Relu, Reshape};' => ['$batch = ["images" => Buffers\Tensor::fromArray(array_map(fn($i) => [array_map(fn($r) => array_map(fn($c) => sin($i * 0.3 + $r + $c * ($i % 2)), range(0, 7)), range(0, 7))], range(0, 63)), Buffers\DType::Float32),'
            . ' "labels" => Buffers\Tensor::fromArray(array_map(fn($i) => $i % 2, range(0, 63)), Buffers\DType::Int64)];',
            ['use Skein\{CrossEntropy' => "use Buffers\\DType;\nuse Skein\\train\\{AdamW, Trainer};\nuse Skein\\{CrossEntropy"], null],
        'use Skein\{Input, Parameter, Relu};' => ['', ['use Skein\{Input, Parameter, Relu};' => "use Buffers\\DType;\nuse Skein\\train\\{AdamW, Trainer};\nuse Skein\\{Input, Parameter, Relu};"], null],
        'use Skein\train\{AdamW, Schedule, Trainer};' => ['$texts = [[1, 5, 9, 12, 7, 3, 2], [4, 4, 8, 1, 6, 2, 9]];', ["'path/to/model'" => $tiny], null],
        'use Skein\{Nonzero, Unique, MaskedSelect, MaskedScatter, Input, Graph, Greater};' => ['', [], null],   /* (widen round 15: self-contained) */
        'use Skein\{WhileLoop, Cond, Less, Sum, Cast, Sqrt};' => ['', ['use Skein\{WhileLoop' => "use Buffers\\DType;\nuse Skein\\{WhileLoop"], null],
        '$w = new Skein\safetensors\Weights($dir);' => ["\$dir = $tiny; \$tokens = Buffers\\Tensor::fromArray([1, 5, 9, 12, 7, 3, 2, 8], Buffers\\DType::Int64);", ['$w = new' => "use Buffers\\DType;\n\$w = new"], null],
        "\$vk = new Skein\\Project('ggml:ggml-vulkan:0');                    // one device: every recipe pinned to it" => [$graph, [], null],
        "\$p = new Skein\\Project(['ggml:ggml-cuda:0' => ['budget' => '20G', 'reserve' => '2G']], leaseTimeout: 30.0, spill: '/var/tmp/skein');" => [$graph,
            ["'/models/qwen3-0.6b'" => $tiny, "'/models/qwen2.5-0.5b'" => $qwen, "'/var/tmp/skein'" => '__DIR__'], null],
        "require 'vendor/autoload.php';                                       // skein-std (composer)" => ['', ["require 'vendor/autoload.php';" => '', "'/models/Llama-3.2-1B-Instruct-Q4_K_M.gguf'" => var_export("$models/gguf/Llama-3.2-1B-Instruct-Q4_K_M.gguf", true)],
            "$models/gguf/Llama-3.2-1B-Instruct-Q4_K_M.gguf"],
        "\$p   = new Skein\\Project('ggml:ggml-cuda:0');                     // where its graphs run (null: the default project)" => ['', ["'/models/bk-sdm-tiny'" => var_export("$models/bk-sdm-tiny", true), 'steps: 25' => 'steps: 2, height: 128, width: 128'], "$models/bk-sdm-tiny"],
        "\$w = Skein\\load('/models/Qwen3-8B-AWQ');            // a directory, a .safetensors file or model.safetensors.index.json; .npy; .npz" => [
            "\$path = $tiny; \$t = Buffers\\Tensor::fromArray([1.0, 2.0], Buffers\\DType::Float32); \$expr = new Skein\\Exp(\$t); \$weights = ['w' => \$t]; \$hfConfig = json_decode(file_get_contents($tiny . '/config.json'), true); "
            . "\$graph = new Skein\\Graph(['y' => new Skein\\Parameter(\$t, 'w') * 2.0]);",
            ["'/models/Qwen3-8B-AWQ'" => $tiny, "'/out/model'" => "__DIR__ . '/out/model'"], null],
        "\$model = Skein\\models\\load('/models/Qwen3.5-0.8B', Buffers\\DType::Float32);     // config.json + safetensors (sharded or not), text only" => ['$prompt = "The capital of Norway is";',
            ["'/models/Qwen3.5-0.8B'" => var_export(getenv('QWEN35_DIR') ?: "$models/qwen35-0.8b-bf16", true), '100,' => '8,'], getenv('QWEN35_DIR') ?: "$models/qwen35-0.8b-bf16"],
    ];
}

/** the devices a README names, as this machine has them: [README's => this machine's] (ggml-cuda:0 the first ggml device, ggml-vulkan:0 another) */
function docs_devices(): array
{
    $g = Skein\backends()['ggml'] ?? [];
    usort($g, fn($a, $b) => str_contains($a, 'cpu') <=> str_contains($b, 'cpu'));   // (GPUs first)
    $r = ['ggml-cuda:0' => $g[0] ?? null, 'ggml-vulkan:0' => $g[1] ?? $g[0] ?? null];
    if (!isset(Skein\backends()['pjrt'])) $r["backend: 'pjrt', options: ['device' => 'pjrt-cuda:0']"] = "backend: 'reference'";
    return $r;
}

t('docs: every ```php example of README-PHP.md and skein-std\'s README.md runs (each with its fixture: the variables a fragment uses, small models for model paths)', function () {
    $fx = docs_fixtures();
    $dev = docs_devices();
    $autoload = var_export(dirname(__DIR__) . '/vendor/autoload.php', true);
    $ran = $skipped = [];
    foreach ([dirname(__DIR__, 4) . '/README-PHP.md', dirname(__DIR__) . '/README.md'] as $md) foreach (docs_blocks($md) as $first => $code) {
        if (!isset($fx[$first])) throw new RuntimeException(basename($md) . ": an example without a fixture in DocsTest.php (its first line: $first)");
        [$pre, $rep, $needs] = $fx[$first];
        if ($needs !== null && !file_exists($needs)) { $skipped[] = basename($md) . ": $first (no $needs)"; continue; }
        if (str_contains($code, 'ggml') && $dev['ggml-cuda:0'] === null) { $skipped[] = basename($md) . ": $first (no ggml devices)"; continue; }
        foreach ($rep as $from => $to) {
            if (!str_contains($code, $from)) throw new RuntimeException(basename($md) . ": the fixture of \"$first\" replaces \"$from\", which the example no longer has");
            $code = str_replace($from, $to, $code);
        }
        foreach ($dev as $from => $to) if ($to !== null) $code = str_replace($from, $to, $code);
        /* (a block's own use statements first: PHP wants them before the code that uses the names) */
        preg_match('/\A((?:\s*use [^;]+;\s*\n)*)(.*)\z/s', $code, $m);
        $dir = docs_scratch();
        file_put_contents("$dir/example.php", "<?php\n{$m[1]}\nrequire $autoload;\n$pre\n{$m[2]}\n");
        [$rc, $out] = docs_run("$dir/example.php", [], $dir);
        /* (the placement's warning that small products run on the CPU although GPUs are listed is the library's choice, not the example's: allowed) */
        $out = preg_replace('/\n?Warning: Skein\\\\Project::compute(Into)?\(\): The placement runs \d+ matrix multiplications with 0 MB of weights on the CPU although GPUs are listed[^\n]*\n/', "\n", $out);
        if ($rc !== 0 || preg_match('/(Fatal error|Warning|Deprecated|Notice):/', $out)) {
            $src = file_get_contents("$dir/example.php");
            docs_rm($dir);
            throw new RuntimeException(basename($md) . ": the example \"$first\" failed (exit $rc):\n$out\n--- the program:\n$src");
        }
        docs_rm($dir);
        $ran[] = $first;
    }
    check(count($ran) + count($skipped) === count($fx), 'every fixture has its example: ' . (count($ran) + count($skipped)) . ' examples, ' . count($fx) . ' fixtures');
    echo '     (', count($ran), ' ran', $skipped ? '; skipped: ' . implode('; ', $skipped) : '', ")\n";
});

t('docs: the programs of skein-std/examples run (the training ones as they are; generate.php and finetune_lora.php on a model of SKEIN_MODELS, with a small dataset, stopped and resumed)', function () {
    $ex = dirname(__DIR__) . '/examples';
    $models = docs_models();
    $want = ['train_tiny.php' => 'resumed at step', 'train_classifier.php' => 'accuracy:', 'train_explained.php' => 'saved', 'train_cnn.php' => 'accuracy:', 'train_cnn_explained.php' => 'accuracy:'];
    $all = array_map('basename', glob("$ex/*.php"));
    $skipped = [];
    foreach ($all as $f) {
        if (in_array($f, ['generate.php', 'finetune_lora.php'], true)) continue;
        if (!isset($want[$f])) throw new RuntimeException("examples/$f: a program DocsTest.php does not run (add what its output shows)");
        $dir = docs_scratch();
        [$rc, $out] = docs_run("$ex/$f", [], $dir);
        docs_rm($dir);
        check($rc === 0 && str_contains($out, $want[$f]) && !preg_match('/(Fatal error|Deprecated|Notice):/', $out), "examples/$f (exit $rc):\n$out");
    }
    $smol = "$models/smollm2-135m";
    if (is_dir($smol)) {
        [$rc, $out] = docs_run("$ex/generate.php", [$smol, 'The capital of Norway is', '--tokens=8'], sys_get_temp_dir());
        check($rc === 0 && str_contains($out, 'tokens/s'), "examples/generate.php (exit $rc):\n$out");
    } else $skipped[] = "generate.php (no $smol)";
    $llama = "$models/llama-3.2-1b";
    /* (the pjrt plugin beside the ggml one, when XLA's plugin is known: SKEIN_PJRT_PLUGIN) */
    $pjrt = dirname((string)getenv('SKEIN_PLUGIN_PATH'), 2) . '/pjrt/libskein-backend-pjrt.so';
    $env = getenv();
    if (!isset(Skein\backends()['pjrt']) && is_file($pjrt) && is_file($xla = (string)getenv('SKEIN_PJRT_PLUGIN'))) {
        $env['SKEIN_PLUGIN_PATH'] .= ":$pjrt";
        /* (the CUDA libraries of XLA's own venv, as tools/cuda-env.sh puts them, not those of another torch on the path) */
        $site = substr($xla, 0, (int)strpos($xla, '/jax_plugins/'));
        $env['LD_LIBRARY_PATH'] = implode(':', array_map(fn($d) => "$site/nvidia/$d/lib", ['curand', 'cuda_runtime', 'cublas', 'cufft', 'cudnn']));
    }
    if (is_dir($llama) && (isset(Skein\backends()['pjrt']) || $env !== getenv())) {
        $dir = docs_scratch();
        $rows = '';
        for ($i = 0; $i < 1000; $i++) $rows .= json_encode(['instruction' => "Count from $i to " . ($i + 30) . ', one number per word.', 'context' => $i % 3 ? '' : "Start at $i.",
            'response' => implode(' ', range($i, $i + 30)), 'category' => 'open_qa']) . "\n";
        file_put_contents("$dir/dolly.jsonl", $rows);
        [$rc1, $o1] = docs_run("$ex/finetune_lora.php", [$llama, "$dir/dolly.jsonl", "$dir/out", '4', '2'], $dir, env: $env);
        [$rc2, $o2] = docs_run("$ex/finetune_lora.php", [$llama, "$dir/dolly.jsonl", "$dir/out", '4'], $dir, env: $env);
        $gguf = is_file("$dir/out/model-q8_0.gguf") && filesize("$dir/out/model-q8_0.gguf") > 1e8;
        docs_rm($dir);
        check($rc1 === 0 && str_contains($o1, 'stopped at step 2') && preg_match('/validation targets/', $o1) && !str_contains($o1, 'NaN'), "examples/finetune_lora.php, steps 0 to 2 (exit $rc1):\n$o1");
        check($rc2 === 0 && str_contains($o2, 'resumed at step 2') && str_contains($o2, 'step 4: loss') && $gguf && !preg_match('/(Warning|Fatal error):/', $o2), "examples/finetune_lora.php, resumed to 4 and exported (exit $rc2):\n$o2");
    } else $skipped[] = "finetune_lora.php (no $llama, or no pjrt plugin: SKEIN_PJRT_PLUGIN)";
    echo '     (', count($all) - count($skipped), ' programs ran', $skipped ? '; skipped: ' . implode('; ', $skipped) : '', ")\n";
});

/* round 97: AGENTS.md's examples are whole programs: each runs as it is, its model paths pointed at this machine's models (a small one of
 * tests/data where any model of the family will do), its devices at this machine's; one whose model is missing is skipped and says so */
t('docs: every ```php program of AGENTS.md runs (model paths and devices of this machine)', function () {
    $models = docs_models();
    $data = dirname(__DIR__) . '/tests/data';
    $paths = [
        '/models/Qwen3.5-0.8B' => getenv('QWEN35_DIR') ?: "$models/qwen35-0.8b-bf16",
        '/models/bk-sdm-tiny' => "$models/bk-sdm-tiny",
        '/images/circle.png' => "$data/vision/circle.png",   // (widen round 1: the vision example)
        '/models/SmolLM2-135M' => "$data/llama-tiny",
    ];
    $dev = docs_devices();
    $autoload = var_export(dirname(__DIR__) . '/vendor/autoload.php', true);
    preg_match_all('/^```php\n(.*?)^```/sm', file_get_contents(dirname(__DIR__, 4) . '/AGENTS.md'), $mm);   // (a list: every program's first line is <?php)
    $blocks = $mm[1];
    check(count($blocks) >= 9, 'AGENTS.md has its examples (' . count($blocks) . ')');
    $ran = $skipped = [];
    foreach ($blocks as $code) {
        $first = strtok($code, "\n");
        if (!str_starts_with($first, '<?php')) throw new RuntimeException("AGENTS.md: an example that is not a whole program (its first line: $first)");
        if (!str_contains($code, "require 'vendor/autoload.php';")) throw new RuntimeException("AGENTS.md: the example after \"$first\" does not require vendor/autoload.php");
        $code = str_replace("require 'vendor/autoload.php';", "require $autoload;", $code);
        $missing = null;
        foreach ($paths as $from => $to) if (str_contains($code, $from)) { if (!file_exists($to)) $missing = $to; $code = str_replace($from, $to, $code); }
        preg_match('/autoload\.php\';\n(?:use [^\n]*\n|\n)*([^\n]+)/', $code, $m);
        $what = substr($m[1] ?? $first, 0, 90);   // (the example's first line after its use statements)
        if ($missing !== null) { $skipped[] = "$what (no $missing)"; continue; }
        if (str_contains($code, 'ggml') && $dev['ggml-cuda:0'] === null) { $skipped[] = "$what (no ggml devices)"; continue; }
        foreach ($dev as $from => $to) if ($to !== null) $code = str_replace($from, $to, $code);
        $dir = docs_scratch();
        file_put_contents("$dir/example.php", $code);
        [$rc, $out] = docs_run("$dir/example.php", [], $dir);
        $out = preg_replace('/\n?Warning: Skein\\\\Project::compute(Into)?\(\): The placement runs \d+ matrix multiplications with 0 MB of weights on the CPU although GPUs are listed[^\n]*\n/', "\n", $out);
        docs_rm($dir);
        if ($rc !== 0 || preg_match('/(Fatal error|Warning|Deprecated|Notice):/', $out)) throw new RuntimeException("AGENTS.md: the example \"$what\" failed (exit $rc):\n$out\n--- the program:\n$code");
        $ran[] = $what;
    }
    echo '     (', count($ran), ' ran', $skipped ? '; skipped: ' . implode('; ', $skipped) : '', ")\n";
});

t('skein-std: every class, interface, enum and trait of src/ is in the file PSR-4 names for it (composer autoloads it by name: a class in another class\'s file exists only once that file is loaded; widen round 5: OutputParser read Python literals with Template.php\'s JinjaExpr, and swallowed the missing class until a Template had been made)', function () {
    $src = dirname(__DIR__) . '/src';
    $bad = [];
    foreach (new RecursiveIteratorIterator(new RecursiveDirectoryIterator($src, FilesystemIterator::SKIP_DOTS)) as $f) {
        if ($f->getExtension() !== 'php') continue;
        $want = basename($f->getFilename(), '.php');   /* (declarations at the start of a line: the files' style; tests run without ext-tokenizer) */
        preg_match_all('/^(?:(?:final|abstract|readonly)\s+)*(?:class|interface|enum|trait)\s+(\w+)/m', file_get_contents($f->getPathname()), $m);
        foreach ($m[1] as $name) if ($name !== $want) $bad[] = substr($f->getPathname(), strlen($src) + 1) . ': ' . $name;
    }
    sort($bad);
    check(!$bad, 'not in their own files: ' . implode(', ', $bad));
});
