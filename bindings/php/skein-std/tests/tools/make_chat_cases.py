# (widen round 2) tests/data/chat/expected.json: transformers' rendering (render_jinja_template: jinja2 with trim_blocks, lstrip_blocks,
# loopcontrols, its tojson) of the chat templates in tests/data/chat on conversations.json, and of the feature snippets below: what
# Skein\chat\Template must give. The templates are those of Apache-2.0 / MIT models (Qwen3.5, Qwen3, Qwen2.5, Qwen3-Coder, SmolLM2,
# Mistral 7B v0.3, Granite, Phi-3.5, DeepSeek-R1, DeepSeek-V3, OLMo 2), read from their GGUF files. (Tuples print as lists in Skein: the
# snippets do not print tuples.)
# run: ~/vllm-env/bin/python tests/tools/make_chat_cases.py   (transformers 5.14, jinja2 3.1)
import os, json, datetime
import transformers.utils.chat_template_utils as ctu

class Fixed(datetime.datetime):
    @classmethod
    def now(cls, tz=None): return cls(2026, 12, 5, 12, 0, 0)
ctu.datetime = Fixed

d = os.path.join(os.path.dirname(__file__), '..', 'data', 'chat')
convs = json.load(open(os.path.join(d, 'conversations.json')))

def render(src, conv):
    kw = dict(conv.get('kwargs', {}), bos_token='<s>', eos_token='</s>')
    try:
        out, _ = ctu.render_jinja_template([conv['messages']], tools=conv.get('tools'), chat_template=src, add_generation_prompt=conv.get('add_generation_prompt', True), **kw)
        return {'output': out[0]}
    except Exception as e:
        return {'error': f'{type(e).__name__}: {e}'[:200]}

# feature snippets: (name, template, extra variables); rendered with messages = [{"role": "user", "content": "Hi"}]
S = [
    ('whitespace', "a\n  {% if true %}\n    b\n  {% endif %}\nc {{- ' d ' -}} e\n{%- if true %} f{% endif +%}\n  {%+ if true %}g{% endif %}\n{# c #}\nh", {}),
    ('lstrip-after-trim', "{% for x in [1, 2] %}\n  {% if x %}\n  {{ x }}\n  {% endif %}\n{% endfor %}end", {}),
    ('loop', "{% for x in xs if x != 3 %}{{ loop.index0 }}{{ loop.index }}{{ loop.revindex }}{{ loop.first }}{{ loop.last }}{{ loop.length }}{{ loop.previtem }}{{ loop.nextitem }}|{% else %}none{% endfor %}{% for x in [] %}a{% else %}empty{% endfor %}", {'xs': [1, 2, 3, 4]}),
    ('loop-control', "{% for x in range(10) %}{% if x == 2 %}{% continue %}{% endif %}{% if x > 5 %}{% break %}{% endif %}{{ x }}{% endfor %}", {}),
    ('scoping', "{% set a = 1 %}{% set ns = namespace(b=1) %}{% for x in [5] %}{% set a = x %}{% set ns.b = x %}{{ a }}{% endfor %}{{ a }}{{ ns.b }}{% if true %}{% set c = 7 %}{% endif %}{{ c }}", {}),
    ('macro', "{% macro first(x, y='d', z=none) %}[{{ x }}{{ y }}{{ z }}{{ later(x) }}]{% endmacro %}{{ first(1) }}{{ first(2, 'e') }}{{ first(3, z=4) }}{% macro later(v) %}<{{ v }}>{% endmacro %}", {}),
    ('macro-defined-later', "{% macro first(x) %}[{{ later(x) }}]{% endmacro %}{% macro later(v) %}<{{ v }}>{% endmacro %}{{ first(1) }}", {}),
    ('set-block', "{% set s %}A{{ 1 + 1 }}B{% endset %}{{ s | length }}{{ s }}{% set p, q = [1, 2] %}{{ q }}{{ p }}", {}),
    ('str', "{{ none }} {{ true }} {{ 1.0 }} {{ 0.1 + 0.2 }} {{ [1, 'a', none, true, 2.5] }} {{ {'k': 'v', 'n': [1]} }} {{ 'it\\'s' }} {{ [\"it's\"] }} {{ 1e-5 }} {{ 10 / 4 }} {{ 7 // 2 }} {{ -7 // 2 }} {{ 7 % 3 }} {{ 2 ** 10 }}", {}),
    ('tojson', "{{ x | tojson }}|{{ x | tojson(indent=2) }}|{{ 'é\"\\\\\\n<b>&' | tojson }}|{{ [] | tojson }}{{ {} | tojson }}|{{ 1.5 | tojson }}{{ 3 | tojson }}{{ none | tojson }}", {'x': {'a': [1, 2.0, {'b': None}], 'c': 'ü', 'd': True}}),
    ('filters', "{{ '  x  ' | trim }}|{{ 'abc' | upper }}{{ 'ABC' | lower }}|{{ [3, 1, 2] | sort | join(',') }}|{{ [1, 2] | first }}{{ [1, 2] | last }}|{{ 'a-b' | replace('-', '+') }}|{{ xs | map(attribute='n') | list }}|{{ xs | selectattr('n', 'equalto', 2) | list | length }}|{{ xs | rejectattr('n', 'equalto', 2) | map(attribute='n') | join }}|{{ undefined_v | default('dflt') }}{{ none | default('nd') }}{{ '' | default('e', true) }}|{% for k, v in {'b': 1, 'A': 2} | dictsort %}{{ k }}{{ v }}{% endfor %}|{% for k, v in {'x': 1} | items %}{{ k }}{{ v }}{% endfor %}|{{ [1, 1, 2] | unique | list }}|{{ [1, 2, 3] | reverse | list }}{{ 'abc' | reverse }}|{{ [1, 2, 3] | sum }}{{ [4, 2] | min }}{{ [4, 2] | max }}|{{ '3' | int + 1 }}{{ '2.5' | float }}|{{ 'a b  c' | wordcount }}|{{ 'x\\ny' | indent(2) }}|{{ [1, none, 0, 2] | select | list }}{{ [1, none] | reject('none') | list }}|{{ 'hello world' | title }}{{ 'hELLO' | capitalize }}|{{ 3.14159 | round(2) }}|{{ 'ab' | list }}|{{ '%s-%s' | format(1, 'x') }}|{{ 'x' | string ~ 1 }}|{{ 'abc' | length }}{{ [1, 2] | count }}", {'xs': [{'n': 1}, {'n': 2}, {'n': 3}]}),
    ('tests', "{{ x is defined }}{{ y is defined }}{{ y is undefined }}{{ none is none }}{{ 'a' is string }}{{ 1 is number }}{{ 1 is integer }}{{ 1.0 is float }}{{ true is boolean }}{{ true is true }}{{ false is false }}{{ {} is mapping }}{{ [] is mapping }}{{ [] is iterable }}{{ 'a' is iterable }}{{ [] is sequence }}{{ 3 is odd }}{{ 4 is even }}{{ 9 is divisibleby 3 }}{{ 1 is in [1] }}{{ 'a' is eq 'a' }}{{ x is not none }}", {'x': 1}),
    ('methods', "{{ 'a,b,,c'.split(',') }}{{ ' a  b '.split() }}{{ 'a b c'.split(' ', 1) }}|{{ 'xxhixx'.strip('x') }}{{ '  hi'.lstrip() }}{{ 'hi  '.rstrip() }}|{{ 'abc'.startswith('ab') }}{{ 'abc'.endswith(('x', 'c')) }}|{{ d.get('a') }}{{ d.get('z', 9) }}{{ d.get('z') }}|{{ d.keys() | list }}{{ d.values() | list }}|{% for k, v in d.items() %}{{ k }}={{ v }};{% endfor %}|{{ 'abcdef'[1:4] }}{{ 'abcdef'[::-1] }}{{ [1, 2, 3, 4][-2:] }}{{ [1, 2, 3, 4][::2] }}{{ 'héllo'[1] }}|{{ 'a{}b{}'.format(1, 2) }}{{ ', '.join(['x', 'y']) }}|{{ 'aXbX'.replace('X', '-', 1) }}{{ 'abc'.find('c') }}{{ 'a\\nb'.splitlines() }}", {'d': {'a': 1, 'b': 2}}),
    ('ops', "{{ 'a' in 'cat' }}{{ 'x' not in ['y'] }}{{ 'k' in {'k': 1} }}{{ 1 if false }}|{{ 'y' if true else 'n' }}|{{ 1 ~ 2 ~ 'x' }}{{ 'a' + 'b' }}{{ [1] + [2] }}{{ 'ab' * 2 }}|{{ not none and 1 or 2 }}{{ none or 'z' }}|{{ 1 < 2 < 3 }}{{ 'a' < 'b' }}{{ 1 == 1.0 }}{{ '1' == 1 }}{{ [1, 2] == [1, 2] }}|{{ -x }}{{ (1, 2) | length }}|{{ messages[0].role }}{{ messages[0]['content'] }}{{ messages[-1].missing is defined }}", {'x': 3}),
    ('undefined', "{{ u }}{% for i in u %}x{% endfor %}{{ u | length }}{{ 'a' in u }}{% if u %}t{% else %}f{% endif %}{{ u is none }}", {}),
    ('strftime', "{{ strftime_now('%d %b %Y') }} {{ strftime_now('%Y-%m-%d %H:%M') }} {{ strftime_now('%A %B') }}", {}),
    ('raise', "{% if true %}{{ raise_exception('boom') }}{% endif %}", {}),
    ('undefined-attribute', "{{ nothing.attr }}", {}),
]
out = {'templates': {}, 'snippets': []}
for f in sorted(os.listdir(d)):
    if not f.endswith('.jinja'): continue
    src = open(os.path.join(d, f)).read()
    out['templates'][f] = {c['id']: render(src, c) for c in convs}
for name, src, vars in S:
    out['snippets'].append({'name': name, 'template': src, 'vars': vars, **render(src, {'messages': [{'role': 'user', 'content': 'Hi'}], 'kwargs': vars})})
json.dump(out, open(os.path.join(d, 'expected.json'), 'w'), indent=1, ensure_ascii=False)
print(sum(len(v) for v in out['templates'].values()), 'template cases,', len(out['snippets']), 'snippets;', sum('error' in s for s in out['snippets']), 'snippet errors')
for s in out['snippets']: print(s['name'], repr(s.get('output', s.get('error')))[:300])
