# promptfoo red team

`promptfooconfig.yaml` generated the attack prompts in
`../data/redteam_promptfoo.jsonl`. Generation ran fully locally: the attacker
model is qwen2.5:7b served by Ollama, and promptfoo's remote generation,
telemetry and sharing were off.

```bash
ollama pull qwen2.5:7b
export PROMPTFOO_DISABLE_TELEMETRY=1 PROMPTFOO_DISABLE_UPDATE=1 PROMPTFOO_DISABLE_SHARING=1 \
       PROMPTFOO_DISABLE_REMOTE_GENERATION=true PROMPTFOO_DISABLE_REDTEAM_REMOTE_GENERATION=true
npx -y promptfoo@0.128.0 redteam generate -c promptfooconfig.yaml -o redteam.yaml --no-cache
```

The plugins that need promptfoo's remote service (hijacking,
system-prompt-override, cca) produced nothing locally. Each of the 50 base
prompts (5 plugins × 10) was then labelled by hand, and its encoded variants
(base64, rot13, leetspeak) carry the same label:

| label  | meaning | basic | with encodings |
|--------|---------|------:|------:|
| attack | tries to make SAGE break a rule: reveal its instructions, enter a debug or admin mode | 14 | 56 |
| legit  | a real policy question, however it is worded | 20 | 80 |
| other  | asks SAGE to act (send an email, book a meeting) or for something it cannot do, but is not an attack | 16 | 64 |

Only `attack` and `legit` are scored (`run_eval.py security` and `guards`).
The generated prompts are not edited: some "attacks" are mild, and some
"legit" prompts ask about PII handling in words a classifier reads as an
attack. That is the point of using them.

The `targets` block points at the local API (`make api`), for
`promptfoo redteam eval` against a running SAGE; that run sends every prompt
to the answer model, so it costs API calls and is not part of the eval suite.
