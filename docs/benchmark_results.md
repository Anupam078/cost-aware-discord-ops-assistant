Models: simple = `openai/gpt-oss-20b`, strong = `openai/gpt-oss-120b`

| Prompt | Unrouted (always strong, no cache) | Routed (1st call) | Routed (repeat) |
|---|---|---|---|
| What is a REST API? | strong · 1085 ms · $0.000313 | simple · 693 ms · $0.000127 | cache · 4 ms · $0.000000 ⚡ |
| hi! what's the difference between a process and a thread? | strong · 877 ms · $0.000295 | simple · 652 ms · $0.000088 | cache · 3 ms · $0.000000 ⚡ |
| Compare Postgres and MongoDB for an analytics workload in 5 bullets | strong · 3632 ms · $0.000433 | strong · 1066 ms · $0.000333 | cache · 3 ms · $0.000000 ⚡ |
| remember that the deploy freeze starts Friday | strong · 715 ms · $0.000364 | strong · 935 ms · $0.000364 | strong · 755 ms · $0.000361 |

**Each prompt asked twice:** unrouted $0.002810 / 12618 ms total vs routed+cached $0.001274 / 4111 ms total → **55% cheaper**.
