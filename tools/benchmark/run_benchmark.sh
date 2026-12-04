#!/bin/bash
# Usage: ./run_benchmark.sh <model-name>
# Tests model against benchmark.txt via Ollama HTTP API.

set -e
MODEL="$1"
SAFE_MODEL="${MODEL//[\/:]/_}"
OUT="benchmark_results/${SAFE_MODEL}.txt"
mkdir -p benchmark_results

{
  echo "════════════════════════════════════════════════════════════════"
  echo "Model:  $MODEL"
  echo "Date:   $(date)"
  echo "════════════════════════════════════════════════════════════════"
} > "$OUT"

docker exec -i ollama ollama ps >> "$OUT" 2>&1
echo "" >> "$OUT"

i=0
total=$(wc -l < benchmark.txt)
while IFS= read -r line; do
    i=$((i+1))
    [ -z "$line" ] && continue

    echo "[$i/$total] Q: $line"

    {
      echo "──────── Q$i ────────"
      echo "Q: $line"
    } >> "$OUT"

    START=$(date +%s)
    RESP=$(curl -s --max-time 120 http://localhost:11434/api/chat -d "$(python3 -c "
import json, sys
print(json.dumps({
    'model': '$MODEL',
    'messages': [{'role': 'user', 'content': sys.argv[1]}],
    'stream': False,
    'keep_alive': -1,
    'options': {'num_predict': 200, 'temperature': 0.3}
}))
" "$line")")
    END=$(date +%s)

    echo "$RESP" | python3 -c "
import json, sys
try:
    d = json.load(sys.stdin)
    if 'error' in d:
        print('ERROR:', d['error'])
    else:
        content = d.get('message', {}).get('content', '[EMPTY]')
        dur = d.get('total_duration', 0) / 1e9
        toks = d.get('eval_count', 0)
        print('A:', content)
        print()
        print(f'[dur: {dur:.1f}s, tokens: {toks}, tps: {toks/dur if dur else 0:.1f}]')
except Exception as e:
    print(f'[PARSE ERROR: {e}]')
" >> "$OUT" 2>&1

    echo "" >> "$OUT"
    echo "[elapsed: $((END-START))s]" >> "$OUT"
    echo "" >> "$OUT"
done < benchmark.txt

echo ""
echo "✅ Done. Results: $OUT"
