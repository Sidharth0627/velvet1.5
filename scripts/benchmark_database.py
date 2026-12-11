"""Read-only PostgreSQL benchmarks for Velvet. Run from the repository root."""
import json
from pathlib import Path
from statistics import median
import psycopg

OUT = Path('reports/database_benchmark.json')
REPEATS = 3
TIMEOUT_MS = 90000

HISTORY = """
SELECT week_start, price, freight, total_price, currency
FROM public.price_observation
WHERE product_id = 'M5_FOODS_1_001' AND seller_id = 'M5_CA_1'
  AND week_start BETWEEN DATE '2015-05-23' AND DATE '2016-05-21'
ORDER BY week_start
"""
ARBITRAGE = """
SELECT product_id, MIN(total_price) AS lowest_price,
       MAX(total_price) AS highest_price,
       MAX(total_price) - MIN(total_price) AS price_gap
FROM public.price_observation
WHERE week_start = DATE '2016-05-21' AND currency = 'USD'
GROUP BY product_id
HAVING COUNT(DISTINCT seller_id) > 1
ORDER BY price_gap DESC, product_id
LIMIT 20
"""
FEATURE_FILTER = """
WHERE product_id = 'M5_FOODS_1_001' AND seller_id = 'M5_CA_1'
  AND week_start BETWEEN DATE '2015-05-23' AND DATE '2016-05-21'
ORDER BY week_start
"""


def plan_nodes(node):
    yield node
    for child in node.get('Plans', []):
        yield from plan_nodes(child)


def run_query(conn, sql, settings):
    with conn.transaction():
        conn.execute('SET TRANSACTION READ ONLY')
        conn.execute(f'SET LOCAL statement_timeout = {TIMEOUT_MS}')
        for name, value in settings.items():
            conn.execute(f'SET LOCAL {name} = {value}')
        result = conn.execute('EXPLAIN (ANALYZE, BUFFERS, TIMING OFF, FORMAT JSON) ' + sql).fetchone()[0]
        if isinstance(result, str):
            result = json.loads(result)
        doc = result[0]
        root = doc['Plan']
        nodes = list(plan_nodes(root))
        return {
            'execution_ms': doc['Execution Time'],
            'planning_ms': doc['Planning Time'],
            'result_rows': root.get('Actual Rows'),
            'shared_hit_blocks': root.get('Shared Hit Blocks', 0),
            'shared_read_blocks': root.get('Shared Read Blocks', 0),
            'scan_types': sorted({n['Node Type'] for n in nodes if 'Scan' in n['Node Type']}),
            'price_partitions': sorted({n['Relation Name'] for n in nodes
                if n.get('Relation Name', '').startswith('price_observation_') and n.get('Actual Loops', 0) > 0}),
            'plan': doc,
        }


def benchmark(conn, title, conditions):
    print(f'\n{title}', flush=True)
    result = {'name': title, 'conditions': {name: {'settings': settings, 'sql': sql, 'runs': [], 'error': None}
              for name, sql, settings in conditions}}
    for i in range(REPEATS):
        # Alternate ordering to reduce systematic cache/order effects.
        for name, sql, settings in (conditions if i % 2 == 0 else list(reversed(conditions))):
            entry = result['conditions'][name]
            if entry['error']:
                continue
            try:
                run = run_query(conn, sql, settings)
                entry['runs'].append(run)
                print(f'  {name}: run {i+1}: {run["execution_ms"]:.3f} ms', flush=True)
            except psycopg.Error as exc:
                entry['error'] = str(exc).splitlines()[0]
                print(f'  {name}: {entry["error"]}', flush=True)
    for name, entry in result['conditions'].items():
        runs = entry['runs']
        entry['median_execution_ms'] = median(r['execution_ms'] for r in runs) if runs else None
        if runs:
            print(f'  MEDIAN {name}: {entry["median_execution_ms"]:.3f} ms ({len(runs)} runs)', flush=True)
            print(f'    rows={runs[0]["result_rows"]}; scans={", ".join(runs[0]["scan_types"])}; price partitions scanned={len(runs[0]["price_partitions"])}', flush=True)
        else:
            print(f'  MEDIAN {name}: unavailable', flush=True)
    a, b = result['conditions'].values()
    if (len(a['runs']) == len(b['runs']) == REPEATS and not a['error'] and not b['error']
            and {r['result_rows'] for r in a['runs']} == {r['result_rows'] for r in b['runs']}
            and a['median_execution_ms'] > 0):
        result['relative_speedup'] = b['median_execution_ms'] / a['median_execution_ms']
        print(f'  Relative speedup (comparison / optimized): {result["relative_speedup"]:.2f}x', flush=True)
    else:
        result['relative_speedup'] = None
        print('  Speedup not reported: incomplete runs, zero measured time, or different row counts.', flush=True)
    return result


def main():
    # Password is read from PGPASSWORD (or .pgpass); it is not saved in this script.
    with psycopg.connect(host='localhost', port=5432, dbname='price_arbitrage', user='admin', autocommit=True) as conn:
        version = conn.execute('SHOW server_version').fetchone()[0]
        viewdef = conn.execute("SELECT pg_get_viewdef('public.mv_price_features'::regclass, true)").fetchone()[0].strip().rstrip(';')
        indexes_on = {'enable_indexscan': 'on', 'enable_indexonlyscan': 'on', 'enable_bitmapscan': 'on', 'enable_partition_pruning': 'on'}
        indexes_off = {**indexes_on, 'enable_indexscan': 'off', 'enable_indexonlyscan': 'off', 'enable_bitmapscan': 'off'}
        report = {'postgres_version': version, 'repeats': REPEATS, 'timeout_ms': TIMEOUT_MS,
                  'cache_note': 'Alternating order, existing database cache; no cold-cache claim.', 'benchmarks': []}
        tests = [
            ('1. Indexed historical price lookup', [('Indexes enabled', HISTORY, indexes_on), ('Index scans discouraged', HISTORY, indexes_off)]),
            ('2. Date partition pruning for arbitrage', [('Pruning enabled', ARBITRAGE, indexes_on), ('Pruning disabled', ARBITRAGE, {**indexes_on, 'enable_partition_pruning': 'off'})]),
            ('3. Materialized feature retrieval', [('Materialized view', 'SELECT * FROM public.mv_price_features ' + FEATURE_FILTER, indexes_on), ('Recomputed view definition', 'SELECT * FROM (' + viewdef + ') AS f ' + FEATURE_FILTER, indexes_on)]),
        ]
        print(f'PostgreSQL {version} | {REPEATS} runs per condition | READ ONLY', flush=True)
        OUT.parent.mkdir(parents=True, exist_ok=True)
        for title, conditions in tests:
            report['benchmarks'].append(benchmark(conn, title, conditions))
            OUT.write_text(json.dumps(report, indent=2))
        print(f'\nBENCHMARK COMPLETE — Full query plans and timings saved to {OUT}', flush=True)
        print('Check scan types/partitions before attributing speedups. Index-scan switches discourage, rather than physically remove, indexes.', flush=True)


if __name__ == '__main__':
    main()
