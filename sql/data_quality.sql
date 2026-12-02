BEGIN;

TRUNCATE TABLE dq_results RESTART IDENTITY;

INSERT INTO dq_results (
    source, table_name, check_name,
    records_checked, failed_records, status
)
SELECT
    'ALL',
    'price_observation',
    'Duplicate price observations',
    (SELECT COUNT(*) FROM price_observation),
    COUNT(*),
    CASE WHEN COUNT(*) = 0 THEN 'PASS' ELSE 'FAIL' END
FROM (
    SELECT product_id, seller_id, week_start
    FROM price_observation
    GROUP BY product_id, seller_id, week_start
    HAVING COUNT(*) > 1
) duplicates;

INSERT INTO dq_results (
    source, table_name, check_name,
    records_checked, failed_records, status
)
SELECT
    'ALL',
    'price_observation',
    'Invalid prices or freight',
    COUNT(*),
    COUNT(*) FILTER (
        WHERE price <= 0 OR freight < 0
        OR price IS NULL OR freight IS NULL
    ),
    CASE
        WHEN COUNT(*) FILTER (
            WHERE price <= 0 OR freight < 0
            OR price IS NULL OR freight IS NULL
        ) = 0 THEN 'PASS'
        ELSE 'FAIL'
    END
FROM price_observation;

INSERT INTO dq_results (
    source, table_name, check_name,
    records_checked, failed_records, status
)
SELECT
    'ALL',
    'price_observation',
    'Orphan product IDs',
    COUNT(*),
    COUNT(*) FILTER (WHERE p.product_id IS NULL),
    CASE
        WHEN COUNT(*) FILTER (
            WHERE p.product_id IS NULL
        ) = 0 THEN 'PASS'
        ELSE 'FAIL'
    END
FROM price_observation po
LEFT JOIN product p
    ON po.product_id = p.product_id;

INSERT INTO dq_results (
    source, table_name, check_name,
    records_checked, failed_records, status
)
SELECT
    'ALL',
    'price_observation',
    'Orphan seller IDs',
    COUNT(*),
    COUNT(*) FILTER (WHERE s.seller_id IS NULL),
    CASE
        WHEN COUNT(*) FILTER (
            WHERE s.seller_id IS NULL
        ) = 0 THEN 'PASS'
        ELSE 'FAIL'
    END
FROM price_observation po
LEFT JOIN seller_or_store s
    ON po.seller_id = s.seller_id;

WITH price_gaps AS (
    SELECT
        product_id,
        seller_id,
        week_start,
        week_start - LAG(week_start) OVER (
            PARTITION BY product_id, seller_id
            ORDER BY week_start
        ) AS days_between
    FROM price_observation
    WHERE currency = 'USD'
)
INSERT INTO dq_results (
    source, table_name, check_name,
    records_checked, failed_records, status,
    details
)
SELECT
    'M5',
    'price_observation',
    'Price history gaps',
    COUNT(days_between),
    COUNT(*) FILTER (WHERE days_between > 7),
    CASE
        WHEN COUNT(*) FILTER (
            WHERE days_between > 7
        ) = 0 THEN 'PASS'
        ELSE 'WARNING'
    END,
    'Counts gaps between observations, not individual missing weeks.'
FROM price_gaps;

INSERT INTO dq_results (
    source, table_name, check_name,
    records_checked, failed_records, status
)
SELECT
    'ALL',
    'sales_weekly',
    'Invalid sales values',
    COUNT(*),
    COUNT(*) FILTER (
        WHERE units_sold < 0 OR units_sold IS NULL
    ),
    CASE
        WHEN COUNT(*) FILTER (
            WHERE units_sold < 0 OR units_sold IS NULL
        ) = 0 THEN 'PASS'
        ELSE 'FAIL'
    END
FROM sales_weekly;

INSERT INTO dq_results (
    source, table_name, check_name,
    records_checked, failed_records, status
)
SELECT
    'M5',
    'sales_weekly',
    'Incomplete sales weeks',
    COUNT(*),
    COUNT(*) FILTER (
        WHERE days_observed < 7 OR days_observed IS NULL
    ),
    CASE
        WHEN COUNT(*) FILTER (
            WHERE days_observed < 7 OR days_observed IS NULL
        ) = 0 THEN 'PASS'
        ELSE 'WARNING'
    END
FROM sales_weekly
WHERE product_id LIKE 'M5_%';

INSERT INTO dq_results (
    source, table_name, check_name,
    records_checked, failed_records, status
)
SELECT
    'ALL',
    'price_observation',
    'Currency and source consistency',
    COUNT(*),
    COUNT(*) FILTER (
        WHERE (p.source = 'M5' AND po.currency <> 'USD')
           OR (p.source = 'OLIST' AND po.currency <> 'BRL')
           OR p.source <> s.source
    ),
    CASE
        WHEN COUNT(*) FILTER (
            WHERE (p.source = 'M5' AND po.currency <> 'USD')
               OR (p.source = 'OLIST' AND po.currency <> 'BRL')
               OR p.source <> s.source
        ) = 0 THEN 'PASS'
        ELSE 'FAIL'
    END
FROM price_observation po
JOIN product p ON po.product_id = p.product_id
JOIN seller_or_store s ON po.seller_id = s.seller_id;

INSERT INTO dq_results (
    source, table_name, check_name,
    records_checked, failed_records, status
)
SELECT
    'M5',
    'price_observation',
    'Missing matching sales observations',
    COUNT(*),
    COUNT(*) FILTER (WHERE sw.product_id IS NULL),
    CASE
        WHEN COUNT(*) FILTER (
            WHERE sw.product_id IS NULL
        ) = 0 THEN 'PASS'
        ELSE 'WARNING'
    END
FROM price_observation po
LEFT JOIN sales_weekly sw
    ON po.product_id = sw.product_id
    AND po.seller_id = sw.seller_id
    AND po.week_start = sw.week_start
WHERE po.currency = 'USD';


COMMIT;

SELECT
    source,
    check_name,
    records_checked,
    failed_records,
    status
FROM dq_results
ORDER BY check_id;