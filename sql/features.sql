CREATE MATERIALIZED VIEW IF NOT EXISTS mv_price_features AS

WITH base AS (
    SELECT
        po.product_id,
        po.seller_id,
        po.week_start,
        po.price::DOUBLE PRECISION AS price,
        p.category,
        p.department,
        s.state,

        EXTRACT(YEAR FROM po.week_start)::INT AS year,
        EXTRACT(MONTH FROM po.week_start)::INT AS month,
        EXTRACT(WEEK FROM po.week_start)::INT AS week_number,

        c.event_days,

        CASE s.state
            WHEN 'CA' THEN c.snap_ca_days
            WHEN 'TX' THEN c.snap_tx_days
            WHEN 'WI' THEN c.snap_wi_days
        END AS snap_days,

        sw.units_sold AS previous_week_sales,

        LAG(po.price::DOUBLE PRECISION) OVER (
            PARTITION BY po.product_id, po.seller_id
            ORDER BY po.week_start
        ) AS previous_price

    FROM price_observation po

    JOIN product p
        ON po.product_id = p.product_id

    JOIN seller_or_store s
        ON po.seller_id = s.seller_id

    JOIN calendar_week c
        ON po.week_start = c.week_start

    LEFT JOIN sales_weekly sw
        ON po.product_id = sw.product_id
        AND po.seller_id = sw.seller_id
        AND sw.week_start = po.week_start - 7
        AND sw.days_observed = 7

    WHERE p.source = 'M5'
),

price_changes AS (
    SELECT
        *,

        CASE
            WHEN price < previous_price THEN 1
            ELSE 0
        END AS price_drop,

        (price - previous_price)
            / NULLIF(previous_price, 0)
            * 100 AS price_change_pct

    FROM base
),

features AS (
    SELECT
        *,

        AVG(price) OVER w4 AS rolling_avg_4,
        AVG(price) OVER w8 AS rolling_avg_8,
        AVG(price) OVER w13 AS rolling_avg_13,
        AVG(price) OVER w52 AS rolling_avg_52,

        STDDEV_SAMP(price) OVER w4 AS volatility_4,
        STDDEV_SAMP(price) OVER w8 AS volatility_8,
        STDDEV_SAMP(price) OVER w13 AS volatility_13,
        STDDEV_SAMP(price) OVER w52 AS volatility_52,

        MAX(price) OVER w4 AS max_price_4,
        MAX(price) OVER w8 AS max_price_8,
        MAX(price) OVER w13 AS max_price_13,
        MAX(price) OVER w52 AS max_price_52,

        SUM(price_drop) OVER w52 AS drops_last_52,

        MAX(week_start) FILTER (
            WHERE price_drop = 1
        ) OVER (
            PARTITION BY product_id, seller_id
            ORDER BY week_start
            ROWS BETWEEN UNBOUNDED PRECEDING
                     AND CURRENT ROW
        ) AS last_drop_date,

        AVG(price) OVER (
            PARTITION BY product_id, week_start
        ) AS cross_store_avg,

        AVG(previous_week_sales) OVER w4
            AS rolling_sales_4,

        AVG(previous_week_sales) OVER w13
            AS rolling_sales_13

    FROM price_changes

    WINDOW

        w4 AS (
            PARTITION BY product_id, seller_id
            ORDER BY week_start
            RANGE BETWEEN INTERVAL '3 weeks' PRECEDING
                      AND CURRENT ROW
        ),

        w8 AS (
            PARTITION BY product_id, seller_id
            ORDER BY week_start
            RANGE BETWEEN INTERVAL '7 weeks' PRECEDING
                      AND CURRENT ROW
        ),

        w13 AS (
            PARTITION BY product_id, seller_id
            ORDER BY week_start
            RANGE BETWEEN INTERVAL '12 weeks' PRECEDING
                      AND CURRENT ROW
        ),

        w52 AS (
            PARTITION BY product_id, seller_id
            ORDER BY week_start
            RANGE BETWEEN INTERVAL '51 weeks' PRECEDING
                      AND CURRENT ROW
        )
)

SELECT
    *,

    (week_start - last_drop_date) / 7
        AS weeks_since_last_drop,

    price - cross_store_avg
        AS cross_store_price_difference,

    (price - cross_store_avg)
        / NULLIF(cross_store_avg, 0) * 100
        AS cross_store_difference_pct

FROM features;

CREATE UNIQUE INDEX IF NOT EXISTS idx_features_primary
ON mv_price_features (
    product_id, seller_id, week_start
);

CREATE INDEX IF NOT EXISTS idx_features_date
ON mv_price_features (week_start);

ANALYZE mv_price_features;

SELECT COUNT(*) AS total_feature_rows
FROM mv_price_features;

SELECT *
FROM mv_price_features
LIMIT 5;