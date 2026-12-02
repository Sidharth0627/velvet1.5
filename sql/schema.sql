CREATE TABLE IF NOT EXISTS product (
    product_id VARCHAR(100) PRIMARY KEY,
    source VARCHAR(10) NOT NULL
        CHECK (source IN ('M5', 'OLIST')),
    original_id VARCHAR(100) NOT NULL,
    category VARCHAR(100),
    department VARCHAR(100),
    metadata JSONB,
    UNIQUE (source, original_id)
);


CREATE TABLE IF NOT EXISTS seller_or_store (
    seller_id VARCHAR(100) PRIMARY KEY,
    source VARCHAR(10) NOT NULL
        CHECK (source IN ('M5', 'OLIST')),
    original_id VARCHAR(100) NOT NULL,
    city VARCHAR(100),
    state VARCHAR(50),
    zip_code VARCHAR(10),
    UNIQUE (source, original_id)
);


CREATE TABLE IF NOT EXISTS calendar_week (
    week_start DATE PRIMARY KEY,
    week_end DATE NOT NULL,
    wm_yr_wk INTEGER UNIQUE,
    event_days INTEGER,
    snap_ca_days INTEGER,
    snap_tx_days INTEGER,
    snap_wi_days INTEGER,

    CHECK (week_end >= week_start)
);


CREATE TABLE IF NOT EXISTS price_observation (
    product_id VARCHAR(100) NOT NULL,
    seller_id VARCHAR(100) NOT NULL,
    week_start DATE NOT NULL,

    price NUMERIC(12, 2) NOT NULL
        CHECK (price > 0),

    freight NUMERIC(12, 2) NOT NULL DEFAULT 0
        CHECK (freight >= 0),

    total_price NUMERIC(12, 2)
        GENERATED ALWAYS AS (price + freight) STORED,

    currency CHAR(3) NOT NULL
        CHECK (currency IN ('USD', 'BRL')),

    PRIMARY KEY (product_id, seller_id, week_start),

    FOREIGN KEY (product_id)
        REFERENCES product(product_id),

    FOREIGN KEY (seller_id)
        REFERENCES seller_or_store(seller_id),

    FOREIGN KEY (week_start)
        REFERENCES calendar_week(week_start)

) PARTITION BY RANGE (week_start);

DO $$
DECLARE
    yr INTEGER;
BEGIN
    FOR yr IN 2011..2018 LOOP
        EXECUTE format(
            'CREATE TABLE IF NOT EXISTS price_observation_%s
             PARTITION OF price_observation
             FOR VALUES FROM (%L) TO (%L)',
            yr,
            make_date(yr, 1, 1),
            make_date(yr + 1, 1, 1)
        );
    END LOOP;
END $$;

CREATE TABLE IF NOT EXISTS price_observation_default
    PARTITION OF price_observation DEFAULT;



CREATE TABLE IF NOT EXISTS sales_weekly (
    product_id VARCHAR(100) NOT NULL,
    seller_id VARCHAR(100) NOT NULL,
    week_start DATE NOT NULL,

    units_sold INTEGER NOT NULL
        CHECK (units_sold >= 0),

    days_observed INTEGER
        CHECK (days_observed BETWEEN 1 AND 7),

    PRIMARY KEY (product_id, seller_id, week_start),

    FOREIGN KEY (product_id)
        REFERENCES product(product_id),

    FOREIGN KEY (seller_id)
        REFERENCES seller_or_store(seller_id),

    FOREIGN KEY (week_start)
        REFERENCES calendar_week(week_start)
);


CREATE TABLE IF NOT EXISTS dq_results (
    check_id BIGSERIAL PRIMARY KEY,
    source VARCHAR(10) NOT NULL,
    table_name VARCHAR(100) NOT NULL,
    check_name VARCHAR(100) NOT NULL,
    records_checked BIGINT,
    failed_records BIGINT,
    status VARCHAR(10)
        CHECK (status IN ('PASS', 'FAIL', 'WARNING')),
    details TEXT,
    checked_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);


CREATE TABLE IF NOT EXISTS predictions (
    prediction_id BIGSERIAL PRIMARY KEY,
    product_id VARCHAR(100) NOT NULL,
    seller_id VARCHAR(100) NOT NULL,
    week_start DATE NOT NULL,

    horizon_weeks INTEGER NOT NULL
        CHECK (horizon_weeks IN (1, 2, 4)),

    discount_threshold NUMERIC(5, 2) NOT NULL
        CHECK (discount_threshold > 0
               AND discount_threshold <= 100),

    drop_probability DOUBLE PRECISION NOT NULL
        CHECK (drop_probability BETWEEN 0 AND 1),

    actual_drop BOOLEAN,
    model_name VARCHAR(100) NOT NULL,
    model_version VARCHAR(50) NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,

    FOREIGN KEY (product_id, seller_id, week_start)
        REFERENCES price_observation(
            product_id, seller_id, week_start
        ),

    UNIQUE (
        product_id,
        seller_id,
        week_start,
        horizon_weeks,
        discount_threshold,
        model_name,
        model_version
    )
);