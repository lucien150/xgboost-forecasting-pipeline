-- INFERENCE DATA: Live, active campaigns
WITH RelevantCampaigns AS (
    SELECT
        [Campaign ID]
    FROM
        -- REPLACE WITH YOUR TABLE NAME
        [dbo].[ad_performance_table]
    GROUP BY
        [Campaign ID]
    HAVING
        -- Campaign is ACTIVE (last date is today or recent)
        MAX([Date]) >= DATEADD(day, -1, GETDATE())
),

ValidCampaigns AS (
    SELECT
        [Campaign ID]
    FROM
        [dbo].[ad_performance_table]
    WHERE
        [Campaign ID] IN (SELECT [Campaign ID] FROM RelevantCampaigns)
    GROUP BY
        [Campaign ID]
    HAVING
        -- We still need a minimal amount of history to make a lag-based prediction (e.g. 7 days)
        COUNT(DISTINCT [Date]) >= 7
),

CleanedData AS (
    SELECT *
    FROM [dbo].[ad_performance_table]
    WHERE
        [Campaign ID] IN (SELECT [Campaign ID] FROM ValidCampaigns)
        -- Only pull recent data for inference (e.g., last 30 days) to keep query fast
        AND [Date] >= DATEADD(day, -30, GETDATE())
        -- Data Integrity Checks
        AND COALESCE([Clicks (All)], 0) <= COALESCE([Reach], 0)
        AND COALESCE([Leads], 0) <= COALESCE([Clicks (All)], 0)
        AND COALESCE([Amount Spent], 0) >= 0
)

SELECT * FROM CleanedData;
