-- TRAINING DATA: Historical, completed campaigns
WITH RelevantCampaigns AS (
    SELECT
        [Campaign ID]
    FROM
        -- REPLACE WITH YOUR TABLE NAME
        [dbo].[ad_performance_table] 
    GROUP BY
        [Campaign ID]
    HAVING
        -- Campaign started at least 30 days ago (enough history)
        MIN([Date]) < DATEADD(day, -30, GETDATE())
        -- AND the campaign is FINISHED (last date is in the past)
        AND MAX([Date]) < GETDATE() 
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
        -- Quality filters: Enough spend and reach to be significant
        COUNT(DISTINCT [Date]) >= 7
        AND SUM([Amount Spent]) >= 50
        AND SUM([Reach]) >= 1000
),

CleanedData AS (
    SELECT *
    FROM [dbo].[ad_performance_table]
    WHERE
        [Campaign ID] IN (SELECT [Campaign ID] FROM ValidCampaigns)
        -- Data Integrity Checks (Treat NULLs as 0)
        AND COALESCE([Clicks (All)], 0) <= COALESCE([Reach], 0)
        AND COALESCE([Leads], 0) <= COALESCE([Clicks (All)], 0)
        AND COALESCE([Amount Spent], 0) >= 0
)

SELECT * FROM CleanedData;
