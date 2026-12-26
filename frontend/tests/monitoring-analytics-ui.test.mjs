import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

const html = readFileSync("frontend/index.html", "utf8");

function pageBetween(startMarker, endMarker) {
    const start = html.indexOf(startMarker);
    const end = html.indexOf(endMarker, start);
    assert.ok(start >= 0 && end > start, `Page boundaries not found: ${startMarker}`);
    return html.slice(start, end);
}

const monitoring = pageBetween(
    '<section id="page-monitoring" class="page">',
    '<section id="page-analytics" class="page">'
);
const analytics = pageBetween(
    '<section id="page-analytics" class="page">',
    '<section id="page-face" class="page">'
);

test("My Monitoring retains every live data and control binding", () => {
    const ids = [
        "monitorAccountName","monitorAccountEmail","monitorAccountUid","monitorAccountStatus",
        "monitorRefreshBtn","monitorRangeSelect","monitorIntervalValue","monitorIntervalUnit",
        "saveMonitoringIntervalBtn","monitorReadingCount","monitorReadingFoot","monitorStressCount",
        "monitorRecoveryCount","monitorBlinkCount","monitorSummaryCountBadge","monitorSummaryList",
        "monitorHeartBadge","monitorHeartChart","monitorHrvBadge","monitorHrvChart","monitorGsrBadge",
        "monitorGsrChart","monitorBlinkBadge","monitorBlinkChart","monitorAccelBadge","monitorAccelChart",
        "monitorGyroBadge","monitorGyroChart","monitorDeviceBadge","monitorDeviceList","monitorLearningBadge",
        "baselineStatusBadge","baselineStatusText","baselineCalibratedAt","calibrateBaselineBtn",
        "monitorLearningDays","monitorLearningText","monitorLearningProgress","monitorLearningNotice",
        "monitorBlinkLearningNotice","personalLabelStatus","monitorLatestBadge","monitorReadingsBody",
        "monitorTimelineBadge","monitorTimeline"
    ];
    for (const id of ids) {
        assert.equal((monitoring.match(new RegExp(`id="${id}"`, "g")) || []).length, 1, id);
    }
    assert.match(monitoring, /data-personal-label="calm"/);
    assert.match(monitoring, /data-personal-label="stressed"/);
    assert.match(monitoring, /monitoring-charts-grid/);
});

test("Analytics has a real range selector and all history chart targets", () => {
    for (const id of [
        "analyticsRangeSelect","analyticsRefreshBtn","analyticsRangeLabel",
        "analyticsReadingCount","analyticsLastUpdated","averageHeartRate","averageHrv",
        "averageGsr","analyticsSessionCount","analyticsHeartChart","analyticsHrvChart",
        "analyticsGsrChart","analyticsTempChart","analyticsHeartStatus","analyticsHrvStatus",
        "analyticsGsrStatus","analyticsTempStatus","highStressCountBadge","highStressEventList"
    ]) {
        assert.equal((analytics.match(new RegExp(`id="${id}"`, "g")) || []).length, 1, id);
    }
    assert.match(analytics, /Last 24 hours/);
    assert.match(analytics, /Last 7 days/);
    assert.match(analytics, /Last 30 days/);
    assert.match(analytics, /Raw ADC counts/);
});

test("Analytics range filter updates aggregates, chart series and event history", () => {
    assert.match(html, /function analyticsReadingsForField\(field\)/);
    assert.match(html, /function analyticsChartSeriesForField\(field\)/);
    assert.match(html, /function drawAnalyticsCharts\(\)/);
    assert.match(html, /analyticsRangeDays = nextRange/);
    assert.match(html, /renderAnalyticsRecords\(null, \{ events: analyticsEvents \}\)/);
    assert.match(html, /const cutoff = Date\.now\(\) - analyticsRangeDays \* 24 \* 60 \* 60 \* 1000/);
});

test("Analytics filtering does not replace the independent Monitoring history range", () => {
    assert.match(html, /let monitoringRangeDays = 7;/);
    assert.match(html, /let analyticsRangeDays = 7;/);
    assert.match(html, /function getMonitoringReadings\(\)/);
    assert.match(html, /function drawIndividualMonitoringCharts\(\)/);
});
