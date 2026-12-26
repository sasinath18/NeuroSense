import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

const html=readFileSync("frontend/index.html","utf8");
function pageBetween(startMarker,endMarker){
 const start=html.indexOf(startMarker),end=html.indexOf(endMarker,start);
 assert.ok(start>=0&&end>start,"Page boundaries not found: "+startMarker);
 return html.slice(start,end);
}
const monitoring=pageBetween('<section id="page-monitoring" class="page">','<section id="page-analytics" class="page">');
const analytics=pageBetween('<section id="page-analytics" class="page">','<section id="page-face" class="page">');

test("My Monitoring keeps the date range and manual interval controls",()=>{
 for(const id of ["monitorRangeSelect","monitorIntervalValue","monitorIntervalUnit","saveMonitoringIntervalBtn"])
  assert.equal((monitoring.match(new RegExp('id="'+id+'"',"g"))||[]).length,1,id);
 assert.match(monitoring,/Time range/);assert.match(monitoring,/Monitoring interval/);assert.match(monitoring,/Save interval/);
});
test("My Monitoring shows six latest measurements and their recorded times",()=>{
 assert.equal((monitoring.match(/<tr><td><span class="monitoring-measurement-name"/g)||[]).length,6);
 for(const label of ["HR","HRV","GSR","BRT","AH","GTH"])assert.match(monitoring,new RegExp(">"+label+"<"));
 assert.match(monitoring,/monitorLatestMeasurementsBody/);assert.match(monitoring,/Latest value/);assert.match(monitoring,/Recorded at/);
});
test("The live trend graph is below the measurement table and uses six time lanes",()=>{
 assert.ok(monitoring.indexOf("monitorLatestMeasurementsBody")<monitoring.indexOf("monitorCombinedChart"));
 assert.match(monitoring,/aria-label="Live measurement trends"/);assert.match(monitoring,/id="monitorCombinedChart"/);
 assert.match(html,/function buildCombinedMonitoringSeries\(\)/);assert.match(html,/function drawMonitoringLiveChart\(\)/);
 assert.match(html,/Math\.hypot\(\.\.\.axes\)/);assert.match(html,/refreshes every 30 seconds/);
});
test("The old My Monitoring overview cards and separate chart panels are removed",()=>{
 for(const obsolete of ["monitorReadingCount","monitorStressCount","monitorRecoveryCount","monitorSummaryList","monitorHeartChart","monitorHrvChart","monitorGsrChart","monitorBlinkChart","monitorAccelChart","monitorGyroChart","monitorDeviceList","calibrateBaselineBtn","monitorReadingsBody","monitorTimeline","monitorRefreshBtn"])
  assert.doesNotMatch(monitoring,new RegExp('id="'+obsolete+'"'));
});
test("Removed Monitoring controls have no direct event bindings",()=>{
 assert.doesNotMatch(html, /\$\("calibrateBaselineBtn"\)\.addEventListener/);
 assert.doesNotMatch(html, /\$\("monitorRefreshBtn"\)\.addEventListener/);
});
test("Analytics remains a separate page with its range filter and chart targets",()=>{
 for(const id of ["analyticsRangeSelect","analyticsRefreshBtn","analyticsRangeLabel","analyticsReadingCount","analyticsLastUpdated","averageHeartRate","averageHrv","averageGsr","analyticsSessionCount","analyticsHeartChart","analyticsHrvChart","analyticsGsrChart","analyticsTempChart","analyticsHeartStatus","analyticsHrvStatus","analyticsGsrStatus","analyticsTempStatus","highStressCountBadge","highStressEventList"])
  assert.equal((analytics.match(new RegExp('id="'+id+'"',"g"))||[]).length,1,id);
 assert.match(analytics,/Last 24 hours/);assert.match(analytics,/Last 7 days/);assert.match(analytics,/Last 30 days/);assert.match(analytics,/Raw ADC counts/);
});
test("Analytics filtering stays independent from Monitoring's time range",()=>{
 assert.match(html,/let monitoringRangeDays = 7;/);assert.match(html,/let analyticsRangeDays = 7;/);
 assert.match(html,/function analyticsReadingsForField\(field\)/);assert.match(html,/function analyticsChartSeriesForField\(field\)/);
 assert.match(html,/function drawAnalyticsCharts\(\)/);assert.match(html,/analyticsRangeDays = nextRange/);
});

test("Analytics includes a full-day date picker, live day timeline and recovery comparison",()=>{
 for(const id of ["analyticsDayDate","analyticsDayMode","analyticsLatestStressScore","analyticsDayOverviewChart","analyticsRecoveryCompareChart","analyticsDayActivityList","analyticsDayReadingCount","analyticsDayFaceCount","analyticsDayRecoveryCount"])
  assert.equal((analytics.match(new RegExp('id="'+id+'"',"g"))||[]).length,1,id);
 assert.match(analytics,/Full-day signal timeline/);
 assert.match(analytics,/00:00 — 24:00/);
 assert.match(html,/function loadAnalyticsDay\(\)/);
 assert.match(html,/function drawAnalyticsDayOverview\(data\)/);
 assert.match(html,/function drawAnalyticsRecoveryComparison\(sessions(?:,|\))/);
 assert.match(analytics,/30 seconds/);
 assert.match(analytics,/Blink rate is descriptive camera data/);
});

test("Analytics empty dates hide the unused session rail and expand the detail area",()=>{
 assert.match(analytics,/class="analytics-session-layout"/);
 assert.match(html,/\.analytics-session-layout\.is-empty\{grid-template-columns:minmax\(0,1fr\)\}/);
 assert.match(html,/\.analytics-session-layout\.is-empty \.analytics-session-rail\{display:none\}/);
 assert.match(html,/const layout = list\.closest\("\.analytics-session-layout"\)/);
 assert.match(html,/layout\?\.classList\.toggle\("is-empty", !hasSessions\)/);
 assert.match(html,/const hasSessions = Array\.isArray\(sessions\) && sessions\.length > 0/);
});

test("Analytics follows the three-panel mockup layout with session list, detail, day summary and trends tabs",()=>{
 for(const id of ["analyticsDayDate","analyticsSessionList","analyticsSelectedSessionTitle","analyticsLatestStressScore","analyticsSessionDetailChart","analyticsFaceBlinkRate","analyticsRecoveryCompareChart","analyticsDayOverviewChart","analyticsPanel-session","analyticsPanel-day","analyticsPanel-trends"])
  assert.equal((analytics.match(new RegExp('id="'+id+'"',"g"))||[]).length,1,id);
 for(const tab of ["Session Analysis","Day Summary","Trends"])assert.match(analytics,new RegExp(tab));
 assert.match(html,/function renderAnalyticsSessionList\(sessions\)/);
 assert.match(html,/function renderAnalyticsSessionDetail\(data, sessions\)/);
 assert.match(html,/function drawAnalyticsSessionTimeline\(readings, faces\)/);
 assert.match(html,/data-analytics-tab/);
 assert.match(html,/Hardware monitoring/);
 assert.match(html,/Blink rate is descriptive camera data/);
});
