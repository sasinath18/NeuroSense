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
test("Analytics has exactly Session Overview and Day Overview tabs",()=>{
 for(const id of ["analyticsSessionTab","analyticsDayTab","analyticsPanel-session","analyticsPanel-day","analyticsDayDate","analyticsRefreshBtn"])
  assert.equal((analytics.match(new RegExp('id="'+id+'"',"g"))||[]).length,1,id);
 assert.match(analytics,/Session Overview/);
 assert.match(analytics,/Day Overview/);
 assert.doesNotMatch(analytics,/data-analytics-tab="trends"|analyticsPanel-trends|Trend window|Last 7 days/);
});
test("Session Overview restores the saved-session graph, score, face details and recovery comparison",()=>{
 for(const id of ["analyticsSessionList","analyticsSelectedSessionTitle","analyticsLatestStressScore","analyticsSessionDetailChart","analyticsFaceBlinkRate","analyticsSessionRecoveryActivityList","analyticsRecoveryCompareChart"])
  assert.equal((analytics.match(new RegExp('id="'+id+'"',"g"))||[]).length,1,id);
 assert.match(analytics,/function renderAnalyticsSessionList\(sessions\)/);
 assert.match(analytics,/function drawAnalyticsSessionTimeline\(readings, faces\)/);
 assert.match(analytics,/function renderAnalyticsLatestScore\(payload\)/);
});
test("Day Overview labels all six sensors with their contextual references",()=>{
 for(const label of ["HR","HRV","GSR","BRT","AH","GTH"]) assert.ok(html.includes('code: "'+label+'"'),label);
 assert.ok(html.includes("60–100 bpm · resting adult"));
 assert.ok(html.includes("15–20 /min · approximate resting"));
 assert.ok(html.includes("Personal baseline needed"));
 assert.ok(html.includes("Raw ADC · personal baseline needed"));
 assert.ok(html.includes("≈1 g when stationary"));
 assert.ok(html.includes("≈0 °/s when stationary"));
});
test("The full-day chart uses six aligned 24-hour lanes and highlights fixed-reference excursions",()=>{
 assert.ok(html.includes("function drawAnalyticsDayOverview(data, baseline = null)"));
 assert.ok(html.includes("[0, 6, 12, 18, 24]"));
 assert.ok(html.includes("outsideColor"));
 assert.ok(html.includes("previous.value < lane.range.min"));
 assert.ok(html.includes("ctx.strokeStyle = outside ? outsideColor : lane.color"));
 assert.ok(html.includes("normalFill"));
 assert.ok(html.includes("analyticsBaseline"));
});

test("Date selection loads that complete local day and its personal baseline",()=>{
 assert.ok(html.includes('apiRequest("/api/analytics/day?" + query.toString())'));
 assert.ok(html.includes('apiRequest("/api/baseline")'));
 assert.ok(html.includes('timezone_offset_minutes: String(new Date(selectedDay + "T12:00:00").getTimezoneOffset())'));
 assert.ok(html.includes("function renderAnalyticsDay(data, isToday)"));
 assert.ok(html.includes('$("analyticsDayDate").addEventListener("change", () => loadAnalyticsDay())'));
});

test("Day Analytics never substitutes a face score or invents missing sensor data",()=>{
 assert.match(analytics,/Blink rate is not a face-based stress score/);
 assert.ok(html.includes("No saved readings"));
 assert.ok(html.includes("No validated sensor-model stress predictions were saved"));
 assert.match(analytics,/NeuroSense analytics are experimental wellness information, not medical diagnoses/);
});
