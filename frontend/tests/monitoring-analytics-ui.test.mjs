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
 assert.match(monitoring,/Time range/);assert.match(monitoring,/Summary interval/);assert.match(monitoring,/Save summary interval/);
 assert.match(monitoring,/ESP32 continues uploading sensor samples at its configured 5-second cadence/);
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
test("Analytics has only the two hand-drawn views",()=>{
 for(const id of ["analyticsSessionTab","analyticsDayTab","analyticsPanel-session","analyticsPanel-day","analyticsDayDate","analyticsRefreshBtn"])
  assert.equal((analytics.match(new RegExp('id="'+id+'"',"g"))||[]).length,1,id);
 assert.match(analytics,/Session Overview/);assert.match(analytics,/Day Overview/);
 assert.doesNotMatch(analytics,/data-analytics-tab="trends"|analyticsPanel-trends/);
});
test("Session Overview keeps Stress Score and replaces Signal Summary with Recovery Suggestion",()=>{
 for(const id of ["analyticsSessionStressScore","analyticsSessionStressRing","analyticsSessionStressLabel","analyticsSessionStressMeta","analyticsRecoverySuggestionBadge","analyticsRecoverySuggestionIcon","analyticsRecoverySuggestionTitle","analyticsRecoverySuggestionText","analyticsOpenRecoveryBtn","analyticsSessionDetailChart","analyticsSessionBeforeAfterChart","analyticsRecoveryBeforeScore","analyticsRecoveryAfterScore","analyticsSessionRecoveryEffect"])
  assert.equal((analytics.match(new RegExp('id="'+id+'"',"g"))||[]).length,1,id);
 assert.match(analytics,/Stress Score/);
 assert.match(analytics,/Recovery Suggestion/);
 assert.match(analytics,/data-go="recovery"/);
 assert.doesNotMatch(analytics,/Signal Summary|analytics-signal-summary-grid|analyticsSessionHR|analyticsSessionHRV|analyticsSessionGSR/);
 assert.match(html,/function analyticsGetSelectedSession\(data\)/);
 assert.match(html,/function drawAnalyticsSessionTimeline\(readings,faces,recoveries=\[\],session=null\)/);
 assert.match(html,/function drawAnalyticsSessionBeforeAfter\(recoveries\)/);
 assert.match(html,/function renderAnalyticsRecoverySuggestion\(score\)/);
 assert.match(html,/score >= 70/);
 assert.match(html,/score >= 40/);
 assert.match(html,/inhale for 4 seconds, hold gently for 4, then exhale for 6/);
});

test("Day Overview is one full-width six-signal time graph with the six reference labels",()=>{
 for(const id of ["analyticsDayOverviewChart","analyticsDayReadingBadge","analyticsDayUpdated"])
  assert.equal((analytics.match(new RegExp('id="'+id+'"',"g"))||[]).length,1,id);
 for(const reference of ["60–100 bpm","40–70 ms","Raw ADC · baseline","15–20 /min","≈1 g stationary","≈0 °/s stationary"])
  assert.ok(analytics.includes(reference),reference);
 assert.match(html,/function drawAnalyticsDayOverview\(data,baseline=null\)/);
 assert.match(html,/Normalized Value/);
});
test("Analytics charts use only actual session/day records and validated stress scores",()=>{
 assert.match(html,/prediction_available/);
 assert.ok(html.includes('apiRequest("/api/analytics/day?" + query.toString())'));
 assert.ok(html.includes('timezone_offset_minutes: String(new Date(selectedDay + "T12:00:00").getTimezoneOffset())'));
 assert.match(analytics,/Face blink rate is descriptive and is not used as a facial stress score/);
});

test("Day Analytics never substitutes a face score or invents missing sensor data",()=>{
 assert.match(analytics,/Face blink rate is descriptive and is not used as a facial stress score/);
 assert.ok(analytics.includes("No saved wearable readings or face scans were found for this date."));
 assert.match(analytics,/NeuroSense analytics are experimental wellness information, not medical diagnoses/);
});


test("Dashboard withholds stress scores when required sensor inputs are incomplete",()=>{
 assert.ok(html.includes('insufficient_input_coverage: "Stress score withheld.'));
 assert.ok(html.includes('status === "insufficient_input_coverage" ? "Required sensors unavailable"'));
 assert.ok(html.includes('status === "insufficient_input_coverage" ? "Insufficient inputs"'));
 assert.ok(html.includes("Missing or uncalibrated inputs: "));
 assert.ok(html.includes("All eight model inputs must be available in calibrated, validated units"));
});


test("Settings provides the baseline calibration control required before stress estimation",()=>{
 for(const id of ["baselineStatusBadge","baselineStatusText","baselineCalibratedAt","calibrateBaselineBtn"])
  assert.equal((html.match(new RegExp('id="'+id+'"',"g"))||[]).length,1,id);
 assert.ok(html.toLowerCase().includes("at least 10 good/moderate wearable readings"));
 assert.match(html,/personal baseline calibration does not calibrate the GSR sensor/i);
 assert.ok(html.includes('apiRequest("/api/baseline/calibrate?lookback_minutes=10"'));
 assert.ok(html.includes('renderBaselineStatus(baseline)'));
});
