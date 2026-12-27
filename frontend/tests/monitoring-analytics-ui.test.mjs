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
test("Analytics is a single selected-date whole-day page without session history or Trends",()=>{
 for(const id of ["analyticsDayDate","analyticsRefreshBtn","analyticsDayMode","analyticsDayReadingCount","analyticsDayAverageStress","analyticsDayPeakStress","analyticsDayFaceCount","analyticsDayRecoveryCount","analyticsDayOverviewChart","analyticsRecoveryCompareChart","analyticsDayActivityList","analyticsFaceBlinkAverage","analyticsDayInsight"])
  assert.equal((analytics.match(new RegExp('id="'+id+'"',"g"))||[]).length,1,id);
 assert.doesNotMatch(analytics,/Session history|Monitoring sessions|data-analytics-tab|analyticsPanel-trends|Trend window|Last 7 days/);
 assert.match(analytics,/Select a date/);
 assert.match(analytics,/00:00–24:00/);
 assert.match(analytics,/Whole-day sensor analysis/);
});

test("Day Overview labels all six sensors and shows the available references beside them",()=>{
 for(const label of ["HR","HRV","GSR","BRT","AH","GTH"])assert.match(html,new RegExp('code: "'+label+'"'));
 assert.match(html,/60–100 bpm · resting adult/);
 assert.match(html,/15–20 \\/min · approximate resting/);
 assert.match(html,/Personal baseline needed/);
 assert.match(html,/Raw ADC · personal baseline needed/);
 assert.match(html,/≈1 g when stationary/);
 assert.match(html,/≈0 °\\/s when stationary/);
});

test("The full-day chart uses six aligned 24-hour lanes and highlights fixed-reference excursions",()=>{
 assert.match(html,/function drawAnalyticsDayOverview\\(data, baseline = null\\)/);
 assert.match(html,/\\[0, 6, 12, 18, 24\\]/);
 assert.match(html,/outsideColor/);
 assert.match(html,/previous\\.value < lane\\.range\\.min/);
 assert.match(html,/ctx\\.strokeStyle = outside \\? outsideColor : lane\\.color/);
 assert.match(html,/normalFill/);
 assert.match(html,/Personal baseline/);
 assert.match(html,/analyticsBaseline/);
});

test("Date selection loads that complete local day and its personal baseline",()=>{
 assert.match(html,/apiRequest\\("\\/api\\/analytics\\/day\\?" \\+ query\\.toString\\(\\)\\)/);
 assert.match(html,/apiRequest\\("\\/api\\/baseline"\\)/);
 assert.match(html,/timezone_offset_minutes: String\\(new Date\\(selectedDay \\+ "T12:00:00"\\)\\.getTimezoneOffset\\(\\)\\)/);
 assert.match(html,/function renderAnalyticsDay\\(data, isToday\\)/);
 assert.match(html,/loadAnalyticsDay\\(\\);/);
});

test("Day Analytics never substitutes a face score or invents missing sensor data",()=>{
 assert.match(analytics,/Blink rate is not a face-based stress score/);
 assert.match(html,/No saved readings/);
 assert.match(html,/No validated sensor-model stress predictions were saved/);
 assert.match(html,/NeuroSense analytics are experimental wellness information, not medical diagnoses/);
});
