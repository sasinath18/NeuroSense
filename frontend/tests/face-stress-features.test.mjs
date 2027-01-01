import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import vm from "node:vm";
import test from "node:test";

const htmlPath = fileURLToPath(new URL("../index.html", import.meta.url));
const html = readFileSync(htmlPath, "utf8");
const scripts = [...html.matchAll(/<script>([\s\S]*?)<\/script>/gi)];
assert.equal(scripts.length, 1, "Expected one inline application script.");

function sourceBetween(script, startMarker, endMarker) {
    const start = script.indexOf(startMarker);
    const end = script.indexOf(endMarker, start);
    assert.ok(start >= 0, `Missing source marker: ${startMarker}`);
    assert.ok(end > start, `Missing end marker: ${endMarker}`);
    return script.slice(start, end).trim();
}

const script = scripts[0][1];
const recordFunction = sourceBetween(
    script,
    "function recordFaceStressSample(",
    "function buildFaceStressFeatureWindows("
);
const buildFunction = sourceBetween(
    script,
    "function buildFaceStressFeatureWindows(",
    "function beginFaceOnlyScan("
);
const optionalSensorFunction = sourceBetween(
    script,
    "function setOptionalSensorDisplay(",
    "function setSystemInformation("
);
const motionDisplayFunction = sourceBetween(
    script,
    "const MOTION_ACCELERATION_DEVIATION_THRESHOLD_G = 0.12;",
    "function clearLiveSensorDisplay("
);
const faceStressPredictionFunction = sourceBetween(
    script,
    "async function fetchFaceStressPrediction(",
    "async function requestFaceStressPrediction("
);

const motionChartSeriesFunction = sourceBetween(
    script,
    "function motionChartSeries(",
    "function drawIndividualMonitoringCharts("
);

function createOptionalSensorContext() {
    const values = new Map();
    const context = {
        values,
        setText: (id, value) => values.set(id, value),
        displayValue: (value, decimals = 0) => {
            if (value === null || value === undefined || value === "") return "--";
            if (!Number.isFinite(Number(value))) return "--";
            return Number(value).toFixed(decimals);
        },
        formatReadingTime: (value) => value ? `formatted ${value}` : "None",
    };
    vm.createContext(context);
    vm.runInContext(optionalSensorFunction, context);
    return context;
}

function createContext(overrides = {}) {
    const context = {
        FACE_STRESS_SAMPLE_INTERVAL_MS: 200,
        FACE_STRESS_WINDOW_SECONDS: 20,
        FACE_STRESS_STEP_SECONDS: 5,
        FACE_STRESS_MIN_WINDOW_COVERAGE: 0.60,
        faceOnlyScanActive: true,
        faceOnlyScanStartedAt: 5_000,
        faceStressLastSampleAt: 0,
        faceStressSamples: [],
        ...overrides,
    };
    vm.createContext(context);
    vm.runInContext(`${recordFunction}\n${buildFunction}`, context);
    return context;
}

function sampleAt(timestamp, score) {
    return {
        timestamp,
        scores: { jawOpen: score },
    };
}

test("FaceScan blendshape sampler enforces a 5 Hz maximum sampling rate", () => {
    const context = createContext();
    const result = {
        faceBlendshapes: [{
            categories: [{ categoryName: "jawOpen", score: 0.25 }],
        }],
    };

    assert.equal(context.recordFaceStressSample(result, 5_000), true);
    assert.equal(context.recordFaceStressSample(result, 5_100), false);
    assert.equal(context.recordFaceStressSample(result, 5_199), false);
    assert.equal(context.recordFaceStressSample(result, 5_200), true);
    assert.equal(context.faceStressSamples.length, 2);
    assert.equal(context.faceStressSamples[0].timestamp, 0);
    assert.equal(context.faceStressSamples[1].timestamp, 0.2);
});

test("FaceScan sampler ignores missing blendshapes and non-finite scores", () => {
    const context = createContext();
    assert.equal(context.recordFaceStressSample({}, 5_000), false);
    assert.equal(context.recordFaceStressSample({
        faceBlendshapes: [{
            categories: [{ categoryName: "jawOpen", score: Number.NaN }],
        }],
    }, 5_000), false);
    assert.equal(context.faceStressSamples.length, 0);
});

test("120-second scan creates 21 aligned 20-second windows at a 5-second step", () => {
    const context = createContext();
    const samples = Array.from({ length: 600 }, (_, index) =>
        sampleAt(index * 0.2, (index % 10) / 10)
    );

    const windows = context.buildFaceStressFeatureWindows(samples, 120);

    assert.equal(windows.length, 21);
    assert.equal(windows[0].startSeconds, 0);
    assert.equal(windows[1].startSeconds, 5);
    assert.equal(windows[20].startSeconds, 100);
    assert.equal(windows[20].endSeconds, 120);
    assert.equal(windows[0].sampleCount, 100);
    assert.ok(Math.abs(
        windows[0].features.blendshape_jawOpen_mean - 0.45
    ) < 1e-12);
    assert.ok(Math.abs(
        windows[0].features.blendshape_jawOpen_std - Math.sqrt(0.0825)
    ) < 1e-12);
});

test("20-second window requires at least 60% of the expected 5 Hz samples", () => {
    const context = createContext();
    const fewerThanMinimum = Array.from({ length: 59 }, (_, index) =>
        sampleAt(index * 0.2, 0.5)
    );
    const minimumCoverage = Array.from({ length: 60 }, (_, index) =>
        sampleAt(index * 0.2, 0.5)
    );

    assert.equal(
        context.buildFaceStressFeatureWindows(fewerThanMinimum, 20).length,
        0
    );
    const windows = context.buildFaceStressFeatureWindows(minimumCoverage, 20);
    assert.equal(windows.length, 1);
    assert.equal(windows[0].sampleCount, 60);
});

test("feature windows are unavailable when scan duration is below 20 seconds", () => {
    const context = createContext();
    const samples = Array.from({ length: 100 }, (_, index) =>
        sampleAt(index * 0.2, 0.5)
    );

    assert.equal(context.buildFaceStressFeatureWindows(samples, 19.99).length, 0);
});


test("unavailable required GSR reports a sensor-connection state, not a not-fitted state", () => {
    const context = createOptionalSensorContext();

    context.setOptionalSensorDisplay(
        "gsrValue",
        "gsrFoot",
        null,
        0,
        "GSR reading unavailable; check the required sensor connection."
    );

    assert.equal(context.values.get("gsrValue"), "--");
    assert.equal(
        context.values.get("gsrFoot"),
        "GSR reading unavailable; check the required sensor connection."
    );
});

test("unconfigured temperature remains unavailable instead of showing a stale timestamp", () => {
    const context = createOptionalSensorContext();

    context.setOptionalSensorDisplay(
        "temperatureValue",
        "temperatureFoot",
        undefined,
        1,
        "Temperature sensor interface is not configured yet."
    );

    assert.equal(context.values.get("temperatureValue"), "--");
    assert.equal(
        context.values.get("temperatureFoot"),
        "Temperature sensor interface is not configured yet."
    );
});

test("optional sensor status still shows genuine historic values with their timestamp", () => {
    const context = createOptionalSensorContext();

    context.setOptionalSensorDisplay(
        "gsrValue",
        "gsrFoot",
        1820,
        0,
        "GSR reading unavailable; check the required sensor connection.",
        "2026-11-21T18:00:00Z"
    );

    assert.equal(context.values.get("gsrValue"), "1820");
    assert.equal(
        context.values.get("gsrFoot"),
        "Updated formatted 2026-11-21T18:00:00Z"
    );
});

test("dashboard keeps GSR required and routes missing GSR/temperature fields through their status messages", () => {
    assert.match(script, /latest\.gsr_raw/);
    assert.match(script, /latest\.skin_temperature_c/);
    assert.match(script, /GSR reading unavailable; check the required sensor connection/);
    assert.doesNotMatch(script, /GSR module not fitted in the current hardware BOM/);
    assert.match(script, /Temperature sensor interface is not configured yet/);
});



function createMotionDisplayContext() {
    const values = new Map();
    const motionIndicator = { dataset: { state: "normal" } };
    const context = {
        values,
        motionIndicator,
        $: (id) => id === "motionIndicator" ? motionIndicator : null,
        setText: (id, value) => values.set(id, value),
        formatReadingTime: (value) => value ? "formatted " + value : "None",
    };
    vm.createContext(context);
    vm.runInContext(motionDisplayFunction, context);
    return context;
}


test("MPU6050 dashboard shows all six values with the correct precision", () => {
    const context = createMotionDisplayContext();
    context.updateMotionSensorDisplay({
        accel_x_g: 0.12549,
        accel_y_g: -0.25,
        accel_z_g: 0.9844,
        gyro_x_dps: 1.5,
        gyro_y_dps: -2.25,
        gyro_z_dps: 0,
        timestamp: "2026-11-22T10:00:00Z",
    });

    assert.equal(context.values.get("motionAccelXValue"), "0.125");
    assert.equal(context.values.get("motionAccelYValue"), "-0.250");
    assert.equal(context.values.get("motionAccelZValue"), "0.984");
    assert.equal(context.values.get("motionGyroXValue"), "1.50");
    assert.equal(context.values.get("motionGyroYValue"), "-2.25");
    assert.equal(context.values.get("motionGyroZValue"), "0.00");
    assert.match(context.values.get("motionSensorFoot"), /excluded from stress score/);
    assert.match(context.values.get("motionSensorFoot"), /formatted 2026-11-22/);
});


test("missing MPU6050 readings show unavailable status without stale values", () => {
    const context = createMotionDisplayContext();
    context.updateMotionSensorDisplay({
        accel_x_g: 0.1,
        gyro_x_dps: 1.2,
    });
    context.updateMotionSensorDisplay(null);

    for (const id of [
        "motionAccelXValue", "motionAccelYValue", "motionAccelZValue",
        "motionGyroXValue", "motionGyroYValue", "motionGyroZValue",
    ]) {
        assert.equal(context.values.get(id), "--");
    }
    assert.equal(
        context.values.get("motionSensorFoot"),
        "MPU6050 not detected or no motion data received."
    );
});



test("stationary fresh MPU6050 readings keep the indicator normal with the LED off", () => {
    const context = createMotionDisplayContext();
    context.updateMotionSensorDisplay({
        accel_x_g: 0,
        accel_y_g: 0,
        accel_z_g: 1,
        gyro_x_dps: 0,
        gyro_y_dps: 0,
        gyro_z_dps: 0,
        received_at: new Date().toISOString(),
    });

    assert.equal(context.motionIndicator.dataset.state, "normal");
});

test("fresh acceleration movement changes the indicator to green blinking state", () => {
    const context = createMotionDisplayContext();
    context.updateMotionSensorDisplay({
        accel_x_g: 0.65,
        accel_y_g: 0,
        accel_z_g: 1,
        gyro_x_dps: 0,
        gyro_y_dps: 0,
        gyro_z_dps: 0,
        received_at: new Date().toISOString(),
    });

    assert.equal(context.motionIndicator.dataset.state, "motion");
});

test("fresh gyroscope movement also activates the motion indicator", () => {
    const context = createMotionDisplayContext();
    context.updateMotionSensorDisplay({
        accel_x_g: 0,
        accel_y_g: 0,
        accel_z_g: 1,
        gyro_x_dps: 18,
        gyro_y_dps: 0,
        gyro_z_dps: 0,
        received_at: new Date().toISOString(),
    });

    assert.equal(context.motionIndicator.dataset.state, "motion");
});

test("stale movement readings do not keep the green motion LED blinking", () => {
    const context = createMotionDisplayContext();
    context.updateMotionSensorDisplay({
        accel_x_g: 0.65,
        accel_y_g: 0,
        accel_z_g: 1,
        gyro_x_dps: 0,
        gyro_y_dps: 0,
        gyro_z_dps: 0,
        received_at: new Date(Date.now() - 120000).toISOString(),
    });

    assert.equal(context.motionIndicator.dataset.state, "normal");
});

test("dashboard renders the motion LED indicator without restoring the old motion metric card", () => {
    assert.match(html, /id="motionIndicator"/);
    assert.match(html, /id="motionIndicatorLed"/);
    assert.match(html, /<strong id="motionIndicatorTitle">Motion detected<\/strong>/);
    assert.doesNotMatch(html, /id="motionAccelXValue"/);
    assert.doesNotMatch(html, /class="card metric-card motion-card"/);
    assert.match(script, /updateMotionSensorDisplay\(latest\)/);
    assert.match(script, /isMotionDetected\(reading\)/);
    assert.match(script, /excluded from stress score/);
});

test("motion indicator checks the latest sample on the existing five-second background poll", () => {
    assert.match(script, /async function pollMotionIndicator\(\)/);
    assert.match(script, /apiRequest\("\/api\/sensors\/history\?limit=1"\)/);
    assert.match(script, /motionIndicatorPollInProgress/);
    assert.match(
        script,
        /stressAlertPollTimer = setInterval\([\s\S]*?pollStressAlert\(\);[\s\S]*?pollMotionIndicator\(\);[\s\S]*?5000/
    );
    assert.match(script, /!\$\("page-dashboard"\)\?\.classList\.contains\("active"\)/);
});



function createMotionChartContext() {
    const context = {
        formatReadingTime: (value) => value ? "t:" + value : "None",
    };
    vm.createContext(context);
    vm.runInContext(motionChartSeriesFunction, context);
    return context;
}


test("MPU6050 motion chart series keeps X/Y/Z values aligned by complete reading", () => {
    const context = createMotionChartContext();
    const readings = [
        {
            timestamp: "2026-11-22T10:00:00Z",
            accel_x_g: 0.1, accel_y_g: -0.2, accel_z_g: 0.98,
        },
        {
            timestamp: "2026-11-22T10:01:00Z",
            accel_x_g: 0.2, accel_y_g: null, accel_z_g: 0.97,
        },
        {
            timestamp: "2026-11-22T10:02:00Z",
            accel_x_g: 0.3, accel_y_g: -0.4, accel_z_g: 0.96,
        },
    ];

    const result = context.motionChartSeries(
        readings,
        ["accel_x_g", "accel_y_g", "accel_z_g"]
    );

    assert.equal(result.count, 2);
    assert.deepEqual(Array.from(result.labels), [
        "t:2026-11-22T10:00:00Z",
        "t:2026-11-22T10:02:00Z",
    ]);
    assert.deepEqual(
        Array.from(result.series, item => Array.from(item.data)),
        [
            [0.1, 0.3],
            [-0.2, -0.4],
            [0.98, 0.96],
        ]
    );
});


test("MPU6050 motion chart ignores missing and non-finite axis values", () => {
    const context = createMotionChartContext();
    const result = context.motionChartSeries(
        [
            {
                timestamp: "2026-11-22T10:00:00Z",
                gyro_x_dps: 1, gyro_y_dps: 2, gyro_z_dps: 3,
            },
            {
                timestamp: "2026-11-22T10:01:00Z",
                gyro_x_dps: 1, gyro_y_dps: Number.NaN, gyro_z_dps: 3,
            },
            {
                timestamp: "2026-11-22T10:02:00Z",
                gyro_x_dps: null, gyro_y_dps: 2, gyro_z_dps: 3,
            },
        ],
        ["gyro_x_dps", "gyro_y_dps", "gyro_z_dps"]
    );

    assert.equal(result.count, 1);
    assert.deepEqual(
        Array.from(result.series, item => Array.from(item.data)),
        [[1], [2], [3]]
    );
});


test("motion history chart renders acceleration and gyroscope as combined trend lanes", () => {
    assert.match(html, /id="monitorCombinedChart"/);
    assert.match(script, /makeVectorSeries\("AH","g resultant"[\s\S]*?\["accel_x_g","accel_y_g","accel_z_g"\]/);
    assert.match(script, /makeVectorSeries\("GTH","°\/s resultant"[\s\S]*?\["gyro_x_dps","gyro_y_dps","gyro_z_dps"\]/);
    assert.match(script, /Math\.hypot\(\.\.\.axes\)/);
    assert.doesNotMatch(html, /id="monitorAccelChart"/);
    assert.doesNotMatch(html, /id="monitorGyroChart"/);
});


function createFaceStressPredictionContext(statusPayload) {
    const calls = [];
    const request = async (path, options = {}) => {
        calls.push({ path, options });
        if (path === "/api/face/stress/status") return statusPayload;
        return {
            status: "prediction_available",
            stress_level: "low_stress",
            confidence: 0.82,
            message: "test-only prediction"
        };
    };
    const context = { calls, apiRequest: request };
    vm.createContext(context);
    vm.runInContext(faceStressPredictionFunction, context);
    return context;
}

function validFaceStressWindows() {
    return Array.from({ length: 21 }, (_, index) => ({
        startSeconds: index * 5,
        endSeconds: index * 5 + 20,
        sampleCount: 60,
        features: {
            blendshape_jawOpen_mean: 0.2,
            blendshape_jawOpen_std: 0.05
        }
    }));
}

test("FaceScan does not upload feature windows when the backend model is unavailable", async () => {
    const context = createFaceStressPredictionContext({
        status: "validation_pending",
        inference_available: false,
        message: "Independent-user validation is still pending."
    });
    const result = await context.fetchFaceStressPrediction(validFaceStressWindows(), 120);
    assert.equal(result.status, "validation_pending");
    assert.equal(result.stress_level, null);
    assert.deepEqual(
        Array.from(context.calls, call => call.path),
        ["/api/face/stress/status"]
    );
});

test("FaceScan submits only facial windows after the backend reports a ready model", async () => {
    const context = createFaceStressPredictionContext({
        status: "ready",
        inference_available: true
    });
    const result = await context.fetchFaceStressPrediction(validFaceStressWindows(), 120);
    assert.equal(result.status, "prediction_available");
    assert.deepEqual(
        Array.from(context.calls, call => call.path),
        ["/api/face/stress/status", "/api/face/stress/predict"]
    );
    const sent = JSON.parse(context.calls[1].options.body);
    assert.equal(sent.duration_seconds, 120);
    assert.equal(sent.windows.length, 21);
    assert.deepEqual(Object.keys(sent), ["duration_seconds", "windows"]);
    assert.deepEqual(
        Object.keys(sent.windows[0]).sort(),
        ["end_seconds", "features", "sample_count", "start_seconds"]
    );
    assert.equal(sent.windows[0].start_seconds, 0);
    assert.equal(sent.windows[1].start_seconds, 5);
    assert.equal(sent.windows[20].end_seconds, 120);
    assert.equal(sent.windows[0].sample_count, 60);
    assert.equal(
        sent.windows.every(window =>
            Object.keys(window.features).every(name => name.startsWith("blendshape_"))
        ),
        true
    );
});

test("Face Assist keeps stress score wearable-only and displays blink count only", () => {
    const cardStart = html.indexOf('<article class="card face-analysis-card face-assist-card">');
    const cardEnd = html.indexOf("</article>", cardStart);
    assert.ok(cardStart >= 0 && cardEnd > cardStart);
    const card = html.slice(cardStart, cardEnd);

    assert.match(card, /Total blinks/);
    assert.match(card, /id="blinkCountValue"/);
    assert.match(card, /Start Face Assist/);
    assert.doesNotMatch(card, /Camera pulse estimate|Face arousal estimate|Eye tracking quality|Extracted pulse signal|AFFEC Felt-Valence Test/);

    assert.match(html, /The wearable model remains the source of the stress score/);
    assert.doesNotMatch(script, /void requestFaceStressPrediction\(completedFaceStressWindows, elapsedSeconds\)/);
    assert.match(script, /wearableStatus = await apiRequest\("\/api\/device\/status"\)/);
    assert.match(script, /stopCamera\(\);/);
    assert.match(script, /faceStressFeatureWindows = \[\]/);
});
