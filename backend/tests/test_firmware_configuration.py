"""Hardware-independent tests for the ESP32's optional sensor contract.

The firmware imports MicroPython modules and performs hardware setup at import
time, so these tests compile only the small functions under test from its AST.
"""
from __future__ import annotations

import ast
import pytest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
FIRMWARE_PATH = REPO_ROOT / "firmware" / "esp32_firmware.py"
SECRET_TEMPLATE_PATH = REPO_ROOT / "firmware" / "neurosense_secrets.example.py"


def _firmware_tree() -> ast.Module:
    return ast.parse(FIRMWARE_PATH.read_text(encoding="utf-8"))


def _module_constant(tree: ast.Module, name: str):
    for node in tree.body:
        if isinstance(node, ast.Assign):
            if any(
                isinstance(target, ast.Name) and target.id == name
                for target in node.targets
            ):
                return ast.literal_eval(node.value)
    raise AssertionError(f"Firmware constant {name!r} was not found.")


def _load_function(tree: ast.Module, name: str, namespace: dict):
    function = next(
        node for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name == name
    )
    isolated_module = ast.Module(body=[function], type_ignores=[])
    code = compile(ast.fix_missing_locations(isolated_module), str(FIRMWARE_PATH), "exec")
    exec(code, namespace)
    return namespace[name]


def test_required_gsr_and_unconfirmed_temperature_remain_safely_disabled_by_default():
    tree = _firmware_tree()

    assert _module_constant(tree, "GSR_SENSOR_ENABLED") is False
    assert _module_constant(tree, "TEMP_SENSOR_ENABLED") is False
    assert _module_constant(tree, "TEMP_SENSOR_MODEL") == ""
    assert _module_constant(tree, "TEMP_SENSOR_I2C_ADDRESS") is None


def test_gsr_adc_is_only_constructed_inside_the_explicit_enable_gate():
    tree = _firmware_tree()
    guarded_initializers = []

    for node in tree.body:
        if isinstance(node, ast.If) and isinstance(node.test, ast.Name):
            if node.test.id != "GSR_SENSOR_ENABLED":
                continue
            guarded_initializers.extend(
                child for child in ast.walk(node)
                if isinstance(child, ast.Call)
                and isinstance(child.func, ast.Name)
                and child.func.id == "ADC"
            )

    assert guarded_initializers, "GSR ADC must be initialized only behind its opt-in flag."


def test_gsr_read_returns_none_only_when_adc_is_unavailable():
    tree = _firmware_tree()

    class UnexpectedADC:
        def read(self):
            raise AssertionError("ADC must not be read when GSR is disabled.")

    read_gsr = _load_function(
        tree,
        "read_gsr",
        {"GSR_SENSOR_ENABLED": False, "gsr_adc": UnexpectedADC()},
    )

    assert read_gsr() is None


def test_primary_gsr_reads_the_configured_adc():
    tree = _firmware_tree()

    class FakeADC:
        def read(self):
            return 1234

    read_gsr = _load_function(
        tree,
        "read_gsr",
        {"GSR_SENSOR_ENABLED": True, "gsr_adc": FakeADC()},
    )

    assert read_gsr() == 1234


def test_sensor_upload_includes_primary_gsr_and_unconfirmed_temperature_null(tmp_path):
    tree = _firmware_tree()
    captured = {}

    def fake_http_request(method, path, payload):
        captured.update({"method": method, "path": path, "payload": payload})
        return 201, "created"

    namespace = _sensor_queue_namespace(
        tmp_path,
        API_PATH="/api/devices/test/readings",
        http_request=fake_http_request,
    )
    _load_sensor_queue_functions(tree, namespace)
    upload = namespace["upload_sensor_reading"]
    metrics = {
        "heart_rate_bpm": 72.0,
        "hrv_ms": 35.0,
        "ibi_ms": [810.0, 830.0, 820.0],
    }

    assert upload(metrics, 1234) == 201
    assert captured["method"] == "POST"
    assert captured["path"] == "/api/devices/test/readings"
    assert captured["payload"]["gsr_raw"] == 1234
    assert captured["payload"]["skin_temperature_c"] is None
    assert captured["payload"]["ibi_ms"] == metrics["ibi_ms"]



def test_primary_gsr_reads_the_configured_adc():
    tree = _firmware_tree()

    class FakeADC:
        def __init__(self):
            self.values = iter([1200, 1234, 1220, 4095, 1210])

        def read(self):
            return next(self.values)

    class FakeTime:
        def __init__(self):
            self.delays = []

        def sleep_ms(self, duration):
            self.delays.append(duration)

    fake_time = FakeTime()
    read_gsr = _load_function(
        tree,
        "read_gsr",
        {
            "GSR_SENSOR_ENABLED": True,
            "GSR_SAMPLES_PER_READING": 5,
            "gsr_adc": FakeADC(),
            "time": fake_time,
        },
    )

    assert read_gsr() == 1220
    assert fake_time.delays == [2, 2, 2, 2]

def test_enabled_gsr_returns_none_for_out_of_range_adc_values():
    tree = _firmware_tree()

    class FakeADC:
        def read(self):
            return 4096

    class FakeTime:
        @staticmethod
        def sleep_ms(_duration):
            pass

    read_gsr = _load_function(
        tree,
        "read_gsr",
        {
            "GSR_SENSOR_ENABLED": True,
            "GSR_SAMPLES_PER_READING": 5,
            "gsr_adc": FakeADC(),
            "time": FakeTime(),
            "print": lambda *args: None,
        },
    )

    assert read_gsr() is None

def test_gsr_can_only_be_enabled_through_private_device_configuration():
    tree = _firmware_tree()
    assignments = [
        node for node in tree.body
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id == "GSR_SENSOR_ENABLED"
            for target in node.targets
        )
    ]
    assert assignments
    assert ast.literal_eval(assignments[0].value) is False

    imports = [
        node for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
        and node.module == "neurosense_secrets"
        and any(alias.name == "GSR_SENSOR_ENABLED" for alias in node.names)
    ]
    assert imports

def test_private_secrets_template_has_placeholders_and_safe_gsr_default():
    source = SECRET_TEMPLATE_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source)
    configured_values = {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    configured_values[target.id] = ast.literal_eval(node.value)

    assert configured_values["WIFI_SSID"] == "YOUR_WIFI_NAME"
    assert configured_values["WIFI_PASSWORD"] == "YOUR_WIFI_PASSWORD"
    assert configured_values["DEVICE_TOKEN"] == "PASTE_NEW_DEVICE_TOKEN_HERE"
    assert configured_values["GSR_SENSOR_ENABLED"] is False
    assert "FIREBASE_SERVICE_ACCOUNT" not in source
    assert "TELEGRAM_BOT_TOKEN" not in source

def test_gsr_enable_requires_a_real_boolean_true():
    tree = _firmware_tree()
    is_enabled = _load_function(
        tree,
        "gsr_enabled_from_private_config",
        {},
    )

    assert is_enabled(True) is True
    assert is_enabled(False) is False
    assert is_enabled("True") is False
    assert is_enabled("False") is False
    assert is_enabled(1) is False

def test_motor_boot_configuration_starts_with_gpio_low():
    tree = _firmware_tree()
    motor_assignment = next(
        node for node in tree.body
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id == "motor"
            for target in node.targets
        )
    )

    assert isinstance(motor_assignment.value, ast.Call)
    assert isinstance(motor_assignment.value.func, ast.Name)
    assert motor_assignment.value.func.id == "Pin"
    keyword_values = {
        item.arg: item.value
        for item in motor_assignment.value.keywords
    }
    assert ast.literal_eval(keyword_values["value"]) == 0


def test_local_haptic_disabled_gate_keeps_motor_low_without_sleeping():
    tree = _firmware_tree()

    class FakeMotor:
        def __init__(self):
            self.values = []

        def value(self, level):
            self.values.append(level)

    class FakeTime:
        @staticmethod
        def sleep_ms(_duration):
            raise AssertionError("Disabled haptics must never energize or sleep.")

    motor = FakeMotor()
    pulse_motor = _load_function(
        tree,
        "pulse_motor",
        {
            "HAPTIC_ENABLED": False,
            "motor": motor,
            "time": FakeTime(),
        },
    )

    pulse_motor(500)

    assert motor.values == [0]


def test_haptic_command_duration_is_clamped_to_100_through_3000_ms(tmp_path):
    import json
    import os

    tree = _firmware_tree()
    calls = []
    pulses = []
    namespace = {
        "HAPTIC_ACK_QUEUE_PATH": str(tmp_path / "haptic-acks.json"),
        "os": os,
        "ujson": json,
    }
    for helper_name in (
        "load_pending_haptic_acks",
        "save_pending_haptic_acks",
        "add_pending_haptic_ack",
        "flush_pending_haptic_acks",
    ):
        _load_function(tree, helper_name, namespace)

    response_body = json.dumps({
        "commands": [
            {"command_id": "short", "duration_ms": 1},
            {"command_id": "long", "duration_ms": 9000},
        ]
    })
    response = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n\r\n" + response_body

    def fake_http_request(method, path, payload=None):
        calls.append((method, path, payload))
        return (200, response if method == "GET" else "HTTP/1.1 200 OK")

    namespace.update({
        "DEVICE_TOKEN": "configured-device-token",
        "COMMAND_PATH": "/api/devices/test/commands",
        "HAPTIC_ENABLED": True,
        "http_request": fake_http_request,
        "pulse_motor": pulses.append,
    })
    poll = _load_function(tree, "poll_and_process_haptic_commands", namespace)

    poll()

    assert pulses == [100, 3000]
    assert [call[0] for call in calls] == ["GET", "POST", "POST"]
    assert calls[1][1] == "/api/devices/test/commands/short/ack"
    assert calls[2][1] == "/api/devices/test/commands/long/ack"


def test_server_haptic_commands_respect_local_disabled_gate(tmp_path):
    import json
    import os

    tree = _firmware_tree()
    motor_values = []
    pulses = []
    namespace = {
        "HAPTIC_ACK_QUEUE_PATH": str(tmp_path / "haptic-acks.json"),
        "os": os,
        "ujson": json,
    }
    for helper_name in (
        "load_pending_haptic_acks",
        "save_pending_haptic_acks",
        "add_pending_haptic_ack",
        "flush_pending_haptic_acks",
    ):
        _load_function(tree, helper_name, namespace)

    response_body = json.dumps({
        "commands": [{"command_id": "ignored", "duration_ms": 500}]
    })
    response = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n\r\n" + response_body

    def fake_http_request(method, path, payload=None):
        return (200, response if method == "GET" else "HTTP/1.1 200 OK")

    namespace.update({
        "DEVICE_TOKEN": "configured-device-token",
        "COMMAND_PATH": "/api/devices/test/commands",
        "HAPTIC_ENABLED": False,
        "http_request": fake_http_request,
        "pulse_motor": pulses.append,
        "motor": type("FakeMotor", (), {
            "value": staticmethod(motor_values.append)
        })(),
    })
    poll = _load_function(tree, "poll_and_process_haptic_commands", namespace)

    poll()

    assert pulses == []
    assert motor_values == [0]



def _valid_firmware_config(**overrides):
    return {
        "WIFI_SSID": "test-network",
        "WIFI_PASSWORD": "test-password",
        "DEVICE_TOKEN": "test-device-token",
        "USE_HTTPS": True,
        "API_PORT": 443,
        "API_HOST": "neurosense-app.onrender.com",
        **overrides,
    }


def test_firmware_configuration_rejects_missing_wifi_ssid():
    tree = _firmware_tree()
    validate = _load_function(
        tree,
        "validate_configuration",
        _valid_firmware_config(WIFI_SSID=""),
    )

    with pytest.raises(RuntimeError, match="WIFI_SSID"):
        validate()


def test_firmware_configuration_rejects_missing_wifi_password():
    tree = _firmware_tree()
    validate = _load_function(
        tree,
        "validate_configuration",
        _valid_firmware_config(WIFI_PASSWORD="YOUR_WIFI_PASSWORD"),
    )

    with pytest.raises(RuntimeError, match="WIFI_PASSWORD"):
        validate()


def test_firmware_configuration_rejects_unpaired_device_token():
    tree = _firmware_tree()
    validate = _load_function(
        tree,
        "validate_configuration",
        _valid_firmware_config(DEVICE_TOKEN="PASTE_NEW_DEVICE_TOKEN_HERE"),
    )

    with pytest.raises(RuntimeError, match="one-time device token"):
        validate()


def test_firmware_configuration_blocks_public_cloud_http_downgrade():
    tree = _firmware_tree()
    validate = _load_function(
        tree,
        "validate_configuration",
        _valid_firmware_config(USE_HTTPS=False),
    )

    with pytest.raises(RuntimeError, match="Plain HTTP is not permitted"):
        validate()


def test_firmware_configuration_requires_standard_cloud_https_port():
    tree = _firmware_tree()
    validate = _load_function(
        tree,
        "validate_configuration",
        _valid_firmware_config(API_PORT=8443),
    )

    with pytest.raises(RuntimeError, match="port 443"):
        validate()


def test_firmware_configuration_allows_verified_cloud_https_and_local_http():
    tree = _firmware_tree()

    cloud_validate = _load_function(
        tree,
        "validate_configuration",
        _valid_firmware_config(),
    )
    cloud_validate()

    local_validate = _load_function(
        tree,
        "validate_configuration",
        _valid_firmware_config(
            USE_HTTPS=False,
            API_HOST="192.168.1.25",
            API_PORT=8000,
        ),
    )
    local_validate()


def test_tls_context_requires_certificate_validation_and_configured_ca_bundle():
    tree = _firmware_tree()
    captured = {}

    class FakeTLSContext:
        def __init__(self):
            self.verify_mode = None

        def load_verify_locations(self, cafile):
            captured["cafile"] = cafile

    class FakeSSL:
        PROTOCOL_TLS_CLIENT = "tls-client"
        CERT_REQUIRED = "certificate-required"

        @staticmethod
        def SSLContext(protocol):
            captured["protocol"] = protocol
            context = FakeTLSContext()
            captured["context"] = context
            return context

    initialize_tls = _load_function(
        tree,
        "initialize_tls",
        {
            "USE_HTTPS": True,
            "CA_CERT_PATH": "/render_ca_bundle.pem",
            "ssl": FakeSSL(),
            "TLS_CONTEXT": None,
        },
    )

    initialize_tls()

    assert captured["protocol"] == FakeSSL.PROTOCOL_TLS_CLIENT
    assert captured["context"].verify_mode == FakeSSL.CERT_REQUIRED
    assert captured["cafile"] == "/render_ca_bundle.pem"


def test_disabling_https_does_not_construct_a_tls_context():
    tree = _firmware_tree()

    class UnexpectedSSL:
        def SSLContext(self, _protocol):
            raise AssertionError("TLS context must not be created for local HTTP.")

    namespace = {
        "USE_HTTPS": False,
        "ssl": UnexpectedSSL(),
        "TLS_CONTEXT": object(),
    }
    initialize_tls = _load_function(tree, "initialize_tls", namespace)

    initialize_tls()

    assert namespace["TLS_CONTEXT"] is None



def test_wifi_reconnect_preserves_an_already_connected_station():
    tree = _firmware_tree()

    class ConnectedStation:
        def isconnected(self):
            return True

        def active(self, _enabled):
            raise AssertionError("A healthy Wi-Fi station must not be reset.")

    station = ConnectedStation()

    def unexpected_reconnect():
        raise AssertionError("A healthy Wi-Fi station must not reconnect.")

    ensure = _load_function(
        tree,
        "ensure_wifi_connected",
        {
            "connect_wifi": unexpected_reconnect,
            "time": type("FakeTime", (), {
                "sleep": staticmethod(lambda _seconds: None)
            })(),
        },
    )

    assert ensure(station) is station


def test_wifi_reconnect_resets_disconnected_station_then_rebuilds_tls():
    tree = _firmware_tree()
    events = []

    class DisconnectedStation:
        def isconnected(self):
            return False

        def active(self, enabled):
            events.append(("active", enabled))

    class FakeTime:
        @staticmethod
        def sleep(seconds):
            events.append(("sleep", seconds))

    replacement = object()

    def fake_connect_wifi():
        events.append(("connect_wifi",))
        return replacement

    ensure = _load_function(
        tree,
        "ensure_wifi_connected",
        {
            "connect_wifi": fake_connect_wifi,
            "time": FakeTime(),
        },
    )

    result = ensure(DisconnectedStation())

    assert result is replacement
    assert events == [
        ("active", False),
        ("sleep", 1),
        ("connect_wifi",),
    ]


def test_wifi_reconnect_reports_failure_instead_of_returning_stale_station():
    tree = _firmware_tree()

    class DisconnectedStation:
        def isconnected(self):
            return False

        def active(self, _enabled):
            pass

    def fail_reconnect():
        raise RuntimeError("Wi-Fi connection failed")

    ensure = _load_function(
        tree,
        "ensure_wifi_connected",
        {
            "connect_wifi": fail_reconnect,
            "time": type("FakeTime", (), {
                "sleep": staticmethod(lambda _seconds: None)
            })(),
        },
    )

    with pytest.raises(RuntimeError, match="Wi-Fi connection failed"):
        ensure(DisconnectedStation())


def test_main_attempts_wifi_reconnect_only_from_oserror_recovery_path():
    tree = _firmware_tree()
    main = next(
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "main"
    )

    oserror_handlers = [
        handler
        for node in ast.walk(main)
        if isinstance(node, ast.Try)
        for handler in node.handlers
        if isinstance(handler.type, ast.Name)
        and handler.type.id == "OSError"
    ]

    assert oserror_handlers, "Firmware main loop must retain its OSError recovery handler."
    assert any(
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "ensure_wifi_connected"
        for handler in oserror_handlers
        for node in ast.walk(handler)
    ), "An OSError must trigger a Wi-Fi link-state check and reconnect attempt."



def _load_class(tree: ast.Module, name: str, namespace: dict):
    cls = next(
        node for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == name
    )
    isolated_module = ast.Module(body=[cls], type_ignores=[])
    code = compile(ast.fix_missing_locations(isolated_module), str(FIRMWARE_PATH), "exec")
    exec(code, namespace)
    return namespace[name]


def test_mpu6050_is_enabled_as_an_optional_shared_i2c_sensor():
    tree = _firmware_tree()
    assert _module_constant(tree, "MPU6050_SENSOR_ENABLED") is True


def test_mpu6050_detects_default_and_alternate_i2c_addresses_and_configures_ranges():
    tree = _firmware_tree()

    class FakeBus:
        def __init__(self, addresses):
            self.addresses = addresses
            self.writes = []

        def scan(self):
            return self.addresses

        def readfrom_mem(self, address, register, count):
            assert register == 0x75
            assert count == 1
            return bytes([0x68])

        def writeto_mem(self, address, register, data):
            self.writes.append((address, register, data[0]))

    class FakeTime:
        @staticmethod
        def sleep_ms(_duration):
            pass

    MPU6050 = _load_class(tree, "MPU6050", {"time": FakeTime()})
    for address in (0x68, 0x69):
        bus = FakeBus([0x57, address])
        sensor = MPU6050(bus)
        assert sensor.address == address
        assert bus.writes == [
            (address, 0x6B, 0x00),
            (address, 0x1A, 0x03),
            (address, 0x1B, 0x00),
            (address, 0x1C, 0x00),
        ]


def test_mpu6050_converts_signed_accelerometer_and_gyroscope_samples():
    tree = _firmware_tree()

    def word(value):
        return int(value & 0xFFFF).to_bytes(2, "big")

    sample = b"".join(
        word(value)
        for value in (
            16384, -8192, 0, 0,  # acceleration + unused temperature
            131, -262, 393,      # gyroscope
        )
    )

    class FakeBus:
        def scan(self):
            return [0x68]

        def writeto_mem(self, _address, _register, _data):
            pass

        def readfrom_mem(self, address, register, count):
            assert address == 0x68
            if register == 0x75:
                assert count == 1
                return bytes([0x68])
            assert register == 0x3B
            assert count == 14
            return sample

    class FakeTime:
        @staticmethod
        def sleep_ms(_duration):
            pass

    MPU6050 = _load_class(tree, "MPU6050", {"time": FakeTime()})
    reading = MPU6050(FakeBus()).read()

    assert reading == {
        "accel_x_g": 1.0,
        "accel_y_g": -0.5,
        "accel_z_g": 0.0,
        "gyro_x_dps": 1.0,
        "gyro_y_dps": -2.0,
        "gyro_z_dps": 3.0,
    }


def test_absent_mpu6050_does_not_block_firmware_startup():
    tree = _firmware_tree()

    class FakeBus:
        def scan(self):
            return [0x57]  # MAX30102 only; no MPU6050 address

    class FakeTime:
        @staticmethod
        def sleep_ms(_duration):
            pass

    MPU6050 = _load_class(tree, "MPU6050", {"time": FakeTime()})
    initialise = _load_function(
        tree,
        "initialize_optional_mpu6050",
        {
            "MPU6050_SENSOR_ENABLED": True,
            "MPU6050": MPU6050,
        },
    )

    assert initialise(FakeBus()) is None


def test_optional_motion_read_returns_none_when_sensor_is_unavailable_or_errors():
    tree = _firmware_tree()

    class FailedSensor:
        def read(self):
            raise OSError("I2C read failed")

    read_motion = _load_function(
        tree,
        "read_optional_motion",
        {},
    )

    assert read_motion(None) is None
    assert read_motion(FailedSensor()) is None


def test_motion_only_firmware_upload_includes_axes_and_keeps_ppg_fields_null(tmp_path):
    tree = _firmware_tree()
    captured = {}

    def fake_http_request(method, path, payload):
        captured.update(method=method, path=path, payload=payload)
        return 201, "created"

    namespace = _sensor_queue_namespace(
        tmp_path,
        API_PATH="/api/devices/test/readings",
        http_request=fake_http_request,
    )
    _load_sensor_queue_functions(tree, namespace)
    upload = namespace["upload_sensor_reading"]
    motion = {
        "accel_x_g": 0.1,
        "accel_y_g": -0.2,
        "accel_z_g": 0.98,
        "gyro_x_dps": 2.5,
        "gyro_y_dps": -1.5,
        "gyro_z_dps": 0.0,
    }

    assert upload(None, None, motion) == 201
    assert captured["method"] == "POST"
    assert captured["path"] == "/api/devices/test/readings"
    assert captured["payload"]["heart_rate_bpm"] is None
    assert captured["payload"]["hrv_ms"] is None
    assert captured["payload"]["ibi_ms"] is None
    assert captured["payload"]["signal_quality"] == "poor"
    for axis, value in motion.items():
        assert captured["payload"][axis] == value


def test_main_initializes_optional_mpu6050_and_uploads_motion_without_ppg():
    tree = _firmware_tree()
    main = next(
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "main"
    )

    calls = [
        node.func.id
        for node in ast.walk(main)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    ]
    assert "initialize_optional_mpu6050" in calls
    assert "read_optional_motion" in calls

    upload_calls = [
        node for node in ast.walk(main)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "upload_sensor_reading"
    ]
    assert upload_calls
    assert any(
        isinstance(node, ast.Name) and node.id == "motion_values"
        for node in ast.walk(upload_calls[0])
    )


def test_mpu6050_firmware_payload_contains_all_six_motion_axes():
    tree = _firmware_tree()
    upload = next(
        node for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "upload_sensor_reading"
    )
    payload_keys = {
        key.value
        for node in ast.walk(upload)
        if isinstance(node, ast.Dict)
        for key in node.keys
        if isinstance(key, ast.Constant) and isinstance(key.value, str)
    }
    assert {
        "accel_x_g", "accel_y_g", "accel_z_g",
        "gyro_x_dps", "gyro_y_dps", "gyro_z_dps",
    }.issubset(payload_keys)



def test_mpu6050_rejects_an_unexpected_who_am_i_chip_identity():
    tree = _firmware_tree()

    class WrongI2CDevice:
        def scan(self):
            return [0x68]

        def readfrom_mem(self, _address, register, _count):
            assert register == 0x75
            return bytes([0x70])

        def writeto_mem(self, _address, _register, _data):
            raise AssertionError("Do not configure an unverified I2C device.")

    class FakeTime:
        @staticmethod
        def sleep_ms(_duration):
            pass

    MPU6050 = _load_class(tree, "MPU6050", {"time": FakeTime()})
    with pytest.raises(RuntimeError, match="Unexpected I2C identity"):
        MPU6050(WrongI2CDevice())


def test_haptic_ack_journal_survives_failures_and_retries_on_next_poll(tmp_path):
    import json
    import os

    tree = _firmware_tree()
    queue_path = str(tmp_path / "haptic-acks.json")
    namespace = {
        "HAPTIC_ACK_QUEUE_PATH": queue_path,
        "COMMAND_PATH": "/api/devices/test/commands",
        "ujson": json,
        "os": os,
    }
    load = _load_function(tree, "load_pending_haptic_acks", namespace)
    _load_function(tree, "save_pending_haptic_acks", namespace)
    add = _load_function(tree, "add_pending_haptic_ack", namespace)
    flush = _load_function(tree, "flush_pending_haptic_acks", namespace)

    add("command-123")
    assert load() == ["command-123"]

    responses = [
        (503, "service unavailable"),
        (200, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n\r\n" + json.dumps({"cloud_sync": "synced"})),
    ]
    calls = []
    def fake_http_request(method, path, payload=None):
        calls.append((method, path, payload))
        return responses.pop(0)

    namespace["http_request"] = fake_http_request
    assert flush() == 0
    assert load() == ["command-123"]

    assert flush() == 1
    assert load() == []
    assert calls == [
        ("POST", "/api/devices/test/commands/command-123/ack", {}),
        ("POST", "/api/devices/test/commands/command-123/ack", {}),
    ]


def test_haptic_command_id_is_persisted_before_motor_pulse(tmp_path):
    import json
    import os

    tree = _firmware_tree()
    queue_path = str(tmp_path / "haptic-acks.json")
    response_body = json.dumps({
        "commands": [{"command_id": "persist-before-pulse", "duration_ms": 250}]
    })
    response = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n\r\n" + response_body
    events = []
    acknowledgement = (
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: application/json\r\n\r\n"
        + json.dumps({"success": True, "status": "acknowledged", "cloud_sync": "synced"})
    )

    def fake_http_request(method, path, payload=None):
        events.append(("http", method, path))
        return (200, response if method == "GET" else acknowledgement)

    def pulse(duration):
        with open(queue_path, "r") as handle:
            saved_ids = json.loads(handle.read())["command_ids"]
        assert "persist-before-pulse" in saved_ids
        events.append(("pulse", duration))

    namespace = {
        "HAPTIC_ACK_QUEUE_PATH": queue_path,
        "COMMAND_PATH": "/api/devices/test/commands",
        "DEVICE_TOKEN": "test-device-token",
        "HAPTIC_ENABLED": True,
        "ujson": json,
        "os": os,
        "http_request": fake_http_request,
        "pulse_motor": pulse,
    }
    for helper_name in (
        "load_pending_haptic_acks",
        "save_pending_haptic_acks",
        "add_pending_haptic_ack",
        "flush_pending_haptic_acks",
    ):
        _load_function(tree, helper_name, namespace)
    poll = _load_function(tree, "poll_and_process_haptic_commands", namespace)
    poll()

    assert ("pulse", 250) in events
    assert json.loads(open(queue_path).read())["command_ids"] == []


def test_duplicate_haptic_delivery_retries_ack_without_a_second_motor_pulse(tmp_path):
    import json
    import os

    tree = _firmware_tree()
    queue_path = str(tmp_path / "haptic-acks.json")
    namespace = {
        "HAPTIC_ACK_QUEUE_PATH": queue_path,
        "COMMAND_PATH": "/api/devices/test/commands",
        "DEVICE_TOKEN": "test-device-token",
        "HAPTIC_ENABLED": True,
        "ujson": json,
        "os": os,
    }
    for helper_name in (
        "load_pending_haptic_acks",
        "save_pending_haptic_acks",
        "add_pending_haptic_ack",
        "flush_pending_haptic_acks",
    ):
        _load_function(tree, helper_name, namespace)
    namespace["add_pending_haptic_ack"]("already-pulsed")
    pulse_calls = []
    response_body = json.dumps({
        "commands": [{"command_id": "already-pulsed", "duration_ms": 300}]
    })
    response = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n\r\n" + response_body
    statuses = [
        (503, "service unavailable"),
        (200, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n\r\n" + json.dumps({"cloud_sync": "synced"})),
    ]
    calls = []

    def fake_http_request(method, path, payload=None):
        calls.append((method, path))
        if method == "GET":
            return 200, response
        return statuses.pop(0)

    namespace.update({
        "http_request": fake_http_request,
        "pulse_motor": pulse_calls.append,
    })
    poll = _load_function(tree, "poll_and_process_haptic_commands", namespace)
    poll()

    assert pulse_calls == []
    assert calls == [
        ("POST", "/api/devices/test/commands/already-pulsed/ack"),
        ("GET", "/api/devices/test/commands"),
        ("POST", "/api/devices/test/commands/already-pulsed/ack"),
    ]
    assert namespace["load_pending_haptic_acks"]() == []


def test_haptic_ack_journal_is_retained_until_cloud_sync_is_confirmed(tmp_path):
    import json
    import os

    tree = _firmware_tree()
    queue_path = str(tmp_path / "haptic-acks.json")
    namespace = {
        "HAPTIC_ACK_QUEUE_PATH": queue_path,
        "COMMAND_PATH": "/api/devices/test/commands",
        "ujson": json,
        "os": os,
    }
    for helper_name in (
        "load_pending_haptic_acks",
        "save_pending_haptic_acks",
        "add_pending_haptic_ack",
        "flush_pending_haptic_acks",
    ):
        _load_function(tree, helper_name, namespace)
    namespace["add_pending_haptic_ack"]("cloud-not-yet-synced")
    replies = [
        (200, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n\r\n" + json.dumps({"cloud_sync": "failed"})),
        (200, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n\r\n" + json.dumps({"cloud_sync": "synced"})),
    ]
    namespace["COMMAND_PATH"] = "/api/devices/test/commands"

    def fake_http_request(method, path, payload=None):
        assert method == "POST"
        return replies.pop(0)

    namespace["http_request"] = fake_http_request
    flush = namespace["flush_pending_haptic_acks"]

    assert flush() == 0
    assert namespace["load_pending_haptic_acks"]() == ["cloud-not-yet-synced"]
    assert flush() == 1
    assert namespace["load_pending_haptic_acks"]() == []


def _sensor_queue_namespace(tmp_path, **overrides):
    import binascii
    import json
    import os
    import time

    return {
        "SENSOR_UPLOAD_QUEUE_PATH": str(tmp_path / "sensor-uploads"),
        "SENSOR_UPLOAD_QUEUE_MAX_ITEMS": 8,
        "SENSOR_UPLOAD_QUEUE_GENERATION": 0,
        "SENSOR_UPLOAD_QUEUE_RETRY_INTERVAL_MS": 10000,
        "API_PATH": "/api/devices/test/readings",
        "ujson": json,
        "os": os,
        "time": time,
        "ubinascii": binascii,
        "machine": type("FakeMachine", (), {
            "unique_id": staticmethod(lambda: b"test-chip")
        })(),
        **overrides,
    }


def _load_sensor_queue_functions(tree, namespace):
    for helper_name in (
        "utc_timestamp_iso",
        "new_sensor_reading_id",
        "load_pending_sensor_uploads",
        "save_pending_sensor_uploads",
        "queue_sensor_upload",
        "flush_pending_sensor_uploads",
        "upload_sensor_reading",
    ):
        _load_function(tree, helper_name, namespace)


def test_sensor_upload_queue_recovers_previous_snapshot_after_interrupted_write(tmp_path):
    import json

    tree = _firmware_tree()
    namespace = _sensor_queue_namespace(tmp_path)
    _load_sensor_queue_functions(tree, namespace)

    first = {"reading_id": "reading-one", "gsr_raw": 1000}
    second = {"reading_id": "reading-two", "gsr_raw": 1100}
    namespace["save_pending_sensor_uploads"]([first])
    namespace["save_pending_sensor_uploads"]([first, second])

    # Generation 2 is slot zero. Simulate power loss while that slot is being
    # written; generation 1 in slot one must remain recoverable.
    with open(namespace["SENSOR_UPLOAD_QUEUE_PATH"] + ".0", "w") as handle:
        handle.write("{truncated")

    restarted = _sensor_queue_namespace(tmp_path)
    _load_sensor_queue_functions(tree, restarted)
    assert restarted["load_pending_sensor_uploads"]() == [first]
    assert restarted["SENSOR_UPLOAD_QUEUE_GENERATION"] == 1


def test_sensor_upload_queue_keeps_fifo_order_until_backend_acknowledges(tmp_path):
    tree = _firmware_tree()
    namespace = _sensor_queue_namespace(tmp_path)
    _load_sensor_queue_functions(tree, namespace)

    first = {"reading_id": "reading-first", "gsr_raw": 1000}
    second = {"reading_id": "reading-second", "gsr_raw": 1100}
    assert namespace["queue_sensor_upload"](first) is True
    assert namespace["queue_sensor_upload"](second) is True

    replies = [503, 201, 201]
    sent_ids = []

    def fake_http_request(method, path, payload):
        assert method == "POST"
        assert path == "/api/devices/test/readings"
        sent_ids.append(payload["reading_id"])
        return replies.pop(0), "response"

    namespace["http_request"] = fake_http_request

    assert namespace["flush_pending_sensor_uploads"](limit=2) == 0
    assert namespace["load_pending_sensor_uploads"]() == [first, second]

    assert namespace["flush_pending_sensor_uploads"](limit=2) == 2
    assert namespace["load_pending_sensor_uploads"]() == []
    assert sent_ids == [
        "reading-first",
        "reading-first",
        "reading-second",
    ]


def test_sensor_upload_queue_never_evicts_oldest_item_when_capacity_is_full(tmp_path):
    tree = _firmware_tree()
    namespace = _sensor_queue_namespace(
        tmp_path,
        SENSOR_UPLOAD_QUEUE_MAX_ITEMS=1,
    )
    _load_sensor_queue_functions(tree, namespace)

    first = {"reading_id": "oldest-reading"}
    second = {"reading_id": "new-reading"}
    assert namespace["queue_sensor_upload"](first) is True
    assert namespace["queue_sensor_upload"](second) is False
    assert namespace["load_pending_sensor_uploads"]() == [first]


def test_failed_sensor_http_upload_is_saved_with_a_stable_reading_id(tmp_path):
    import re

    tree = _firmware_tree()
    calls = []
    namespace = _sensor_queue_namespace(tmp_path)
    _load_sensor_queue_functions(tree, namespace)

    def fake_http_request(method, path, payload):
        # Durability ordering: the exact payload must already be on flash
        # before the first HTTP request is attempted.
        assert namespace["load_pending_sensor_uploads"]() == [dict(payload)]
        calls.append((method, path, dict(payload)))
        return 503, "service unavailable"

    namespace["http_request"] = fake_http_request
    status_code = namespace["upload_sensor_reading"](
        {"heart_rate_bpm": 72.0, "hrv_ms": 35.0, "ibi_ms": [810.0, 830.0, 820.0]},
        1234,
        {"accel_x_g": 0.1},
    )

    assert status_code == 202
    assert len(calls) == 1
    queued = namespace["load_pending_sensor_uploads"]()
    assert len(queued) == 1
    assert re.fullmatch(r"[0-9a-f]{16,64}", queued[0]["reading_id"])
    assert queued[0]["gsr_raw"] == 1234
    assert queued[0]["accel_x_g"] == 0.1
    assert queued[0]["timestamp"].endswith("+00:00")


def test_firmware_main_retries_persistent_sensor_queue_after_startup():
    tree = _firmware_tree()
    main = next(
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "main"
    )
    calls = {
        node.func.id
        for node in ast.walk(main)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }
    assert "load_pending_sensor_uploads" in calls
    assert "flush_pending_sensor_uploads" in calls



def test_successful_sensor_upload_is_removed_only_after_backend_ack(tmp_path):
    tree = _firmware_tree()
    namespace = _sensor_queue_namespace(tmp_path)
    _load_sensor_queue_functions(tree, namespace)

    def fake_http_request(method, path, payload):
        assert method == "POST"
        assert namespace["load_pending_sensor_uploads"]() == [dict(payload)]
        return 201, "created"

    namespace["http_request"] = fake_http_request
    status_code = namespace["upload_sensor_reading"](
        {"heart_rate_bpm": 70.0, "hrv_ms": 36.0, "ibi_ms": [800.0, 820.0, 810.0]},
        1250,
    )

    assert status_code == 201
    assert namespace["load_pending_sensor_uploads"]() == []



def test_gsr_temperature_acceptance_protocol_requires_identified_parts_and_independent_validation():
    guide_path = REPO_ROOT / "docs" / "GSR_TEMPERATURE_CALIBRATION_ACCEPTANCE.md"
    guide = guide_path.read_text(encoding="utf-8")

    assert "No confirmed GSR module make/model" in guide
    assert "exact sensor part number" in guide
    assert "GSR_SENSOR_ENABLED = False" in guide
    assert "TEMP_SENSOR_ENABLED = False" in guide
    assert "independent standards" in guide
    assert "reference validation" in guide
    assert "Do not choose a DS18B20, MLX90614, TMP117" in guide
    assert "BLOCKED" in guide


def test_max30205_requires_explicit_model_address_and_no_max30102_conflict():
    tree = _firmware_tree()
    validate = _load_function(tree, "temperature_sensor_config_is_valid", {})

    assert validate(False, "MAX30205", 0x48) is False
    assert validate(True, "MAX30205", 0x48) is True
    assert validate(True, "LM35", 0x48) is False
    assert validate(True, "MAX30205", "0x48") is False
    assert validate(True, "MAX30205", True) is False
    assert validate(True, "MAX30205", 0x57) is False
    assert validate(True, "MAX30205", 0x60) is False


def test_max30205_reads_signed_fixed_point_temperature_from_i2c():
    tree = _firmware_tree()
    calls = []

    class FakeI2C:
        def scan(self):
            return [0x48]

        def readfrom_mem(self, address, register, count):
            calls.append((address, register, count))
            return bytes([0x21, 0x40])  # 0x2140 / 256 = 33.25 °C

    driver = _load_class(
        tree,
        "MAX30205",
        {"MAX30102_ADDRESS": 0x57, "MAX30205_TEMP_REGISTER": 0x00},
    )
    sensor = driver(FakeI2C(), 0x48)

    assert sensor.read_celsius() == 33.25
    assert calls == [(0x48, 0x00, 2)]


def test_max30205_rejects_missing_device_and_out_of_range_temperature():
    tree = _firmware_tree()

    class MissingI2C:
        def scan(self):
            return [0x57]

    driver = _load_class(
        tree,
        "MAX30205",
        {"MAX30102_ADDRESS": 0x57, "MAX30205_TEMP_REGISTER": 0x00},
    )
    with pytest.raises(OSError, match="not detected"):
        driver(MissingI2C(), 0x48)

    class InvalidTemperatureI2C:
        def scan(self):
            return [0x48]

        def readfrom_mem(self, address, register, count):
            return bytes([0x33, 0x00])  # 51 °C; outside MAX30205 operating range.

    sensor = driver(InvalidTemperatureI2C(), 0x48)
    with pytest.raises(ValueError, match="0–50"):
        sensor.read_celsius()


def test_max30205_temperature_adapter_returns_none_when_sensor_is_unavailable():
    tree = _firmware_tree()
    read_temperature = _load_function(
        tree,
        "read_optional_skin_temperature",
        {"print": lambda *args: None},
    )
    assert read_temperature(None) is None

    class FailedSensor:
        def read_celsius(self):
            raise OSError("I2C bus error")

    assert read_temperature(FailedSensor()) is None


def test_max30205_candidate_is_disabled_in_the_private_secrets_template():
    source = SECRET_TEMPLATE_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source)
    values = {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    values[target.id] = ast.literal_eval(node.value)

    assert values["TEMP_SENSOR_ENABLED"] is False
    assert values["TEMP_SENSOR_MODEL"] == ""
    assert values["TEMP_SENSOR_I2C_ADDRESS"] is None


def test_max30205_integration_remains_optional_and_supplies_live_value_to_upload():
    tree = _firmware_tree()
    main = next(
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "main"
    )
    calls = [
        node for node in ast.walk(main)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "upload_sensor_reading"
    ]
    assert len(calls) == 1
    assert len(calls[0].args) == 4
    assert isinstance(calls[0].args[3], ast.Name)
    assert calls[0].args[3].id == "skin_temperature_c"

    main_calls = {
        node.func.id
        for node in ast.walk(main)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }
    assert "initialize_optional_temperature_sensor" in main_calls
    assert "read_optional_skin_temperature" in main_calls
