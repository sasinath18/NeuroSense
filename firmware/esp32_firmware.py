
"""
NeuroSense - ESP32 Wearable Firmware
Board: ESP32 DevKit V1
Framework: MicroPython

Sensors:
    MAX30102 - Wrist PPG (BVP)
    GSR      - Analog skin conductance module
    TEMP     - Optional; currently disabled

Communication:
    ESP32 -> Wi-Fi -> NeuroSense FastAPI backend

Safety:
    Motor stays OFF by default.
    Do not connect a vibration motor directly to GPIO.
    Do not use localhost as the ESP32 backend address.
"""

import network
import machine
import socket
import time
import ujson
import math
import ssl
import ntptime
import os
import ubinascii

from machine import Pin, I2C, ADC

# Optional untracked local secrets file. Never commit real credentials.
try:
    from neurosense_secrets import WIFI_SSID, WIFI_PASSWORD, DEVICE_TOKEN
except ImportError:
    WIFI_SSID = "YOUR_WIFI_NAME"
    WIFI_PASSWORD = "YOUR_WIFI_PASSWORD"
    DEVICE_TOKEN = "PASTE_NEW_DEVICE_TOKEN_HERE"


# ============================================================
# 1. USER CONFIGURATION
# ============================================================

# Production defaults target the NeuroSense Render service over HTTPS.
# For local bench tests set USE_HTTPS=False and use your laptop IP/port.
API_HOST = "neurosense-app.onrender.com"
API_PORT = 443
USE_HTTPS = True
CA_CERT_PATH = "/render_ca_bundle.pem"

DEVICE_ID = "neurosense-esp32-01"
DEVICE_TOKEN_HEADER = "X-Device-Token"
API_PATH = "/api/devices/{}/readings".format(DEVICE_ID)
COMMAND_PATH = "/api/devices/{}/commands".format(DEVICE_ID)
COMMAND_POLL_INTERVAL_MS = 1000
HAPTIC_ACK_QUEUE_PATH = "neurosense_haptic_ack_queue.json"
SENSOR_UPLOAD_QUEUE_PATH = "neurosense_sensor_upload_queue"
SENSOR_UPLOAD_QUEUE_MAX_ITEMS = 720  # One hour at the normal five-second sample interval.
SENSOR_UPLOAD_QUEUE_RETRY_INTERVAL_MS = 10000
SENSOR_UPLOAD_QUEUE_GENERATION = 0
TLS_CONTEXT = None

# Sensor upload interval
UPLOAD_INTERVAL_MS = 5000

# MAX30102 sample rate
PPG_SAMPLE_RATE = 100

# Physical sensor pins
I2C_SDA_PIN = 21
I2C_SCL_PIN = 22
GSR_PIN = 34
MOTOR_PIN = 25

def gsr_enabled_from_private_config(value):
    """Enable GSR only for an actual Python boolean True in the private config."""
    return value is True


# GSR is a required primary sensor in the NeuroSense hardware design.
# Keep ADC acquisition disabled by default until the selected module, electrode
# wiring, output voltage and calibration have been checked on the actual board.
# Set GSR_SENSOR_ENABLED = True in the private neurosense_secrets.py file only
# after confirming the module output is safe for ESP32 GPIO34 (ADC1 input).
GSR_SENSOR_ENABLED = False
try:
    from neurosense_secrets import GSR_SENSOR_ENABLED as _configured_gsr_sensor_enabled
    GSR_SENSOR_ENABLED = gsr_enabled_from_private_config(_configured_gsr_sensor_enabled)
    if _configured_gsr_sensor_enabled is not False and not GSR_SENSOR_ENABLED:
        print("Invalid GSR_SENSOR_ENABLED setting; expected True/False. GSR remains disabled.")
except ImportError:
    pass

# Median of five 12-bit ADC samples reduces short spikes in the raw channel.
# This remains raw ADC data; it is not calibrated EDA in microsiemens.
GSR_SAMPLES_PER_READING = 5

# The latest shopping list names MAX30205 as an optional skin-temperature
# candidate, but the exact breakout, address straps and purchased part are not
# yet verified. Keep acquisition disabled until the physical module is checked.
TEMP_SENSOR_ENABLED = False
TEMP_SENSOR_MODEL = ""
TEMP_SENSOR_I2C_ADDRESS = None


def temperature_sensor_config_is_valid(enabled, model, address):
    """Fail closed unless an explicitly configured MAX30205 address is safe."""
    if enabled is not True or model != "MAX30205":
        return False
    if isinstance(address, bool) or not isinstance(address, int):
        return False
    # MAX30205 addresses are 7-bit; 0x57 is occupied by the MAX30102.
    return 0x40 <= address <= 0x5F and address != 0x57


try:
    from neurosense_secrets import (
        TEMP_SENSOR_ENABLED as _configured_temp_sensor_enabled,
        TEMP_SENSOR_MODEL as _configured_temp_sensor_model,
        TEMP_SENSOR_I2C_ADDRESS as _configured_temp_sensor_i2c_address,
    )
    TEMP_SENSOR_MODEL = _configured_temp_sensor_model
    TEMP_SENSOR_I2C_ADDRESS = _configured_temp_sensor_i2c_address
    TEMP_SENSOR_ENABLED = temperature_sensor_config_is_valid(
        _configured_temp_sensor_enabled,
        TEMP_SENSOR_MODEL,
        TEMP_SENSOR_I2C_ADDRESS,
    )
    if _configured_temp_sensor_enabled is True and not TEMP_SENSOR_ENABLED:
        print(
            "Invalid temperature sensor configuration; expected enabled MAX30205 "
            "with an explicit 7-bit I2C address that does not conflict with MAX30102."
        )
except ImportError:
    # Older private secrets files do not contain temperature settings.
    # Treat missing configuration as disabled, never as an implicit enable.
    pass

# MPU6050 shares the ESP32 I2C bus with the MAX30102. It is optional at boot:
# an absent/unwired module must not stop the PPG wearable from starting.
MPU6050_SENSOR_ENABLED = True

# Enable only after the Wi-Fi, TLS CA bundle and device token are configured.
SEND_SENSOR_DATA = True

# The motor GPIO remains LOW at boot. A short vibration is allowed only
# after an authenticated, server-queued command (the server checks the
# signed-in user's current haptic preference before delivery).
HAPTIC_ENABLED = True


# ============================================================
# 2. MAX30102 REGISTER DEFINITIONS
# ============================================================

MAX30102_ADDRESS = 0x57

# MAX30205 uses a 7-bit I2C address selected by its A0/A1/A2 strap pins.
# The configured address must be explicit; 0x57 is reserved by MAX30102 here.
MAX30205_TEMP_REGISTER = 0x00


class MAX30205:
    """Optional MAX30205 human-body temperature IC; no automatic address guessing."""

    def __init__(self, bus, address):
        if (
            isinstance(address, bool)
            or not isinstance(address, int)
            or not 0x40 <= address <= 0x5F
            or address == MAX30102_ADDRESS
        ):
            raise ValueError("MAX30205 requires a valid, non-conflicting 7-bit I2C address.")
        self.i2c = bus
        self.address = address
        if self.address not in self.i2c.scan():
            raise OSError("Configured MAX30205 address was not detected on the I2C bus.")

    def read_celsius(self):
        raw = self.i2c.readfrom_mem(self.address, MAX30205_TEMP_REGISTER, 2)
        if raw is None or len(raw) != 2:
            raise OSError("MAX30205 returned an incomplete temperature register.")

        value = (raw[0] << 8) | raw[1]
        if value & 0x8000:
            value -= 0x10000

        # MAX30205 TEMP is signed two's-complement with 1/256 °C per LSB.
        temperature_c = value / 256.0
        if temperature_c < 0.0 or temperature_c > 50.0:
            raise ValueError("MAX30205 reading is outside its 0–50 °C operating range.")
        return temperature_c


def initialize_optional_temperature_sensor(bus):
    """Initialise only a specifically configured MAX30205; otherwise stay disabled."""
    if not TEMP_SENSOR_ENABLED:
        return None
    try:
        sensor = MAX30205(bus, TEMP_SENSOR_I2C_ADDRESS)
        print("MAX30205 detected at I2C address 0x{:02X}.".format(sensor.address))
        return sensor
    except Exception as error:
        print("Temperature sensor unavailable; readings remain null:", error)
        return None


def read_optional_skin_temperature(sensor):
    """Return a fresh MAX30205 value or None; never synthesize a fallback value."""
    if sensor is None:
        return None
    try:
        temperature_c = float(sensor.read_celsius())
        if temperature_c != temperature_c or temperature_c < 0.0 or temperature_c > 50.0:
            return None
        return round(temperature_c, 2)
    except Exception as error:
        print("Skin-temperature sample unavailable:", error)
        return None


REG_INT_STATUS_1 = 0x00
REG_FIFO_WRITE_PTR = 0x04
REG_FIFO_OVERFLOW = 0x05
REG_FIFO_READ_PTR = 0x06
REG_FIFO_DATA = 0x07
REG_FIFO_CONFIG = 0x08
REG_MODE_CONFIG = 0x09
REG_SPO2_CONFIG = 0x0A
REG_LED1_PA = 0x0C
REG_LED2_PA = 0x0D
REG_PART_ID = 0xFF


# ============================================================
# 3. HARDWARE INITIALIZATION
# ============================================================

print("\n===================================")
print("       NEUROSENSE ESP32")
print("===================================")


# Main motor output.
# Keep motor OFF during startup.

motor = Pin(
    MOTOR_PIN,
    Pin.OUT,
    value=0
)


# Required GSR channel. It stays disabled unless the private device
# configuration explicitly enables it after the hardware safety/calibration
# checks. A missing or faulty GSR input must not prevent PPG from starting.
gsr_adc = None

if GSR_SENSOR_ENABLED:
    try:
        gsr_adc = ADC(Pin(GSR_PIN))
        gsr_adc.atten(ADC.ATTN_11DB)
        try:
            gsr_adc.width(ADC.WIDTH_12BIT)
        except AttributeError:
            pass
        print("GSR ADC configured on GPIO{} (raw 12-bit only).".format(GSR_PIN))
    except Exception as error:
        gsr_adc = None
        GSR_SENSOR_ENABLED = False
        print("GSR ADC unavailable; continuing without GSR readings:", error)
else:
    print("GSR is a required channel but acquisition is not configured yet.")


# I2C initialization

i2c = I2C(
    0,
    scl=Pin(I2C_SCL_PIN),
    sda=Pin(I2C_SDA_PIN),
    freq=400000
)


# ============================================================
# 4. MAX30102 DRIVER
# ============================================================

class MAX30102:

    def __init__(self, bus):

        self.i2c = bus
        self.address = MAX30102_ADDRESS

        devices = self.i2c.scan()

        if self.address not in devices:

            raise RuntimeError(
                "MAX30102 not detected at I2C address 0x57"
            )

        print("MAX30102 detected.")

        self.initialize()


    def write_register(
        self,
        register,
        value
    ):

        self.i2c.writeto_mem(
            self.address,
            register,
            bytes([value])
        )


    def read_register(self, register):

        return self.i2c.readfrom_mem(
            self.address,
            register,
            1
        )[0]


    def initialize(self):

        # Software reset

        self.write_register(
            REG_MODE_CONFIG,
            0x40
        )

        time.sleep_ms(100)

        # Clear FIFO pointers

        self.write_register(
            REG_FIFO_WRITE_PTR,
            0x00
        )

        self.write_register(
            REG_FIFO_OVERFLOW,
            0x00
        )

        self.write_register(
            REG_FIFO_READ_PTR,
            0x00
        )

        # FIFO averaging and rollover

        self.write_register(
            REG_FIFO_CONFIG,
            0x5F
        )

        # SpO2 mode
        # ADC range: 4096
        # Sample rate: 100 Hz
        # Pulse width: 411 microseconds

        self.write_register(
            REG_SPO2_CONFIG,
            0x27
        )

        # Red and IR LED current

        self.write_register(
            REG_LED1_PA,
            0x1F
        )

        self.write_register(
            REG_LED2_PA,
            0x1F
        )

        # Enable SpO2 mode

        self.write_register(
            REG_MODE_CONFIG,
            0x03
        )

        time.sleep_ms(100)

        print("MAX30102 initialized.")


    def read_available_samples(self):

        write_pointer = (
            self.read_register(
                REG_FIFO_WRITE_PTR
            ) & 0x1F
        )

        read_pointer = (
            self.read_register(
                REG_FIFO_READ_PTR
            ) & 0x1F
        )

        available = (
            write_pointer - read_pointer
        ) & 0x1F

        results = []

        for _ in range(available):

            raw = self.i2c.readfrom_mem(
                self.address,
                REG_FIFO_DATA,
                6
            )

            # Three bytes Red + three bytes IR

            red = (
                (raw[0] << 16)
                | (raw[1] << 8)
                | raw[2]
            ) & 0x3FFFF

            infrared = (
                (raw[3] << 16)
                | (raw[4] << 8)
                | raw[5]
            ) & 0x3FFFF

            results.append(
                {
                    "red": red,
                    "ir": infrared
                }
            )

        return results


# ============================================================
# 5. MPU6050 MOTION SENSOR
# ============================================================

class MPU6050:
    """Optional 6-axis motion sensor on the shared I2C bus.

    The default ranges are ±2 g and ±250 degrees/second. Values are
    telemetry only; they are deliberately excluded from stress inference.
    """

    ADDRESS_CANDIDATES = (0x68, 0x69)
    REG_CONFIG = 0x1A
    REG_GYRO_CONFIG = 0x1B
    REG_ACCEL_CONFIG = 0x1C
    REG_ACCEL_XOUT_H = 0x3B
    REG_PWR_MGMT_1 = 0x6B
    REG_WHO_AM_I = 0x75
    ACCEL_LSB_PER_G = 16384.0
    GYRO_LSB_PER_DPS = 131.0

    def __init__(self, bus):
        self.i2c = bus
        devices = bus.scan()
        self.address = next(
            (address for address in self.ADDRESS_CANDIDATES if address in devices),
            None,
        )
        if self.address is None:
            raise RuntimeError("MPU6050 not detected at I2C address 0x68/0x69")

        identity = self.i2c.readfrom_mem(
            self.address,
            self.REG_WHO_AM_I,
            1,
        )[0]
        if (identity & 0x7E) != 0x68:
            raise RuntimeError(
                "Unexpected I2C identity 0x{:02X}; MPU6050 WHO_AM_I must be 0x68".format(identity)
            )

        # Wake the device and select known, conservative measurement ranges.
        self.i2c.writeto_mem(self.address, self.REG_PWR_MGMT_1, bytes([0x00]))
        self.i2c.writeto_mem(self.address, self.REG_CONFIG, bytes([0x03]))
        self.i2c.writeto_mem(self.address, self.REG_GYRO_CONFIG, bytes([0x00]))
        self.i2c.writeto_mem(self.address, self.REG_ACCEL_CONFIG, bytes([0x00]))
        time.sleep_ms(100)
        print("MPU6050 detected at I2C address 0x{:02X}.".format(self.address))

    @staticmethod
    def _signed_word(high, low):
        value = (high << 8) | low
        return value - 65536 if value & 0x8000 else value

    def read(self):
        raw = self.i2c.readfrom_mem(
            self.address,
            self.REG_ACCEL_XOUT_H,
            14,
        )
        if len(raw) != 14:
            raise OSError("MPU6050 returned an incomplete 14-byte sample")

        accel = [
            self._signed_word(raw[0], raw[1]),
            self._signed_word(raw[2], raw[3]),
            self._signed_word(raw[4], raw[5]),
        ]
        gyro = [
            self._signed_word(raw[8], raw[9]),
            self._signed_word(raw[10], raw[11]),
            self._signed_word(raw[12], raw[13]),
        ]

        return {
            "accel_x_g": round(accel[0] / self.ACCEL_LSB_PER_G, 4),
            "accel_y_g": round(accel[1] / self.ACCEL_LSB_PER_G, 4),
            "accel_z_g": round(accel[2] / self.ACCEL_LSB_PER_G, 4),
            "gyro_x_dps": round(gyro[0] / self.GYRO_LSB_PER_DPS, 2),
            "gyro_y_dps": round(gyro[1] / self.GYRO_LSB_PER_DPS, 2),
            "gyro_z_dps": round(gyro[2] / self.GYRO_LSB_PER_DPS, 2),
        }


def initialize_optional_mpu6050(bus):
    """Start MPU6050 when present; keep the main PPG sensor usable if absent."""
    if not MPU6050_SENSOR_ENABLED:
        print("MPU6050 acquisition is disabled.")
        return None

    try:
        return MPU6050(bus)
    except Exception as error:
        print("MPU6050 unavailable; continuing without motion telemetry:", error)
        return None


def read_optional_motion(motion_sensor):
    if motion_sensor is None:
        return None
    try:
        return motion_sensor.read()
    except OSError as error:
        print("MPU6050 sample unavailable:", error)
        return None


# ============================================================
# 6. WIFI CONNECTION
# ============================================================

def initialize_tls():
    """Create a certificate-verifying TLS context; never silently downgrade."""
    global TLS_CONTEXT
    if not USE_HTTPS:
        TLS_CONTEXT = None
        return
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    context.verify_mode = ssl.CERT_REQUIRED
    context.load_verify_locations(cafile=CA_CERT_PATH)
    TLS_CONTEXT = context


def validate_configuration():
    """Fail fast when local secrets or the cloud transport are not configured."""
    if not WIFI_SSID or WIFI_SSID == "YOUR_WIFI_NAME":
        raise RuntimeError(
            "Configure WIFI_SSID in neurosense_secrets.py before starting."
        )
    if not WIFI_PASSWORD or WIFI_PASSWORD == "YOUR_WIFI_PASSWORD":
        raise RuntimeError(
            "Configure WIFI_PASSWORD in neurosense_secrets.py before starting."
        )
    if not DEVICE_TOKEN or DEVICE_TOKEN == "PASTE_NEW_DEVICE_TOKEN_HERE":
        raise RuntimeError(
            "Pair this ESP32 in NeuroSense and configure its one-time device token."
        )
    if USE_HTTPS and API_PORT != 443:
        raise RuntimeError(
            "Cloud HTTPS must use port 443. Do not weaken TLS for deployment."
        )
    if not USE_HTTPS and API_HOST == "neurosense-app.onrender.com":
        raise RuntimeError(
            "Plain HTTP is not permitted for the public NeuroSense service."
        )


def connect_wifi():

    print("\nConnecting to Wi-Fi...")

    wlan = network.WLAN(
        network.STA_IF
    )

    wlan.active(True)

    if not wlan.isconnected():

        wlan.connect(
            WIFI_SSID,
            WIFI_PASSWORD
        )

        timeout = 25

        while (
            not wlan.isconnected()
            and timeout > 0
        ):

            print("Waiting for Wi-Fi...")

            time.sleep(1)

            timeout -= 1

    if not wlan.isconnected():

        raise RuntimeError(
            "Wi-Fi connection failed. Check SSID and password."
        )

    print("Wi-Fi connected.")

    if USE_HTTPS:
        try:
            # Certificate validation requires a correctly set RTC.
            ntptime.settime()
            initialize_tls()
            print("Verified HTTPS is ready.")
        except Exception as error:
            raise RuntimeError(
                "Verified HTTPS setup failed. Check SSL support and CA bundle: {}".format(error)
            )

    print(
        "ESP32 IP:",
        wlan.ifconfig()[0]
    )

    print(
        "Backend address:",
        API_HOST,
        API_PORT
    )

    return wlan


def ensure_wifi_connected(wlan):
    """Reconnect the station after a link drop without resetting a healthy link."""
    if wlan is not None and wlan.isconnected():
        return wlan

    print("Wi-Fi link is down. Reconnecting the ESP32 station...")

    if wlan is not None:
        try:
            wlan.active(False)
            time.sleep(1)
        except Exception as error:
            print("Could not reset the previous Wi-Fi interface:", error)

    # connect_wifi() also refreshes device time and rebuilds verified TLS.
    return connect_wifi()


# ============================================================
# 6. PULSE AND HRV FEATURE EXTRACTION
# ============================================================

ir_samples = []

last_ibi_values = []


def estimate_pulse(samples):

    if len(samples) < 900:

        return None

    segment = samples[-1000:]

    minimum = min(segment)
    maximum = max(segment)

    amplitude = maximum - minimum

    # Weak or flat PPG signal

    if amplitude < 30 or maximum < 5000:

        return None

    threshold = (
        minimum + amplitude * 0.55
    )

    peaks = []

    last_peak = -1000

    # Simple exploratory peak detector.
    # Real signal quality must be validated on the wrist.

    for i in range(
        1,
        len(segment) - 1
    ):

        is_peak = (
            segment[i] > segment[i - 1]
            and segment[i] >= segment[i + 1]
            and segment[i] > threshold
        )

        if (
            is_peak
            and (i - last_peak) >= 30
        ):

            peaks.append(i)

            last_peak = i

    if len(peaks) < 4:

        return None

    ibi_values = []

    for i in range(
        1,
        len(peaks)
    ):

        interval_samples = (
            peaks[i] - peaks[i - 1]
        )

        interval_ms = (
            interval_samples
            * 1000.0
            / PPG_SAMPLE_RATE
        )

        # Exploratory physiological limits

        if (
            300 <= interval_ms <= 1500
        ):

            ibi_values.append(
                interval_ms
            )

    if len(ibi_values) < 3:

        return None

    sorted_ibi = sorted(
        ibi_values
    )

    median_ibi = sorted_ibi[
        len(sorted_ibi) // 2
    ]

    heart_rate = (
        60000.0 / median_ibi
    )

    if not (
        40 <= heart_rate <= 180
    ):

        return None

    # RMSSD from successive beat intervals

    differences = []

    for i in range(
        1,
        len(ibi_values)
    ):

        differences.append(
            ibi_values[i]
            - ibi_values[i - 1]
        )

    if not differences:

        return None

    rmssd = math.sqrt(
        sum(
            value * value
            for value in differences
        ) / len(differences)
    )

    # This HRV estimate is preliminary.
    # 64 Hz WESAD training data and real device
    # measurements require validation before deployment.

    return {
        "heart_rate_bpm": round(
            heart_rate,
            2
        ),

        "hrv_ms": round(
            rmssd,
            2
        ),

        "ibi_ms": [
            round(value, 2)
            for value in ibi_values
        ]
    }


# ============================================================
# 7. GSR READING
# ============================================================

def read_gsr():
    """Return a median raw ADC sample; never label it as calibrated conductance."""
    if not GSR_SENSOR_ENABLED or gsr_adc is None:
        return None

    samples = []
    try:
        for index in range(GSR_SAMPLES_PER_READING):
            value = int(gsr_adc.read())
            if value < 0 or value > 4095:
                raise ValueError("GSR ADC value must be within the 12-bit range.")
            samples.append(value)
            if index + 1 < GSR_SAMPLES_PER_READING:
                time.sleep_ms(2)
    except Exception as error:
        print("GSR sample unavailable:", error)
        return None

    samples.sort()
    return samples[len(samples) // 2]


# ============================================================
# 8. SIMPLE HTTP REQUEST
# ============================================================

def http_request(
    method,
    path,
    payload=None
):

    if API_HOST in ("192.168.1.100", "YOUR_RENDER_HOST"):
        raise ValueError("Set API_HOST to the NeuroSense backend host.")

    if DEVICE_TOKEN == "PASTE_NEW_DEVICE_TOKEN_HERE":
        raise ValueError("Pair the ESP32 and configure its one-time device token.")

    address = socket.getaddrinfo(API_HOST, API_PORT)[0][-1]
    raw_connection = socket.socket()
    raw_connection.settimeout(12)
    connection = raw_connection

    try:
        raw_connection.connect(address)
        if USE_HTTPS:
            if TLS_CONTEXT is None:
                raise RuntimeError("Verified TLS is not initialized.")
            connection = TLS_CONTEXT.wrap_socket(
                raw_connection,
                server_hostname=API_HOST
            )

        headers = {

            "Host": "{}:{}".format(
                API_HOST,
                API_PORT
            ),

            "Connection": "close",

            "Content-Type": "application/json",

            "Accept": "application/json"
        }

        # Device API requires X-Device-Token, not Authorization.
        if DEVICE_TOKEN and DEVICE_TOKEN != "PASTE_NEW_DEVICE_TOKEN_HERE":
            headers[DEVICE_TOKEN_HEADER] = DEVICE_TOKEN

        body = ""

        if payload is not None:

            body = ujson.dumps(payload)

            headers["Content-Length"] = str(
                len(body.encode())
            )

        request = (
            "{} {} HTTP/1.1\r\n".format(
                method,
                path
            )
        )

        for key, value in headers.items():

            request += "{}: {}\r\n".format(
                key,
                value
            )

        request += "\r\n"
        request += body
        encoded_request = request.encode()

        if USE_HTTPS:
            connection.write(encoded_request)
        else:
            connection.send(encoded_request)

        response = b""
        while True:
            chunk = connection.read(1024) if USE_HTTPS else connection.recv(1024)
            if not chunk:
                break
            response += chunk

        response_text = response.decode(
            "utf-8",
            "ignore"
        )

        first_line = response_text.split(
            "\r\n",
            1
        )[0]

        print(
            "Backend response:",
            first_line
        )

        parts = first_line.split()

        status_code = int(
            parts[1]
        ) if len(parts) >= 2 else 0

        return (
            status_code,
            response_text
        )

    finally:
        try:
            connection.close()
        except Exception:
            pass
        if connection is not raw_connection:
            try:
                raw_connection.close()
            except Exception:
                pass


# ============================================================
# 9. PERSISTENT SENSOR UPLOAD QUEUE
# ============================================================

def utc_timestamp_iso():
    """Capture one UTC timestamp; it remains unchanged in the retry queue."""
    parts = time.gmtime()
    return "{:04d}-{:02d}-{:02d}T{:02d}:{:02d}:{:02d}+00:00".format(
        parts[0], parts[1], parts[2], parts[3], parts[4], parts[5]
    )


def new_sensor_reading_id():
    """Create a stable 128-bit idempotency key for one captured sensor sample."""
    try:
        return ubinascii.hexlify(os.urandom(16)).decode()
    except Exception:
        # Older MicroPython builds may not expose os.urandom. The chip ID plus
        # monotonic tick is unique per device/sample interval and contains no secret.
        chip_id = ubinascii.hexlify(machine.unique_id()).decode()
        return (chip_id + "{:08x}".format(time.ticks_ms() & 0xffffffff))[-64:]


def load_pending_sensor_uploads():
    """Read the newest valid alternating queue snapshot after a reset."""
    global SENSOR_UPLOAD_QUEUE_GENERATION

    newest_generation = -1
    newest_items = []
    for slot in (0, 1):
        path = SENSOR_UPLOAD_QUEUE_PATH + "." + str(slot)
        try:
            with open(path, "r") as handle:
                record = ujson.loads(handle.read())
            if (
                not isinstance(record, dict)
                or record.get("version") != 1
                or not isinstance(record.get("generation"), int)
                or not isinstance(record.get("items"), list)
            ):
                continue
            generation = record["generation"]
            items = record["items"]
            if generation < 0 or len(items) > SENSOR_UPLOAD_QUEUE_MAX_ITEMS:
                continue
            if any(
                not isinstance(item, dict)
                or not isinstance(item.get("reading_id"), str)
                or not item.get("reading_id")
                for item in items
            ):
                continue
            if generation > newest_generation:
                newest_generation = generation
                newest_items = items
        except (OSError, ValueError, TypeError):
            # A torn/corrupt newest slot is ignored; the other slot still holds
            # the previous complete snapshot.
            continue

    SENSOR_UPLOAD_QUEUE_GENERATION = max(0, newest_generation)
    return newest_items


def save_pending_sensor_uploads(items):
    """Commit a queue snapshot to alternating files to survive interrupted writes.

    The previous generation is never overwritten by the same save. If power is
    lost while writing one slot, the other slot remains a valid prior snapshot.
    """
    global SENSOR_UPLOAD_QUEUE_GENERATION

    if len(items) > SENSOR_UPLOAD_QUEUE_MAX_ITEMS:
        raise ValueError("Sensor upload queue exceeds its configured capacity.")

    generation = SENSOR_UPLOAD_QUEUE_GENERATION + 1
    slot = generation % 2
    path = SENSOR_UPLOAD_QUEUE_PATH + "." + str(slot)
    record = {
        "version": 1,
        "generation": generation,
        "items": items,
    }
    with open(path, "w") as handle:
        handle.write(ujson.dumps(record))
        handle.flush()
    try:
        if hasattr(os, "sync"):
            os.sync()
    except Exception:
        pass
    SENSOR_UPLOAD_QUEUE_GENERATION = generation


def queue_sensor_upload(payload):
    """Persist a reading once; never evict older unacknowledged readings."""
    items = load_pending_sensor_uploads()
    reading_id = str(payload.get("reading_id") or "")
    if not reading_id:
        raise ValueError("A sensor reading id is required before queueing.")
    for item in items:
        if item.get("reading_id") == reading_id:
            return True
    if len(items) >= SENSOR_UPLOAD_QUEUE_MAX_ITEMS:
        print(
            "Sensor upload queue is full; preserving older unacknowledged readings. "
            "This new sample could not be queued."
        )
        return False
    items.append(dict(payload))
    save_pending_sensor_uploads(items)
    print("Sensor reading queued locally:", reading_id, "pending:", len(items))
    return True


def flush_pending_sensor_uploads(limit=3):
    """Upload oldest queued readings first; delete them only after HTTP 200/201."""
    items = load_pending_sensor_uploads()
    if not items:
        return 0

    safe_limit = max(1, min(10, int(limit)))
    acknowledged = 0
    while items and acknowledged < safe_limit:
        current = items[0]
        status_code, response = http_request(
            "POST",
            API_PATH,
            current,
        )
        if status_code not in (200, 201):
            print(
                "Queued sensor upload remains pending. HTTP:",
                status_code,
                "reading:",
                current.get("reading_id"),
            )
            if status_code in (400, 409, 422):
                print("Backend rejected this queued payload; keeping it for inspection.")
            break
        items.pop(0)
        acknowledged += 1

    if acknowledged:
        save_pending_sensor_uploads(items)
        print(
            "Sensor upload queue acknowledged:",
            acknowledged,
            "remaining:",
            len(items),
        )
    return acknowledged


# ============================================================
# 10. SEND SENSOR DATA TO BACKEND
# ============================================================

def upload_sensor_reading(
    metrics,
    gsr_value,
    motion_values=None,
    skin_temperature_c=None,
):

    metrics = metrics or {}
    motion_values = motion_values or {}

    temperature_value = None
    if skin_temperature_c is not None:
        try:
            candidate_temperature = float(skin_temperature_c)
            if 20.0 <= candidate_temperature <= 45.0:
                temperature_value = round(candidate_temperature, 1)
            else:
                print("Temperature sample outside the accepted 20-45 C range; omitting.")
        except (TypeError, ValueError):
            print("Invalid temperature sample; omitting.")

    payload = {
        "reading_id": new_sensor_reading_id(),
        "timestamp": utc_timestamp_iso(),

        "heart_rate_bpm":
            metrics.get("heart_rate_bpm"),

        "hrv_ms":
            metrics.get("hrv_ms"),

        "gsr_raw":
            gsr_value,

        "accel_x_g": motion_values.get("accel_x_g"),
        "accel_y_g": motion_values.get("accel_y_g"),
        "accel_z_g": motion_values.get("accel_z_g"),
        "gyro_x_dps": motion_values.get("gyro_x_dps"),
        "gyro_y_dps": motion_values.get("gyro_y_dps"),
        "gyro_z_dps": motion_values.get("gyro_z_dps"),

        # Temperature remains null until a confirmed driver supplies a valid sample.
        "skin_temperature_c": temperature_value,

        "signal_quality": "moderate" if metrics else "poor",

        "source": "wearable",

        "ibi_ms": metrics.get("ibi_ms")
    }

    # Write the sample to flash before making any network request. A power
    # cut after capture but before/during HTTP therefore leaves a replayable
    # record; it is removed only after the backend acknowledges HTTP 200/201.
    queued = queue_sensor_upload(payload)
    if not queued:
        # Try to make room without evicting any older unacknowledged reading.
        try:
            flush_pending_sensor_uploads(limit=3)
        except OSError as error:
            print("Sensor queue retry deferred until network recovers:", error)
        queued = queue_sensor_upload(payload)
    if not queued:
        return 507

    try:
        flush_pending_sensor_uploads(limit=3)
    except OSError as error:
        print("Sensor upload remains queued until network recovers:", error)

    remaining = load_pending_sensor_uploads()
    if any(item.get("reading_id") == payload["reading_id"] for item in remaining):
        return 202
    return 201


# ============================================================
# 10. HAPTIC MOTOR CONTROL
# ============================================================

def set_haptic(enabled):

    global HAPTIC_ENABLED

    HAPTIC_ENABLED = bool(
        enabled
    )

    if not HAPTIC_ENABLED:

        motor.value(0)

    print(
        "Haptic feedback:",
        "ON" if HAPTIC_ENABLED else "OFF"
    )


def pulse_motor(duration_ms=300):

    if not HAPTIC_ENABLED:

        print(
            "Haptic disabled. Motor remains OFF."
        )

        motor.value(0)

        return

    motor.value(1)

    time.sleep_ms(
        duration_ms
    )

    motor.value(0)


def load_pending_haptic_acks():
    """Load unique pending acknowledgement IDs from the ESP32 filesystem journal."""
    command_ids = []
    for path in (HAPTIC_ACK_QUEUE_PATH, HAPTIC_ACK_QUEUE_PATH + ".tmp"):
        try:
            with open(path, "r") as queue_file:
                payload = ujson.loads(queue_file.read())
            values = payload.get("command_ids", []) if isinstance(payload, dict) else []
            if isinstance(values, list):
                for value in values:
                    command_id = str(value)
                    if command_id and command_id not in command_ids:
                        command_ids.append(command_id)
        except OSError:
            continue
        except Exception as error:
            print("Could not read haptic acknowledgement journal:", error)
    return command_ids


def save_pending_haptic_acks(command_ids):
    """Write the acknowledgement journal via a recoverable temporary file."""
    unique_ids = []
    for value in command_ids:
        command_id = str(value)
        if command_id and command_id not in unique_ids:
            unique_ids.append(command_id)

    temporary_path = HAPTIC_ACK_QUEUE_PATH + ".tmp"
    with open(temporary_path, "w") as queue_file:
        queue_file.write(ujson.dumps({"command_ids": unique_ids}))

    # If power fails between removing the previous journal and renaming the
    # temporary file, load_pending_haptic_acks() merges both journal paths.
    try:
        os.remove(HAPTIC_ACK_QUEUE_PATH)
    except OSError:
        pass
    os.rename(temporary_path, HAPTIC_ACK_QUEUE_PATH)


def add_pending_haptic_ack(command_id):
    """Persist a command ID before motor activation to prevent replay after reboot."""
    command_id = str(command_id)
    if not command_id:
        raise ValueError("Haptic command ID is required.")
    pending = load_pending_haptic_acks()
    if command_id not in pending:
        pending.append(command_id)
        save_pending_haptic_acks(pending)
    return pending


def flush_pending_haptic_acks():
    """Retry queued acknowledgements; repeated server ACKs are idempotent."""
    pending = load_pending_haptic_acks()
    remaining = []
    acknowledged = 0
    for command_id in pending:
        ack_path = COMMAND_PATH + "/" + command_id + "/ack"
        try:
            status_code, response = http_request("POST", ack_path, {})
        except Exception as error:
            print("Haptic acknowledgement retry failed:", error)
            remaining.append(command_id)
            continue

        if status_code in (404, 409):
            # Missing or expired commands are terminal; retrying cannot deliver
            # a useful acknowledgement and would retain the journal forever.
            acknowledged += 1
            print("Haptic acknowledgement is terminal:", command_id, status_code)
        elif status_code == 200:
            try:
                body = response.split("\r\n\r\n", 1)[1]
                cloud_sync = ujson.loads(body).get("cloud_sync")
            except Exception as error:
                cloud_sync = None
                print("Could not confirm cloud acknowledgement state:", error)

            if cloud_sync == "synced" or cloud_sync == "not_configured":
                acknowledged += 1
                print("Haptic acknowledgement persisted:", command_id, cloud_sync)
            else:
                remaining.append(command_id)
                print("Haptic acknowledgement deferred; cloud sync:", cloud_sync)
        else:
            remaining.append(command_id)
            print("Haptic acknowledgement deferred. HTTP:", status_code)

    if pending != remaining:
        save_pending_haptic_acks(remaining)
    return acknowledged


def poll_and_process_haptic_commands():
    """Poll commands and persist their IDs before any haptic output."""
    if DEVICE_TOKEN == "PASTE_NEW_DEVICE_TOKEN_HERE":
        return

    # A failed acknowledgement from an earlier poll/reboot is retried first.
    flush_pending_haptic_acks()

    status_code, response = http_request("GET", COMMAND_PATH)
    if status_code != 200:
        print("Haptic command poll failed. HTTP:", status_code)
        return

    try:
        body = response.split("\r\n\r\n", 1)[1]
        commands = ujson.loads(body).get("commands", [])
    except Exception as error:
        print("Could not parse haptic command response:", error)
        return

    for command in commands:
        command_id = command.get("command_id")
        duration_ms = max(100, min(3000, int(command.get("duration_ms", 500))))
        if not command_id:
            continue

        # Save first. If flash persistence fails, do not pulse because the
        # device could otherwise replay the same command after a reboot.
        try:
            pending_before = load_pending_haptic_acks()
            already_processed = str(command_id) in pending_before
            add_pending_haptic_ack(command_id)
        except Exception as error:
            motor.value(0)
            print("Could not persist haptic command ID; skipping pulse:", error)
            continue

        if already_processed:
            # The server may be redelivering because its earlier response/ACK
            # was lost. The journal prevents a second physical pulse.
            print("Duplicate haptic delivery; retrying ACK without another pulse:", command_id)
            continue

        if HAPTIC_ENABLED:
            pulse_motor(duration_ms)
        else:
            motor.value(0)
            print("Haptic command ignored by local safety gate.")

    flush_pending_haptic_acks()


# ============================================================
# 11. MAIN SENSOR LOOP
# ============================================================

def main():

    motor.value(0)

    validate_configuration()
    wlan = connect_wifi()

    sensor = MAX30102(i2c)
    temperature_sensor = initialize_optional_temperature_sensor(i2c)
    motion_sensor = initialize_optional_mpu6050(i2c)

    print("\nNeuroSense wearable is ready.")

    print(
        "Place your finger/wrist steadily on MAX30102."
    )

    print(
        "Press Ctrl+C to stop."
    )

    last_upload = time.ticks_ms()
    last_command_poll = time.ticks_ms()
    last_sensor_queue_retry = time.ticks_ms()
    pending_sensor_uploads = load_pending_sensor_uploads()
    if pending_sensor_uploads:
        print(
            "Recovered", len(pending_sensor_uploads),
            "pending sensor upload(s) from local flash."
        )

    global ir_samples

    while True:

        try:

            new_samples = (
                sensor.read_available_samples()
            )

            for sample in new_samples:

                ir_samples.append(
                    sample["ir"]
                )

            # Keep a rolling 12-second buffer.

            if len(ir_samples) > 1200:

                ir_samples = ir_samples[-1200:]


            now = time.ticks_ms()

            command_elapsed = time.ticks_diff(now, last_command_poll)
            if command_elapsed >= COMMAND_POLL_INTERVAL_MS:
                last_command_poll = now
                poll_and_process_haptic_commands()

            queue_retry_elapsed = time.ticks_diff(now, last_sensor_queue_retry)
            if queue_retry_elapsed >= SENSOR_UPLOAD_QUEUE_RETRY_INTERVAL_MS:
                last_sensor_queue_retry = now
                flush_pending_sensor_uploads(limit=3)

            elapsed = time.ticks_diff(
                now,
                last_upload
            )

            if elapsed >= UPLOAD_INTERVAL_MS:

                last_upload = now

                metrics = estimate_pulse(
                    ir_samples
                )

                gsr_value = read_gsr()
                motion_values = read_optional_motion(motion_sensor)
                skin_temperature_c = read_optional_skin_temperature(temperature_sensor)

                print("\n------------------------------")

                if gsr_value is None:
                    print("GSR acquisition unavailable; check sensor connection and ADC wiring.")
                else:
                    print("GSR ADC:", gsr_value)

                print(
                    "MAX30102 IR samples:",
                    len(ir_samples)
                )

                if metrics is None:
                    print("PPG signal not ready or insufficient quality.")
                else:
                    print(
                        "Heart rate:",
                        metrics["heart_rate_bpm"],
                        "BPM"
                    )
                    print(
                        "Exploratory HRV:",
                        metrics["hrv_ms"],
                        "ms"
                    )

                if skin_temperature_c is not None:
                    print("Skin temperature:", skin_temperature_c, "degC")

                if motion_values is not None:
                    print(
                        "MPU6050 acceleration (g):",
                        motion_values["accel_x_g"],
                        motion_values["accel_y_g"],
                        motion_values["accel_z_g"]
                    )
                    print(
                        "MPU6050 gyroscope (deg/s):",
                        motion_values["gyro_x_dps"],
                        motion_values["gyro_y_dps"],
                        motion_values["gyro_z_dps"]
                    )

                has_measurement = (
                    metrics is not None
                    or gsr_value is not None
                    or motion_values is not None
                    or skin_temperature_c is not None
                )

                if not has_measurement:
                    print("No valid sensor measurement available to upload.")
                    continue

                if SEND_SENSOR_DATA:

                    upload_sensor_reading(
                        metrics,
                        gsr_value,
                        motion_values,
                        skin_temperature_c,
                    )

                else:

                    print(
                        "Sensor upload disabled."
                    )

            time.sleep_ms(10)

        except OSError as error:

            print(
                "Hardware / network error:",
                error
            )

            motor.value(0)

            try:
                wlan = ensure_wifi_connected(wlan)
            except Exception as reconnect_error:
                print("Wi-Fi reconnect attempt failed:", reconnect_error)

            time.sleep(2)

        except Exception as error:

            print(
                "Firmware error:",
                error
            )

            motor.value(0)

            time.sleep(2)


# ============================================================
# 12. ENTRY POINT
# ============================================================

if __name__ == "__main__":

    try:

        main()

    except KeyboardInterrupt:

        print(
            "\nNeuroSense firmware stopped."
        )

        motor.value(0)
