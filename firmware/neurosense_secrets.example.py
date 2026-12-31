"""
Copy this file to neurosense_secrets.py on the ESP32.
Replace the Wi-Fi credentials and device token locally on the board only.
Never commit neurosense_secrets.py or paste its contents into chat.
"""

WIFI_SSID = "YOUR_WIFI_NAME"
WIFI_PASSWORD = "YOUR_WIFI_PASSWORD"
DEVICE_TOKEN = "PASTE_NEW_DEVICE_TOKEN_HERE"

# GSR is a required NeuroSense channel. Keep disabled until the exact module,
# electrode connection, output voltage and calibration are verified on-board.
# The firmware reports only a median raw 12-bit ADC count, not microsiemens.
# GPIO34 must not receive a voltage outside the ESP32 ADC electrical limits.
GSR_SENSOR_ENABLED = False
