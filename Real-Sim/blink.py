# ESP32-S3 çalışıyor mu testi (MicroPython): yerleşik RGB LED'i yakıp söndürür, seri porta sayaç basar.
# Karta yükleme:  mpremote cp blink.py :main.py && mpremote reset
import time
from machine import Pin
from neopixel import NeoPixel

LED_PIN = 48  # ESP32-S3-DevKitC-1 v1.0; v1.1 kartlarda 38

led = NeoPixel(Pin(LED_PIN), 1)
n = 0
while True:
    led[0] = (0, 40, 0)  # yeşil
    led.write()
    time.sleep(0.5)
    led[0] = (0, 0, 0)
    led.write()
    time.sleep(0.5)
    n += 1
    print("blink", n)
