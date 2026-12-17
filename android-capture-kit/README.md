# AnyISP Capture Kit (`org.anyisp.capture`)

A lightweight, guided Android Camera2 app for collecting standardized **16-bit unpacked RAW (`RAW_SENSOR`) + OEM JPEG + DNG + exhaustive Camera2 metadata** across diverse Android devices (Android 7.0+ / API 24–34, stock ROMs and TrebleDroid GSIs).

---

## Building & Installing

### Prerequisites
- JDK 17 (`java -version`)
- Android SDK (`ANDROID_HOME` or `ANDROID_SDK_ROOT` pointing to SDK with `platforms;android-34` and `build-tools;34.0.0`)
- Gradle 8.7+ (or Android Studio)

### Build Debug APK
```bash
cd android-capture-kit
gradle assembleDebug   # or open android-capture-kit/ in Android Studio
adb install -r app/build/outputs/apk/debug/app-debug.apk
```

---

## Guided Capture Protocol (~3 Minutes per Device)

Open **AnyISP Capture** on the phone, pick the sensor in the top dropdown (defaults to primary back RAW camera), and walk through the built-in checklist:

1. **Dark Frames (Auto Gain Sweep)** — Place the phone face-down on a dark cloth/table so zero light reaches the lens. Tap **Start Dark Sweep**. The app automatically disables AE/AF/AWB and captures 4 frames across the sensor's sensitivity range (min, ~33% analog, max analog, 2× analog) at 10 ms exposure. *(Falls back cleanly to 1 auto dark frame if a HAL lacks manual AE.)*
2. **Uniform White Flat-Field (LSC)** — Hold a clean sheet of white paper against a bright window, or press the lens gently against a blank white monitor/tablet screen (out of focus). Tap **Capture**.
   - Watch the feedback banner: target **p99 between 35% and 80%** with `0.00%` clipping. If it warns "too bright", slide the **EV** slider down (`-1.0` to `-2.0`) and tap **Retake**.
3. **Gray / White Reference Area** — Point at a neutral white or gray sheet of paper / matte wall under normal daylight or room light. **Tap or drag** the cyan box onto the neutral region, then tap **Capture**. Exact sensor-space pixel coordinates are saved in metadata.
4. **Color Target *(Optional)*** — Shoot a ColorChecker or 24-patch sRGB chart on a monitor, or tap **Skip**.
5–10. **Standard Test Scenes** — Quick real-world shots for cross-device benchmarking (Outdoor Daylight, Indoor Warm Lamp, Indoor White LED/Office, Backlit HDR, Low Light / Dim Room, Fine Text / Patterns).
11. **Extra Shots *(Optional)*** — Capture any additional scenes (multiple shots supported).

Tap **Path** at the top right at any time to see the exact session directory and copy the `adb pull` command.

---

## Pulling & Verifying Captures

Everything for a device + camera lives in a single self-contained folder under:
```text
/sdcard/Android/data/org.anyisp.capture/files/sessions/<manufacturer>_<model>_<device>_cam<id>_<timestamp>/
```

Pull via `adb` (or `rsync` the folder directly):
```bash
./scripts/pull_captures.sh ./captures
```
Or inspect & generate quick visual previews (with the gray ROI overlay drawn in sensor space):
```bash
python3 scripts/inspect_capture.py ./captures --previews
```

---

## Output Directory Schema

Each session folder is 100% self-describing:

| File | Contents |
| :--- | :--- |
| `session_info.json` | Device `Build.*` info, schema version, camera ID, checklist completion map |
| `camera_inventory.json` | Summary of all Camera2 camera IDs on the device (including non-RAW cameras) |
| `device_characteristics.json` | Parsed sensor fields + **complete dump of every `CameraCharacteristics.Key`** (including OEM `ColorTransform1/2`, `CalibrationTransform1/2`, `ForwardMatrix1/2`, `BlackLevelPattern`, `WhiteLevel`, CFA, sensitivity/exposure ranges) |
| `<shot>.raw16` | Exact tightly-packed little-endian `uint16` Bayer buffer (`width × height × 2` bytes, DMA `rowStride` padding stripped) |
| `<shot>.dng` | Best-effort DNG via Android `DngCreator` (skipped gracefully if HAL tags are incomplete) |
| `<shot>.jpg` | Simultaneous stock OEM JPEG captured on the same shutter trigger (for side-by-side ISP comparison) |
| `<shot>_meta.json` | Category, raw stats (`min/p01/p50/p99/max/clipped_fraction`, 2×2 channel means), `gray_roi` in preview & sensor coordinates, + **complete dump of every `CaptureResult.Key`** (including `SENSOR_SENSITIVITY`, `POST_RAW_SENSITIVITY_BOOST`, `SENSOR_EXPOSURE_TIME`, `SENSOR_DYNAMIC_BLACK_LEVEL`, `SENSOR_NOISE_PROFILE`, `COLOR_CORRECTION_GAINS`, `COLOR_CORRECTION_TRANSFORM`, `STATISTICS_LENS_SHADING_CORRECTION_MAP`, `TONEMAP_CURVE`) |
