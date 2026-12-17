package org.anyisp.capture

import android.annotation.SuppressLint
import android.content.Context
import android.graphics.ImageFormat
import android.graphics.Rect
import android.graphics.RectF
import android.graphics.SurfaceTexture
import android.hardware.camera2.CameraCaptureSession
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraDevice
import android.hardware.camera2.CameraManager
import android.hardware.camera2.CameraMetadata
import android.hardware.camera2.CaptureFailure
import android.hardware.camera2.CaptureRequest
import android.hardware.camera2.CaptureResult
import android.hardware.camera2.DngCreator
import android.hardware.camera2.TotalCaptureResult
import android.media.Image
import android.media.ImageReader
import android.os.Build
import android.os.Handler
import android.os.HandlerThread
import android.util.Log
import android.util.Range
import android.util.Size
import android.view.Surface
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.io.FileOutputStream
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.TimeZone
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import kotlin.math.abs
import kotlin.math.roundToInt

data class CameraOption(
    val cameraId: String,
    val facing: String,
    val cfa: String,
    val rawSize: Size,
    val jpegSize: Size?,
    val previewSize: Size,
    val sensorOrientation: Int,
    val hardwareLevel: String,
    val manualAeSupported: Boolean,
    val aeCompRange: Range<Int>,
    val aeCompStep: Float,
) {
    fun displayLabel(): String {
        val mp = (rawSize.width.toLong() * rawSize.height.toLong()) / 1_000_000.0
        return String.format(
            Locale.US,
            "Cam %s (%s %.1fMP %dx%d %s)",
            cameraId,
            facing,
            mp,
            rawSize.width,
            rawSize.height,
            cfa,
        )
    }
}

data class LiveTelemetry(
    val iso: Int?,
    val exposureNs: Long?,
    val focusDistance: Float?,
    val aeState: Int?,
    val afState: Int?,
    val evIndex: Int,
    val evStep: Float,
)

data class CaptureOutcome(
    val categoryId: String,
    val savedBasenames: List<String>,
    val summaryMessage: String,
    val isWarning: Boolean = false,
)

data class RoiSpec(
    val previewNorm: RectF,
    val rawSensorNorm: RectF,
    val rawSensorPx: Rect,
    val sensorOrientation: Int,
    val displayRotationDeg: Int,
    val lensFacing: String,
)

class CameraController(
    private val context: Context,
    private val onStatus: (String) -> Unit,
    private val onTelemetry: (LiveTelemetry) -> Unit,
    private val onCameraOpened: (CameraOption, CameraCharacteristics) -> Unit,
    private val onError: (String) -> Unit,
) {
    companion object {
        private const val TAG = "AnyISPCamera"
    }

    private val cameraManager = context.getSystemService(Context.CAMERA_SERVICE) as CameraManager

    private var bgThread: HandlerThread? = null
    private var bgHandler: Handler? = null

    private var cameraDevice: CameraDevice? = null
    private var captureSession: CameraCaptureSession? = null
    private var previewSurface: Surface? = null
    private var rawReader: ImageReader? = null
    private var jpegReader: ImageReader? = null
    private var jpegStreamActive: Boolean = false

    private var activeOption: CameraOption? = null
    private var activeCharacteristics: CameraCharacteristics? = null
    private var currentEvIndex: Int = 0
    private var lastTelemetryMs: Long = 0L

    @Volatile
    private var isCapturing: Boolean = false

    // Synchronized slot for the currently in-flight still capture
    private class PendingShot(val expectJpeg: Boolean) {
        val lock = Any()
        var result: TotalCaptureResult? = null
        var rawImage: Image? = null
        var jpegImage: Image? = null
        var failedReason: String? = null
        val doneLatch = CountDownLatch(1)

        fun trySignalReady() {
            val ready = failedReason != null ||
                (result != null && rawImage != null && (!expectJpeg || jpegImage != null))
            if (ready) doneLatch.countDown()
        }

        fun closeImages() {
            try { rawImage?.close() } catch (_: Throwable) {}
            try { jpegImage?.close() } catch (_: Throwable) {}
            rawImage = null
            jpegImage = null
        }
    }

    @Volatile
    private var activeShot: PendingShot? = null

    fun startBackgroundThread() {
        if (bgThread != null) return
        bgThread = HandlerThread("AnyISPCamThread").apply { start() }
        bgHandler = Handler(bgThread!!.looper)
    }

    fun stopBackgroundThread() {
        closeCamera()
        bgThread?.quitSafely()
        try { bgThread?.join(1000) } catch (_: InterruptedException) {}
        bgThread = null
        bgHandler = null
    }

    fun discoverCameras(): Pair<List<CameraOption>, JSONArray> {
        val options = mutableListOf<CameraOption>()
        val inventory = JSONArray()

        for (id in cameraManager.cameraIdList) {
            try {
                val chars = cameraManager.getCameraCharacteristics(id)
                val caps = chars.get(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES) ?: IntArray(0)
                val hasRawCap = caps.contains(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES_RAW)
                val map = chars.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP)
                val rawSizes = map?.getOutputSizes(ImageFormat.RAW_SENSOR)
                val jpegSizes = map?.getOutputSizes(ImageFormat.JPEG)
                val previewSizes = map?.getOutputSizes(SurfaceTexture::class.java)

                val invObj = JSONObject()
                invObj.put("camera_id", id)
                invObj.put("facing", Camera2JsonSerializer.lensFacingName(chars.get(CameraCharacteristics.LENS_FACING)))
                invObj.put("hardware_level", Camera2JsonSerializer.hardwareLevelName(chars.get(CameraCharacteristics.INFO_SUPPORTED_HARDWARE_LEVEL)))
                invObj.put("has_raw_capability", hasRawCap)
                invObj.put("cfa", Camera2JsonSerializer.cfaName(chars.get(CameraCharacteristics.SENSOR_INFO_COLOR_FILTER_ARRANGEMENT)))
                invObj.put("raw_sizes", Camera2JsonSerializer.serializeValue(rawSizes))
                inventory.put(invObj)

                if (rawSizes != null && rawSizes.isNotEmpty()) {
                    val bestRaw = rawSizes.maxByOrNull { it.width.toLong() * it.height.toLong() }!!
                    val rawAspect = bestRaw.width.toDouble() / bestRaw.height.toDouble()
                    val bestJpeg = jpegSizes
                        ?.sortedWith(
                            compareBy<Size> { abs((it.width.toDouble() / it.height.toDouble()) - rawAspect) }
                                .thenByDescending { it.width.toLong() * it.height.toLong() }
                        )
                        ?.firstOrNull()
                    val bestPreview = choosePreviewSize(previewSizes, rawAspect)
                    val aeModes = chars.get(CameraCharacteristics.CONTROL_AE_AVAILABLE_MODES) ?: IntArray(0)
                    val manualAe = aeModes.contains(CameraMetadata.CONTROL_AE_MODE_OFF)
                    val aeRange = chars.get(CameraCharacteristics.CONTROL_AE_COMPENSATION_RANGE) ?: Range(0, 0)
                    val aeStep = chars.get(CameraCharacteristics.CONTROL_AE_COMPENSATION_STEP)?.toFloat() ?: 0f

                    options.add(
                        CameraOption(
                            cameraId = id,
                            facing = Camera2JsonSerializer.lensFacingName(chars.get(CameraCharacteristics.LENS_FACING)),
                            cfa = Camera2JsonSerializer.cfaName(chars.get(CameraCharacteristics.SENSOR_INFO_COLOR_FILTER_ARRANGEMENT)),
                            rawSize = bestRaw,
                            jpegSize = bestJpeg,
                            previewSize = bestPreview,
                            sensorOrientation = chars.get(CameraCharacteristics.SENSOR_ORIENTATION) ?: 90,
                            hardwareLevel = Camera2JsonSerializer.hardwareLevelName(
                                chars.get(CameraCharacteristics.INFO_SUPPORTED_HARDWARE_LEVEL)
                            ),
                            manualAeSupported = manualAe,
                            aeCompRange = aeRange,
                            aeCompStep = aeStep,
                        )
                    )
                }
            } catch (e: Throwable) {
                Log.w(TAG, "Failed to inspect camera $id", e)
            }
        }

        // Prefer back cameras first, highest MP first
        options.sortWith(
            compareBy<CameraOption> { if (it.facing == "BACK") 0 else 1 }
                .thenByDescending { it.rawSize.width.toLong() * it.rawSize.height.toLong() }
        )
        return Pair(options, inventory)
    }

    private fun choosePreviewSize(sizes: Array<Size>?, targetAspect: Double): Size {
        if (sizes == null || sizes.isEmpty()) return Size(1280, 960)
        val reasonable = sizes.filter { it.width <= 1920 && it.height <= 1440 }.ifEmpty { sizes.toList() }
        return reasonable.minByOrNull {
            val aspectErr = abs((it.width.toDouble() / it.height.toDouble()) - targetAspect)
            val areaPenalty = abs(it.width - 1280) / 10000.0
            aspectErr * 10.0 + areaPenalty
        } ?: sizes.first()
    }

    @SuppressLint("MissingPermission")
    fun openCamera(option: CameraOption, surfaceTexture: SurfaceTexture) {
        closeCamera()
        startBackgroundThread()
        val handler = bgHandler ?: return

        activeOption = option
        currentEvIndex = 0
        val chars = cameraManager.getCameraCharacteristics(option.cameraId)
        activeCharacteristics = chars

        surfaceTexture.setDefaultBufferSize(option.previewSize.width, option.previewSize.height)
        previewSurface = Surface(surfaceTexture)

        rawReader = ImageReader.newInstance(
            option.rawSize.width,
            option.rawSize.height,
            ImageFormat.RAW_SENSOR,
            2,
        ).apply {
            setOnImageAvailableListener({ reader ->
                val img = reader.acquireLatestImage() ?: return@setOnImageAvailableListener
                val shot = activeShot
                if (shot == null) {
                    img.close()
                    return@setOnImageAvailableListener
                }
                synchronized(shot.lock) {
                    if (shot.rawImage != null) {
                        img.close()
                    } else {
                        shot.rawImage = img
                        shot.trySignalReady()
                    }
                }
            }, handler)
        }

        if (option.jpegSize != null) {
            jpegReader = ImageReader.newInstance(
                option.jpegSize.width,
                option.jpegSize.height,
                ImageFormat.JPEG,
                2,
            ).apply {
                setOnImageAvailableListener({ reader ->
                    val img = reader.acquireLatestImage() ?: return@setOnImageAvailableListener
                    val shot = activeShot
                    if (shot == null) {
                        img.close()
                        return@setOnImageAvailableListener
                    }
                    synchronized(shot.lock) {
                        if (shot.jpegImage != null) {
                            img.close()
                        } else {
                            shot.jpegImage = img
                            shot.trySignalReady()
                        }
                    }
                }, handler)
            }
        }

        onStatus("Opening camera ${option.cameraId}...")
        try {
            cameraManager.openCamera(
                option.cameraId,
                object : CameraDevice.StateCallback() {
                    override fun onOpened(camera: CameraDevice) {
                        cameraDevice = camera
                        createSessionWithFallback(camera, option, chars, tryWithJpeg = jpegReader != null)
                    }

                    override fun onDisconnected(camera: CameraDevice) {
                        camera.close()
                        cameraDevice = null
                        onError("Camera ${option.cameraId} disconnected")
                    }

                    override fun onError(camera: CameraDevice, error: Int) {
                        camera.close()
                        cameraDevice = null
                        onError("Camera ${option.cameraId} error code: $error")
                    }
                },
                handler,
            )
        } catch (e: Throwable) {
            onError("Failed to open camera ${option.cameraId}: ${e.message}")
        }
    }

    @Suppress("DEPRECATION")
    private fun createSessionWithFallback(
        camera: CameraDevice,
        option: CameraOption,
        chars: CameraCharacteristics,
        tryWithJpeg: Boolean,
    ) {
        val handler = bgHandler ?: return
        val surfaces = mutableListOf<Surface>()
        previewSurface?.let { surfaces.add(it) }
        rawReader?.surface?.let { surfaces.add(it) }
        if (tryWithJpeg) {
            jpegReader?.surface?.let { surfaces.add(it) }
        }

        try {
            camera.createCaptureSession(
                surfaces,
                object : CameraCaptureSession.StateCallback() {
                    override fun onConfigured(session: CameraCaptureSession) {
                        captureSession = session
                        jpegStreamActive = tryWithJpeg && jpegReader != null
                        startPreview()
                        onCameraOpened(option, chars)
                        val modeStr = if (jpegStreamActive) "RAW16 + OEM JPEG + DNG" else "RAW16 + DNG (no JPEG stream)"
                        onStatus("Ready (${option.displayLabel()} — $modeStr)")
                    }

                    override fun onConfigureFailed(session: CameraCaptureSession) {
                        if (tryWithJpeg) {
                            Log.w(TAG, "3-surface session failed; retrying with Preview + RAW_SENSOR only")
                            createSessionWithFallback(camera, option, chars, tryWithJpeg = false)
                        } else {
                            onError("Failed to configure Camera2 RAW session on camera ${option.cameraId}")
                        }
                    }
                },
                handler,
            )
        } catch (e: Throwable) {
            if (tryWithJpeg) {
                createSessionWithFallback(camera, option, chars, tryWithJpeg = false)
            } else {
                onError("Session creation failed: ${e.message}")
            }
        }
    }

    fun setExposureCompensation(evIndex: Int) {
        val opt = activeOption ?: return
        currentEvIndex = evIndex.coerceIn(opt.aeCompRange.lower, opt.aeCompRange.upper)
        bgHandler?.post {
            if (!isCapturing) startPreview()
        }
    }

    private fun startPreview() {
        val camera = cameraDevice ?: return
        val session = captureSession ?: return
        val surface = previewSurface ?: return
        val opt = activeOption ?: return
        val handler = bgHandler ?: return

        try {
            val req = camera.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW).apply {
                addTarget(surface)
                set(CaptureRequest.CONTROL_MODE, CameraMetadata.CONTROL_MODE_AUTO)
                set(CaptureRequest.CONTROL_AE_MODE, CameraMetadata.CONTROL_AE_MODE_ON)
                set(CaptureRequest.CONTROL_AWB_MODE, CameraMetadata.CONTROL_AWB_MODE_AUTO)
                set(CaptureRequest.CONTROL_AF_MODE, CameraMetadata.CONTROL_AF_MODE_CONTINUOUS_PICTURE)
                if (opt.aeCompRange.lower != opt.aeCompRange.upper) {
                    set(CaptureRequest.CONTROL_AE_EXPOSURE_COMPENSATION, currentEvIndex)
                }
            }
            session.setRepeatingRequest(
                req.build(),
                object : CameraCaptureSession.CaptureCallback() {
                    override fun onCaptureCompleted(
                        session: CameraCaptureSession,
                        request: CaptureRequest,
                        result: TotalCaptureResult,
                    ) {
                        val now = System.currentTimeMillis()
                        if (now - lastTelemetryMs >= 200L) {
                            lastTelemetryMs = now
                            onTelemetry(
                                LiveTelemetry(
                                    iso = result.get(CaptureResult.SENSOR_SENSITIVITY),
                                    exposureNs = result.get(CaptureResult.SENSOR_EXPOSURE_TIME),
                                    focusDistance = result.get(CaptureResult.LENS_FOCUS_DISTANCE),
                                    aeState = result.get(CaptureResult.CONTROL_AE_STATE),
                                    afState = result.get(CaptureResult.CONTROL_AF_STATE),
                                    evIndex = currentEvIndex,
                                    evStep = opt.aeCompStep,
                                )
                            )
                        }
                    }
                },
                handler,
            )
        } catch (e: Throwable) {
            Log.e(TAG, "Preview failed", e)
        }
    }

    fun closeCamera() {
        activeShot?.let {
            synchronized(it.lock) {
                it.failedReason = "Camera closed"
                it.trySignalReady()
                it.closeImages()
            }
        }
        activeShot = null
        try { captureSession?.close() } catch (_: Throwable) {}
        captureSession = null
        try { cameraDevice?.close() } catch (_: Throwable) {}
        cameraDevice = null
        try { rawReader?.close() } catch (_: Throwable) {}
        rawReader = null
        try { jpegReader?.close() } catch (_: Throwable) {}
        jpegReader = null
        try { previewSurface?.release() } catch (_: Throwable) {}
        previewSurface = null
        jpegStreamActive = false
    }

    fun captureChecklistItem(
        item: ChecklistItem,
        sessionManager: SessionManager,
        roiSpec: RoiSpec?,
        onDone: (Result<CaptureOutcome>) -> Unit,
    ) {
        val handler = bgHandler
        if (handler == null) {
            onDone(Result.failure(IllegalStateException("Camera thread not running")))
            return
        }
        if (isCapturing) {
            onDone(Result.failure(IllegalStateException("Capture already in progress")))
            return
        }

        // Run orchestration on a worker thread so the Camera2 callback handler is never blocked!
        Thread {
            isCapturing = true
            try {
                val outDir = sessionManager.currentSessionDir
                    ?: throw IllegalStateException("No active session directory")
                val outcome = when (item.mode) {
                    CaptureMode.DARK_SWEEP -> runDarkSweep(item, outDir, sessionManager)
                    CaptureMode.FLATFIELD_WHITE -> runSingleAutoShot(item, outDir, sessionManager, roiSpec = null, checkFlatField = true)
                    CaptureMode.GRAY_ROI -> runSingleAutoShot(item, outDir, sessionManager, roiSpec = roiSpec, checkFlatField = false)
                    CaptureMode.STANDARD -> runSingleAutoShot(item, outDir, sessionManager, roiSpec = null, checkFlatField = false)
                    CaptureMode.MULTI_EXTRA -> runSingleAutoShot(item, outDir, sessionManager, roiSpec = null, checkFlatField = false, multiExtra = true)
                }
                onDone(Result.success(outcome))
            } catch (e: Throwable) {
                Log.e(TAG, "Capture failed", e)
                onDone(Result.failure(e))
            } finally {
                isCapturing = false
                bgHandler?.post { startPreview() }
            }
        }.start()
    }

    private fun runDarkSweep(
        item: ChecklistItem,
        outDir: File,
        sessionManager: SessionManager,
    ): CaptureOutcome {
        val chars = activeCharacteristics ?: throw IllegalStateException("No camera characteristics")
        val opt = activeOption ?: throw IllegalStateException("No active camera")

        val sensRange = chars.get(CameraCharacteristics.SENSOR_INFO_SENSITIVITY_RANGE)
        val maxAnalog = chars.get(CameraCharacteristics.SENSOR_MAX_ANALOG_SENSITIVITY)
        val expRange = chars.get(CameraCharacteristics.SENSOR_INFO_EXPOSURE_TIME_RANGE)

        val saved = mutableListOf<String>()
        if (opt.manualAeSupported && sensRange != null && expRange != null) {
            val minIso = sensRange.lower
            val maxIso = sensRange.upper
            val topAnalog = (maxAnalog ?: maxIso).coerceIn(minIso, maxIso)
            val expNs = 10_000_000L.coerceIn(expRange.lower, expRange.upper) // 10 ms short exposure

            val rawTargets = linkedMapOf(
                "0_min" to minIso,
                "1_low" to (minIso + ((topAnalog - minIso) * 0.33).roundToInt()).coerceIn(minIso, maxIso),
                "2_maxanalog" to topAnalog,
                "3_high" to (topAnalog * 2).coerceIn(minIso, maxIso),
            )
            // Keep distinct gain levels in order (always at least 1)
            val seen = mutableSetOf<Int>()
            val sweepSteps = rawTargets.entries.filter { seen.add(it.value) }

            val statsLines = mutableListOf<String>()
            sweepSteps.forEachIndexed { idx, (label, iso) ->
                onStatus("Dark sweep ${idx + 1}/${sweepSteps.size}: settling ISO $iso...")
                val settledIso = settleManualExposure(iso, expNs)
                onStatus("Dark sweep ${idx + 1}/${sweepSteps.size}: capturing ISO ${settledIso ?: iso}...")
                val basename = String.format(Locale.US, "%02d_%s_%s", item.index, item.categoryId, label)
                val stats = executeSingleCapture(
                    outDir = outDir,
                    basename = basename,
                    item = item,
                    manualIso = iso,
                    manualExposureNs = expNs,
                    roiSpec = null,
                    extraTag = "dark_sweep_step_${idx}_req_${iso}_settled_${settledIso ?: -1}",
                )
                sessionManager.recordShot(item.categoryId, basename)
                saved.add(basename)
                statsLines.add("ISO ${settledIso ?: iso}: mean=${String.format(Locale.US, "%.2f", stats.meanVal)}")
            }
            return CaptureOutcome(
                categoryId = item.categoryId,
                savedBasenames = saved,
                summaryMessage = "Dark sweep saved (${saved.size} shots) — ${statsLines.joinToString(", ")}",
                isWarning = false,
            )
        } else {
            onStatus("Manual AE unsupported on HAL — taking 1 auto dark frame...")
            val basename = String.format(Locale.US, "%02d_%s_auto", item.index, item.categoryId)
            val stats = executeSingleCapture(
                outDir = outDir,
                basename = basename,
                item = item,
                manualIso = null,
                manualExposureNs = null,
                roiSpec = null,
                extraTag = "dark_auto_fallback",
            )
            sessionManager.recordShot(item.categoryId, basename)
            saved.add(basename)
            return CaptureOutcome(
                categoryId = item.categoryId,
                savedBasenames = saved,
                summaryMessage = "Saved 1 auto dark frame (manual ISO unsupported by HAL), mean=${String.format(Locale.US, "%.1f", stats.meanVal)}",
                isWarning = true,
            )
        }
    }

    private fun runSingleAutoShot(
        item: ChecklistItem,
        outDir: File,
        sessionManager: SessionManager,
        roiSpec: RoiSpec?,
        checkFlatField: Boolean,
        multiExtra: Boolean = false,
    ): CaptureOutcome {
        onStatus("Capturing ${item.shortTitle}...")
        val basename = if (multiExtra) {
            val n = sessionManager.nextExtraIndex()
            String.format(Locale.US, "%02d_%s_%02d", item.index, item.categoryId, n)
        } else {
            String.format(Locale.US, "%02d_%s", item.index, item.categoryId)
        }
        val stats = executeSingleCapture(
            outDir = outDir,
            basename = basename,
            item = item,
            manualIso = null,
            manualExposureNs = null,
            roiSpec = roiSpec,
            extraTag = null,
        )
        sessionManager.recordShot(item.categoryId, basename)

        val p99Pct = if (stats.whiteLevel > 0) (stats.p99 * 100.0 / stats.whiteLevel) else 0.0
        val clipPct = stats.clippedFraction * 100.0

        if (checkFlatField) {
            val warning = p99Pct > 85.0 || p99Pct < 20.0 || clipPct > 0.5
            val msg = when {
                p99Pct > 85.0 || clipPct > 0.5 -> String.format(
                    Locale.US,
                    "WARNING: Flat-field too bright (p99=%.0f%%, clipped=%.2f%%). Lower EV and Retake!",
                    p99Pct,
                    clipPct,
                )
                p99Pct < 20.0 -> String.format(
                    Locale.US,
                    "WARNING: Flat-field too dark (p99=%.0f%%). Raise EV or use brighter white surface!",
                    p99Pct,
                )
                else -> String.format(
                    Locale.US,
                    "Flat-field OK! p99=%.0f%% of white level (clipped=%.2f%%)",
                    p99Pct,
                    clipPct,
                )
            }
            return CaptureOutcome(item.categoryId, listOf(basename), msg, isWarning = warning)
        }

        if (roiSpec != null && stats.roiChannelMeans2x2 != null) {
            val ch = stats.roiChannelMeans2x2
            val warning = clipPct > 5.0 || p99Pct < 10.0
            val msg = String.format(
                Locale.US,
                "Gray ROI saved (%d px, 2x2 means=[%.0f, %.0f, %.0f, %.0f], p99=%.0f%%)",
                stats.roiPixelCount,
                ch[0], ch[1], ch[2], ch[3],
                p99Pct,
            )
            return CaptureOutcome(item.categoryId, listOf(basename), msg, isWarning = warning)
        }

        val msg = String.format(
            Locale.US,
            "Saved %s (%dx%d, p99=%.0f%%, clipped=%.2f%%)",
            basename,
            stats.width,
            stats.height,
            p99Pct,
            clipPct,
        )
        return CaptureOutcome(item.categoryId, listOf(basename), msg, isWarning = false)
    }

    /**
     * Runs a short manual-exposure repeating preview burst so CMOS sensor I2C gain/exposure
     * registers latch before we fire the still RAW capture (avoids 1-2 frame pipeline lag).
     */
    private fun settleManualExposure(targetIso: Int, targetExpNs: Long): Int? {
        val camera = cameraDevice ?: return null
        val session = captureSession ?: return null
        val surface = previewSurface ?: return null
        val chars = activeCharacteristics ?: return null
        val handler = bgHandler ?: return null

        val latch = CountDownLatch(1)
        var frameCount = 0
        var lastIso: Int? = null
        val tol = kotlin.math.max(12, (targetIso * 0.15).roundToInt())

        try {
            val req = camera.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW).apply {
                addTarget(surface)
                set(CaptureRequest.CONTROL_MODE, CameraMetadata.CONTROL_MODE_OFF)
                set(CaptureRequest.CONTROL_AE_MODE, CameraMetadata.CONTROL_AE_MODE_OFF)
                set(CaptureRequest.CONTROL_AWB_MODE, CameraMetadata.CONTROL_AWB_MODE_OFF)
                set(CaptureRequest.CONTROL_AF_MODE, CameraMetadata.CONTROL_AF_MODE_OFF)
                set(CaptureRequest.SENSOR_SENSITIVITY, targetIso)
                set(CaptureRequest.SENSOR_EXPOSURE_TIME, targetExpNs)
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.N) {
                    val boostRange = chars.get(CameraCharacteristics.CONTROL_POST_RAW_SENSITIVITY_BOOST_RANGE)
                    if (boostRange != null && boostRange.contains(100)) {
                        set(CaptureRequest.CONTROL_POST_RAW_SENSITIVITY_BOOST, 100)
                    }
                }
            }

            session.setRepeatingRequest(
                req.build(),
                object : CameraCaptureSession.CaptureCallback() {
                    override fun onCaptureCompleted(
                        session: CameraCaptureSession,
                        request: CaptureRequest,
                        result: TotalCaptureResult,
                    ) {
                        frameCount++
                        val iso = result.get(CaptureResult.SENSOR_SENSITIVITY)
                        lastIso = iso
                        val matched = iso != null && abs(iso - targetIso) <= tol
                        if ((matched && frameCount >= 2) || frameCount >= 6) {
                            latch.countDown()
                        }
                    }
                },
                handler,
            )

            latch.await(1200, TimeUnit.MILLISECONDS)
        } catch (e: Throwable) {
            Log.w(TAG, "settleManualExposure warning for ISO $targetIso", e)
        }
        return lastIso
    }

    private fun executeSingleCapture(
        outDir: File,
        basename: String,
        item: ChecklistItem,
        manualIso: Int?,
        manualExposureNs: Long?,
        roiSpec: RoiSpec?,
        extraTag: String?,
    ): RawSummaryStats {
        val camera = cameraDevice ?: throw IllegalStateException("Camera not open")
        val session = captureSession ?: throw IllegalStateException("Capture session not ready")
        val rawSurf = rawReader?.surface ?: throw IllegalStateException("RAW reader not ready")
        val chars = activeCharacteristics ?: throw IllegalStateException("No camera characteristics")
        val opt = activeOption ?: throw IllegalStateException("No camera option")
        val handler = bgHandler ?: throw IllegalStateException("No camera handler")

        val includeJpeg = jpegStreamActive && jpegReader != null
        val shot = PendingShot(expectJpeg = includeJpeg)
        activeShot = shot

        val builder = camera.createCaptureRequest(CameraDevice.TEMPLATE_STILL_CAPTURE).apply {
            addTarget(rawSurf)
            if (includeJpeg) {
                addTarget(jpegReader!!.surface)
            }
            // Request OEM lens shading correction map in CaptureResult when supported
            val lscModes = chars.get(CameraCharacteristics.STATISTICS_INFO_AVAILABLE_LENS_SHADING_MAP_MODES)
            if (lscModes != null && lscModes.contains(CameraMetadata.STATISTICS_LENS_SHADING_MAP_MODE_ON)) {
                set(CaptureRequest.STATISTICS_LENS_SHADING_MAP_MODE, CameraMetadata.STATISTICS_LENS_SHADING_MAP_MODE_ON)
            }
            if (manualIso != null && manualExposureNs != null) {
                set(CaptureRequest.CONTROL_MODE, CameraMetadata.CONTROL_MODE_OFF)
                set(CaptureRequest.CONTROL_AE_MODE, CameraMetadata.CONTROL_AE_MODE_OFF)
                set(CaptureRequest.CONTROL_AWB_MODE, CameraMetadata.CONTROL_AWB_MODE_OFF)
                set(CaptureRequest.CONTROL_AF_MODE, CameraMetadata.CONTROL_AF_MODE_OFF)
                set(CaptureRequest.SENSOR_SENSITIVITY, manualIso)
                set(CaptureRequest.SENSOR_EXPOSURE_TIME, manualExposureNs)
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.N) {
                    val boostRange = chars.get(CameraCharacteristics.CONTROL_POST_RAW_SENSITIVITY_BOOST_RANGE)
                    if (boostRange != null && boostRange.contains(100)) {
                        set(CaptureRequest.CONTROL_POST_RAW_SENSITIVITY_BOOST, 100)
                    }
                }
            } else {
                set(CaptureRequest.CONTROL_MODE, CameraMetadata.CONTROL_MODE_AUTO)
                set(CaptureRequest.CONTROL_AE_MODE, CameraMetadata.CONTROL_AE_MODE_ON)
                set(CaptureRequest.CONTROL_AWB_MODE, CameraMetadata.CONTROL_AWB_MODE_AUTO)
                set(CaptureRequest.CONTROL_AF_MODE, CameraMetadata.CONTROL_AF_MODE_CONTINUOUS_PICTURE)
                if (opt.aeCompRange.lower != opt.aeCompRange.upper) {
                    set(CaptureRequest.CONTROL_AE_EXPOSURE_COMPENSATION, currentEvIndex)
                }
            }
        }

        val callback = object : CameraCaptureSession.CaptureCallback() {
            override fun onCaptureCompleted(
                session: CameraCaptureSession,
                request: CaptureRequest,
                result: TotalCaptureResult,
            ) {
                synchronized(shot.lock) {
                    shot.result = result
                    shot.trySignalReady()
                }
            }

            override fun onCaptureFailed(
                session: CameraCaptureSession,
                request: CaptureRequest,
                failure: CaptureFailure,
            ) {
                synchronized(shot.lock) {
                    shot.failedReason = "Capture failed (reason=${failure.reason})"
                    shot.trySignalReady()
                }
            }
        }

        // Note: For manual dark sweeps, settleManualExposure() already set a matching manual
        // repeating preview stream, so we do NOT stopRepeating() or revert to Auto AE here.

        session.capture(builder.build(), callback, handler)

        // Wait up to 8 seconds for full capture (or 5s if only waiting on optional JPEG)
        val completed = shot.doneLatch.await(8, TimeUnit.SECONDS)
        activeShot = null

        try {
            synchronized(shot.lock) {
                if (shot.failedReason != null) {
                    throw RuntimeException(shot.failedReason)
                }
                val result = shot.result ?: throw RuntimeException("Timed out waiting for CaptureResult")
                val rawImg = shot.rawImage ?: throw RuntimeException("Timed out waiting for RAW_SENSOR image")
                val jpegImg = shot.jpegImage

                val dynWhite = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.N) {
                    result.get(CaptureResult.SENSOR_DYNAMIC_WHITE_LEVEL)
                } else {
                    null
                }
                val whiteLevel = dynWhite
                    ?: chars.get(CameraCharacteristics.SENSOR_INFO_WHITE_LEVEL)
                    ?: 1023

                // 1. Write exact unpacked little-endian uint16 .raw16 + compute stats
                val raw16File = File(outDir, "$basename.raw16")
                val stats = RawWriter.writeRaw16AndAnalyze(
                    image = rawImg,
                    outFile = raw16File,
                    whiteLevel = whiteLevel,
                    roiSensorPx = roiSpec?.rawSensorPx,
                )

                // 2. Best-effort DNG via Android DngCreator (never fails the capture if HAL has missing tags)
                var dngSaved = false
                var dngError: String? = null
                val dngFile = File(outDir, "$basename.dng")
                try {
                    val dngCreator = DngCreator(chars, result)
                    try {
                        FileOutputStream(dngFile).use { fos ->
                            dngCreator.writeImage(fos, rawImg)
                        }
                    } finally {
                        dngCreator.close()
                    }
                    dngSaved = true
                } catch (e: Throwable) {
                    dngError = "${e.javaClass.simpleName}: ${e.message}"
                    Log.w(TAG, "DngCreator skipped for $basename: $dngError")
                    if (dngFile.exists()) dngFile.delete()
                }

                // 3. Save simultaneous OEM JPEG if received (remove any stale file on retake)
                var jpegSaved = false
                val jpegFile = File(outDir, "$basename.jpg")
                if (jpegImg != null) {
                    val buf = jpegImg.planes[0].buffer
                    val bytes = ByteArray(buf.remaining())
                    buf.get(bytes)
                    FileOutputStream(jpegFile).use { it.write(bytes) }
                    jpegSaved = true
                } else if (jpegFile.exists()) {
                    jpegFile.delete()
                }

                // 4. Write exhaustive per-shot metadata JSON
                val utcFmt = SimpleDateFormat("yyyy-MM-dd'T'HH:mm:ss.SSS'Z'", Locale.US).apply {
                    timeZone = TimeZone.getTimeZone("UTC")
                }
                val meta = JSONObject()
                meta.put("schema_version", 1)
                meta.put("basename", basename)
                meta.put("category_id", item.categoryId)
                meta.put("checklist_index", item.index)
                meta.put("checklist_title", item.title)
                meta.put("extra_tag", extraTag ?: JSONObject.NULL)
                meta.put("captured_utc", utcFmt.format(Date()))
                meta.put("camera_id", opt.cameraId)
                meta.put("cfa_pattern", opt.cfa)
                meta.put("sensor_orientation", opt.sensorOrientation)
                meta.put("requested_manual_iso", manualIso ?: JSONObject.NULL)
                meta.put("requested_manual_exposure_ns", manualExposureNs ?: JSONObject.NULL)
                meta.put("requested_ev_index", currentEvIndex)
                meta.put("timed_out_waiting_optional_jpeg", !completed && includeJpeg && !jpegSaved)
                meta.put("files", JSONObject().apply {
                    put("raw16", raw16File.name)
                    put("dng", if (dngSaved) dngFile.name else JSONObject.NULL)
                    put("dng_error", dngError ?: JSONObject.NULL)
                    put("oem_jpeg", if (jpegSaved) "$basename.jpg" else JSONObject.NULL)
                })
                meta.put("raw_stats", stats.toJson())
                if (roiSpec != null) {
                    meta.put("gray_roi", JSONObject().apply {
                        put("preview_norm", JSONObject().apply {
                            put("left", roiSpec.previewNorm.left)
                            put("top", roiSpec.previewNorm.top)
                            put("right", roiSpec.previewNorm.right)
                            put("bottom", roiSpec.previewNorm.bottom)
                        })
                        put("raw_sensor_norm", JSONObject().apply {
                            put("left", roiSpec.rawSensorNorm.left)
                            put("top", roiSpec.rawSensorNorm.top)
                            put("right", roiSpec.rawSensorNorm.right)
                            put("bottom", roiSpec.rawSensorNorm.bottom)
                        })
                        put("raw_sensor_px", Camera2JsonSerializer.serializeValue(roiSpec.rawSensorPx))
                        put("sensor_orientation", roiSpec.sensorOrientation)
                        put("display_rotation_deg", roiSpec.displayRotationDeg)
                        put("lens_facing", roiSpec.lensFacing)
                    })
                }
                meta.put("capture_result", Camera2JsonSerializer.serializeCaptureResult(result))
                File(outDir, "${basename}_meta.json").writeText(meta.toString(2))

                return stats
            }
        } finally {
            shot.closeImages()
        }
    }
}
