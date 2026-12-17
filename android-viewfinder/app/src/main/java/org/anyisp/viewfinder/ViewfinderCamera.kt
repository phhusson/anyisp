package org.anyisp.viewfinder

import android.annotation.SuppressLint
import android.content.Context
import android.graphics.ImageFormat
import android.graphics.SurfaceTexture
import android.hardware.camera2.CameraCaptureSession
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraDevice
import android.hardware.camera2.CameraManager
import android.hardware.camera2.CameraMetadata
import android.hardware.camera2.CaptureRequest
import android.hardware.camera2.CaptureResult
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
import java.io.File
import java.io.FileOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.Locale
import kotlin.math.abs

enum class AwbMode {
    ANYISP,
    OEM,
    LOCKED,
}

data class ViewfinderCameraOption(
    val cameraId: String,
    val facing: String,
    val cfaPattern: String,
    val cfaOffsetX: Int,
    val cfaOffsetY: Int,
    val rawSize: Size,
    val sensorOrientation: Int,
    val whiteLevel: Float,
    val staticBlackLevelRggb: FloatArray,
    val aeCompRange: Range<Int>,
    val aeCompStep: Float,
) {
    fun label(): String {
        val mp = (rawSize.width.toLong() * rawSize.height.toLong()) / 1_000_000.0
        return String.format(Locale.US, "Cam %s (%s %.1fMP %s)", cameraId, facing, mp, cfaPattern)
    }
}

data class ViewfinderHudInfo(
    val iso: Int?,
    val exposureNs: Long?,
    val cctK: Double,
    val gR: Float,
    val gB: Float,
    val rawW: Int,
    val rawH: Int,
    val uploadedW: Int,
    val uploadedH: Int,
    val decimated2x: Boolean,
)

class ViewfinderCamera(
    private val context: Context,
    private val renderer: RawIspRenderer,
    private val onRequestRender: () -> Unit,
    private val onHudUpdate: (ViewfinderHudInfo) -> Unit,
    private val onStatus: (String) -> Unit,
) {
    companion object {
        private const val TAG = "ViewfinderCamera"
    }

    private val cameraManager = context.getSystemService(Context.CAMERA_SERVICE) as CameraManager
    private val awbEngine = FastAwbEngine()

    private var bgThread: HandlerThread? = null
    private var bgHandler: Handler? = null

    private var cameraDevice: CameraDevice? = null
    private var captureSession: CameraCaptureSession? = null
    private var rawReader: ImageReader? = null
    private var dummyTex: SurfaceTexture? = null
    private var dummySurface: Surface? = null

    private var activeOpt: ViewfinderCameraOption? = null
    private var activeProfile: LoadedDeviceProfile? = null

    // Double-buffered direct ByteBuffers to avoid GC pressure on 30fps live stream
    private var ringBuffers: Array<ByteBuffer>? = null
    private var ringW = 0
    private var ringH = 0
    private var ringIdx = 0
    private var rowScratch: ByteArray? = null

    @Volatile
    var awbMode: AwbMode = AwbMode.ANYISP
    @Volatile
    var fastMode: Boolean = false
    @Volatile
    var lscEnabled: Boolean = true
    @Volatile
    var lutStrength: Float = 1.0f
    @Volatile
    var contrast: Float = 1.0f
    @Volatile
    var splitX: Float = -1.0f

    private var currentEvIndex: Int = 0
    private var frameCounter: Int = 0
    private var lastIso: Int? = null
    private var lastExpNs: Long? = null
    private var lastOemWb: FloatArray = floatArrayOf(1.65f, 1.0f, 1.65f)
    private var lastAwb: AwbEstimate = AwbEstimate(1.65f, 1.0f, 1.65f, 4800.0, 0.0)
    private var lastDynamicBlRggb: FloatArray? = null

    private val latestRawLock = Any()
    private var latestSlot: RawFrameSlot? = null

    fun startThread() {
        if (bgThread != null) return
        bgThread = HandlerThread("AnyISPViewfinderCam").apply { start() }
        bgHandler = Handler(bgThread!!.looper)
    }

    fun stopThread() {
        closeCamera()
        bgThread?.quitSafely()
        try { bgThread?.join(1000) } catch (_: InterruptedException) {}
        bgThread = null
        bgHandler = null
    }

    fun discoverRawCameras(): List<ViewfinderCameraOption> {
        val list = mutableListOf<ViewfinderCameraOption>()
        for (id in cameraManager.cameraIdList) {
            try {
                val chars = cameraManager.getCameraCharacteristics(id)
                val map = chars.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP) ?: continue
                val rawSizes = map.getOutputSizes(ImageFormat.RAW_SENSOR) ?: continue
                if (rawSizes.isEmpty()) continue

                // Prefer smallest RAW size >= 1280px if multiple exist (faster live viewfinder), else max
                val chosenRaw = rawSizes.minByOrNull { abs(it.width - 2048) } ?: rawSizes.first()
                val cfaCode = chars.get(CameraCharacteristics.SENSOR_INFO_COLOR_FILTER_ARRANGEMENT)
                val (cfaName, offX, offY) = when (cfaCode) {
                    CameraCharacteristics.SENSOR_INFO_COLOR_FILTER_ARRANGEMENT_GRBG -> Triple("GRBG", 1, 0)
                    CameraCharacteristics.SENSOR_INFO_COLOR_FILTER_ARRANGEMENT_GBRG -> Triple("GBRG", 0, 1)
                    CameraCharacteristics.SENSOR_INFO_COLOR_FILTER_ARRANGEMENT_BGGR -> Triple("BGGR", 1, 1)
                    else -> Triple("RGGB", 0, 0)
                }
                val facing = when (chars.get(CameraCharacteristics.LENS_FACING)) {
                    CameraCharacteristics.LENS_FACING_FRONT -> "FRONT"
                    CameraCharacteristics.LENS_FACING_EXTERNAL -> "EXT"
                    else -> "BACK"
                }
                val white = (chars.get(CameraCharacteristics.SENSOR_INFO_WHITE_LEVEL) ?: 1023).toFloat()
                val blPat = chars.get(CameraCharacteristics.SENSOR_BLACK_LEVEL_PATTERN)
                val nativeBl = IntArray(4)
                blPat?.copyTo(nativeBl, 0)
                val rggbBl = reorderNativeBlToRggb(nativeBl, cfaName)
                val aeRange = chars.get(CameraCharacteristics.CONTROL_AE_COMPENSATION_RANGE) ?: Range(0, 0)
                val aeStep = chars.get(CameraCharacteristics.CONTROL_AE_COMPENSATION_STEP)?.toFloat() ?: 0f

                list.add(
                    ViewfinderCameraOption(
                        cameraId = id,
                        facing = facing,
                        cfaPattern = cfaName,
                        cfaOffsetX = offX,
                        cfaOffsetY = offY,
                        rawSize = chosenRaw,
                        sensorOrientation = chars.get(CameraCharacteristics.SENSOR_ORIENTATION) ?: 90,
                        whiteLevel = white,
                        staticBlackLevelRggb = rggbBl,
                        aeCompRange = aeRange,
                        aeCompStep = aeStep,
                    )
                )
            } catch (e: Throwable) {
                Log.w(TAG, "Skip camera $id", e)
            }
        }
        list.sortWith(compareBy<ViewfinderCameraOption> { if (it.facing == "BACK") 0 else 1 })
        return list
    }

    private fun reorderNativeBlToRggb(native: IntArray, cfa: String): FloatArray = when (cfa) {
        "GRBG" -> floatArrayOf(native[1].toFloat(), native[0].toFloat(), native[3].toFloat(), native[2].toFloat())
        "GBRG" -> floatArrayOf(native[2].toFloat(), native[3].toFloat(), native[0].toFloat(), native[1].toFloat())
        "BGGR" -> floatArrayOf(native[3].toFloat(), native[2].toFloat(), native[1].toFloat(), native[0].toFloat())
        else -> floatArrayOf(native[0].toFloat(), native[1].toFloat(), native[2].toFloat(), native[3].toFloat())
    }

    @SuppressLint("MissingPermission")
    fun openCamera(opt: ViewfinderCameraOption, profile: LoadedDeviceProfile?) {
        closeCamera()
        startThread()
        val handler = bgHandler ?: return

        activeOpt = opt
        activeProfile = profile
        awbEngine.reset()
        currentEvIndex = 0
        frameCounter = 0
        lastDynamicBlRggb = null

        if (profile != null && profile.lscRgba8 != null) {
            renderer.setLscGrid(profile.lscRows, profile.lscCols, profile.lscRgba8)
        } else {
            renderer.setLscGrid(1, 1, null)
        }
        pushRenderState()

        // Tiny dummy SurfaceTexture keeps Qualcomm/Exynos 3A/AF engines active alongside RAW_SENSOR!
        dummyTex = SurfaceTexture(0).apply { setDefaultBufferSize(320, 240) }
        dummySurface = Surface(dummyTex)

        rawReader = ImageReader.newInstance(
            opt.rawSize.width,
            opt.rawSize.height,
            ImageFormat.RAW_SENSOR,
            3,
        ).apply {
            setOnImageAvailableListener({ reader ->
                val img = reader.acquireLatestImage() ?: return@setOnImageAvailableListener
                try {
                    handleIncomingRawImage(img)
                } finally {
                    img.close()
                }
            }, handler)
        }

        onStatus("Opening ${opt.label()}...")
        try {
            cameraManager.openCamera(
                opt.cameraId,
                object : CameraDevice.StateCallback() {
                    override fun onOpened(camera: CameraDevice) {
                        cameraDevice = camera
                        createSession(camera, withDummyPreview = true)
                    }

                    override fun onDisconnected(camera: CameraDevice) {
                        camera.close()
                        cameraDevice = null
                    }

                    override fun onError(camera: CameraDevice, error: Int) {
                        camera.close()
                        cameraDevice = null
                        onStatus("Camera error: $error")
                    }
                },
                handler,
            )
        } catch (e: Throwable) {
            onStatus("Failed to open camera: ${e.message}")
        }
    }

    @Suppress("DEPRECATION")
    private fun createSession(camera: CameraDevice, withDummyPreview: Boolean) {
        val handler = bgHandler ?: return
        val surfaces = mutableListOf<Surface>()
        rawReader?.surface?.let { surfaces.add(it) }
        if (withDummyPreview) {
            dummySurface?.let { surfaces.add(it) }
        }
        try {
            camera.createCaptureSession(
                surfaces,
                object : CameraCaptureSession.StateCallback() {
                    override fun onConfigured(session: CameraCaptureSession) {
                        captureSession = session
                        startRepeating(withDummyPreview)
                        onStatus("Live RAW GLES 3.0 active")
                    }

                    override fun onConfigureFailed(session: CameraCaptureSession) {
                        if (withDummyPreview) {
                            createSession(camera, withDummyPreview = false)
                        } else {
                            onStatus("Failed to configure RAW_SENSOR preview session")
                        }
                    }
                },
                handler,
            )
        } catch (e: Throwable) {
            if (withDummyPreview) {
                createSession(camera, withDummyPreview = false)
            } else {
                onStatus("Session error: ${e.message}")
            }
        }
    }

    private fun startRepeating(withDummyPreview: Boolean) {
        val camera = cameraDevice ?: return
        val session = captureSession ?: return
        val rawSurf = rawReader?.surface ?: return
        val opt = activeOpt ?: return
        val handler = bgHandler ?: return

        try {
            val req = camera.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW).apply {
                addTarget(rawSurf)
                if (withDummyPreview) dummySurface?.let { addTarget(it) }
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
                        lastIso = result.get(CaptureResult.SENSOR_SENSITIVITY)
                        lastExpNs = result.get(CaptureResult.SENSOR_EXPOSURE_TIME)
                        result.get(CaptureResult.COLOR_CORRECTION_GAINS)?.let { vec ->
                            val g = 0.5f * (vec.greenEven + vec.greenOdd)
                            if (g > 1e-4f) {
                                lastOemWb = floatArrayOf(
                                    (vec.red / g).coerceIn(0.8f, 4.0f),
                                    1.0f,
                                    (vec.blue / g).coerceIn(0.8f, 4.5f),
                                )
                            }
                        }
                        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.N) {
                            result.get(CaptureResult.SENSOR_DYNAMIC_BLACK_LEVEL)?.let { dbl ->
                                if (dbl.size == 4) {
                                    val ints = IntArray(4) { i -> dbl[i].toInt() }
                                    lastDynamicBlRggb = reorderNativeBlToRggb(ints, opt.cfaPattern)
                                }
                            }
                        }
                    }
                },
                handler,
            )
        } catch (e: Throwable) {
            Log.e(TAG, "Repeating preview request failed", e)
        }
    }

    fun setExposureCompensation(evIndex: Int) {
        val opt = activeOpt ?: return
        currentEvIndex = evIndex.coerceIn(opt.aeCompRange.lower, opt.aeCompRange.upper)
        bgHandler?.post { startRepeating(withDummyPreview = dummySurface != null) }
    }

    fun pushRenderState() {
        val opt = activeOpt ?: return
        val prof = activeProfile
        val bl = prof?.blackLevelRggb ?: lastDynamicBlRggb ?: opt.staticBlackLevelRggb
        val wl = prof?.whiteLevel ?: opt.whiteLevel

        val wb = when (awbMode) {
            AwbMode.ANYISP -> floatArrayOf(lastAwb.gR, 1.0f, lastAwb.gB)
            AwbMode.OEM -> lastOemWb.copyOf()
            AwbMode.LOCKED -> renderer.renderState.wbGains.copyOf()
        }
        val (cct, duv) = FastAwbEngine.estimateCctAndDuv(wb[0].toDouble(), wb[2].toDouble())
        val ccmCol = prof?.interpolateCcmColMajor(cct, duv) ?: LoadedDeviceProfile.CANONICAL_CCM_COL_MAJOR

        renderer.renderState = ViewfinderRenderState(
            cfaOffsetX = opt.cfaOffsetX,
            cfaOffsetY = opt.cfaOffsetY,
            blackLevel = bl.copyOf(),
            whiteLevel = wl,
            wbGains = wb,
            ccmColMajor = ccmCol,
            exposureScale = 1.0f,
            contrast = contrast,
            lutStrength = lutStrength,
            lscEnabled = lscEnabled,
            fastMode = fastMode,
            splitX = splitX,
            sensorOrientation = opt.sensorOrientation,
            mirrorX = (opt.facing == "FRONT"),
        )
        onRequestRender()
    }

    private fun handleIncomingRawImage(img: Image) {
        val opt = activeOpt ?: return
        val srcW = img.width
        val srcH = img.height
        val plane = img.planes[0]
        val rowStride = plane.rowStride
        val srcBuf = plane.buffer

        // Automatically decimate 2x (preserving Bayer 2x2 quad phase!) if texture exceeds GPU limit OR in Fast MSM8909 mode
        val decimate2x = (srcW > renderer.maxTextureSize || srcH > renderer.maxTextureSize) ||
            (fastMode && (srcW >= 2400 || srcH >= 1800))

        val dstW = if (decimate2x) ((srcW / 4) * 2) else srcW
        val dstH = if (decimate2x) ((srcH / 4) * 2) else srcH
        val dstBytes = dstW * dstH * 2

        if (ringBuffers == null || ringW != dstW || ringH != dstH) {
            ringBuffers = Array(2) { ByteBuffer.allocateDirect(dstBytes).order(ByteOrder.LITTLE_ENDIAN) }
            ringW = dstW
            ringH = dstH
            ringIdx = 0
        }
        val dst = ringBuffers!![ringIdx]
        ringIdx = (ringIdx + 1) and 1
        dst.clear()

        if (!decimate2x && rowStride == srcW * 2) {
            // Fast zero-loop bulk direct copy
            srcBuf.rewind()
            dst.put(srcBuf)
        } else if (!decimate2x) {
            val rowBytes = srcW * 2
            val scratch = rowScratch?.takeIf { it.size >= rowBytes } ?: ByteArray(rowBytes).also { rowScratch = it }
            for (y in 0 until srcH) {
                srcBuf.position(y * rowStride)
                srcBuf.get(scratch, 0, rowBytes)
                dst.put(scratch, 0, rowBytes)
            }
        } else {
            // Bayer-preserving 2x decimation: keep every even 2x2 Bayer quad (4x less upload & GPU bandwidth!)
            val srcRowBytes = srcW * 2
            val dstRowBytes = dstW * 2
            val scratch = rowScratch?.takeIf { it.size >= srcRowBytes } ?: ByteArray(srcRowBytes).also { rowScratch = it }
            val outRow = ByteArray(dstRowBytes)
            for (dy in 0 until dstH step 2) {
                val sy = dy * 2
                // Copy row sy (even row of quad) and sy+1 (odd row of quad)
                for (sub in 0..1) {
                    srcBuf.position((sy + sub) * rowStride)
                    srcBuf.get(scratch, 0, srcRowBytes)
                    var ox = 0
                    var sx = 0
                    while (ox < dstRowBytes) {
                        // Copy 2 pixels (4 bytes) per Bayer quad, then skip next 2 pixels (4 bytes)
                        outRow[ox] = scratch[sx]
                        outRow[ox + 1] = scratch[sx + 1]
                        outRow[ox + 2] = scratch[sx + 2]
                        outRow[ox + 3] = scratch[sx + 3]
                        ox += 4
                        sx += 8
                    }
                    dst.put(outRow, 0, dstRowBytes)
                }
            }
        }
        dst.rewind()

        val slot = RawFrameSlot(dstW, dstH, dst)
        synchronized(latestRawLock) { latestSlot = slot }

        // Run ultra-fast AWB every 4th frame (~7.5 Hz) asynchronously off the GL thread
        frameCounter++
        if (awbMode == AwbMode.ANYISP && (frameCounter == 1 || frameCounter % 4 == 0)) {
            val bl = activeProfile?.blackLevelRggb ?: lastDynamicBlRggb ?: opt.staticBlackLevelRggb
            val wl = activeProfile?.whiteLevel ?: opt.whiteLevel
            lastAwb = awbEngine.estimateFromRaw16(
                buf = dst,
                width = dstW,
                height = dstH,
                cfaOffsetX = opt.cfaOffsetX,
                cfaOffsetY = opt.cfaOffsetY,
                blackLevelRggb = bl,
                whiteLevel = wl,
            )
        }

        renderer.submitRawFrame(slot)
        pushRenderState()

        if (frameCounter == 1 || frameCounter % 6 == 0) {
            val wb = renderer.renderState.wbGains
            val (cct, _) = FastAwbEngine.estimateCctAndDuv(wb[0].toDouble(), wb[2].toDouble())
            onHudUpdate(
                ViewfinderHudInfo(
                    iso = lastIso,
                    exposureNs = lastExpNs,
                    cctK = cct,
                    gR = wb[0],
                    gB = wb[2],
                    rawW = srcW,
                    rawH = srcH,
                    uploadedW = dstW,
                    uploadedH = dstH,
                    decimated2x = decimate2x,
                )
            )
        }
    }

    fun saveLatestRaw16(outFile: File): Boolean {
        val slot = synchronized(latestRawLock) { latestSlot } ?: return false
        return try {
            val dup = slot.buffer.duplicate()
            dup.rewind()
            val bytes = ByteArray(dup.remaining())
            dup.get(bytes)
            FileOutputStream(outFile).use { it.write(bytes) }
            true
        } catch (e: Throwable) {
            Log.e(TAG, "Failed saving raw snapshot", e)
            false
        }
    }

    fun closeCamera() {
        try { captureSession?.close() } catch (_: Throwable) {}
        captureSession = null
        try { cameraDevice?.close() } catch (_: Throwable) {}
        cameraDevice = null
        try { rawReader?.close() } catch (_: Throwable) {}
        rawReader = null
        try { dummySurface?.release() } catch (_: Throwable) {}
        dummySurface = null
        try { dummyTex?.release() } catch (_: Throwable) {}
        dummyTex = null
    }
}
