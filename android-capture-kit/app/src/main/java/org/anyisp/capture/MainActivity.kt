package org.anyisp.capture

import android.Manifest
import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import android.content.pm.PackageManager
import android.graphics.Color
import android.graphics.SurfaceTexture
import android.hardware.camera2.CameraCharacteristics
import android.os.Bundle
import android.view.Surface
import android.view.TextureView
import android.view.View
import android.widget.AdapterView
import android.widget.ArrayAdapter
import android.widget.Button
import android.widget.FrameLayout
import android.widget.LinearLayout
import android.widget.SeekBar
import android.widget.Spinner
import android.widget.TextView
import android.widget.Toast
import androidx.appcompat.app.AlertDialog
import androidx.appcompat.app.AppCompatActivity
import androidx.core.app.ActivityCompat
import androidx.core.content.ContextCompat
import org.json.JSONArray
import java.util.Locale
import kotlin.math.min
import kotlin.math.roundToInt

class MainActivity : AppCompatActivity() {

    companion object {
        private const val REQ_CAMERA = 1001
    }

    private lateinit var spinnerCamera: Spinner
    private lateinit var btnChecklist: Button
    private lateinit var btnSessionInfo: Button
    private lateinit var previewContainer: FrameLayout
    private lateinit var textureView: TextureView
    private lateinit var roiOverlay: RoiOverlayView
    private lateinit var tvTelemetry: TextView
    private lateinit var tvStatusBanner: TextView
    private lateinit var tvStepTitle: TextView
    private lateinit var tvStepBadge: TextView
    private lateinit var tvStepInstruction: TextView
    private lateinit var rowEvControl: LinearLayout
    private lateinit var tvEvLabel: TextView
    private lateinit var seekEv: SeekBar
    private lateinit var btnResetEv: Button
    private lateinit var btnPrev: Button
    private lateinit var btnSkip: Button
    private lateinit var btnCapture: Button
    private lateinit var btnNext: Button

    private lateinit var sessionManager: SessionManager
    private lateinit var cameraController: CameraController

    private var cameraOptions: List<CameraOption> = emptyList()
    private var cameraInventory: JSONArray = JSONArray()
    private var selectedCamera: CameraOption? = null
    private var currentStepPos: Int = 0
    private var busyCapturing: Boolean = false
    private var suppressSpinnerCallback: Boolean = false

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        spinnerCamera = findViewById(R.id.spinnerCamera)
        btnChecklist = findViewById(R.id.btnChecklist)
        btnSessionInfo = findViewById(R.id.btnSessionInfo)
        previewContainer = findViewById(R.id.previewContainer)
        textureView = findViewById(R.id.textureView)
        roiOverlay = findViewById(R.id.roiOverlay)
        tvTelemetry = findViewById(R.id.tvTelemetry)
        tvStatusBanner = findViewById(R.id.tvStatusBanner)
        tvStepTitle = findViewById(R.id.tvStepTitle)
        tvStepBadge = findViewById(R.id.tvStepBadge)
        tvStepInstruction = findViewById(R.id.tvStepInstruction)
        rowEvControl = findViewById(R.id.rowEvControl)
        tvEvLabel = findViewById(R.id.tvEvLabel)
        seekEv = findViewById(R.id.seekEv)
        btnResetEv = findViewById(R.id.btnResetEv)
        btnPrev = findViewById(R.id.btnPrev)
        btnSkip = findViewById(R.id.btnSkip)
        btnCapture = findViewById(R.id.btnCapture)
        btnNext = findViewById(R.id.btnNext)

        sessionManager = SessionManager(this)
        cameraController = CameraController(
            context = this,
            onStatus = { msg -> runOnUiThread { setBanner(msg, isError = false, isWarning = false) } },
            onTelemetry = { t -> runOnUiThread { updateTelemetryUi(t) } },
            onCameraOpened = { opt, chars -> runOnUiThread { onCameraReady(opt, chars) } },
            onError = { err -> runOnUiThread { setBanner("ERROR: $err", isError = true, isWarning = false) } },
        )

        setupButtons()
        setupTextureListener()
        updateStepUi()

        if (hasCameraPermission()) {
            initCameras()
        } else {
            ActivityCompat.requestPermissions(this, arrayOf(Manifest.permission.CAMERA), REQ_CAMERA)
        }
    }

    override fun onResume() {
        super.onResume()
        cameraController.startBackgroundThread()
        if (hasCameraPermission() && textureView.isAvailable && selectedCamera != null) {
            openSelectedCamera()
        }
    }

    override fun onPause() {
        cameraController.stopBackgroundThread()
        super.onPause()
    }

    private fun hasCameraPermission(): Boolean =
        ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED

    override fun onRequestPermissionsResult(
        requestCode: Int,
        permissions: Array<out String>,
        grantResults: IntArray,
    ) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults)
        if (requestCode == REQ_CAMERA && grantResults.firstOrNull() == PackageManager.PERMISSION_GRANTED) {
            initCameras()
        } else {
            setBanner("Camera permission is required to capture RAW16 frames.", isError = true, isWarning = false)
        }
    }

    private fun initCameras() {
        val (opts, inv) = cameraController.discoverCameras()
        cameraOptions = opts
        cameraInventory = inv

        if (opts.isEmpty()) {
            setBanner("No Camera2 RAW_SENSOR-capable cameras found on this device.", isError = true, isWarning = false)
            btnCapture.isEnabled = false
            return
        }

        val labels = opts.map { it.displayLabel() }
        suppressSpinnerCallback = true
        val adapter = ArrayAdapter(this, android.R.layout.simple_spinner_item, labels).apply {
            setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item)
        }
        spinnerCamera.adapter = adapter
        spinnerCamera.onItemSelectedListener = object : AdapterView.OnItemSelectedListener {
            override fun onItemSelected(parent: AdapterView<*>?, view: View?, position: Int, id: Long) {
                if (suppressSpinnerCallback) {
                    suppressSpinnerCallback = false
                    return
                }
                val chosen = cameraOptions.getOrNull(position) ?: return
                if (chosen.cameraId != selectedCamera?.cameraId) {
                    selectedCamera = chosen
                    currentStepPos = 0
                    updateStepUi()
                    if (textureView.isAvailable) openSelectedCamera()
                }
            }

            override fun onNothingSelected(parent: AdapterView<*>?) {}
        }

        selectedCamera = opts.first()
        if (textureView.isAvailable) {
            openSelectedCamera()
        }
    }

    private fun setupTextureListener() {
        textureView.surfaceTextureListener = object : TextureView.SurfaceTextureListener {
            override fun onSurfaceTextureAvailable(surface: SurfaceTexture, width: Int, height: Int) {
                if (hasCameraPermission() && selectedCamera != null) {
                    openSelectedCamera()
                }
            }

            override fun onSurfaceTextureSizeChanged(surface: SurfaceTexture, width: Int, height: Int) {
                selectedCamera?.let { fitPreviewToAspect(it) }
            }

            override fun onSurfaceTextureDestroyed(surface: SurfaceTexture): Boolean = true
            override fun onSurfaceTextureUpdated(surface: SurfaceTexture) {}
        }
    }

    private fun openSelectedCamera() {
        val opt = selectedCamera ?: return
        val st = textureView.surfaceTexture ?: return
        fitPreviewToAspect(opt)
        cameraController.openCamera(opt, st)
    }

    private fun onCameraReady(opt: CameraOption, chars: CameraCharacteristics) {
        if (sessionManager.currentSessionDir == null || sessionManager.currentCameraId != opt.cameraId) {
            sessionManager.startNewSession(opt.cameraId, chars, cameraInventory)
        }
        configureEvSlider(opt)
        fitPreviewToAspect(opt)
        updateStepUi()
    }

    /**
     * Fits the TextureView and RoiOverlayView to the exact displayed camera aspect ratio so
     * touch coordinates on RoiOverlayView correspond 1:1 to normalized preview pixels.
     */
    private fun fitPreviewToAspect(opt: CameraOption) {
        val containerW = previewContainer.width
        val containerH = previewContainer.height
        if (containerW <= 0 || containerH <= 0) return

        val rotDeg = displayRotationDegrees()
        val relRot = (opt.sensorOrientation - rotDeg + 360) % 360
        val swapped = (relRot == 90 || relRot == 270)
        val dispW = if (swapped) opt.previewSize.height.toFloat() else opt.previewSize.width.toFloat()
        val dispH = if (swapped) opt.previewSize.width.toFloat() else opt.previewSize.height.toFloat()

        val scale = min(containerW / dispW, containerH / dispH)
        val targetW = (dispW * scale).roundToInt().coerceAtLeast(1)
        val targetH = (dispH * scale).roundToInt().coerceAtLeast(1)

        if (textureView.layoutParams.width != targetW || textureView.layoutParams.height != targetH) {
            textureView.layoutParams = FrameLayout.LayoutParams(targetW, targetH, android.view.Gravity.CENTER)
            roiOverlay.layoutParams = FrameLayout.LayoutParams(targetW, targetH, android.view.Gravity.CENTER)
        }
    }

    @Suppress("DEPRECATION")
    private fun displayRotationDegrees(): Int {
        val rot = if (android.os.Build.VERSION.SDK_INT >= android.os.Build.VERSION_CODES.R) {
            display?.rotation ?: Surface.ROTATION_0
        } else {
            windowManager.defaultDisplay.rotation
        }
        return when (rot) {
            Surface.ROTATION_90 -> 90
            Surface.ROTATION_180 -> 180
            Surface.ROTATION_270 -> 270
            else -> 0
        }
    }

    private fun configureEvSlider(opt: CameraOption) {
        val minEv = opt.aeCompRange.lower
        val maxEv = opt.aeCompRange.upper
        val span = maxEv - minEv
        if (span <= 0) {
            seekEv.isEnabled = false
            seekEv.max = 1
            seekEv.progress = 0
            tvEvLabel.text = "EV  N/A"
            return
        }
        seekEv.isEnabled = true
        seekEv.max = span
        seekEv.progress = (0 - minEv).coerceIn(0, span)
        tvEvLabel.text = "EV  0.0"

        seekEv.setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
            override fun onProgressChanged(seekBar: SeekBar?, progress: Int, fromUser: Boolean) {
                val evIndex = minEv + progress
                val evVal = evIndex * opt.aeCompStep
                tvEvLabel.text = String.format(Locale.US, "EV %+.1f", evVal)
                if (fromUser) {
                    cameraController.setExposureCompensation(evIndex)
                }
            }

            override fun onStartTrackingTouch(seekBar: SeekBar?) {}
            override fun onStopTrackingTouch(seekBar: SeekBar?) {}
        })
    }

    private fun setupButtons() {
        btnPrev.setOnClickListener {
            if (busyCapturing) return@setOnClickListener
            if (currentStepPos > 0) {
                currentStepPos--
                updateStepUi()
            }
        }

        btnNext.setOnClickListener {
            if (busyCapturing) return@setOnClickListener
            if (currentStepPos < CaptureChecklist.items.lastIndex) {
                currentStepPos++
                updateStepUi()
            } else {
                showSessionInfoDialog()
            }
        }

        btnSkip.setOnClickListener {
            if (busyCapturing) return@setOnClickListener
            val item = CaptureChecklist.items[currentStepPos]
            sessionManager.markSkipped(item.categoryId)
            if (currentStepPos < CaptureChecklist.items.lastIndex) {
                currentStepPos++
            }
            updateStepUi()
        }

        btnResetEv.setOnClickListener {
            val opt = selectedCamera ?: return@setOnClickListener
            val minEv = opt.aeCompRange.lower
            val maxEv = opt.aeCompRange.upper
            if (maxEv > minEv) {
                seekEv.progress = (0 - minEv).coerceIn(0, maxEv - minEv)
                cameraController.setExposureCompensation(0)
            }
        }

        btnChecklist.setOnClickListener { showChecklistDialog() }
        btnSessionInfo.setOnClickListener { showSessionInfoDialog() }

        btnCapture.setOnClickListener {
            if (busyCapturing) return@setOnClickListener
            val item = CaptureChecklist.items[currentStepPos]
            val opt = selectedCamera ?: return@setOnClickListener
            if (sessionManager.currentSessionDir == null) {
                setBanner("Session not initialized yet.", isError = true, isWarning = false)
                return@setOnClickListener
            }

            val roiSpec = if (item.mode == CaptureMode.GRAY_ROI) {
                roiOverlay.buildRoiSpec(
                    rawSize = opt.rawSize,
                    sensorOrientation = opt.sensorOrientation,
                    displayRotationDeg = displayRotationDegrees(),
                    lensFacing = opt.facing,
                )
            } else {
                null
            }

            setBusy(true)
            cameraController.captureChecklistItem(
                item = item,
                sessionManager = sessionManager,
                roiSpec = roiSpec,
            ) { result ->
                runOnUiThread {
                    setBusy(false)
                    result.onSuccess { outcome ->
                        setBanner(outcome.summaryMessage, isError = false, isWarning = outcome.isWarning)
                        updateStepUi()
                    }.onFailure { err ->
                        setBanner("Capture failed: ${err.message}", isError = true, isWarning = false)
                    }
                }
            }
        }
    }

    private fun setBusy(busy: Boolean) {
        busyCapturing = busy
        btnCapture.isEnabled = !busy
        btnPrev.isEnabled = !busy
        btnNext.isEnabled = !busy
        btnSkip.isEnabled = !busy
        spinnerCamera.isEnabled = !busy
        btnCapture.text = if (busy) "CAPTURING..." else captureButtonLabel()
    }

    private fun captureButtonLabel(): String {
        val item = CaptureChecklist.items[currentStepPos]
        val count = sessionManager.shotCount(item.categoryId)
        return when {
            item.mode == CaptureMode.MULTI_EXTRA -> if (count > 0) "ADD SHOT (#${count + 1})" else "CAPTURE"
            count > 0 -> "RETAKE"
            item.mode == CaptureMode.DARK_SWEEP -> "START DARK SWEEP"
            else -> "CAPTURE"
        }
    }

    private fun updateStepUi() {
        val item = CaptureChecklist.items[currentStepPos]
        val count = sessionManager.shotCount(item.categoryId)
        val skipped = sessionManager.isSkipped(item.categoryId)

        tvStepTitle.text = item.title
        tvStepInstruction.text = item.instruction

        when {
            count > 0 -> {
                tvStepBadge.text = if (count > 1) "DONE ($count)" else "DONE ✓"
                tvStepBadge.setBackgroundColor(Color.parseColor("#238636"))
            }
            skipped -> {
                tvStepBadge.text = "SKIPPED"
                tvStepBadge.setBackgroundColor(Color.parseColor("#6E7681"))
            }
            item.optional -> {
                tvStepBadge.text = "OPTIONAL"
                tvStepBadge.setBackgroundColor(Color.parseColor("#4C566A"))
            }
            else -> {
                tvStepBadge.text = "TODO"
                tvStepBadge.setBackgroundColor(Color.parseColor("#9E6A03"))
            }
        }

        roiOverlay.roiEnabled = (item.mode == CaptureMode.GRAY_ROI)
        rowEvControl.visibility = if (item.mode == CaptureMode.DARK_SWEEP) View.GONE else View.VISIBLE

        btnPrev.isEnabled = currentStepPos > 0 && !busyCapturing
        btnNext.text = if (currentStepPos == CaptureChecklist.items.lastIndex) "Finish" else "Next >"
        btnNext.backgroundTintList = android.content.res.ColorStateList.valueOf(
            Color.parseColor(if (count > 0) "#238636" else "#2B3342")
        )
        btnCapture.text = captureButtonLabel()

        val done = sessionManager.completedChecklistCount()
        btnChecklist.text = "List $done/${CaptureChecklist.items.size}"
    }

    private fun updateTelemetryUi(t: LiveTelemetry) {
        val isoStr = t.iso?.let { "ISO $it" } ?: "ISO --"
        val expStr = t.exposureNs?.let { ns ->
            val sec = ns / 1_000_000_000.0
            if (sec >= 0.5) String.format(Locale.US, "%.2fs", sec)
            else if (sec > 0.0) String.format(Locale.US, "1/%.0fs", 1.0 / sec)
            else "--s"
        } ?: "--s"
        val evStr = String.format(Locale.US, "EV %+.1f", t.evIndex * t.evStep)
        tvTelemetry.text = "$isoStr · $expStr · $evStr"
    }

    private fun setBanner(msg: String, isError: Boolean, isWarning: Boolean) {
        tvStatusBanner.text = msg
        val bg = when {
            isError -> "#CC8E1519"
            isWarning -> "#CC9A6700"
            else -> "#CC161B22"
        }
        tvStatusBanner.setBackgroundColor(Color.parseColor(bg))
        tvStatusBanner.setTextColor(Color.WHITE)
    }

    private fun showChecklistDialog() {
        val labels = CaptureChecklist.items.map { item ->
            val count = sessionManager.shotCount(item.categoryId)
            val prefix = when {
                count > 0 -> "[✓ ${count}] "
                sessionManager.isSkipped(item.categoryId) -> "[skip] "
                item.optional -> "[opt] "
                else -> "[   ] "
            }
            "$prefix${item.title}"
        }.toTypedArray()

        AlertDialog.Builder(this)
            .setTitle("Capture Checklist (${sessionManager.completedChecklistCount()}/${CaptureChecklist.items.size})")
            .setItems(labels) { _, which ->
                currentStepPos = which
                updateStepUi()
            }
            .setNegativeButton("Close", null)
            .show()
    }

    private fun showSessionInfoDialog() {
        val dir = sessionManager.currentSessionDir
        val path = dir?.absolutePath ?: "(not created yet)"
        val adbCmd = "adb pull \"$path\" ./captures/"
        val allRoot = sessionManager.sessionsRootDir().absolutePath
        val adbAllCmd = "adb pull \"$allRoot\" ./captures/"
        val done = sessionManager.completedChecklistCount()

        val msg = """
            Progress: $done / ${CaptureChecklist.items.size} checklist items completed.

            Current session folder:
            $path

            Pull this session:
            $adbCmd

            Pull ALL sessions on this phone:
            $adbAllCmd
        """.trimIndent()

        AlertDialog.Builder(this)
            .setTitle("Session & Export Path")
            .setMessage(msg)
            .setPositiveButton("Copy adb pull") { _, _ ->
                val cm = getSystemService(Context.CLIPBOARD_SERVICE) as ClipboardManager
                cm.setPrimaryClip(ClipData.newPlainText("adb pull", adbCmd))
                Toast.makeText(this, "Copied adb pull command", Toast.LENGTH_SHORT).show()
            }
            .setNeutralButton("New Session") { _, _ ->
                val opt = selectedCamera ?: return@setNeutralButton
                val cm = getSystemService(Context.CAMERA_SERVICE) as android.hardware.camera2.CameraManager
                val chars = cm.getCameraCharacteristics(opt.cameraId)
                sessionManager.startNewSession(opt.cameraId, chars, cameraInventory)
                currentStepPos = 0
                updateStepUi()
                setBanner("Started new session: ${sessionManager.currentSessionDir?.name}", isError = false, isWarning = false)
            }
            .setNegativeButton("Close", null)
            .show()
    }
}
